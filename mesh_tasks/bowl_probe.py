"""One-step counterfactuals on identical Newton states. Excluded from speed measurements."""

import argparse
import json
from unittest.mock import patch

import numpy as np
import warp as wp

import run_bowls
import run_sharpa
from bowl_ablation import OUT, advance, predict
from bowl_reduction import reduced_conversion
from check_bowls import assess
from sharpa import PERIOD, ROOT


class Probe:
    def __init__(self, seed, *, adaptive=False, steps=10, forces=False):
        adaptive = adaptive or forces
        self.substeps = steps
        self.dt = PERIOD / steps
        self.modes = ("base", "repeat", "adaptive" if adaptive else "bake")
        if forces:
            self.modes += ("stack",)
        self.modes += ("reduce",)  # Fixed reduction edits points and stiffness in place.
        self.forces = forces
        if not adaptive:
            self.cache = wp.array(np.load(OUT / str(seed) / "baked.npy"), dtype=float)
        self.index = wp.zeros(1, dtype=int)
        self.hits = wp.zeros(1, dtype=int)
        self.tick = 0
        self.steps = []
        self.records = []

    def prepare(self, pipe, engine, contacts, ctrl, s, t):
        assert engine.update_data_interval == 1
        d = engine.mjw_data
        assert engine.mjw_model.na == 0
        self.time = wp.empty_like(d.time)
        self.actual_time = d.time
        self.warm = wp.empty_like(d.qacc_warmstart)
        convert = type(engine)._convert_contacts_to_mjwarp
        self.reducers = {"reduce": reduced_conversion(convert)}
        if "adaptive" in self.modes:
            from adaptive_contact import reduced_conversion as adaptive_conversion

            self.reducers["adaptive"] = adaptive_conversion(convert)
            if self.forces:
                self.reducers["stack"] = adaptive_conversion(convert, keep_fingers=True)
                np.testing.assert_array_equal(engine.mjc_dof_to_newton_dof.numpy()[0], np.arange(87))
                np.testing.assert_array_equal(engine.mj_model.jnt_dofadr[-5:], np.arange(57, 87, 6))
        self.buffers = []
        with wp.ScopedCapture() as cap:
            for src, dst in ((s, t), (t, s)):
                src.clear_forces()
                pipe.collide(src, contacts)
                wp.copy(self.time, d.time)
                wp.copy(self.warm, d.qacc_warmstart)
                # Rebuild the MJWarp state and contact mapping each time. Only the
                # final branch changes contact buffers, after all full-contact solves.
                for mode in self.modes:
                    wp.copy(d.time, self.time)
                    wp.copy(d.qacc_warmstart, self.warm)
                    engine._invalidate_contact_fast_path()
                    if mode == "bake":
                        wp.launch(
                            predict, 57, inputs=[self.index, d.qacc_warmstart, d.nefc, self.cache, self.hits]
                        )
                    if mode in self.reducers:
                        with patch.object(type(engine), "_convert_contacts_to_mjwarp", self.reducers[mode]):
                            engine.step(src, dst, ctrl, contacts, self.dt)
                    else:
                        engine.step(src, dst, ctrl, contacts, self.dt)
                    fields = [d.solver_niter, d.nacon, dst.joint_qd, d.overflow]
                    if self.forces:
                        fields.append(d.qfrc_constraint)
                    self.buffers.append([wp.clone(x) for x in fields])
                # Advance the real trajectory with the original pipeline.
                wp.copy(d.time, self.time)
                wp.copy(d.qacc_warmstart, self.warm)
                pipe.collide(src, contacts)
                engine.step(src, dst, ctrl, contacts, self.dt)
                wp.launch(advance, 1, inputs=[self.index])
        self.graph = cap.graph

    def begin(self):
        pass

    def launch(self, graph, events):
        pairs = self.substeps // 2
        sample = self.tick // 6 % pairs if self.tick % 6 == 0 else -1
        wp.record_event(events[0])
        for j in range(pairs):
            if j == sample:
                start = self.substeps * self.tick + 2 * j
                self.steps.extend((start, start + 1))
                self.index.fill_(start)
                wp.capture_launch(self.graph)
            else:
                wp.capture_launch(graph)
        wp.record_event(events[1])

    def end(self):
        if self.tick % 6 == 0:
            for iterations, count, velocity, overflow, *forces in self.buffers:
                assert not overflow.numpy().any()
                extra = [forces[0].numpy()[0]] if forces else []
                self.records.append(
                    np.concatenate([iterations.numpy(), count.numpy(), velocity.numpy(), *extra])
                )
        self.tick += 1


def report(probe):
    data = np.asarray(probe.records).reshape(-1, len(probe.modes), 176 if probe.forces else 89)
    steps = np.asarray(probe.steps)
    assert np.isfinite(data).all() and len(steps) == len(data)
    np.savez_compressed(run_bowls.OUT / "samples.npz", steps=steps, data=data)
    keep = steps >= 30 * probe.substeps
    values = data[keep]
    substep = steps[keep] % probe.substeps
    delta = values - values[:, :1]
    out = {"samples": len(values)}
    if "adaptive" in probe.modes:
        ticks = steps[keep] // probe.substeps
        release = (ticks < 4800) & (ticks % 1200 >= 1060) & (ticks % 1200 < 1160)
        out.update(dt_ms=1000 * probe.dt, release_samples=int(release.sum()), modes=probe.modes)
    else:
        out["cache_hits_including_warmup"] = int(probe.hits.numpy()[0])
    for i, mode in enumerate(probe.modes):
        # Five free joints are stored as linear xyz then angular xyz.
        v = delta[:, i, 59:89].reshape(-1, 5, 6)
        dv = np.linalg.norm(v[:, :, :3], axis=2) * 1000
        dw = np.linalg.norm(v[:, :, 3:], axis=2)
        out[mode] = {
            "contacts": values[:, i, 1].mean(),
            "niter": values[:, i, 0].mean(),
            "mean_niter_by_substep": [values[substep == j, i, 0].mean() for j in range(probe.substeps)],
            "fewer_iterations": int((delta[:, i, 0] < 0).sum()),
            "more_iterations": int((delta[:, i, 0] > 0).sum()),
            "linear_rms_mm_s": np.sqrt(np.mean(dv**2)),
            "linear_p99_mm_s": np.percentile(dv, 99),
            "linear_peak_mm_s": dv.max(),
            "peak_time_s": float(steps[keep][dv.argmax() // 5] * probe.dt),
            "angular_rms_rad_s": np.sqrt(np.mean(dw**2)),
            "robot_rms_rad_s": np.sqrt(np.mean(delta[:, i, 2:59] ** 2)),
        }
        if "adaptive" in probe.modes:
            out[mode].update(
                release_linear_rms_mm_s=np.sqrt(np.mean(dv[release] ** 2)),
                release_linear_p99_mm_s=np.percentile(dv[release], 99),
                release_linear_peak_mm_s=dv[release].max(),
                release_peak_time_s=float(steps[keep][release][dv[release].argmax() // 5] * probe.dt),
                release_angular_rms_rad_s=np.sqrt(np.mean(dw[release] ** 2)),
            )
        if probe.forces:
            # Generalized force on each free joint, about the body origin.
            wrench = delta[:, i, -30:].reshape(-1, 5, 6)
            for key, vec in (("force_N", wrench[:, :, :3]), ("torque_Nm", wrench[:, :, 3:])):
                error = np.linalg.norm(vec, axis=2)
                out[mode][key] = {
                    "rms": np.sqrt(np.mean(error**2)),
                    "p99": np.percentile(error, 99),
                    "peak": error.max(),
                    "release_rms": np.sqrt(np.mean(error[release] ** 2)),
                    "release_peak": error[release].max(),
                }
    out["task_passed"] = assess(run_bowls.scene(), next(run_bowls.OUT.glob("hydro*.npz")))["passed"]
    print(out)
    (ROOT / "bowl_experiments").mkdir(exist_ok=True)
    (ROOT / "bowl_experiments" / f"{run_bowls.OUT.name}_{run_bowls.OUT.parent.name}.json").write_text(
        json.dumps(out, indent=2) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("seed", type=int)
    p.add_argument("--adaptive", action="store_true", help="Replace baking with adaptive contact reduction")
    p.add_argument(
        "--forces", action="store_true", help="Also compare stack-only reduction and constraint forces"
    )
    p.add_argument("--steps", type=int, choices=(2, 4, 6, 8, 10), default=10)
    args = p.parse_args()
    if args.forces:
        args.adaptive = True
    if not args.adaptive and args.steps != 10:
        p.error("The baked cache uses 10 steps per control interval")
    wp.config.log_level = wp.LOG_WARNING
    wp.init()
    wp.set_device("cuda:0")
    name = "force" if args.forces else "adaptive"
    run_bowls.OUT = OUT / str(args.seed) / (f"{name}_probe_{args.steps}" if args.adaptive else "probe")
    probe = Probe(args.seed, adaptive=args.adaptive, steps=args.steps, forces=args.forces)
    with patch.object(run_sharpa, "DT", probe.dt), patch.object(run_bowls, "DT", probe.dt):
        run_bowls.run("hydro", 4, False, args.seed, profile=probe)
    assert abs(probe.actual_time.numpy()[0] - probe.tick * PERIOD) < 0.03
    report(probe)
