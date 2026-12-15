"""Compare serial and concurrent MJWarp forward passes from the same live states."""

import json
import sys
from contextlib import nullcontext
from unittest.mock import patch

import numpy as np
import warp as wp

import realtime as rt
from sparse_fused import fused


class Probe(rt.Trial):
    def prepare(self, pipe, engine, contacts, ctrl, s, t):
        m, d = engine.mjw_model, engine.mjw_data
        assert not (m.na or m.ntendon or m.nacttrnbody or m.nsensor or engine.enable_sleeping)
        self.samples = []
        self.records = []
        self.stream = wp.Stream()
        branch = nullcontext()
        if self.tree:
            from tree_inertia import body_plan, setup, tree_solve

            self.tree_schedule = setup(m), body_plan(m)
            branch = tree_solve(m, self.tree_schedule)
        self.timers = [wp.Event(enable_timing=True) for _ in range(6)]
        self.times = []
        tile = rt.tiled_solve(m) if self.args.tile32 else nullcontext()
        with engine._scoped_mujoco_warp_execution(), tile, wp.ScopedCapture() as cap:
            s.clear_forces()
            pipe.collide(s, contacts)
            engine._apply_mjc_control(engine.model, s, ctrl, d)
            engine.mjw_model.opt.timestep.fill_(self.dt)
            warm = wp.clone(d.qacc_warmstart)
            clock = wp.clone(d.time)
            # The normal graph reloads qpos and qvel from s before its first step.
            for j, concurrent in enumerate((False, True, False)):
                engine._update_mjc_data(d, engine.model, s)
                wp.record_event(self.timers[2 * j], external=True)
                kernels = fused(m) if concurrent and self.fusion else nullcontext()
                with branch if concurrent else nullcontext(), kernels:
                    if concurrent:
                        rt.start_dynamics(m, d, self.stream)
                    engine._convert_contacts_to_mjwarp(engine.model, s, contacts)
                    if concurrent:
                        rt.finish_dynamics(m, d, self.stream, self.prefactor)
                    else:
                        engine._mujoco_warp_step()
                wp.record_event(self.timers[2 * j + 1], external=True)
                self.records.append(
                    [wp.clone(x) for x in (d.nefc, d.solver_niter, d.qacc_smooth, d.qvel, d.overflow)]
                )
                wp.copy(d.qacc_warmstart, warm)
                wp.copy(d.time, clock)
        self.graph = cap.graph

    def launch(self, graph, events):
        if self.ticks % 5 == 0:
            wp.capture_launch(self.graph)
            self.probe_collisions += 1
            self.samples.append([[x.numpy().copy().ravel() for x in row] for row in self.records])
            self.times.append(
                [1000 * wp.get_event_elapsed_time(a, b) for a, b in zip(self.timers[::2], self.timers[1::2])]
            )
        super().launch(graph, events)

    def report(self):
        rows, nit, smooth, velocity, overflow = (
            np.asarray([[record[k] for record in sample] for sample in self.samples]) for k in range(5)
        )
        assert (rows == rows[:, :1]).all() and not overflow.any() and np.isfinite(velocity).all()
        report = {"samples": len(rows), "peak_rows": int(rows.max())}
        for name, k in (("concurrent", 1), ("serial_repeat", 2)):
            delta = velocity[:, k].astype(float) - velocity[:, 0]
            report[name] = {
                "smooth_relative": float(
                    np.linalg.norm(smooth[:, k] - smooth[:, 0]) / np.linalg.norm(smooth[:, 0])
                ),
                "smooth_max_abs": float(np.max(np.abs(smooth[:, k] - smooth[:, 0]))),
                "velocity_rms": np.sqrt(np.mean(delta**2)),
                "velocity_max_abs": np.max(np.abs(delta)),
                "different_iterations": int(np.sum(nit[:, k] != nit[:, 0])),
            }
        report["median_us"] = np.median(self.times[6:], axis=0).tolist()
        return report


if __name__ == "__main__":
    wp.config.log_level = wp.LOG_WARNING
    wp.init()
    wp.set_device("cuda:0")
    task = sys.argv[1]
    steps = {"bowls": "4", "l1": "5", "l2": "6"}[task]
    fusion = "--fusion" in sys.argv[2:]
    flags = ["probe", task, "--batch", "--broad", "explicit"]
    if fusion:
        flags += ["--jacobian", "sparse", "--hydro-routes", "--grid", "32768", "--compact-hydro"]
        flags += ["--ls-threads", "64" if task == "l2" else "128"]
        if task == "bowls":
            flags += ["--tile32"]
    else:
        flags += ["--steps", steps]
    test = Probe(rt.parse_args(flags))
    test.fusion = fusion
    test.prefactor = "--prefactor" in sys.argv[2:]
    test.tree = fusion or "--tree" in sys.argv[2:]
    assert not (test.tree and test.prefactor)
    with patch.object(rt, "Trial", return_value=test), patch.object(rt, "OUT", rt.ROOT / "results/streams"):
        result = rt.experiment(test.args)
    report = dict(test.report(), passed=result["passed"], dt_ms=result["dt_ms"])
    name = "fusion" if fusion else "tree" if test.tree else "prefactor" if test.prefactor else "streams"
    path = rt.ROOT / f"realtime/{name}_{task}.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(report)
