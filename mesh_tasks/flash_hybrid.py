"""Compare a single CPU MuJoCo world coupled synchronously to Newton's GPU hydroelastic contacts.

This is an analytical alternative to FlashNeRD. All steps, copies, waits, controls and
diagnostics count toward wall RTF. No contact or state is taken from an earlier rollout.
"""

import argparse
import json
import time
from types import SimpleNamespace
from unittest.mock import patch

import mujoco as mj
import numpy as np
import warp as wp
from mujoco_warp._src.types import vec5

from bowl_reduction import reduced_conversion
from flash_native import native, sync_model
from realtime import TASKS, record_hydro, setup_hydro
from run_sharpa import pipeline
from sharpa import PERIOD, ROOT


@wp.kernel
def pack(
    used: wp.array[int],
    raw: wp.array[int],
    a: wp.array[int],
    b: wp.array[int],
    k: wp.array[float],
    dist: wp.array[float],
    margin: wp.array[float],
    dim: wp.array[int],
    geom: wp.array[wp.vec2i],
    pos: wp.array[wp.vec3],
    frame: wp.array[wp.mat33],
    friction: wp.array[vec5],
    imp: wp.array[vec5],
    ref: wp.array[wp.vec2],
    ref_friction: wp.array[wp.vec2],
    out: wp.array2d[float],
):
    i = wp.tid()
    row = i + 1
    if i == 0:
        out[0, 0] = float(used[0])
        out[0, 1] = float(raw[0])
        out[0, 2] = float(out.shape[0] - 1)
    # There are fewer than 64 shape IDs in each hydroelastic scene. Preserve them separately from reduced contacts.
    if i < raw[0]:
        code = float(1 + 64 * a[i] + b[i])
        out[row, 31] = wp.where(k[i] > 0.0, code, -code)
    if i >= used[0]:
        return
    out[row, 0] = dist[i]
    out[row, 1] = margin[i]
    out[row, 2] = float(dim[i])
    for j in range(2):
        out[row, 3 + j] = float(geom[i][j])
        out[row, 27 + j] = ref[i][j]
        out[row, 29 + j] = ref_friction[i][j]
    for j in range(3):
        out[row, 5 + j] = pos[i][j]
        for c in range(3):
            out[row, 8 + 3 * j + c] = frame[i][j, c]
    for j in range(5):
        out[row, 17 + j] = friction[i][j]
        out[row, 22 + j] = imp[i][j]


class Hybrid:
    def __init__(self, args):
        self.args = args
        self.dt = PERIOD / args.steps
        self.lib = native()
        self.period_ms = []
        self.peaks = wp.zeros(13 if args.compact else 10, dtype=int)
        self.audit = np.zeros(10, dtype=np.int64)

    def capture(self, model, mode, mx):
        assert mode == "hydro" and model.shape_count <= 64
        self.capacity = mx
        broad = "explicit" if self.args.routes else "sap"
        pipe, engine, contact, control, s, t = pipeline(
            model, mode, mx, broad_phase=broad, compact=self.args.compact
        )
        m = sync_model(engine)
        assert m.nv == {"bowls": 87, "l1": 31, "l2": 35}[self.args.task] and m.npair == 0
        self.free_count = m.nq - m.nv
        if self.args.task == "l1":
            np.testing.assert_allclose(m.body_pos[-1], [0, 0, 0.04325], atol=1.0e-7)
            np.testing.assert_array_equal(m.jnt_type[-2:], [mj.mjtJoint.mjJNT_SLIDE, mj.mjtJoint.mjJNT_HINGE])
        assert m.opt.integrator == mj.mjtIntegrator.mjINT_IMPLICITFAST
        assert not m.opt.disableflags & mj.mjtDisableBit.mjDSBL_CONTACT
        np.testing.assert_array_equal(engine.mjc_body_to_newton.numpy()[0], np.arange(-1, m.nbody - 1))
        np.testing.assert_array_equal(engine.mjc_dof_to_newton_dof.numpy()[0], np.arange(m.nv))
        np.testing.assert_array_equal(m.actuator_trnid[:, 0], np.arange(m.nu))
        m.opt.timestep = self.dt
        self.template_tolerance = m.opt.tolerance
        self.mjw_tolerance = float(engine.mjw_model.opt.tolerance.numpy()[0])
        if self.args.match_tolerance:
            m.opt.tolerance = self.mjw_tolerance
        if self.args.jacobian:
            m.opt.jacobian = getattr(mj.mjtJacobian, "mjJAC_" + self.args.jacobian.upper())
        m.opt.iterations = self.args.iterations
        self.sparse = bool(mj.mj_isSparse(m))
        assert m.opt.cone == mj.mjtCone.mjCONE_ELLIPTIC
        for mask in (m.geom_contype, m.geom_conaffinity, m.body_contype, m.body_conaffinity):
            mask.fill(0)
        self.d = mj.MjData(m)
        engine._update_mjc_data(self.d, model, s)
        self.poses = wp.empty_like(s.body_q, device="cpu", pinned=True)
        wp.copy(self.poses, s.body_q)
        self.body = self.poses.numpy()
        buf = wp.empty((mx + 1, 32), dtype=float)
        self.payload = wp.empty_like(buf, device="cpu", pinned=True)
        self.rows = self.payload.numpy()
        self.ptr = (m._address, self.d._address)
        self.twists = wp.empty_like(s.body_qd, device="cpu", pinned=True)
        wp.copy(self.twists, s.body_qd)
        self.finish_ptr = (
            *self.ptr,
            self.payload.ptr,
            self.poses.ptr,
            self.twists.ptr,
            self.audit.ctypes.data,
        )
        self.convert = type(engine)._convert_contacts_to_mjwarp
        if self.args.reduce:
            self.convert = reduced_conversion(self.convert)
        if self.args.adaptive:
            import adaptive_contact

            self.convert = adaptive_contact.reduced_conversion(self.convert)

        narrow = pipe.narrow_phase
        self.limits = setup_hydro(
            model, narrow, self.args.routes, 32768 if self.args.routes else None, self.args.compact
        )
        d = engine.mjw_data
        c = d.contact
        assert d.naconmax == mx
        with wp.ScopedCapture() as cap:
            wp.copy(s.body_q, self.poses)
            wp.copy(s.body_qd, self.twists)
            pipe.collide(s, contact)
            record_hydro(narrow, self.peaks)
            self.convert(engine, model, s, contact)
            wp.launch(
                pack,
                mx,
                inputs=[
                    d.nacon,
                    contact.rigid_contact_count,
                    contact.rigid_contact_shape0,
                    contact.rigid_contact_shape1,
                    contact.rigid_contact_stiffness,
                    c.dist,
                    c.includemargin,
                    c.dim,
                    c.geom,
                    c.pos,
                    c.frame,
                    c.friction,
                    c.solimp,
                    c.solref,
                    c.solreffriction,
                    buf,
                ],
            )
            wp.copy(self.payload, buf)
        self.buf = buf
        # Warm up only collision and packing. No CPU state is advanced.
        wp.capture_launch(cap.graph)
        wp.synchronize_stream()
        self.peaks.zero_()
        self.generation = contact.contact_generation
        self.start_generation = int(self.generation.numpy()[0])
        ctrl = SimpleNamespace(
            joint_target_q=wp.empty_like(control.joint_target_q, device="cpu"),
            joint_f=wp.empty_like(control.joint_f, device="cpu"),
        )
        self.target = ctrl.joint_target_q.numpy()
        self.force = ctrl.joint_f.numpy()
        return pipe, engine, contact, ctrl, s, t, cap

    def prepare(self, *components):
        pass

    def begin(self):
        if not self.period_ms:
            self.wall_start = time.time()
        self.start = time.perf_counter()

    def launch(self, graph, events):
        self.d.ctrl[:] = self.target[: self.d.ctrl.size]
        self.d.qfrc_applied[:] = self.force
        wp.record_event(events[0])
        for _ in range(self.args.steps):
            wp.capture_launch(graph)
            self.lib.prepare(*self.ptr)
            wp.synchronize_stream()
            status = self.lib.finish(*self.finish_ptr)
            if status < 0:
                raise RuntimeError((self.d.time, status, self.rows[0, :2]))
        wp.record_event(events[1])
        wp.synchronize_event(events[1])

    def read(self, tick):
        d = self.d
        raw = int(self.rows[0, 1])
        codes = self.rows[1 : raw + 1, 31].astype(int)
        ids = np.abs(codes) - 1
        a, b = np.sort([ids // 64, ids % 64], axis=0)
        q = d.qpos.astype("f")
        if self.free_count:
            tail = q[-7 * self.free_count :].reshape(-1, 7)
            tail[:, 3:] = tail[:, [4, 5, 6, 3]]
        counts = [raw, np.count_nonzero(codes > 0), d.ncon, d.nefc, d.solver_niter.sum()]
        if d.warning.number.any() or not np.isfinite(q).all():
            raise RuntimeError((tick, d.warning.number))
        return q, self.body.copy(), a, b, counts

    def end(self):
        self.period_ms.append((time.perf_counter() - self.start) * 1000)


def run(args):
    rt = Hybrid(args)
    task, checker = TASKS[args.task]
    bowls = args.task == "bowls"
    out = ROOT / "results/flash" / args.trial / "hybrid" / (str(args.seed) if bowls else args.task)
    out.mkdir(parents=True, exist_ok=True)
    with patch.multiple(task, OUT=out, DT=rt.dt, capture=rt.capture, make_reader=lambda *_: rt.read):
        if bowls:
            task.run("hydro", args.cycles, False, args.seed, profile=rt)
        elif args.task == "l1":
            task.run("hydro", args.cycles, False, profile=rt)
        else:
            task.run("hydro", args.cycles, False, False, profile=rt)
    path = out / ("hydro.npz" if args.seed == 3 else f"hydro_{args.seed}.npz")
    info = json.loads(path.with_suffix(".json").read_text())
    # CUDA events bracket all substeps, including gaps while waiting for the CPU solver.
    info.setdefault("steps", len(rt.period_ms) * args.steps)
    info["mixed_span_rtf"] = info.pop("gpu_rtf")
    info["backend"] = "GPU Newton collision + CPU MuJoCo solve"
    path.with_suffix(".json").write_text(json.dumps(info, indent=2) + "\n")
    assert info["steps"] == len(rt.period_ms) * args.steps and info["dt"] == rt.dt
    assert abs(rt.d.time - info["steps"] * rt.dt) < 1.0e-6
    assert abs(info["rtf"] * info["wall_s"] - rt.d.time) < 1.0e-6
    assert sum(rt.period_ms) <= 1000 * info["wall_s"]
    checks = checker.assess(checker.scene(), path)
    peaks = rt.peaks.numpy().tolist()
    limits = list(map(int, rt.limits))
    valid = all(n <= limit for n, limit in zip(peaks, limits, strict=True))
    steps, peak, cap, warnings, raw, used, rows, total, iterations, generated = map(int, rt.audit)
    updates = int(rt.generation.numpy()[0]) - rt.start_generation
    valid = valid and updates == steps == info["steps"] and not cap and not warnings and raw < rt.capacity
    valid = valid and (args.reduce or args.adaptive or total == generated)
    result = {
        "steps": steps,
        "collision_updates": updates,
        "peak_iterations": peak,
        "iteration_limit_steps": cap,
        "iteration_limit_pct": 100 * cap / steps,
        "warnings_mask": warnings,
        "warnings": rt.d.warning.number.tolist(),
        "peak_raw": raw,
        "peak_used": used,
        "peak_rows": rows,
        "contacts": total / steps,
        "raw_contacts": generated / steps,
        "mean_max_island_iterations": iterations / steps,
        "sparse": rt.sparse,
        "template_tolerance": rt.template_tolerance,
        "mjw_tolerance": rt.mjw_tolerance,
        "tolerance": rt.d.model.opt.tolerance,
        "args": vars(args),
        "sim_s": rt.d.time,
        "wall_start_unix": rt.wall_start,
        "wall_s": info["wall_s"],
        "rtf": info["rtf"],
        "loop_us": info["wall_s"] * 1.0e6 / info["steps"],
        "p95_period_ms": np.percentile(rt.period_ms, 95),
        "over_5ms_pct": 100 * np.mean(np.array(rt.period_ms) > 5.0),
        "hydro_peaks": peaks,
        "hydro_limits": limits,
        "valid": valid,
        "passed": valid and checks["passed"],
        "audit": checks,
    }
    np.save(out / "period_ms.npy", rt.period_ms)
    (out / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print("RESULT", json.dumps(result))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("trial")
    p.add_argument("--task", choices=("bowls", "l1", "l2"), default="bowls")
    p.add_argument("--steps", type=int, choices=range(2, 11), default=10)
    p.add_argument("--seed", type=int, default=3)
    reduction = p.add_mutually_exclusive_group()
    reduction.add_argument("--reduce", action="store_true")
    reduction.add_argument("--adaptive", action="store_true")
    p.add_argument("--routes", action="store_true")
    p.add_argument("--compact", action="store_true", help="smaller mesh/table queues and grid")
    p.add_argument("--jacobian", choices=("dense", "sparse"))
    p.add_argument("--iterations", type=int, default=30)
    p.add_argument("--match-tolerance", action="store_true", help="use MJWarp's effective solver tolerance")
    p.add_argument("--cycles", type=int)
    wp.config.log_level = wp.LOG_WARNING
    wp.init()
    wp.set_device("cuda:0")
    args = p.parse_args()
    if args.task != "bowls" and (args.reduce or args.adaptive or args.seed != 3):
        p.error("Only bowls supports a reducer or layout seed")
    if args.compact and (args.task != "bowls" or not args.routes):
        p.error("--compact requires bowls and --routes")
    if args.cycles is None:
        args.cycles = 4 if args.task == "bowls" else 14
    if not 1 <= args.cycles <= (4 if args.task == "bowls" else 14):
        p.error("Invalid cycle count")
    if args.iterations < 1:
        p.error("iterations must be positive")
    run(args)
