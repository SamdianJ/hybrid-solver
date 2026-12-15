"""Test the sparse tree inverse on native poses against dense FP64 solves."""

import json
from unittest.mock import patch

import mujoco as mj
import numpy as np
import warp as wp

import realtime as rt
from flash_native import sync_model
from tree_inertia import _inverse, setup


class Ready(Exception):
    pass


def verify(task):
    module = rt.TASKS[task][0]
    # The three contact modes share rigid bodies. Build the convex version on CPU.
    with patch.object(module, "capture", side_effect=Ready) as capture:
        try:
            module.run(
                "convex",
                4 if task == "bowls" else 14,
                False,
                *{"bowls": (3,), "l1": (), "l2": (False,)}[task],
            )
        except Ready:
            model, mode, _ = capture.call_args.args
    _, engine, _, _, state, _ = rt.run_sharpa.pipeline(model, mode, 160)
    m = sync_model(engine)
    mw = engine.mjw_model
    schedule = setup(mw)
    m.opt.disableflags |= mj.mjtDisableBit.mjDSBL_CONTACT
    d = mj.MjData(m)
    with np.load(rt.OUT / f"ref/{task}/hydro/3/hydro.npz") as frames:
        q = frames["joint"]
    summary = {}
    n = m.nv
    out = wp.empty((1, n), dtype=float)
    rhs = wp.empty_like(out)
    mass = wp.empty_like(engine.mjw_data.M)
    step = wp.array([0.0005], dtype=float)
    rng = np.random.default_rng(3)
    full = np.empty((n, n), dtype="d")
    rows = np.repeat(np.arange(n), mw.M_rownnz.numpy())
    cols = mw.M_colind.numpy()
    mask = np.ones_like(full, dtype=bool)
    mask[rows, cols] = mask[cols, rows] = False
    shift = np.diag(schedule[-1].numpy().astype(float)) * 0.0005
    for part in range(2):
        err = []
        res = []
        off = 0.0
        for pose in q:
            state.joint_q.assign(pose)
            engine._update_mjc_data(d, engine.model, state)
            mj.mj_fwdPosition(m, d)
            mj.mj_fullM(m, d, full)
            off = max(off, np.max(np.abs(full[mask])))
            M = full.astype("f")
            mass.numpy()[0] = M[rows, cols]
            y = rng.normal(size=n).astype("f")
            rhs.numpy()[0] = y
            wp.launch_tiled(
                _inverse, dim=1, inputs=[mass, rhs, out, *schedule, step, bool(part)], block_dim=128
            )
            mat = M + part * shift
            actual = out.numpy()[0].astype(float)
            expected = np.linalg.solve(mat, y)
            res.append(np.linalg.norm(mat @ actual - y) / np.linalg.norm(y))
            err.append(np.linalg.norm(expected - actual) / np.linalg.norm(expected))
        values = {
            "poses": len(err),
            "max_off_pattern": float(off),
            "relative_max": max(err),
            "relative_median": np.median(err),
            "residual_max": max(res),
        }
        print(task, part, values, flush=True)
        assert off < 1e-10 and max(err) < 2e-5 and max(res) < 2e-4
        summary[task + ("_implicit" if part else "_smooth")] = values
    return summary


if __name__ == "__main__":
    wp.config.log_level = wp.LOG_WARNING
    wp.init()
    wp.set_device("cpu")
    results = {}
    for task in ("l1", "l2", "bowls"):
        results.update(verify(task))
    (rt.ROOT / "realtime/tree_states.json").write_text(json.dumps(results, indent=2) + "\n")
