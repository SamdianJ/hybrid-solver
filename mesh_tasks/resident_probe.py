"""Time each solver on every input of the resident 384-contact CUDA graph."""

import argparse
import json
from contextlib import nullcontext
from unittest.mock import patch

import numpy as np
import warp as wp
from mujoco_warp._src import solver

import folded
import realtime as rt
from sparse_fused import fused


class Resident(rt.Trial):
    def __init__(self, args, reverse):
        super().__init__(args)
        self.order = ["control", "terms", "fold", "repeat"]
        if reverse:
            self.order[1:3] = reversed(self.order[1:3])
        self.states = args.steps * len(self.order)
        self.niter = wp.empty(self.states, dtype=int)
        self.rows = wp.empty(self.states, dtype=int)
        self.overflows = wp.empty(self.states, dtype=int)
        self.starts = []
        self.stops = []
        self.original = solver.solve
        self.samples = []

    def solve(self, m, d):
        assert d.naconmax == 384 and d.njmax == 1232
        for k in self.order:
            ctx = nullcontext()
            if k == "terms":
                ctx = fused(m, contact_terms=True)
            elif k == "fold":
                ctx = patch.object(solver, "_solve", folded.solve)
            i = len(self.starts)
            self.starts.append(wp.Event(enable_timing=True))
            self.stops.append(wp.Event(enable_timing=True))
            wp.record_event(self.starts[i], external=True)
            with ctx:
                self.original(m, d)
            wp.record_event(self.stops[i], external=True)
            wp.copy(self.niter, d.solver_niter, dest_offset=i, count=1)
            wp.copy(self.rows, d.nefc, dest_offset=i, count=1)
            wp.copy(self.overflows, d.overflow, dest_offset=i, count=1)

    def end(self):
        super().end()
        assert len(self.starts) == self.states and not self.overflows.numpy().any()
        us = [wp.get_event_elapsed_time(a, b) * 1000 for a, b in zip(self.starts, self.stops, strict=True)]
        self.samples.append(np.column_stack((us, self.niter.numpy(), self.rows.numpy())))


def summarize(us, nit, rows, order):
    assert np.isfinite(us).all() and us.min() > 0 and nit.max() < 30
    assert (rows[:, 1:] == rows[:, :1]).all()
    baseline = (us[:, 0] + us[:, -1]) * 0.5
    info = {"samples": len(us), "peak_rows": int(rows.max()), "peak_iterations": int(nit.max())}
    for key, mask in (
        ("all", rows[:, 0] >= 0),
        ("many", rows[:, 0] >= 400),
        ("grasp_20s", (np.arange(len(us)) + 300) // 2000 == 20),
    ):
        data = {"samples": int(mask.sum())}
        for j, name in enumerate(order):
            x = us[mask, j]
            data[name] = {
                "mean_us": float(x.mean()),
                "p95_us": float(np.percentile(x, 95)),
                "paired_speed": float(np.median(baseline[mask] / x)),
                "total_speed": float(baseline[mask].sum() / x.sum()),
                "mean_niter": float(nit[mask, j].mean()),
                "changed": int((nit[mask, j] != nit[mask, 0]).sum()),
            }
        info[key] = data
    return info


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=3)
    p.add_argument("--reverse", action="store_true")
    cfg = p.parse_args()
    wp.config.log_level = wp.LOG_WARNING
    wp.init()
    wp.set_device("cuda:0")
    name = f"resident_{cfg.seed}" + ("_reverse" if cfg.reverse else "")
    a = rt.parse_args([name, "bowls", "--keep-dt", "--seed", str(cfg.seed)])
    probe = Resident(a, cfg.reverse)
    folder = rt.ROOT / "results/streams"
    with (
        patch.object(rt, "Trial", return_value=probe),
        patch.object(rt, "OUT", folder),
        patch.object(solver, "solve", probe.solve),
    ):
        trial = rt.experiment(a)
    us, nit, rows = np.asarray(probe.samples).reshape(-1, len(probe.order), 3).transpose(2, 0, 1)
    assert len(us) == trial["steps"] == 49200
    np.savez_compressed(folder / name / "samples.npz", us=us, nit=nit, rows=rows, names=probe.order)
    result = summarize(us[300:], nit[300:], rows[300:], probe.order)
    result.update(seed=cfg.seed, order=probe.order, passed=trial["passed"], valid=trial["valid"])
    print(result)
    (rt.ROOT / f"realtime/{name}.json").write_text(json.dumps(result, indent=2) + "\n")
