"""Compare contact-wise assembly with the original sparse Newton update on identical inputs."""

import argparse
import json
from contextlib import nullcontext
from functools import partial
from unittest.mock import patch

import numpy as np
import warp as wp
from mujoco_warp._src import solver

import folded
import run_bowls
from block_direction import block_direction
from check_bowls import assess, scene
from group_search import grouped
from neural_probe import Probe
from neural_start import AlternatingStart
from sharpa import ROOT
from sparse_fused import fused


class Terms(Probe):
    batch = True

    def __init__(self, fold):
        super().__init__()
        self.fold = fold
        self.guess = AlternatingStart(self.period)
        self.snapshots = []
        self.forces = []

    def solve(self, m, d):
        search = partial(grouped, threads=384)
        with block_direction(m), patch.object(solver, "_linesearch_iterative", search):
            self.guess(d)
            if not self.sampling:
                with fused(m, contact_terms=self.fold):
                    self.original(m, d)
                return
            for enable in (False, True, False):
                kernel = (
                    patch.object(solver, "_solve", folded.solve) if self.fold and enable else nullcontext()
                )
                with fused(m, contact_terms=self.fold or enable), kernel:
                    self.mark()
                    self.original(m, d)
                    self.mark()
                    self.records.append((wp.clone(d.solver_niter), wp.clone(d.qacc)))
                    self.snapshots.append((wp.clone(d.qfrc_constraint), wp.clone(d.overflow)))

    def end(self):
        if self.tick % 6 == 0:
            assert not any(x.numpy()[0] for _, x in self.snapshots)
            self.forces.append([v.numpy()[0] for v, _ in self.snapshots])
        super().end()


def run(seed, fold):
    name = f"fold_{seed}" if fold else f"terms_{seed}"
    out = ROOT / "results/streams" / name
    probe = Terms(fold)
    with patch.object(solver, "solve", probe.solve), patch.object(run_bowls, "OUT", out):
        run_bowls.run("hydro", 4, False, seed, profile=probe)
    ok = assess(scene(), next(out.glob("hydro*.npz")))["passed"]
    assert (probe.guess.tick.numpy() == 49200).all()
    steps = np.array(probe.steps)
    keep = steps >= 300
    us, nit, acc, force = [
        np.asarray(x).reshape(len(steps), 3, -1)[keep] for x in (*zip(*probe.data), probe.forces)
    ]
    us, nit = us[:, :, 0], nit[:, :, 0]
    assert all(np.isfinite(v).all() for v in (us, nit, acc, force))
    assert nit.max() < 30 and us.min() > 0
    np.savez_compressed(out / "samples.npz", steps=steps[keep], us=us, nit=nit, accel=acc, force=force)
    data = {"samples": len(us), "passed": ok, "seed": seed, "max_iterations": int(nit.max())}
    control = (us[:, 0] + us[:, -1]) / 2
    names = ("terms", "fold", "repeat") if fold else ("native", "terms", "repeat")
    for j, key in enumerate(names):
        delta = force[:, j] - force[:, 0]
        torque = delta[:, np.r_[10:30, 37:57]]
        bowls = delta[:, 57:].reshape(-1, 5, 6)[:, :, :3]
        data[key] = {
            "paired_speed": float(np.median(control / us[:, j])),
            "median_us": float(np.median(us[:, j])),
            "p95_us": float(np.percentile(us[:, j], 95)),
            "mean_niter": float(nit[:, j].mean()),
            "different_iterations": int((nit[:, 0] != nit[:, j]).sum()),
            "accel_rms": float(np.sqrt(np.mean((acc[:, 0] - acc[:, j]) ** 2))),
            "force_rms_n": float(np.sqrt(np.mean(np.sum(bowls**2, axis=-1)))),
            "finger_rms_nm": float(np.sqrt(np.mean(torque**2))),
        }
    print(data)
    (ROOT / f"realtime/{name}.json").write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=3)
    p.add_argument(
        "--fold", action="store_true", help="Compare fused iteration control after contact assembly"
    )
    args = p.parse_args()
    wp.config.log_level = wp.LOG_WARNING
    wp.init()
    wp.set_device("cuda:0")
    run(args.seed, args.fold)
