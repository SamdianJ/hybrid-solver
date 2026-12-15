"""Compare MJWarp Newton line-search thread counts on the same live constraints."""

import argparse
import json
from contextlib import nullcontext
from unittest.mock import patch

import numpy as np
import warp as wp
from mujoco_warp._src import solver

import run_bowls
from check_bowls import assess, scene
from neural_capture import pipeline
from neural_probe import Probe
from realtime import tiled_solve
from sharpa import ROOT


class Sweep(Probe):
    batch = True
    counts = (32, 64, 128, 256, 32)
    tiles = False
    single = False
    arrow = False
    panels = False
    fusion = False
    branches = False
    cones = False

    def direction(self, m, i):
        if self.cones and i in (1, 2):
            from functools import partial

            from group_search import grouped

            return patch.object(solver, "_linesearch_iterative", partial(grouped, threads=384 if i == 1 else 512))
        if self.branches and i in (1, 2):
            from block_direction import block_direction

            return block_direction(m, 512 if i == 1 else 1024)
        if self.fusion and i == 1:
            from sparse_fused import fused

            return fused(m)
        if self.panels and i in (2, 3):
            from panel_direction import panel_direction

            return panel_direction(m, 256 if i == 2 else 512)
        if self.arrow and i in (2, 3):
            from arrow_direction import arrow_direction

            return arrow_direction(m, 256 if i == 2 else 512)
        if self.single and i in (2, 3):
            from fast_direction import fast_direction

            return fast_direction(m, 128 if i == 2 else 256)
        if self.tiles and i in (1, 3) or (self.single or self.arrow or self.panels) and i == 1:
            return tiled_solve(m)
        return nullcontext()

    def solve(self, m, d):
        if self.branches:
            from sparse_fused import fused

            m.block_dim.linesearch_iterative = 128
            from block_direction import block_direction

            direction = block_direction(m) if self.cones else tiled_solve(m)
            with direction, fused(m):
                self.sweep(m, d)
        elif self.fusion:
            m.block_dim.linesearch_iterative = 128
            with tiled_solve(m):
                self.sweep(m, d)
        else:
            self.sweep(m, d)

    def sweep(self, m, d):
        if not self.sampling:
            self.original(m, d)
            return
        original = m.block_dim.linesearch_iterative
        # The warm start is advanced by integration, after the final stock repeat.
        order = list(range(len(self.counts)))
        if self.branches and self.records:
            order[1:3] = [2, 1]
        for i in order:
            threads = self.counts[i]
            m.block_dim.linesearch_iterative = threads
            self.mark()
            with self.direction(m, i):
                self.original(m, d)
            self.mark()
            self.records.append((wp.clone(d.solver_niter), wp.clone(d.qacc)))
        m.block_dim.linesearch_iterative = original


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--adaptive4", action="store_true")
    test = p.add_mutually_exclusive_group()
    test.add_argument(
        "--tiles", action="store_true", help="Compare 16- and 32-wide tiles at 32 and 128 threads"
    )
    test.add_argument("--single", action="store_true", help="Compare blocked and full 87-DoF factorizations")
    test.add_argument("--arrow", action="store_true", help="Compare blocked and parallel arm elimination")
    test.add_argument("--panels", action="store_true", help="Compare blocked and 29-row Schur elimination")
    test.add_argument("--fusion", action="store_true", help="Compare sparse Newton fusion at 128 threads")
    test.add_argument("--branches", action="store_true", help="Compare parallel finger and arm solves")
    test.add_argument("--cones", action="store_true", help="Compare contact-wise line search")
    args = p.parse_args()
    wp.config.log_level = wp.LOG_WARNING
    wp.init()
    wp.set_device("cuda:0")
    probe = Sweep(args.adaptive4)
    if args.tiles:
        probe.tiles = True
        probe.counts = (32, 32, 128, 128, 32)
    name = ("tiles" if args.tiles else "ls") + f"_{probe.period}"
    if args.single or args.arrow or args.panels:
        probe.single = args.single
        probe.arrow = args.arrow
        probe.panels = args.panels
        probe.counts = (128,) * 5
        name = ("single" if args.single else "arrow" if args.arrow else "panels") + f"_{probe.period}"
    if args.fusion:
        probe.fusion = True
        probe.counts = (128,) * 3
        name = f"fusion_{probe.period}"
    if args.branches or args.cones:
        probe.branches = True
        probe.cones = args.cones
        probe.counts = (128,) * 4
        name = ("cones" if args.cones else "branches") + f"_{probe.period}"
    run_bowls.OUT = ROOT / "results/streams" / name
    run_bowls.OUT.mkdir(exist_ok=True, parents=True)
    with pipeline(probe.period, args.adaptive4), patch.object(solver, "solve", probe.solve):
        run_bowls.run("hydro", 4, False, 3, profile=probe)
    keep = np.asarray(probe.steps) >= 30 * probe.period
    us, nit, qacc = (np.asarray(a).reshape(len(keep), len(probe.counts), -1)[keep] for a in zip(*probe.data))
    if args.branches or args.cones:
        for arr in (us, nit, qacc):
            arr[1::2, 1:3] = arr[1::2, 2:0:-1].copy()
        np.savez_compressed(
            run_bowls.OUT / "samples.npz", steps=np.asarray(probe.steps)[keep], us=us, nit=nit, qacc=qacc
        )
    assert np.isfinite(qacc).all() and np.isfinite(us).all() and nit.max() < 30
    summary = {
        "samples": len(us),
        "passed": assess(scene(), run_bowls.OUT / "hydro.npz")["passed"],
    }
    for i, threads in enumerate(probe.counts):
        key = "repeat" if i == len(probe.counts) - 1 else str(threads)
        if args.tiles and i in (1, 3):
            key += "_tile32"
        if args.single:
            key = ("tile16", "tile32", "single128", "single256", "repeat")[i]
        if args.arrow:
            key = ("tile16", "tile32", "arrow256", "arrow512", "repeat")[i]
        if args.panels:
            key = ("tile16", "tile32", "panels256", "panels512", "repeat")[i]
        if args.fusion:
            key = ("native", "fusion", "repeat")[i]
        if args.branches or args.cones:
            key = ("tile32", "branches512", "branches1024", "repeat")[i]
        if args.cones:
            key = ("ordinary", "cones384", "cones512", "repeat")[i]
        summary[key] = {
            "us": float(us[:, i].mean()),
            "median_us": float(np.median(us[:, i])),
            "mean_niter": float(nit[:, i].mean()),
            "different_iterations": int((nit[:, i] != nit[:, 0]).sum()),
            "accel_rms": float(np.sqrt(np.mean((qacc[:, i] - qacc[:, 0]) ** 2))),
        }
        if args.branches or args.cones:
            control = (us[:, 0] + us[:, -1]) / 2
            summary[key]["paired_speed"] = float(np.median(control / us[:, i]))
        if args.fusion or args.branches or args.cones:
            summary[key]["accel_peak"] = float(np.abs(qacc[:, i] - qacc[:, 0]).max())
    target = ROOT / "realtime" / f"{name}.json"
    target.write_text(json.dumps(summary, indent=2) + "\n")
    print(summary)
