"""Independent Hydroelastic bowl experiments on the original CUDA graph."""

import argparse
from contextlib import ExitStack
from unittest.mock import patch

import numpy as np
import warp as wp
from mujoco_warp._src import solver

import run_bowls
from bowl_plan import CYCLE
from bowl_reduction import reduced_conversion
from profile_tasks import Profiler
from sharpa import DT, ROOT

OUT = ROOT / "results/bowl_ablation"
STEPS = round((4 * CYCLE + 0.6) / DT)


@wp.kernel
def record(index: wp.array[int], acc: wp.array2d[float], rows: wp.array[int], cache: wp.array2d[float]):
    j = wp.tid()
    i = index[0]
    if j == acc.shape[1]:
        cache[i, j] = float(rows[0])
    else:
        cache[i, j] = acc[0, j]


@wp.kernel
def advance(index: wp.array[int]):
    index[0] += 1


@wp.kernel
def predict(
    index: wp.array[int],
    warm: wp.array2d[float],
    rows: wp.array[int],
    cache: wp.array2d[float],
    hits: wp.array[int],
):
    j = wp.tid()
    i = index[0]
    if wp.abs(rows[0] - int(cache[i, 87])) <= wp.max(12, rows[0] // 10):
        warm[0, j] = cache[i, j]
        if j == 0:
            wp.atomic_add(hits, 0, 1)


def experiment(mode, seed, trial):
    path = OUT / str(seed)
    run_bowls.OUT = path / trial / mode
    index = wp.zeros(1, dtype=int)
    hits = wp.zeros(1, dtype=int)
    original = solver.solve
    profile = None if mode == "record" else Profiler()
    if mode == "bake":
        values = np.load(path / "baked.npy")
        assert values.shape == (STEPS, 88) and np.isfinite(values).all()
        cache = wp.array(values, dtype=float)
    elif mode == "record":
        cache = wp.empty((STEPS, 88), dtype=float)

    def solve(model, data):
        assert data.qacc.shape == (1, 87)
        if mode == "bake":
            wp.launch(predict, 57, inputs=[index, data.qacc_warmstart, data.nefc, cache, hits])
        original(model, data)
        if mode == "record":
            wp.launch(record, 88, inputs=[index, data.qacc, data.nefc, cache])
        wp.launch(advance, 1, inputs=[index])

    with ExitStack() as context:
        if mode == "reduce":
            engine = run_bowls.nt.solvers.SolverMuJoCo
            convert = engine._convert_contacts_to_mjwarp
            context.enter_context(
                patch.object(engine, "_convert_contacts_to_mjwarp", reduced_conversion(convert))
            )
        elif mode in ("bake", "record"):
            context.enter_context(patch.object(solver, "solve", solve))
        run_bowls.run("hydro", 4, False, seed, profile=profile)
    if mode in ("bake", "record"):
        assert index.numpy()[0] == STEPS
    if mode == "record":
        np.save(path / "baked.npy", cache.numpy())
    else:
        profile.save(run_bowls.OUT / "hydro_timing.npz")
        np.save(run_bowls.OUT / "hits.npy", hits.numpy())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["record", "base", "bake", "reduce"])
    parser.add_argument("seed", type=int)
    parser.add_argument("trial")
    args = parser.parse_args()
    wp.config.log_level = wp.LOG_WARNING
    wp.init()
    wp.set_device("cuda:0")
    experiment(args.mode, args.seed, args.trial)
