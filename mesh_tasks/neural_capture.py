"""Record one warm-start teacher trace without changing the solver or its tolerances."""

import argparse
from contextlib import ExitStack, contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np
import warp as wp
from mujoco_warp._src import solver

import run_bowls
import run_sharpa
from bowl_ablation import advance
from check_bowls import assess, scene

OUT = Path(__file__).resolve().parent / "results/neural"


@wp.kernel
def save_step(
    tick: wp.array[int],
    accel: wp.array2d[float],
    smooth: wp.array2d[float],
    vel: wp.array2d[float],
    force: wp.array2d[float],
    constraint: wp.array2d[float],
    warm: wp.array2d[float],
    rows: wp.array[int],
    iterations: wp.array[int],
    buf: wp.array3d[float],
    stats: wp.array2d[int],
):
    j = wp.tid()
    i = tick[0]
    buf[i, 0, j] = accel[0, j]
    buf[i, 1, j] = smooth[0, j]
    buf[i, 2, j] = vel[0, j]
    buf[i, 3, j] = force[0, j]
    buf[i, 4, j] = constraint[0, j]
    buf[i, 5, j] = warm[0, j]
    if j == 0:
        stats[i, 0] = rows[0]
        stats[i, 1] = iterations[0]


@contextmanager
def pipeline(steps, adaptive):
    """Use the two-step graph and the same dt for Newton and MJWarp."""
    assert steps >= 4 and steps % 2 == 0
    with ExitStack() as cx:
        for task in (run_sharpa, run_bowls):
            cx.enter_context(patch.object(task, "DT", run_bowls.PERIOD / steps))
        if adaptive:
            from adaptive_contact import reduced_conversion

            engine = run_bowls.nt.solvers.SolverMuJoCo
            cx.enter_context(
                patch.object(
                    engine,
                    "_convert_contacts_to_mjwarp",
                    reduced_conversion(engine._convert_contacts_to_mjwarp),
                )
            )
        yield


def capture(seed, steps, adaptive):
    total = 4920 * steps
    suffix = (f"_s{steps}" if steps != 10 else "") + ("_adaptive" if adaptive else "")
    run_bowls.OUT = OUT / f"teacher_{seed}{suffix}"
    tick = wp.zeros(1, dtype=int)
    buf = wp.empty((total, 6, 87), dtype=float)
    stats = wp.empty((total, 2), dtype=int)
    original = solver.solve

    def collect(m, d):
        assert d.qacc.shape == (1, 87)
        original(m, d)
        wp.launch(
            save_step,
            87,
            inputs=[
                tick,
                d.qacc,
                d.qacc_smooth,
                d.qvel,
                d.qfrc_smooth,
                d.qfrc_constraint,
                d.qacc_warmstart,
                d.nefc,
                d.solver_niter,
                buf,
                stats,
            ],
        )
        wp.launch(advance, 1, inputs=[tick])

    with pipeline(steps, adaptive), patch.object(solver, "solve", collect):
        run_bowls.run("hydro", 4, False, seed)
    assert tick.numpy()[0] == total
    x = buf.numpy()
    assert np.isfinite(x).all()
    result = run_bowls.OUT / "teacher.npz"
    np.savez_compressed(
        result,
        accel=x[:, 0],
        smooth=x[:, 1],
        vel=x[:, 2],
        force=x[:, 3],
        constraint=x[:, 4],
        warm=x[:, 5],
        stats=stats.numpy(),
    )
    print("Saved", result, "max warm vs last", np.abs(x[1:, 5] - x[:-1, 0]).max())
    report = assess(scene(), next(run_bowls.OUT.glob("hydro*.npz")))
    print("Task passed", report["passed"], "transfers", report["transfers"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=3)
    parser.add_argument("--steps", type=int, choices=(4, 6, 8, 10), default=10)
    parser.add_argument("--adaptive", action="store_true")
    args = parser.parse_args()
    wp.config.log_level = wp.LOG_WARNING
    wp.init()
    wp.set_device("cuda:0")
    capture(**vars(args))
