"""Inject a trained FlashNeRD prediction into MJWarp while retaining analytical two-way contacts."""

import argparse
import json
from contextlib import ExitStack
from unittest.mock import patch

import mujoco_warp as mjw
import numpy as np
import warp as wp
from mujoco_warp._src import solver

import run_bowls
from bowl_reduction import reduced_conversion
from check_bowls import assess
from flash_warp import Streaming
from sharpa import ROOT

OUT = ROOT / "results/flash"


def checkpoint(name):
    trained = OUT / name
    return trained if trained.is_file() else ROOT / "realtime/models/flash" / name


@wp.kernel
def replace(
    predicted: wp.array[float],
    smooth: wp.array2d[float],
    guarded: bool,
    accepted: wp.array[int],
):
    j = wp.tid()
    exact = smooth[0, j]
    proposal = predicted[j]
    if wp.isfinite(proposal) and (not guarded or wp.abs(proposal - exact) <= 5.0 + 0.15 * wp.abs(exact)):
        smooth[0, j] = proposal
        accepted[j] += 1


def run(args):
    base = solver.solve
    nerd = Streaming(checkpoint("free.npz"))
    hits = wp.zeros(57, dtype=int)

    def hybrid(m, d):
        assert (m.nv, m.nu, d.nworld) == (87, 57, 1)
        proposal = nerd.predict(d.qpos, d.qvel, d.ctrl, d.qfrc_applied)
        wp.launch(replace, 57, inputs=[proposal, d.qacc_smooth, args.mode == "guard", hits])
        mjw.mul_m(m, d, d.qfrc_smooth, d.qacc_smooth)
        base(m, d)

    run_bowls.OUT = OUT / args.trial / args.mode
    with ExitStack() as context:
        if args.reduce:
            cls = run_bowls.nt.solvers.SolverMuJoCo
            context.enter_context(
                patch.object(
                    cls, "_convert_contacts_to_mjwarp", reduced_conversion(cls._convert_contacts_to_mjwarp)
                )
            )
        if args.mode != "base":
            context.enter_context(patch.object(solver, "solve", hybrid))
        run_bowls.run("hydro", args.cycles, False, args.seed)

    path = run_bowls.OUT / ("hydro.npz" if args.seed == 3 else f"hydro_{args.seed}.npz")
    trajectory = json.loads(path.with_suffix(".json").read_text())
    if args.mode != "base":
        assert int(nerd.step.numpy()[0]) == trajectory["steps"]
    with np.load(path) as data:
        stats = data["stats"]
    summary = {
        "mode": args.mode,
        "reduced": args.reduce,
        "rtf": trajectory["rtf"],
        "gpu_rtf": trajectory["gpu_rtf"],
        "accepted_fraction": float(hits.numpy().mean() / trajectory["steps"]),
        "mean_contacts": float(stats[:, 3].mean()),
        "mean_iterations": float(stats[:, 5].mean()),
    }
    try:
        summary["checks"] = assess(run_bowls.scene(), path)
    except AssertionError as error:
        summary["checks"] = {"passed": False, "validation_error": str(error)}
    print(summary)
    (run_bowls.OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("base", "raw", "guard"))
    parser.add_argument("trial")
    parser.add_argument("--seed", type=int, default=3)
    parser.add_argument("--cycles", type=int, choices=range(1, 5), default=4)
    parser.add_argument("--reduce", action="store_true")
    wp.config.log_level = wp.LOG_WARNING
    wp.init()
    wp.set_device("cuda:0")
    run(parser.parse_args())
