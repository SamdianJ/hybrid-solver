"""Command-line interface shared by the Skill and wheel."""

import argparse
import sys
from pathlib import Path

from .core import Objective
from .g1 import catalog
from .optimizer import Optimizer


def parser():
    cli = argparse.ArgumentParser(prog="rigid-opt", description="Audit single-world rigid simulation speed.")
    commands = cli.add_subparsers(dest="action", required=True)
    commands.add_parser("list", help="Show the built-in scenes and available presets")
    for action, help_text in (
        ("profile", "Show stage timings from the archive, or measure with --live"),
        ("recommend", "Filter the embedded archive without CUDA"),
        ("search", "Run paired GPU rollouts using a hybrid-solver checkout"),
    ):
        p = commands.add_parser(action, help=help_text)
        p.add_argument("scene", choices=("bowls", "l1", "l2"))
        p.add_argument("--mode", choices=("hydro", "sdf", "convex"), default="hydro")
        p.add_argument("--target-rtf", type=float, default=0.8)
        p.add_argument("--out", type=Path, required=action == "search", help="Fresh report directory")
        p.add_argument("--json", action="store_true", help="Print complete JSON to stdout")
        if action != "recommend":
            p.add_argument("--repo", default=".", help="hybrid-solver repository root")
            p.add_argument("--python", help="Simulation Python (defaults to this interpreter)")
        if action == "profile":
            p.add_argument("--live", action="store_true", help="Run an instrumented GPU rollout")
            p.add_argument("--seed", type=int, default=3)
            continue
        p.add_argument("--metric", choices=("mean", "window", "p95"), default="mean")
        p.add_argument("--allow-contact-reduction", action="store_true")
        p.add_argument("--allow-dt-change", action="store_true")
        p.add_argument("--max-position-rms-mm", type=float, help="Whole-trajectory RMS")
        p.add_argument("--max-carry-rms-mm", type=float, help="Carried bowl only")
        p.add_argument("--min-on-time-pct", type=float, help="Require a separate paced rollout")
        p.add_argument("--only", nargs="+", metavar="NAME", help="Restrict to named settings in this order")
        if action == "recommend":
            p.add_argument("--scope", choices=("default", "layouts", "stress"), default="default")
        else:
            p.add_argument("--trials", type=int, help="Maximum distinct settings to evaluate")
            p.add_argument("--seeds", type=int, nargs="+", default=[3])
            p.add_argument("--repeats", type=int, default=1)
    return cli


def main(argv=None):
    cli = parser()
    a = cli.parse_args(argv)
    if a.action == "list":
        for key, d in sorted(catalog()["scenes"].items()):
            print(f"{key:14}", " ".join(d["recipes"]))
        return 0
    if a.action == "profile" and a.live and not a.out:
        cli.error("--live needs --out")
    if a.out and a.out.exists() and (not a.out.is_dir() or any(a.out.iterdir())):
        cli.error(f"Output folder is not empty: {a.out}")
    runner = Optimizer(a.scene, a.mode, repo=getattr(a, "repo", "."), python=getattr(a, "python", None))
    try:
        if a.action == "profile":
            result = runner.profile(
                target_rtf=a.target_rtf, live=a.live, seed=a.seed, workdir=a.out / "runs" if a.live else None
            )
        else:
            goal = Objective(
                target_rtf=a.target_rtf,
                metric=a.metric,
                preserve_timestep=not a.allow_dt_change,
                allow_contact_reduction=a.allow_contact_reduction,
                max_position_rms_mm=a.max_position_rms_mm,
                max_carry_rms_mm=a.max_carry_rms_mm,
                min_on_time_pct=a.min_on_time_pct,
            )
            if a.action == "recommend":
                result = runner.recommend(goal, scope=a.scope, only=a.only)
            else:
                result = runner.optimize(
                    goal,
                    workdir=a.out / "runs",
                    seeds=a.seeds,
                    repeats=a.repeats,
                    trials=a.trials,
                    only=a.only,
                )
        if a.out:
            result.export(a.out)
    except (ValueError, RuntimeError, OSError) as exc:
        cli.error(str(exc))
    print(result.to_json() if a.json else result.text())
    return 0 if result.selected or result.data.get("passed") else 1


if __name__ == "__main__":
    sys.exit(main())
