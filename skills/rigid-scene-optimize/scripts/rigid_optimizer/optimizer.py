"""Select archived evidence or benchmark a fresh, paired set of trials."""

import math
import tempfile
from pathlib import Path
from statistics import median

from .core import Objective, SceneAdapter, assess, audit, decide, number, restrictions
from .g1 import G1, catalog, geometry
from .report import Result

DEFAULT = Objective()


def _folder(path):
    if path is None:
        return Path(tempfile.mkdtemp(prefix="rigid-opt-"))
    root = Path(path).resolve()
    root.mkdir(parents=True, exist_ok=False)
    return root


class Optimizer:
    def __init__(self, scene: str | SceneAdapter, mode="hydro", *, repo=".", python=None):
        self.adapter = G1(scene, mode, repo, python) if isinstance(scene, str) else scene

    def _choices(self, goal, only):
        a = self.adapter
        if goal.control_hz != a.control_hz:
            raise ValueError(f"Scene requires {a.control_hz} Hz")
        if isinstance(a, G1) and a.scene != "bowls" and goal.max_carry_rms_mm is not None:
            raise ValueError("Carry RMS applies to bowls. Use position RMS for assembly.")
        choices = {c.name: c for c in a.candidates}
        if len(choices) != len(a.candidates) or a.baseline.name in choices:
            raise ValueError("Candidate names must be unique")
        if only is None:
            return list(choices.values())
        keys = [only] if isinstance(only, str) else list(only)
        if not keys or len(set(keys)) != len(keys) or set(keys) - choices.keys():
            raise ValueError(f"Choose distinct names from {', '.join(choices)}")
        return [choices[k] for k in keys]

    def recommend(self, objective=DEFAULT, *, scope="default", only=None):
        a = self.adapter
        if not isinstance(a, G1):
            raise TypeError("The embedded catalog covers G1 only. Use optimize() with an adapter.")
        if scope not in ("default", "layouts", "stress"):
            raise ValueError("Unknown scope")
        groups = {
            "default": {"default": 3},
            "layouts": {"layouts": 16},
            "stress": {"layouts": 16, "stress": 24},
        }[scope]
        baseline = a.data["baseline"] if scope == "default" else []
        if any(audit(r, a.baseline, objective, baseline=True) for r in baseline):
            raise ValueError("Invalid archived baseline")
        reference = median(r["rtf"] for r in baseline) if baseline else None
        results = []
        for c in self._choices(objective, only):
            recipe = a.data["recipes"][c.name]
            runs = [r for g in groups for r in recipe.get(g, [])]
            paced = [r for r in recipe["paced"] if r["target"] == objective.target_rtf] if baseline else []
            item = assess(
                c, a.baseline, objective, runs, paced, expected=sum(groups.values()), reference_rtf=reference
            )
            item["expanded"] = recipe["expanded"]
            item["other_failures"] = recipe["other_failures"] + [
                f"{r['trial']}/{r['seed']}"
                for g in ("default", "layouts", "stress")
                if g not in groups
                for r in recipe.get(g, [])
                if not r["passed"]
            ]
            results.append(item)
        return decide(
            a,
            objective,
            "archive",
            scope,
            results,
            baseline,
            gpu=catalog()["gpu"],
            sources=catalog()["sources"],
            groups=groups,
        )

    def optimize(self, objective=DEFAULT, *, trials=None, seeds=(3,), repeats=1, only=None, workdir=None):
        """trials caps distinct settings. Every selected setting gets the same seed × repeat grid."""
        a = self.adapter
        if trials is not None and (type(trials) is not int or trials < 1):
            raise ValueError("trials must be a positive integer")
        seeds = tuple(seeds)
        if (
            not seeds
            or any(type(s) is not int or s < 0 for s in seeds)
            or len(set(seeds)) != len(seeds)
            or type(repeats) is not int
            or repeats < 1
        ):
            raise ValueError("Use distinct nonnegative integer seeds and positive repeats")
        if isinstance(a, G1):
            for seed in seeds:
                a.check_seed(seed)
        candidates = [c for c in self._choices(objective, only) if not restrictions(c, a.baseline, objective)]
        if not candidates:
            raise ValueError("No requested candidate respects the physics permissions")
        candidates = candidates[:trials]
        root = _folder(workdir)
        grid = [(s, n) for s in seeds for n in range(repeats)]

        def run(c, i, seed, repeat, ref=None, target=None):
            suffix = "-paced" if target is not None else ""
            folder = root / f"{i:02d}-{seed}-{repeat}{suffix}"
            folder.mkdir()
            row = dict(a.run(c, seed, folder, ref, target))
            for key, value in list(row.items()):
                if isinstance(value, float) and not math.isfinite(value):
                    row[key] = None
                    row["valid"] = False
            row.update(seed=seed, trial=folder.name, target=target)
            return row

        base = []
        for seed, repeat in grid:
            row = run(a.baseline, 0, seed, repeat)
            base.append(row)
            problems = audit(row, a.baseline, objective, baseline=True)
            if problems:
                return decide(
                    a,
                    objective,
                    "live",
                    "paired",
                    [],
                    base,
                    seeds=seeds,
                    repeats=repeats,
                    gpu=row.get("gpu"),
                    workdir=str(root),
                    baseline_errors=problems,
                )
        speed = median(r["rtf"] for r in base)
        results = []
        for i, c in enumerate(candidates, 1):
            runs, paced = [], []
            for (seed, repeat), ref in zip(grid, base, strict=True):
                for target in (
                    [None, objective.target_rtf] if objective.min_on_time_pct is not None else [None]
                ):
                    row = run(c, i, seed, repeat, root / ref["trial"], target)
                    if not number(row.get("sim_s")) or not math.isclose(row["sim_s"], ref["sim_s"]):
                        row["valid"] = False
                    (runs if target is None else paced).append(row)
            results.append(
                assess(c, a.baseline, objective, runs, paced, expected=len(grid), reference_rtf=speed)
            )
        return decide(
            a,
            objective,
            "live",
            "paired",
            results,
            base,
            seeds=seeds,
            repeats=repeats,
            gpu=base[0].get("gpu"),
            workdir=str(root),
        )

    def profile(self, *, target_rtf=0.8, live=False, seed=3, workdir=None):
        """Attribute an instrumented reference. Keep it out of speedup denominators."""
        a = self.adapter
        if not number(target_rtf) or target_rtf <= 0:
            raise ValueError("target_rtf must be finite and positive")
        if live:
            if not hasattr(a, "profile"):
                raise ValueError("The adapter has no profile method")
            if isinstance(a, G1):
                a.check_seed(seed)
            folder = _folder(workdir)
            data = a.profile(seed, folder)
            origin, shape = "live", a.geometry
            meta = {k: data[k] for k in ("monitor_samples", "shared_gpu", "versions") if k in data}
            meta["workdir"] = str(folder)
        else:
            if not isinstance(a, G1) or seed != 3:
                raise ValueError("Archive profiles use G1 with seed 3")
            data = a.data
            origin, shape = "archive", geometry(a.scene, a.mode, instrumented_archive=True)
            meta = {"sources": catalog()["sources"]}
        total = next(p for p in data["phases"] if p["phase"] == "all")
        stages = ("collision", "bridge", "forward", "constraint", "solver", "integration")
        shares = sorted(((key, total[key + "_pct"]) for key in stages), key=lambda x: -x[1])
        budget = 1000 * a.baseline.dt_ms / target_rtf
        return Result(
            {
                "source": origin,
                "scene": a.scene,
                "mode": a.mode,
                "geometry": shape,
                "gpu": data.get("gpu") if live else catalog()["gpu"],
                "passed": data["passed"],
                "seed": seed,
                "target_rtf": target_rtf,
                "budget_us": budget,
                "phases": data["phases"],
                "stages_pct": dict(shares),
                "estimated_loop_us_without_top_stage": total["loop_us"]
                - total["gpu_us"] * shares[0][1] / 100,
                **meta,
            }
        )
