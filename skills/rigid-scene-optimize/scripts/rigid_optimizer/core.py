"""Constrained choice across complete, audited rollouts. Standard library only."""

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import median
from typing import Protocol


def number(x):
    return type(x) in (float, int) and math.isfinite(x)


@dataclass(frozen=True)
class Objective:
    target_rtf: float = 0.8
    metric: str = "mean"
    preserve_timestep: bool = True
    allow_contact_reduction: bool = False
    max_position_rms_mm: float | None = None
    max_carry_rms_mm: float | None = None
    min_on_time_pct: float | None = None
    control_hz: int = 200

    def __post_init__(self):
        if self.metric not in ("mean", "window", "p95"):
            raise ValueError("metric must be mean, window or p95")
        if not number(self.target_rtf) or self.target_rtf <= 0:
            raise ValueError("target_rtf must be finite and positive")
        if type(self.control_hz) is not int or self.control_hz <= 0:
            raise ValueError("control_hz must be a positive integer")
        for x in (self.max_position_rms_mm, self.max_carry_rms_mm, self.min_on_time_pct):
            if x is not None and (not number(x) or x < 0):
                raise ValueError("Limits must be finite and nonnegative")
        if self.min_on_time_pct is not None and self.min_on_time_pct > 100:
            raise ValueError("min_on_time_pct must be in [0, 100]")
        if type(self.preserve_timestep) is not bool or type(self.allow_contact_reduction) is not bool:
            raise ValueError("Physics permissions must be booleans")


@dataclass(frozen=True)
class Candidate:
    name: str
    dt_ms: float = 0.5
    reduction: str = "off"
    flags: tuple[str, ...] = ()

    def __post_init__(self):
        if not self.name or not number(self.dt_ms) or self.dt_ms <= 0 or not self.reduction:
            raise ValueError("A candidate needs a name, positive dt_ms and explicit reduction")


class SceneAdapter(Protocol):
    scene: str
    mode: str
    geometry: str
    control_hz: int
    baseline: Candidate
    candidates: Sequence[Candidate]

    def run(
        self, candidate: Candidate, seed: int, folder: Path, reference: Path | None, target: float | None
    ) -> dict:
        """Reset and measure one rollout. See references/adapter.md for the return keys."""
        ...


def restrictions(candidate, base, goal):
    errors = []
    if goal.preserve_timestep and not math.isclose(candidate.dt_ms, base.dt_ms):
        errors.append("timestep changed")
    if candidate.reduction != base.reduction and not goal.allow_contact_reduction:
        errors.append("extra contact reduction")
    return errors


def audit(row, candidate, goal, *, baseline=False):
    """Return all failures, including missing measurements. Never drop failed trials."""
    issues = []
    if row.get("passed") is not True:
        issues.append("task failed")
    if row.get("valid") is not True or not number(row.get("overflow")) or row["overflow"] != 0:
        issues.append("invalid physics or overflow")
    steps = row.get("steps")
    if (
        type(steps) is not int
        or steps < 1
        or type(row.get("collision_updates")) is not int
        or row["collision_updates"] != steps
    ):
        issues.append("incomplete collision refresh")
    if not number(row.get("dt_ms")) or not math.isclose(row["dt_ms"], candidate.dt_ms):
        issues.append("unverified timestep")
    if row.get("reduction") != candidate.reduction:
        issues.append("unverified reduction")
    if row.get("shared_gpu") is True:
        issues.append("shared device")
    elif (
        row.get("shared_gpu") is not False
        or type(row.get("monitor_samples")) is not int
        or row["monitor_samples"] < 1
    ):
        issues.append("unmonitored device")
    if not all(number(row.get(k)) and row[k] > 0 for k in ("rtf", "wall_s", "sim_s")):
        issues.append("missing timing")
    elif (
        not math.isclose(row["rtf"], row["sim_s"] / row["wall_s"], rel_tol=1e-5)
        or type(steps) is not int
        or not math.isclose(steps * candidate.dt_ms, 1000 * row["sim_s"], rel_tol=1e-5)
    ):
        issues.append("inconsistent duration")
    if baseline:
        return issues
    for key, limit in (
        ("position_rms_mm", goal.max_position_rms_mm),
        ("carry_rms_mm", goal.max_carry_rms_mm),
    ):
        value = row.get(key)
        if limit is not None:
            if not number(value) or value < 0:
                issues.append(f"missing {key}")
            elif value > limit:
                issues.append(f"{key} > {limit:g}")
    if row.get("target") is not None:
        pct = row.get("on_time_pct")
        if not number(pct) or not 0 <= pct <= 100 or row["target"] != goal.target_rtf:
            issues.append("missing paced timing")
        elif goal.min_on_time_pct is not None and pct < goal.min_on_time_pct:
            issues.append(f"on-time < {goal.min_on_time_pct:g}%")
    else:
        if number(row.get("rtf")) and row["rtf"] < goal.target_rtf:
            issues.append(f"RTF < {goal.target_rtf:g}")
        if goal.metric != "mean":
            speed = score(row, goal)
            if speed is None:
                issues.append(f"missing {goal.metric} timing")
            elif speed < goal.target_rtf:
                issues.append(f"{goal.metric} < {goal.target_rtf:g}")
    return issues


def score(row, goal):
    key = {"mean": "rtf", "window": "slowest_second_rtf", "p95": "p95_period_ms"}[goal.metric]
    x = row.get(key)
    if not number(x) or x <= 0:
        return None
    return 1000 / goal.control_hz / x if goal.metric == "p95" else x


def stat(rows, key, fn):
    values = [r[key] for r in rows if number(r.get(key))]
    return fn(values) if values else None


def assess(candidate, base, goal, runs, paced, *, expected, reference_rtf=None):
    errors = restrictions(candidate, base, goal)
    if not runs or len(runs) != expected:
        errors.append(f"incomplete evidence {len(runs)}/{expected}")
    tested = list(runs)
    if goal.min_on_time_pct is not None:
        if not paced or {r["seed"] for r in runs} - {r["seed"] for r in paced}:
            errors.append("missing paced coverage")
        tested.extend(paced)
    for row in tested:
        errors.extend(audit(row, candidate, goal))
    speeds = [score(row, goal) for row in runs]
    median_rtf = stat(runs, "rtf", median)
    return {
        **asdict(candidate),
        "accepted": not errors,
        "reasons": list(dict.fromkeys(errors)),
        "passed": sum(r.get("passed") is True for r in runs),
        "count": len(runs),
        "median_rtf": median_rtf,
        "min_rtf": stat(runs, "rtf", min),
        "speedup": median_rtf / reference_rtf if median_rtf and reference_rtf else None,
        "score": min(speeds) if speeds and None not in speeds else None,
        "window_floor": stat(runs, "slowest_second_rtf", min),
        "worst_p95_ms": stat(runs, "p95_period_ms", max),
        "max_position_rms_mm": stat(tested, "position_rms_mm", max),
        "max_carry_rms_mm": stat(tested, "carry_rms_mm", max),
        "min_on_time_pct": stat(paced, "on_time_pct", min),
        "max_late_ms": stat(paced, "max_late_ms", max),
        "runs": runs,
        "paced": paced,
    }


def decide(adapter, goal, source, scope, rows, baseline, **metadata):
    from .report import Result

    eligible = [c for c in rows if c["accepted"]]

    def priority(c):
        return (
            not math.isclose(c["dt_ms"], adapter.baseline.dt_ms),
            c["reduction"] != adapter.baseline.reduction,
            -c["score"],
            c["name"],
        )

    best = min(eligible, key=priority) if eligible else None
    return Result(
        {
            "source": source,
            "scene": adapter.scene,
            "mode": adapter.mode,
            "geometry": adapter.geometry,
            "scope": scope,
            "objective": asdict(goal),
            "selected": best["name"] if best else None,
            "baseline": baseline,
            "candidates": rows,
            **metadata,
        }
    )
