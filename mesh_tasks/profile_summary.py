"""Audit nine trajectories and summarize CUDA stages separately from unmarked control intervals."""

import csv
import json

import numpy as np

import check_bowls
import check_l2
import check_sharpa
from sharpa import DT, PERIOD, ROOT

RAW = ROOT / "results/profile"
REPORT = ROOT / "profiling"
STEPS = round(PERIOD / DT)
WARMUP = 30
CHECKS = {"sharpa": check_sharpa, "l2": check_l2, "table_bowls": check_bowls}
GROUPS = {
    "collision": "broad narrow gjk_mpr gjk mpr manifold hydro surface reduce",
    "bridge": "input convert output",
    "forward": "position dynamics",
    "constraint": "constraint",
    "solver": "solve_init iterations",
    "integration": "integrate",
}


def phases(task, i):
    yield "all", i >= 0
    if task == "table_bowls":
        u = i % 1200
        yield "reach", (i < 4800) & (u < 404)
        yield "grip_lift", (404 <= u) & (u < 664)
        yield "carry", (664 <= u) & (u < 972)
        yield "place", u >= 972
        yield "settle", i >= 4800
    else:
        start = 480 if task == "l2" else 0
        if start:
            yield "pickup_transfer", i < start
            yield "first_drive", (start + 66 <= i) & (i < start + 198)
            yield "first_turn", (start <= i) & (i < start + 320)
            yield "later_cycles", i >= start + 320
        u = (i - start) % 320
        yield "turn", (i >= start) & (66 <= u) & (u < 198)
        yield "release_return", (i >= start) & (u >= 200)


def contact_bins(task, mode, path):
    """Only the 10th step has matching solver_niter and contact counts."""
    with np.load(path) as data, np.load(path.with_name(mode + "_timing.npz")) as trace:
        ticks = 3 * np.arange(len(trace["pairs"]))
        mask = (ticks >= WARMUP) & (trace["pairs"] == STEPS // 2 - 1)
        stats = data["stats"][ticks[mask]]
        time_us = 1000 * trace["gpu_ms"][mask, -1, trace["labels"].tolist().index("iterations")]
    counts, nit = stats[:, 3], stats[:, 5]
    assert (nit > 0).all()
    for lo, hi in ((0, 20), (20, 50), (50, 100), (100, 150), (150, 200), (200, np.inf)):
        selected = (counts >= lo) & (counts < hi)
        if selected.any():
            yield {
                "task": task,
                "mode": mode,
                "contacts_from": lo,
                "contacts_to_exclusive": hi if hi < np.inf else "",
                "samples": int(selected.sum()),
                "mean_iterations": nit[selected].mean(),
                "median_us_per_iteration": np.median(time_us[selected] / nit[selected]),
            }


def analyze(task, mode, path):
    with np.load(path) as data, np.load(path.with_name(mode + "_timing.npz")) as trace:
        stats = data["stats"]
        labels = trace["labels"].tolist()
        gpu = trace["gpu_ms"] * 1000
        host = trace["host_s"] * (1e6 / STEPS)
        pairs = trace["pairs"]
    i = np.arange(len(stats))
    assert host.shape == (len(i), 2) and gpu.shape == (len(i[::3]), 2, len(labels))
    assert np.array_equal(pairs, np.arange(len(pairs)) % (STEPS // 2))
    assert np.isfinite(gpu).all() and gpu.min() >= 0 and np.isfinite(host).all()
    assert labels[0] == "empty" and len(labels) == len(set(labels))
    assert {"constraint", "iterations", "integrate", "solve_init", "narrow", "position"} <= set(labels)
    if mode == "hydro":
        assert {"hydro", "surface", "reduce"} <= set(labels)
    for phase, selected in phases(task, i):
        selected &= i >= WARMUP
        ref = selected & (i % 3 != 0)
        timed = selected & (i % 3 == 0)
        samples = gpu[selected[::3]].reshape(-1, len(labels))
        measured = dict(zip(labels, samples.mean(axis=0), strict=True))
        empty = measured.pop("empty")
        total = sum(measured.values())
        raw = stats[ref, 0] * 1000 / STEPS
        control, wall = host[ref].mean(axis=0)
        summary = {
            "task": task,
            "mode": mode,
            "phase": phase,
            "reference_intervals": int(ref.sum()),
            "sampled_steps": len(samples),
            "gpu_us": raw.mean(),
            "gpu_p95_us": np.percentile(raw, 95),
            "control_us": control,
            "other_us": wall - raw.mean() - control,
            "loop_us": wall,
            "gpu_rtf": DT * 1e6 / raw.mean(),
            "loop_rtf": DT * 1e6 / wall,
            "contacts": stats[ref, 3].mean(),
            "constraints": stats[ref, 4].mean(),
            "iterations": stats[ref, 5].mean(),
            "marked_delta_pct": 100 * (stats[timed, 0].mean() / stats[ref, 0].mean() - 1),
            "sampled_us": total,
            "empty_us": empty,
        }
        for group, keys in GROUPS.items():
            summary[group + "_pct"] = 100 * sum(measured.get(k, 0) for k in keys.split()) / total
        assert np.isclose(sum(summary[g + "_pct"] for g in GROUPS), 100)
        detail = [
            {
                "task": task,
                "mode": mode,
                "phase": phase,
                "stage": k,
                "mean_us": v,
                "p95_us": np.percentile(samples[:, labels.index(k)], 95),
                "pct": 100 * v / total,
            }
            for k, v in measured.items()
        ]
        yield summary, detail


def main():
    summaries, stages, bins, checks = [], [], [], {}
    for task, checker in CHECKS.items():
        model = checker.scene()
        baseline = json.loads((ROOT / "results/baseline" / task / "checks.json").read_text())
        for mode in ("convex", "sdf", "hydro"):
            path = RAW / task / (mode + ".npz")
            report = checker.assess(model, path)
            bins.extend(contact_bins(task, mode, path))
            checks[task + "/" + mode] = report
            for summary, detail in analyze(task, mode, path):
                summary["passed"] = report["passed"]
                summary["baseline_passed"] = baseline[mode]["passed"]
                summaries.append(summary)
                stages.extend(detail)
                if summary["phase"] == "all":
                    print(task, mode, report["passed"], round(summary["gpu_us"]), round(summary["loop_rtf"], 3))
    REPORT.mkdir(exist_ok=True)
    for name, rows in (("summary", summaries), ("stages", stages), ("contact_bins", bins)):
        with (REPORT / f"{name}.csv").open("w", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            for row in rows:
                writer.writerow(
                    {k: round(float(v), 5) if isinstance(v, np.floating) else v for k, v in row.items()}
                )
    template = (ROOT / "profile_view.html").read_text()
    payload = json.dumps({"summary": summaries, "stages": stages}, allow_nan=False)
    (RAW / "index.html").write_text(template.replace("/*PROFILE_DATA*/null", payload))
    (REPORT / "checks.json").write_text(json.dumps(checks, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
