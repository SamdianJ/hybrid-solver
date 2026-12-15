"""Compare elapsed times, task acceptance and deviations from a matched unmodified run."""

import csv
import json

import numpy as np
from scipy.spatial.transform import Rotation

import check_bowls
from bowl_ablation import OUT, STEPS
from profile_summary import WARMUP, analyze
from sharpa import ROOT

REPORT = ROOT / "bowl_experiments"


def deviations(reference, path):
    with np.load(reference) as ref, np.load(path) as sim:
        for key in ("stations", "targets", "labels"):
            np.testing.assert_array_equal(ref[key], sim[key])
        before, after = (a["joint"].astype(float) for a in (ref, sim))
    np.testing.assert_array_equal(before[0], after[0])
    a, b = (x[:, 57:].reshape(-1, 5, 7) for x in (before, after))
    distance = np.linalg.norm(a[:, :, :3] - b[:, :, :3], axis=2) * 1000
    ra, rb = (Rotation.from_quat(x[:, :, 3:].reshape(-1, 4)) for x in (a, b))
    angle = np.rad2deg((ra.inv() * rb).magnitude())
    axes = (ra.inv() * rb).apply([0.0, 0.0, 1.0])
    tilt = np.rad2deg(np.arccos(np.clip(axes[:, 2], -1, 1)))

    def carrying(values):
        return np.concatenate([values[1200 * i + 664 : 1200 * i + 972, i + 1] for i in range(4)])

    carry = carrying(distance)
    carry_tilt = carrying(tilt.reshape(-1, 5))
    return {
        "xyz_rms_mm": np.sqrt(np.mean(distance**2)),
        "xyz_p95_mm": np.percentile(distance, 95),
        "xyz_max_mm": distance.max(),
        "carry_rms_mm": np.sqrt(np.mean(carry**2)),
        "carry_max_mm": carry.max(),
        "carry_tilt_rms_deg": np.sqrt(np.mean(carry_tilt**2)),
        "tilt_rms_deg": np.sqrt(np.mean(tilt**2)),
        "attitude_rms_deg": np.sqrt(np.mean(angle**2)),
        "joint_rms_deg": np.rad2deg(np.sqrt(np.mean((before[:, :57] - after[:, :57]) ** 2))),
    }


def main():
    REPORT.mkdir(exist_ok=True)
    checks, rows, phases, noise = {}, [], [], []
    model = check_bowls.scene()
    for metadata in sorted(OUT.glob("*/*/base/hydro*.json")):
        base = metadata.with_suffix(".npz")
        trial = base.parent.parent
        if not base.with_name("hydro_timing.npz").exists():
            continue
        for mode in ("base", "reduce", "bake"):
            path = trial / mode / base.name
            if not (path.parent / "hydro_timing.npz").exists():
                continue
            ident = str(path.parent.relative_to(OUT))
            check = check_bowls.assess(model, path)
            checks[ident] = check
            with np.load(path) as sim:
                assert len(sim["stats"]) * 10 == STEPS
                stats = sim["stats"][WARMUP:]
                assert (stats[:, 3] <= stats[:, 1]).all()
                assert mode == "reduce" or (stats[:, 3] == stats[:, 1]).all()
            for summary, detail in analyze("table_bowls", "hydro", path):
                times = {d["stage"]: d["mean_us"] for d in detail}
                report = {
                    "run": ident,
                    "phase": summary["phase"],
                    **{
                        k: summary[k]
                        for k in (
                            "gpu_us",
                            "gpu_p95_us",
                            "loop_us",
                            "loop_rtf",
                            "contacts",
                            "constraints",
                            "iterations",
                        )
                    },
                    "convert_us": times["convert"],
                    "solver_us": times["solve_init"] + times["iterations"],
                    "iterations_us": times["iterations"],
                }
                phases.append(report)
                if summary["phase"] == "all":
                    row = report.copy()
            if mode == "base":
                ref = row
            row.update(
                gpu_speedup=ref["gpu_us"] / row["gpu_us"],
                loop_speedup=ref["loop_us"] / row["loop_us"],
                cache_fraction=int(np.load(path.parent / "hits.npy")[0]) / STEPS,
                passed=check["passed"],
                transfers=check["transfers"],
                offset_mm=check["max_offset_mm"],
                drift_mm=check["drift_mm"],
                grip_min=min(d["bilateral_fraction"] for d in check["details"]),
                **deviations(base, path),
            )
            rows.append(row)
            print(ident, [round(float(v), 4) if v is not None else None for v in list(row.values())[2:]])
        teacher = trial.parent / "teacher/record" / base.name
        if teacher.exists():
            checks[str(teacher.parent.relative_to(OUT))] = check_bowls.assess(model, teacher)
            for other in [teacher, *sorted(trial.parent.glob("*/base/" + base.name))]:
                if other == teacher or other < base:
                    noise.append(
                        {
                            "reference": str(trial.relative_to(OUT)),
                            "other": other.parents[1].name,
                            **deviations(base, other),
                        }
                    )
    for name, data in [("trials", rows), ("phases", phases), ("noise", noise)]:
        if not data:
            continue
        with (REPORT / f"{name}.csv").open("w") as out:
            writer = csv.DictWriter(out, fieldnames=data[0].keys(), lineterminator="\n")
            writer.writeheader()
            writer.writerows(data)
    (REPORT / "checks.json").write_text(json.dumps(checks, indent=2) + "\n")


if __name__ == "__main__":
    main()
