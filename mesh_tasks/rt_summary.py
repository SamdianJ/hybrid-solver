"""Summarize complete real-time trials and compare against matching 0.5 ms trajectories."""

import csv
import hashlib
import json
import re
import shlex
from functools import cache
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from bowl_compare import deviations
from check_l2 import measures
from profile_summary import phases
from sharpa import PERIOD, ROOT

RUNS = ROOT / "results/rt"
OUT = ROOT / "realtime"


def gpu_load(data, telemetry):
    if telemetry is None or "wall_start_unix" not in data:
        # These exploratory runs predate automatic timestamping. A second process
        # was observed with nvidia-smi during the session.
        if "wall_start_unix" not in data and data["args"]["trial"] in ("h6", "ov4", "ov5", "ov6"):
            return {"shared_gpu": True}
        return {}
    elapsed = telemetry["epoch"] - data["wall_start_unix"]
    samples = telemetry[(elapsed >= 0) & (elapsed < data["wall_s"])]
    if not len(samples):
        return {}
    shared = int((samples["contexts"] > 1).sum())
    return {
        "monitor_samples": len(samples),
        "multi_context_samples": shared,
        "shared_gpu": bool(shared),
        "gpu_mhz": samples["sm_mhz"].mean(),
        "gpu_temp_c": samples["temp_c"].mean(),
    }


def command(args):
    # Expand presets so the replay command survives later changes to recommended settings.
    cmd = ["python", "realtime.py", args["trial"], args["task"]]
    for key, val in args.items():
        if key in ("trial", "task", "preset") or val is None or val is False:
            continue
        cmd.append("--" + key.replace("_", "-"))
        if val is not True:
            cmd.append(str(val))
    return shlex.join(cmd)


def compare(task, ref, trial):
    if task == "bowls":
        return deviations(ref, trial)
    with np.load(ref) as x, np.load(trial) as y:
        np.testing.assert_array_equal(x["joint"][0], y["joint"][0])
        joint = x["joint"].astype(float) - y["joint"]
        if task == "l2":
            p, yaw, tilt = measures(x["body"])
            q, angle, lean = measures(y["body"])
            shift = np.linalg.norm(p - q, axis=1)
            rotation = yaw - angle
        else:
            shift = np.abs(joint[:, -2]) * 1000
            rotation = joint[:, -1]
    return {
        "joint_rms_deg": np.rad2deg(np.sqrt(np.mean(joint[:, :29] ** 2))),
        "nut_rms_mm": np.sqrt(np.mean(shift**2)),
        "nut_max_mm": shift.max(),
        "yaw_rms_deg": np.rad2deg(np.sqrt(np.mean(rotation**2))),
        "lean_rms_deg": np.sqrt(np.mean((tilt - lean) ** 2)) if task == "l2" else None,
    }


def compare_reference(row, args, root):
    # Match both throughput and paced trajectories to the same 0.5 ms geometry.
    label = "shape" if args.get("swept") or args.get("rings") else "ref"
    reference = RUNS / label / args["task"] / args["mode"] / str(args["seed"])
    metrics = reference / "metrics.json"
    if not row["passed"] or root == reference or not metrics.exists():
        return None
    baseline = json.loads(metrics.read_text())
    base = baseline["args"]
    if root.is_relative_to(RUNS) and re.fullmatch(r"repeat[12]|fresh[123]", args["trial"]):
        assert {k: v for k, v in args.items() if v and k != "trial"} == {
            k: v for k, v in base.items() if v and k != "trial"
        }
    if not baseline["passed"]:
        return None
    assert base["steps"] == 10
    for kind in ("swept", "rings"):
        assert bool(base.get(kind)) == bool(args.get(kind))
    row["reference"] = label
    path = next(root.glob("*.npz"))
    row.update(compare(args["task"], reference / path.name, path))
    return baseline


def save_rows(path, rows):
    with path.open("w", newline="") as fp:
        header = dict.fromkeys(k for row in rows for k in row)
        writer = csv.DictWriter(fp, fieldnames=header, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def preset_summary(rows):
    groups = {}
    for row in rows:
        if row["seed"] == 3 and re.fullmatch(r"stable[1-3]", row["trial"]):
            groups.setdefault((row["task"], row["mode"]), []).append(row)
    result = []
    for (task, mode), group in sorted(groups.items()):
        first = group[0]
        assert len({r["command"].split(" ", 3)[3] for r in group}) == 1
        speed = [r["rtf"] for r in group]
        error = "carry_rms_mm" if task == "bowls" else "nut_rms_mm"
        controls = {"fresh1", "fresh2", "fresh3"}
        cell = [r for r in rows if (r["task"], r["mode"], r["seed"]) == (task, mode, 3)]
        base = [r for r in cell if r["trial"] in controls]
        good = [r for r in base if r["passed"]]
        strict = [r for r in cell if r["trial"] in ("strict1", "strict2", "strict3")]
        fast = [r for r in cell if r["trial"] in ("quick1", "quick2", "quick3")]
        keep = [r for r in cell if r["trial"] in ("keep1", "keep2", "keep3")]
        terms = [r for r in cell if r["trial"] in ("terms1", "terms2", "terms3")]
        baked = [r for r in cell if r["trial"] in ("baked1", "baked2", "baked3")]
        fixed = [r for r in cell if r["trial"] in ("fixedRt1", "fixedRt2", "fixedRt3")]
        for series in (strict, fast, keep, terms, baked, fixed):
            assert len({r["command"].split(" ", 3)[3] for r in series}) <= 1
        unchanged = [r["rtf"] for r in strict]
        result.append(
            {
                "task": task,
                "mode": mode,
                "dt_ms": first["dt_ms"],
                "runs": len(group),
                "passed": sum(r["passed"] for r in group),
                "shared": sum(bool(r.get("shared_gpu")) for r in group),
                "monitored": sum("monitor_samples" in r for r in group),
                "strict_05_trials": len(unchanged),
                "strict_05_passed": sum(r["passed"] for r in strict),
                "strict_05_rtf_min": min(unchanged, default=None),
                "strict_05_rtf_median": np.median(unchanged) if strict else None,
                "strict_05_rtf_max": max(unchanged, default=None),
                "strict_05_max_rms_mm": max((r[error] for r in strict if error in r), default=None),
                "strict_05_p95_ms": np.median([r["p95_period_ms"] for r in strict]) if strict else None,
                "keep_trials": len(keep),
                "keep_passed": sum(r["passed"] for r in keep),
                "keep_rtf_median": np.median([r["rtf"] for r in keep]) if keep else None,
                "keep_p95_ms": np.median([r["p95_period_ms"] for r in keep]) if keep else None,
                "keep_max_rms_mm": max((r[error] for r in keep if error in r), default=None),
                "keep_command": keep[0]["command"] if keep else None,
                "terms_trials": len(terms),
                "terms_passed": sum(r["passed"] for r in terms),
                "terms_rtf_median": np.median([r["rtf"] for r in terms]) if terms else None,
                "terms_p95_ms": np.median([r["p95_period_ms"] for r in terms]) if terms else None,
                "terms_max_rms_mm": max((r[error] for r in terms if error in r), default=None),
                "terms_command": terms[0]["command"] if terms else None,
                "baked_trials": len(baked),
                "baked_passed": sum(r["passed"] for r in baked),
                "baked_rtf_median": np.median([r["rtf"] for r in baked]) if baked else None,
                "baked_p95_ms": np.median([r["p95_period_ms"] for r in baked]) if baked else None,
                "baked_max_rms_mm": max((r[error] for r in baked if error in r), default=None),
                "baked_command": baked[0]["command"] if baked else None,
                "fixed_rt_trials": len(fixed),
                "fixed_rt_passed": sum(r["passed"] for r in fixed),
                "fixed_rt_min": min((r["rtf"] for r in fixed), default=None),
                "fixed_rt_median": np.median([r["rtf"] for r in fixed]) if fixed else None,
                "fixed_rt_p95_ms": np.median([r["p95_period_ms"] for r in fixed]) if fixed else None,
                "fixed_rt_max_rms_mm": max((r[error] for r in fixed if error in r), default=None),
                "fixed_rt_command": fixed[0]["command"] if fixed else None,
                "fast_trials": len(fast),
                "fast_passed": sum(r["passed"] for r in fast),
                "fast_dt_ms": fast[0]["dt_ms"] if fast else None,
                "fast_rtf_median": np.median([r["rtf"] for r in fast]) if fast else None,
                "fast_p95_ms": np.median([r["p95_period_ms"] for r in fast]) if fast else None,
                "fast_max_rms_mm": max((r[error] for r in fast if error in r), default=None),
                "fast_command": fast[0]["command"] if fast else None,
                "rtf_min": min(speed),
                "rtf_median": np.median(speed),
                "gpu_rtf_median": np.median([r["gpu_rtf"] for r in group]),
                "rtf_max": max(speed),
                "below_08": sum(r["rtf"] < 0.8 for r in group),
                "worst_peak_raw": max(r["peak_raw"] for r in group),
                "worst_peak_iterations": max(r["peak_iterations"] for r in group),
                "peak_depth_mm": max((r["depth_max_mm"] for r in group if "depth_max_mm" in r), default=None),
                "max_depth_p95_mm": max(
                    (r["depth_p95_mm"] for r in group if "depth_p95_mm" in r), default=None
                ),
                "p95_ms_median": np.median([r["p95_period_ms"] for r in group]),
                "over_6_25ms_pct_median": np.median([r["over_6_25ms_pct"] for r in group]),
                "over_5ms_pct_median": np.median([r["over_5ms_pct"] for r in group]),
                "reference": first.get("reference"),
                "baseline_passed": len(good),
                "baseline_shared": sum(bool(r.get("shared_gpu")) for r in base),
                "baseline_monitored": sum("monitor_samples" in r for r in base),
                "baseline_trials": len(base),
                "baseline_rtf_median": np.median([r["rtf"] for r in good]) if good else None,
                "baseline_rtf_min": min((r["rtf"] for r in good), default=None),
                "baseline_rtf_max": max((r["rtf"] for r in good), default=None),
                "baseline_peak_depth_mm": max(
                    (r["depth_max_mm"] for r in good if "depth_max_mm" in r), default=None
                ),
                "baseline_max_rms_mm": max((r[error] for r in good if error in r), default=None),
                "metric": error,
                "max_rms_mm": max((r[error] for r in group if error in r), default=None),
                "command": first["command"],
            }
        )
    if result:
        save_rows(OUT / "presets.csv", result)


def geometry(reports, key, trajectory):
    sample, grip = (report.get(str(key)) for report in reports)
    if not sample and not grip:
        return {}
    digest = hashlib.sha256(trajectory.read_bytes()).hexdigest()
    result = {}
    if sample and digest == sample["sha256_npz"]:
        if sample.get("verified_peak_mm"):
            assert abs(float(sample["verified_peak_mm"]) - float(sample["max_mm"])) <= 0.001
        result.update({"depth_" + k: float(sample[k]) for k in ("max_mm", "p95_mm", "end_mm", "time_s")})
    if grip and digest == grip["sha256_npz"]:
        if grip.get("verified_peak_mm"):
            assert abs(float(grip["verified_peak_mm"]) - float(grip["grip_max_mm"])) <= 0.001
        for k in ("grip_max_mm", "grip_p95_mm", "grip_time_s", "table_max_mm", "table_p95_mm"):
            if grip[k]:
                result[k] = float(grip[k])
        result["peak_link"] = grip["peak_link"]
    return result


@cache
def bowl_vertices():
    from meshbench import load

    return load("bowl").vertices


def failed_placements(audit):
    return [6 * entry["bowl"] for entry in audit["details"] if not entry["stacked"]]


def placement_heights(trace):
    # Match the 6, 12, 18 and 24 s acceptance checks, including failed transfers.
    bottom = trace["body"][:, -5].astype(float)
    z = bottom[:, 2] * 1000
    touch = trace["touch"]
    result = {}
    for layer, s in enumerate((6, 12, 18, 24), 1):
        start, end = round((s - 1.14) / PERIOD), round(s / PERIOD)
        result[f"bottom_{s}s_mm"] = z[end]
        vertical = Rotation.from_quat(bottom[end, 3:]).as_matrix()[2]
        result[f"bottom_tilt_{s}s_deg"] = np.degrees(np.arccos(np.clip(vertical[2], -1, 1)))
        result[f"bottom_low_{s}s_mm"] = z[end] + 1000 * (bowl_vertices() @ vertical).min()
        # The controller descends at t=4.86. Exclude the carried and waiting bowls.
        result[f"stack_touch_{s}s"] = int(touch[start:end, :, :layer].any(axis=(1, 2)).sum())
        result[f"base_rise_{s}s_mm"] = z[start + 1 : end + 1].max() - 37.7
    return result


def alternatives(telemetry, depth):
    # Keep other backends out of the GPU MJWarp timing matrix.
    root = ROOT / "results/flash"
    records, rows = {}, []
    for path in sorted(root.rglob("metrics.json")):
        data = json.loads(path.read_text())
        if "collision_updates" not in data:
            continue
        key = path.parent.relative_to(root)
        if key.parts[1] == "overlap":
            assert data["inference_steps"] + data["skipped_inference_steps"] == data["steps"]
            assert np.isclose(data["learned_fraction"], 1 - data["analytical_steps"] / data["steps"])
            with np.load(next(path.parent.glob("hydro*.npz"))) as trace:
                stats = trace["stats"]
                heights = placement_heights(trace)
            # All raw contacts except table/bowl and bowl/bowl involve a hand.
            hands = stats[:, 1] > stats[:, 7] + stats[:, 8]
            skipped = np.r_[False, hands[:-1]]
            assert skipped.sum() * data["args"]["steps"] == data["skipped_inference_steps"]
            assert np.sum(skipped[:-1] & ~skipped[1:]) == data["resumes"]
        records[str(key)] = data
        args = data["args"]
        task, seed = args["task"], str(args["seed"])
        row = {
            "run": str(key),
            "task": task,
            "seed": seed,
            "backend": key.parts[1],
            "dt_ms": 5 / args["steps"],
        }
        row.update({k: v for k, v in data.items() if not isinstance(v, (list, dict))})
        row.update(gpu_load(data, telemetry))
        if key.parts[1] == "overlap":
            row["drift_mm"] = data["audit"]["drift_mm"]
            row.update(heights)
        if data.get("timing_valid") is False:
            row["shared_gpu"] = True
        assert np.isclose(data["rtf"] * data["wall_s"], data["sim_s"])
        trajectory = next(path.parent.glob("hydro*.npz"))
        row.update(geometry(depth, Path("flash") / key, trajectory))
        if data["passed"]:
            assert data["steps"] == data["collision_updates"]
            reference = RUNS / "ref" / task / "hydro" / seed / trajectory.name
            if reference.exists() and json.loads(reference.with_name("metrics.json").read_text())["passed"]:
                row.update(compare(task, reference, trajectory))
        if key.parts[1] == "overlap" or key.parts[:2] == ("test2", "staged_guard"):
            if key.parts[1] == "overlap" and args.get("preset"):
                # trial3, trial4 and trial5 are paired with repeated preset runs 1 to 3.
                n = {"trial4": 2, "trial5": 3}.get(key.parts[0], 1)
                label = f"strict{n}" if seed == "3" else "holdResidual"
                if args["steps"] == 4:
                    label = "latency1" if n == 1 else f"fastset{n - 1}"
                    if seed != "3":
                        label = "fast"
                if re.fullmatch(r"proof[1-5]", key.parts[0]):
                    label = key.parts[0] + ("Quick" if args["steps"] == 4 else "Residual")
                if re.fullmatch(r"confirm\d+r\d+", key.parts[0]):
                    label = key.parts[0] + "Residual"
                if args.get("bake_jacobian"):
                    label = key.parts[0]
            elif key.parts[1] == "overlap":
                label = f"native{args['steps']}"
            else:
                label = "paired4" if args["steps"] == 4 else "io10"
            pair = RUNS / label / task / "hydro" / seed / trajectory.name
            if pair.exists():
                baseline = json.loads(pair.with_name("metrics.json").read_text())
                defaults = {
                    "cone_threads": None,
                    "branches": None,
                    "alternate_warm": False,
                    "contact_terms": False,
                    "fold_iterations": False,
                    "no_progress": False,
                    "bake_jacobian": False,
                    "early_implicit": False,
                    "parallel_export": False,
                    "cache_patches": False,
                }
                assert {**defaults, **args, "trial": label} == {**defaults, **baseline["args"]}
                row["control"] = label
                if data["passed"] and baseline["passed"]:
                    row.update({"matched_" + k: v for k, v in compare(task, pair, trajectory).items()})
        rows.append(row)
    if rows:
        save_rows(OUT / "alternatives.csv", rows)
        (OUT / "alternatives.json").write_text(json.dumps(records, indent=2) + "\n")
    return rows


def paced(telemetry):
    root = RUNS.parent / "pace"
    rows, clocks, checks = [], {}, {}
    for path in sorted(root.glob("*/*/*/*/*/metrics.json")):
        data = json.loads(path.read_text())
        args = data["args"]
        key = str(path.parent.relative_to(root))
        checks[key] = data
        clocks[key] = np.load(path.with_name("clock_ns.npy"))
        assert len(clocks[key]) == data["timing"]["ticks"] == round(data["sim_s"] / PERIOD)
        row = {"run": key, "command": command(args).replace("realtime.py", "rt_pace.py", 1)}
        row["command"] += f" --target {data['target']}"
        row.update({k: args[k] for k in ("trial", "task", "mode", "seed")})
        row.update({k: data[k] for k in ("target", "passed", "dt_ms", "sim_s", "wall_s", "rtf", "steps")})
        compare_reference(row, args, path.parent)
        row.update(data["timing"])
        starts, ends = clocks[key].T
        work = (ends - starts) * 1e-6
        peak = work.argmax()
        with np.load(next(path.parent.glob("*.npz"))) as tr:
            gpu = float(tr["stats"][peak, 0])
            if args["task"] == "bowls":
                row.update(placement_heights(tr))
                row["drift_mm"] = data["audit"]["drift_mm"]
                row["failed_at_s"] = failed_placements(data["audit"])
        row.update(
            peak_work_start_s=peak * PERIOD,
            peak_work_ms=work[peak],
            gpu_at_peak_ms=gpu,
            outside_at_peak_ms=work[peak] - gpu,
        )
        row.update(gpu_load(data, telemetry))
        rows.append(row)
    if rows:
        save_rows(OUT / "paced.csv", rows)
        np.savez_compressed(OUT / "paced.npz", **clocks)
        (OUT / "paced.json").write_text(json.dumps(checks, indent=2) + "\n")
        for row in rows:
            ends = clocks[row["run"]][:, 1]
            deadlines = np.arange(1, len(ends) + 1) * round(1e9 * PERIOD / row["target"])
            late = np.maximum(0, ends - deadlines).reshape(-1, 20).max(axis=1)
            row["lag"] = (late * 1e-6).round(4).tolist()
    return rows


def summarize():
    OUT.mkdir(exist_ok=True)
    rows, checks, curves, intervals = [], {}, {}, []
    stations = {}
    depth, grip = {}, {}
    if (OUT / "depth.csv").exists():
        with (OUT / "depth.csv").open() as f:
            depth = {r["run"]: r for r in csv.DictReader(f) if r.get("sign") == "winding"}
    if (OUT / "grip.csv").exists():
        with (OUT / "grip.csv").open() as f:
            grip = {r["run"]: r for r in csv.DictReader(f)}
    monitor = OUT / "gpu_activity.csv"
    telemetry = np.genfromtxt(monitor, names=True, delimiter=",", ndmin=1) if monitor.exists() else None
    clock_rows = paced(telemetry)
    for path in sorted(RUNS.glob("*/*/*/*/metrics.json")):
        data = json.loads(path.read_text())
        args = data["args"]
        task = args["task"]
        key = path.parent.relative_to(RUNS)
        assert key == Path(args["trial"], task, args["mode"], str(args["seed"]))
        info = data["audit"]
        checks[str(key)] = data
        row = args.copy()
        row["substeps"] = row.pop("steps")
        row["max_iterations"] = row.pop("iterations")
        row.update({k: v for k, v in data.items() if not isinstance(v, (dict, list)) and k != "tolerance"})
        row["solver_tolerance"] = data.get("tolerance")
        row["gpu_rtf"] = 1000 * data["dt_ms"] / data["gpu_us"]
        row["command"] = command(args)
        row.update(gpu_load(data, telemetry))
        assert np.isclose(row["steps"] * row["dt_ms"], 1000 * row["sim_s"])
        assert np.isclose(row["sim_s"] / row["wall_s"], row["rtf"])
        if args.get("fine_release"):
            step_counts = np.load(path.with_name("substeps.npy"))
            assert step_counts.sum() == row["steps"]
            assert np.isin(step_counts, (args["steps"], 2 * args["steps"])).all()
            row["fine_ticks"] = int(np.sum(step_counts == 2 * args["steps"]))
            row["fine_pct"] = 100 * row["fine_ticks"] / len(step_counts)
        if str(key) in depth or str(key) in grip:
            row.update(geometry((depth, grip), key, next(path.parent.glob("*.npz"))))
        timing = path.with_name("period_ms.npy")
        if timing.exists():
            periods = np.load(timing)
            assert len(periods) == round(row["sim_s"] / PERIOD)
            assert periods.sum() <= 1000 * row["wall_s"]
            np.testing.assert_allclose(np.percentile(periods, 95), row["p95_period_ms"])
            row["p99_period_ms"] = np.percentile(periods, 99)
            with np.load(next(path.parent.glob("*.npz"))) as tr:
                gpu_ms = tr["stats"][:, 0]
                if task == "bowls":
                    row.update(placement_heights(tr))
            peak_tick = periods.argmax()
            outside = periods - gpu_ms
            row.update(
                peak_period_ms=periods[peak_tick],
                peak_period_start_s=peak_tick * PERIOD,
                gpu_at_peak_ms=gpu_ms[peak_tick],
                outside_graph_median_ms=np.median(outside),
                outside_graph_p99_ms=np.percentile(outside, 99),
                outside_graph_max_ms=outside.max(),
                late_ticks=int((periods > 6.25).sum()),
                late_gpu_ticks=int((gpu_ms > 6.25).sum()),
            )
            # Slide by one control tick to catch a busy phase crossing a whole-second boundary.
            cumulative = np.r_[0.0, np.cumsum(periods)]
            # Wait on early completion and carry late work to the next control tick.
            row["cycle_gap_ms"] = 1000 * row["wall_s"] - cumulative[-1]
            chart = {"time": (5.0 / periods.reshape(-1, 20).mean(axis=1)).round(4).tolist()}
            for name, budget in (("08", 6.25), ("10", 5.0)):
                excess = cumulative - budget * np.arange(len(cumulative))
                lag = (excess - np.minimum.accumulate(excess))[1:]
                row[f"peak_lag_{name}_ms"] = lag.max()
                chart["lag" + name] = lag.reshape(-1, 20).max(axis=1).round(3).tolist()
            window = round(1 / PERIOD)
            elapsed = cumulative[window:] - cumulative[:-window]
            row["slowest_second_rtf"] = 1000 / elapsed.max()
            row["slowest_second_start_s"] = elapsed.argmax() * PERIOD
            row["over_6_25ms_pct"] = 100 * np.mean(periods > 6.25)
            phase_task = {"l1": "sharpa", "l2": "l2", "bowls": "table_bowls"}[task]
            for name, selected in phases(phase_task, np.arange(len(periods))):
                times = periods[selected]
                intervals.append(
                    {
                        "run": str(key),
                        "phase": name,
                        "ticks": len(times),
                        "rtf": PERIOD * 1000 / times.mean(),
                        "p95_ms": np.percentile(times, 95),
                        "over_5ms_pct": 100 * np.mean(times > 5),
                        "over_6_25ms_pct": 100 * np.mean(times > 6.25),
                    }
                )
            curves[str(key)] = chart
        if task == "bowls":
            row.update({k: info[k] for k in ("transfers", "max_offset_mm", "drift_mm", "waiting_drift_mm")})
            if row["seed"] != 3 and row["seed"] not in stations:
                with np.load(next(path.parent.glob("*.npz"))) as pose:
                    stations[row["seed"]] = pose["stations"].tolist()
            row["failed_at_s"] = failed_placements(info)
            row["bilateral_min"] = min(r["bilateral_fraction"] for r in info["details"])
        elif task == "l1":
            row.update(
                feed_mm=info["feed_after_release_mm"][-1],
                turns=info["turns_after_release"][-1],
                pitch_mm=info["late_pitch_mm"],
                release_count=info["release_count"],
            )
        else:
            row.update(
                {
                    k: info[k]
                    for k in (
                        "feed_mm",
                        "turns",
                        "pitch_mm",
                        "release_count",
                        "supported_releases",
                        "final_error_mm",
                        "final_tilt_deg",
                    )
                }
            )
        baseline = compare_reference(row, args, path.parent)
        if (
            baseline
            and row.get("shared_gpu") is False
            and gpu_load(baseline, telemetry).get("shared_gpu") is False
        ):
            row["rtf_ratio"] = row["rtf"] / baseline["rtf"]
            row["per_step_speedup"] = baseline["loop_us"] / row["loop_us"]
        if row["passed"] and task == "bowls" and row["mode"] == "convex":
            fixed = re.fullmatch(r"fixedRt([123]|Check)", args["trial"])
            if fixed:
                control = "convexRepeat" + fixed[1]
                pair = (
                    RUNS / control / task / "convex" / str(row["seed"]) / next(path.parent.glob("*.npz")).name
                )
                if pair.is_file() and json.loads(pair.with_name("metrics.json").read_text())["passed"]:
                    row["control"] = control
                    delta = deviations(pair, path.with_name(pair.name))
                    row.update({"matched_" + k: v for k, v in delta.items()})
        if row["passed"] and task == "bowls" and row["mode"] == "hydro":
            control = None
            if args["trial"] in ("nn4", "res4", "gate4"):
                control = "paired4"
            if args["trial"] in ("nn10", "gate10", "res10", "ar10", "arr10"):
                control = "io10"
            if pair := re.fullmatch(
                r"(tuned|boost[123]|proof[1-5]|hold)(Reduce|Direct|Gate|Residual|Both)", args["trial"]
            ):
                control = pair[1] + "Native"
            if args["trial"] == "fixedCheck":
                control = "holdNative"
            if mix := re.fullmatch(r"mixReduce([123])", args["trial"]):
                control = f"mixCore{mix[1]}"
            if warm := re.fullmatch(r"bake(Red|Net|Gate|Res|Mix|d)([123])", args["trial"]):
                control = f"bakeRaw{warm[2]}"
            baked = re.fullmatch(r"bake(Out|Early|Jac)([123])", args["trial"])
            if baked:
                control = f"bakeRef{baked[2]}"
            cached = re.fullmatch(r"patch(Mix|Eight|Nine)?([123]|Check)", args["trial"])
            if cached and cached[2] != "Check":
                prefix = (
                    "bake" + cached[1] if cached[1] in ("Eight", "Nine") else f"patch{cached[1] or ''}Base"
                )
                control = prefix + cached[2]
            if args["trial"] == "patchCheck":
                control = "bakedCheck"
            pipelined = re.fullmatch(r"pipeline([123]|Check)", args["trial"])
            if pipelined:
                control = "pipelineBase" + pipelined[1]
            reduced_pipe = re.fullmatch(r"patchMixPipe([123]|Check)", args["trial"])
            if reduced_pipe:
                control = "pipeline" + reduced_pipe[1]
            terms = re.fullmatch(r"terms([123]|Check)", args["trial"])
            if terms:
                control = "coneQuietCheck" if terms[1] == "Check" else f"termsBase{terms[1]}"
            fold = re.fullmatch(r"fold([123]|Check)", args["trial"])
            if fold:
                control = "termsCheck" if fold[1] == "Check" else f"foldBase{fold[1]}"
            silent = re.fullmatch(r"silent([123])", args["trial"])
            if silent:
                control = f"quick{silent[1]}"
            if group := re.fullmatch(r"quiet(Reduce|Default)?([123])", args["trial"]):
                control = "final" + group[2] if group[1] == "Default" else f"boost{group[2]}Native"
            branch = re.fullmatch(r"branch(Reduce|Quiet)?([123])", args["trial"])
            if branch:
                control = f"pair{branch[1] or 'Strict'}{branch[2]}"
            cone = re.fullmatch(r"cone(Reduce|Quiet)?([123])", args["trial"])
            if cone:
                control = f"coneBase{cone[1] or ''}{cone[2]}"
            if control:
                pair = (
                    RUNS / control / task / "hydro" / str(row["seed"]) / next(path.parent.glob("*.npz")).name
                )
                metadata = pair.with_name("metrics.json")
                baseline = json.loads(metadata.read_text()) if metadata.exists() else {}
                if baseline.get("passed"):
                    base = baseline["args"]
                    omit = {"trial", "neural", "residual", "reduction", "alternate_warm", "preset"}
                    if baked:
                        flag = {"Out": "parallel_export", "Early": "early_implicit", "Jac": "bake_jacobian"}
                        omit = {"trial", flag[baked[1]]}
                    if cached:
                        omit = {"trial", "cache_patches"}
                    if pipelined:
                        omit = {"trial", "pipeline_dynamics"}
                    if reduced_pipe:
                        omit = {"trial", "reduction"}
                    if branch:
                        omit = {"trial", "tile32", "branches"}
                    if cone:
                        omit = {"trial", "cone_threads"}
                    if terms:
                        omit = {"trial", "contact_terms"}
                    if fold:
                        omit = {"trial", "fold_iterations"}
                    if silent:
                        omit = {"trial", "no_progress"}
                    assert {k: v for k, v in base.items() if v and k not in omit} == {
                        k: v for k, v in args.items() if v and k not in omit
                    }
                    delta = deviations(pair, path.with_name(pair.name))
                    row["control"] = control
                    row.update({"matched_" + k: v for k, v in delta.items()})
        rows.append(row)
    if not rows:
        raise SystemExit("No completed runs. Use realtime.py to generate trajectories first.")
    save_rows(OUT / "measurements.csv", rows)
    if intervals:
        save_rows(OUT / "phases.csv", intervals)
    preset_summary(rows)
    other = alternatives(telemetry, (depth, grip))
    (OUT / "checks.json").write_text(json.dumps(checks, indent=2) + "\n")
    template = (ROOT / "rt_view.html").read_text()
    prior = OUT / "contended.csv"
    if prior.is_file():
        repeats = {}
        with prior.open() as f:
            for item in csv.DictReader(f):
                repeats.setdefault(float(item["active_start"]), []).append(float(item["rtf"]))
        for row in rows:
            if row.get("wall_start_unix") in repeats:
                row["contended_rtf"] = repeats[row["wall_start_unix"]]
    payload = json.dumps(rows, allow_nan=False, ensure_ascii=False).replace("<", "\\u003c")
    lines = json.dumps(curves, allow_nan=False).replace("<", "\\u003c")
    flash = [r for r in other if r["backend"] in ("staged_guard", "overlap")]
    template = template.replace("__STATIONS__", json.dumps(stations, allow_nan=False))
    template = template.replace("__PACED__", json.dumps(clock_rows, allow_nan=False).replace("<", "\\u003c"))
    template = template.replace("__FLASH__", json.dumps(flash, allow_nan=False).replace("<", "\\u003c"))
    probes = {}
    for path in [
        OUT / "methods.json",
        OUT / "methods_reverse.json",
        *sorted(OUT.glob("horizon*.json")),
        *sorted(OUT.glob("assembly_*.json")),
        *sorted(OUT.glob("release_*.json")),
        *sorted(OUT.glob("local_bowls_*.json")),
    ]:
        if path.is_file():
            probes[path.stem] = json.loads(path.read_text())
    template = template.replace("__PROBES__", json.dumps(probes, allow_nan=False).replace("<", "\\u003c"))
    (RUNS / "index.html").write_text(template.replace("__CURVES__", lines).replace("__RUNS__", payload))
    print(len(rows), "complete trials,", sum(r["passed"] for r in rows), "passed")


if __name__ == "__main__":
    summarize()
