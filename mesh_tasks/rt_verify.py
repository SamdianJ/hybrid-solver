"""Recheck all completed trajectories on CPU, or select trial labels after rt_summary.py."""

import csv
import hashlib
import json
import re
import shlex
import sys
from itertools import product

import numpy as np
from scipy.spatial.transform import Rotation

from profile_summary import phases
from realtime import PERIOD, TASKS, parse_args, release_multiplier
from rt_summary import OUT, RUNS, bowl_vertices, compare, placement_heights


def verify_paced(models):
    if not (OUT / "paced.csv").exists():
        return
    with (OUT / "paced.csv").open() as fp:
        rows = list(csv.DictReader(fp))
    catalog = json.loads((OUT / "paced.json").read_text())
    with np.load(OUT / "paced.npz") as raw:
        assert set(raw.files) == set(catalog) == {r["run"] for r in rows}
        for row in rows:
            key, task = row["run"], row["task"]
            root = RUNS.parent / "pace" / key
            d = catalog[key]
            assert d == json.loads((root / "metrics.json").read_text())
            args = d["args"]
            replay = shlex.split(row["command"])[2:]
            assert replay[-2:] == ["--target", str(d["target"])]
            assert dict(args, preset=False) == vars(parse_args(replay[:-2]))
            if match := re.fullmatch("(quick|fast|six|reducedPipe)([23])", args["trial"]):
                original = key.replace("/" + args["trial"] + "/", "/" + match[1] + "/")
                base = catalog[original]["args"]
                assert dict(args, trial=match[1]) == base
            if args["trial"] == "fixedRt":
                flags = ["fixedRt", task, "--mode", args["mode"], "--fixed-rt", "--no-progress"]
                assert args == vars(parse_args(flags)) and args["steps"] == 10
            assert key == "/".join(
                str(x) for x in (d["target"], args["trial"], task, args["mode"], args["seed"])
            )
            path = next(root.glob("*.npz"))
            check = TASKS[task][1].assess(models[task], path)
            assert check == d["audit"] and d["passed"] == (d["valid"] and check["passed"])
            label = "shape" if args.get("swept") or args.get("rings") else "ref"
            ref = RUNS / label / task / row["mode"] / row["seed"] / path.name
            metrics = ref.with_name("metrics.json")
            if d["passed"] and metrics.exists() and json.loads(metrics.read_text())["passed"]:
                assert row["reference"] == label
                for name, value in compare(task, ref, path).items():
                    if value is not None:
                        assert abs(float(row[name]) - value) < 1e-8, (key, name)
            else:
                assert not any(row.get(k) for k in ("reference", "carry_rms_mm", "nut_rms_mm"))
            assert d["valid"] and d["overflow"] == 0 and d["peak_iterations"] < 30
            starts, ends = raw[key].T
            np.testing.assert_array_equal(raw[key], np.load(root / "clock_ns.npy"))
            n = round(d["sim_s"] / PERIOD)
            assert len(starts) == n and d["steps"] == d["collision_updates"] == n * args["steps"]
            assert np.full(d["steps"], PERIOD / args["steps"], dtype="f").cumsum()[-1] == d["device_s"]
            assert np.all(starts < ends) and np.all(starts[1:] >= ends[:-1])
            per = round(1e9 * PERIOD / float(row["target"]))
            assert starts[0] == 0 and all(t >= i * per for i, t in enumerate(starts))
            late = np.array([max(0, t - j * per) / 1e6 for j, t in enumerate(ends, 1)])
            peak = np.argmax(ends - starts)
            with np.load(path) as tr:
                gpu = tr["stats"][peak, 0]
                if task == "bowls":
                    verify_heights(row, tr)
                    assert float(row["drift_mm"]) == check["drift_mm"]
                    assert json.loads(row["failed_at_s"]) == [
                        6 * i for i, x in enumerate(check["details"], 1) if not x["stacked"]
                    ]
            assert peak * PERIOD == float(row["peak_work_start_s"])
            assert gpu == float(row["gpu_at_peak_ms"])
            work = (ends[peak] - starts[peak]) / 1e6
            np.testing.assert_allclose(
                [work, work - gpu], [float(row["peak_work_ms"]), float(row["outside_at_peak_ms"])]
            )
            assert int(row["misses"]) == np.count_nonzero(late)
            assert ends[-1] <= d["wall_s"] * 1e9 and float(row["rtf"]) <= d["target"]
            names = "on_time_pct p99_late_ms max_late_ms end_late_ms p95_work_ms rtf"
            np.testing.assert_allclose(
                [float(row[k]) for k in names.split()],
                [
                    100 * np.mean(late == 0),
                    np.percentile(late, 99),
                    late.max(),
                    late[-1],
                    np.percentile(ends - starts, 95) / 1e6,
                    n * PERIOD / d["wall_s"],
                ],
            )
    print("Rechecked", len(rows), "paced trajectories")


def verify_torques():
    for report in sorted(OUT.glob("torque_*.json")):
        info = json.loads(report.read_text())
        cfg = "full10" if info["steps"] == 49200 else "adaptive4"
        tag = "flash_torque_baked" if report.stem.startswith("torque_baked_") else "flash_torque"
        base = RUNS.parent / "streams" / tag / "overlap" / cfg / "bowls/hydro" / str(info["seed"])
        if not (base / "torque.npz").is_file():
            continue
        data = json.loads((base / "metrics.json").read_text())
        with np.load(base / "torque.npz") as tr:
            ids, tau, native = tr["step"], tr["predicted_nm"], tr["native_nm"]
            lo, hi = tr["range_nm"].T
        assert len(ids) == info["accepted"] == data["steps"] - data["analytical_steps"]
        assert 0 <= ids[0] < ids[-1] < data["steps"] and np.all(np.diff(ids) > 0)
        assert tau.shape == native.shape == (len(ids), 57) and data["passed"] == info["task_passed"]
        over = np.maximum(lo - tau, tau - hi) > 0.001
        assert (
            over.sum() == info["above_1mNm_joint_samples"] and over.any(1).sum() == info["above_1mNm_steps"]
        )
        np.testing.assert_allclose(np.maximum(tau / hi, tau / lo).max(), info["max_limit_ratio"])
        np.testing.assert_allclose(np.mean((tau - native) ** 2) ** 0.5, info["torque_error_nm"]["rms"])
        if tag == "flash_torque_baked":
            with np.load(base / "implicit.npz") as f:
                graph = f["graph"]
                rel = f["error"] / np.maximum(f["scale"], 1e-12)
            assert rel.shape == graph.shape == (data["steps"],) and np.max(rel) < 1e-4
            assert np.isin(graph, (1, 2)).all() and np.all(graph[ids] == 2)
            assert (graph == 1).sum() == data["skipped_inference_steps"]
            first = np.flatnonzero(np.diff(graph) == 1) + 1
            assert len(first) == data["resumes"]
            guard = 60 * data["args"]["steps"] + 3
            assert np.array_equal(np.searchsorted(ids, first), np.searchsorted(ids, first + guard))
            for name, ix in (
                ("accepted", ids),
                ("fallback", np.setdiff1d(np.flatnonzero(graph == 2), ids)),
                ("physics", graph == 1),
                ("resumed_first_step", first),
            ):
                stats = info["implicit_relative_residual"][name]
                assert len(rel[ix]) == stats["steps"]
                np.testing.assert_allclose(
                    np.percentile(rel[ix], [99, 100]), [stats["p99"], stats["maximum"]]
                )
        print("Rechecked", report.stem, len(ids), "predictions")


def verify_heights(row, trace):
    if row.get("bottom_6s_mm"):
        observed = [float(row[f"bottom_{s}s_mm"]) for s in (6, 12, 18, 24)]
        bottom = trace["joint"][1200:4801:1200, 57:64].astype(float)
        np.testing.assert_allclose(observed, bottom[:, 2] * 1000, atol=0.001)
        for s, pose in zip((6, 12, 18, 24), bottom):
            vertices = Rotation.from_quat(pose[3:]).apply(bowl_vertices()) + pose[:3]
            q = pose[3:] / np.linalg.norm(pose[3:])
            tilt = np.degrees(2 * np.arcsin(np.linalg.norm(q[:2])))
            np.testing.assert_allclose(float(row[f"bottom_tilt_{s}s_deg"]), tilt, atol=0.001)
            np.testing.assert_allclose(
                float(row[f"bottom_low_{s}s_mm"]), vertices[:, 2].min() * 1000, atol=0.001
            )
        if row.get("stack_touch_6s"):
            z, hands = trace["joint"][1:, 59].astype(float), trace["touch"]
            for i in range(1, 5):
                k = slice(1200 * i - 228, 1200 * i)
                frames = (hands[k, :, :i].sum(axis=(1, 2)) > 0).sum()
                assert frames == int(row[f"stack_touch_{6 * i}s"])
                peak = float(row[f"base_rise_{6 * i}s_mm"])
                np.testing.assert_allclose(peak, z[k].max() * 1000 - 37.7, atol=0.001)


def verify_flash(model, geometry):
    catalog = OUT / "alternatives.json"
    if not catalog.exists():
        return
    with (OUT / "alternatives.csv").open() as f:
        trials = {r["run"]: r for r in csv.DictReader(f)}
    n = steps = 0
    for key, data in json.loads(catalog.read_text()).items():
        if "/overlap/" not in key:
            continue
        folder = RUNS.parent / "flash" / key
        assert data == json.loads((folder / "metrics.json").read_text())
        path = next(folder.glob("hydro*.npz"))
        if sample := geometry.get("flash/" + key):
            assert hashlib.sha256(path.read_bytes()).hexdigest() == sample["sha256_npz"]
        check = TASKS["bowls"][1].assess(model, path)
        assert check == data["audit"] and (check["passed"] and data["valid"]) == data["passed"]
        with np.load(path) as trace:
            verify_heights(trials[key], trace)
        periods = np.load(folder / "period_ms.npy")
        count = data["args"]["steps"]
        assert len(periods) == 4920 and len(periods) * count == data["steps"] == data["collision_updates"]
        assert np.full(data["steps"], PERIOD / count, dtype="f").cumsum()[-1] == data["device_s"]
        assert data["valid"] and data["peak_iterations"] < 30 and not data["overflow"]
        assert data["inference_steps"] + data["skipped_inference_steps"] == data["steps"]
        assert data["skipped_inference_steps"] < data["analytical_steps"] < data["steps"]
        np.testing.assert_allclose(np.percentile(periods, 95), data["p95_period_ms"])
        n += 1
        steps += data["steps"]
    print("Rechecked", n, "FlashNeRD dual-graph trials,", steps, "steps")


def verify_solves():
    for report in sorted(OUT.glob("budget_*.json")):
        path = RUNS.parent / "streams" / report.stem / "samples.npz"
        if not path.is_file():
            continue
        info = json.loads(report.read_text())
        steps = info["steps"]
        with np.load(path) as samples:
            assert samples["names"].tolist() == info["order"]
            values = samples["us"][30 * steps :]
        assert len(values) == info["samples"] == steps * 4890 and info["valid"] and values.min() > 0
        base = (values[:, 0] + values[:, -1]) / 2
        for j, name in enumerate(info["order"]):
            item = info[name]
            np.testing.assert_allclose(item["mean_us"], values[:, j].mean())
            np.testing.assert_allclose(item["paired_speed"], np.median(base / values[:, j]))
            np.testing.assert_allclose(item["reference_minus_us"], (base - values[:, j]).mean())
        print("Rechecked", report.stem, len(values), "overlap comparisons")
    for report in sorted(OUT.glob("breakdown_*.json")):
        path = RUNS.parent / "streams" / report.stem / "samples.npz"
        if not path.is_file():
            continue
        info = json.loads(report.read_text())
        with np.load(path) as samples:
            values = samples["values"]
            names = samples["names"].tolist()
        assert names[-2:] == ["niter", "rows"] and info["valid"] and values.min() >= 0
        assert len(values) == info["samples"] == 1223 and values[:, -2].max() < 30
        rows = values[:, -1]
        for part, mask in (("all", rows >= 0), ("few", rows < 200), ("many", rows >= 400)):
            if mask.any():
                stats = info[part]
                assert stats["n"] == mask.sum()
                pair = np.stack([values[mask].mean(0), np.median(values[mask], axis=0)], axis=1)
                np.testing.assert_allclose([stats[k] for k in names], pair, atol=0.00051)
        print("Rechecked", report.stem, len(values), "timed steps")
    for report in sorted(OUT.glob("resident_*.json")):
        path = RUNS.parent / "streams" / report.stem / "samples.npz"
        if not path.is_file():
            continue
        info = json.loads(report.read_text())
        with np.load(path) as samples:
            us, nit, rows = (samples[k][300:] for k in ("us", "nit", "rows"))
            assert samples["names"].tolist() == info["order"]
        assert len(us) == info["samples"] == 48900 and nit.max() < 30 and info["valid"]
        assert np.all(rows == rows[:, :1]) and rows.max() == info["peak_rows"]
        for j, method in enumerate(info["order"]):
            control = (us[:, 0] + us[:, -1]) / 2
            item = info["all"][method]
            np.testing.assert_allclose(item["paired_speed"], np.median(control / us[:, j]))
            np.testing.assert_allclose(item["total_speed"], control.sum() / us[:, j].sum())
            assert item["changed"] == (nit[:, j] != nit[:, 0]).sum()
        print("Rechecked", report.stem, len(us), "paired solves")
    for report in sorted([*OUT.glob("terms_*.json"), *OUT.glob("fold_*.json")]):
        folder = RUNS.parent / "streams" / report.stem
        if not (folder / "samples.npz").is_file():
            continue
        info = json.loads(report.read_text())
        name = report.stem.split("_")[0]
        with np.load(folder / "samples.npz") as samples:
            us, force, nit = (samples[k] for k in ("us", "force", "nit"))
        assert len(us) == info["samples"] == 1630 and nit.max() == info["max_iterations"] < 30
        ratio = (us[:, 0] + us[:, 2]) / (2 * us[:, 1])
        np.testing.assert_allclose(np.median(ratio), info[name]["paired_speed"])
        diff = (force[:, 1] - force[:, 0])[:, 57:].reshape(-1, 6)[:, :3]
        np.testing.assert_allclose(np.mean((diff**2).sum(1)) ** 0.5, info[name]["force_rms_n"])
        print("Rechecked", report.stem, len(us), "solves")


def verify_threads():
    for report in sorted(OUT.glob("thread_*.json")):
        folder = RUNS.parent / "streams" / report.stem
        if not (folder / "samples.npz").is_file():
            continue
        task, mode = report.stem.split("_")[-2:]
        info = json.loads(report.read_text())
        path = folder / (mode + ".npz")
        checker = TASKS[task][1]
        assert checker.assess(checker.scene(), path)["passed"] == info["reference_passed"]
        with np.load(folder / "samples.npz") as samples, np.load(path) as ref:
            q, force = samples["q"].astype(float), samples["force"].astype(float)
            names, steps = samples["names"], samples["steps"]
            np.testing.assert_array_equal(q[:, 0], ref["joint"][1:])
        assert len(q) == info["intervals"] == (4480 if task == "l1" else 4960)
        end = 30 if task == "l1" else 32
        if task == "l1":
            centers, yaw = q[..., -2:-1] * 1000, q[..., -1]
        else:
            rotation = Rotation.from_quat(q[..., -4:].reshape(-1, 4)).as_matrix().reshape(*q.shape[:2], 3, 3)
            centers = 1000 * q[..., -7:-4] + 28 * rotation[..., 2]
            yaw = np.unwrap(np.arctan2(rotation[..., 1, 0], rotation[..., 0, 0]), axis=0)
        for j, name in enumerate(names):
            assert info[name]["steps"] == len(q) * steps[j] and info[name]["peak_iterations"] < 30
            df = force[:, j] - force[:, 0]
            errors = {
                "center_mm": np.linalg.norm(centers[:, j] - centers[:, 0], axis=1),
                "yaw_deg": np.abs(np.rad2deg(yaw[:, j] - yaw[:, 0])),
                "force_n": np.linalg.norm(df[:, 29:end], axis=1),
                "torque_nm": np.linalg.norm(df[:, end:], axis=1),
                "finger_nm": np.linalg.norm(df[:, 7:29], axis=1) / np.sqrt(22),
            }
            for field, values in errors.items():
                np.testing.assert_allclose(values.max(), info[name]["peak"][field], atol=1e-10)
                for phase, mask in phases(task, np.arange(len(q))):
                    rms = np.sqrt(np.mean(values[mask] ** 2))
                    np.testing.assert_allclose(rms, info[name][phase][field], atol=1e-10)
        print("Rechecked", report.stem, len(q), "windows,", len(names), "branches")


def verify_windows():
    bowls = TASKS["bowls"][1]
    model = bowls.scene()
    references = {}

    def reference(path, mode, info):
        ref = next(path.parent.glob(f"{mode}*.npz"))
        check = bowls.assess(model, ref)
        assert check["passed"] == info["reference_passed"]
        with np.load(ref) as trace:
            check.update(placement_heights(trace))
            verify_heights(check, trace)
        references[path.parent.name] = check
        return ref

    for report in sorted(OUT.glob("release_*.json")):
        path = RUNS.parent / "streams" / report.stem / "samples.npz"
        if not path.is_file():
            continue
        info = json.loads(report.read_text())
        ref = reference(path, "hydro", info)
        with np.load(path) as samples, np.load(ref) as tr:
            pose = samples["poses"].astype(float)
            names = samples["names"].tolist()
            times = np.arange(1001, 1201) + np.arange(4)[:, None] * 1200
            np.testing.assert_array_equal(pose[:, 0], tr["body"][times.ravel(), -5:])
        assert names == list(info["settings"]) and pose.shape == (800, len(names), 5, 7)
        q = pose[..., 3:]
        q /= np.linalg.norm(q, axis=-1, keepdims=True)
        angles = np.degrees(2 * np.arccos(np.clip(np.abs((q * q[:, :1]).sum(-1)), 0, 1)))
        x, y, z, w = np.moveaxis(q, -1, 0)
        axis = np.stack((2 * (x * z + y * w), 2 * (y * z - x * w), 1 - 2 * (x * x + y * y)), axis=-1)
        tilts = np.degrees(np.arccos(np.clip((axis * axis[:, :1]).sum(-1), -1, 1)))
        distances = np.linalg.norm(pose[..., :3] - pose[:, :1, :, :3], axis=-1) * 1000
        used = np.arange(5) < np.arange(2, 6)[:, None]
        for j, name in enumerate(names):
            for ms, data in info["errors"][name].items():
                end = np.arange(4) * 200 + int(ms) // 5 - 1
                for key, values in (("mm", distances), ("attitude_deg", angles), ("axis_deg", tilts)):
                    error = values[end, j][used]
                    np.testing.assert_allclose(data[key]["rms"], np.mean(error**2) ** 0.5, atol=5e-6)
                    np.testing.assert_allclose(data[key]["max"], error.max(), atol=5e-6)
        print("Rechecked", report.stem, len(names), "placement branches")
    for report in sorted(
        [*OUT.glob("horizon*.json"), *OUT.glob("assembly_*.json"), *OUT.glob("local_bowls_*.json")]
    ):
        path = RUNS.parent / "streams" / report.stem / "samples.npz"
        if not path.is_file():
            continue
        case = json.loads(report.read_text())
        mode = report.stem.split("_")[2] if report.stem.startswith("local_bowls_") else "hydro"
        ref = reference(path, mode, case)
        with np.load(path) as samples, np.load(ref) as tr:
            poses = samples["values"].astype(float)
            joints = samples["joints"].astype(float)
            names, release = samples["names"].tolist(), samples["release"]
            assert len(poses) == case["intervals"] and int(release.sum()) == case["release"]
            np.testing.assert_allclose(poses[:, 0, :, :3], tr["body"][1:, -5:, :3], atol=1e-7)
            np.testing.assert_allclose(joints[:, 0, 0], tr["joint"][1:, :57], atol=1e-7)
            assert np.isfinite(poses).all() and np.isfinite(joints).all()
            counts = samples["substeps"].sum(axis=0)
        for i, key in enumerate(names):
            stats = case[key]
            assert counts[i] == stats["steps"] and stats["peak_niter"] < 30
            delta = poses[:, i] - poses[:, 0]
            for j, field in enumerate(("center_mm", "linear_mm_s", "angular_rad_s", "mean_force_n")):
                values = np.linalg.norm(delta[:, :, 3 * j : 3 * j + 3], axis=2) * (1000 if j < 2 else 1)
                result = stats[field]
                np.testing.assert_allclose(
                    [np.mean(values**2) ** 0.5, np.mean(values[release] ** 2) ** 0.5, values.max()],
                    [result["rms"], result["release_rms"], result["peak"]],
                )
            torque = (joints[:, i] - joints[:, 0])[:, 1, np.r_[10:30, 37:57]]
            np.testing.assert_allclose((torque**2).mean() ** 0.5, stats["finger_rms_nm"])
            if "paired_control" in stats:
                j = names.index(stats["paired_control"])
                diff = poses[:, i] - poses[:, j]
                if "paired_finger_rms_nm" in stats:
                    torque = (joints[:, i] - joints[:, j])[:, 1, np.r_[10:30, 37:57]]
                    np.testing.assert_allclose(np.sqrt(np.mean(torque**2)), stats["paired_finger_rms_nm"])
                force = np.linalg.norm(diff[:, :, 9:], axis=-1)
                np.testing.assert_allclose(np.sqrt(np.mean(force**2)), stats["paired_force_rms_n"])
                if "paired_center_rms_mm" in stats:
                    center = np.linalg.norm(diff[:, :, :3], axis=-1) * 1000
                    np.testing.assert_allclose(np.sqrt(np.mean(center**2)), stats["paired_center_rms_mm"])
                    np.testing.assert_allclose(
                        np.sqrt(np.mean(force[release] ** 2)), stats["paired_release_force_rms_n"]
                    )
        print("Rechecked", path.parent.name, len(poses), "windows,", len(names), "branches")
    if references:
        (OUT / "window_checks.json").write_text(json.dumps(references, indent=2, allow_nan=False) + "\n")


def verify(labels):
    catalog = json.loads((OUT / "checks.json").read_text())
    with (OUT / "measurements.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len(catalog)
    with (OUT / "depth.csv").open() as f:
        geometry = {r["run"]: r for r in csv.DictReader(f)}
    grip = {}
    if (OUT / "grip.csv").is_file():
        with (OUT / "grip.csv").open() as f:
            grip = {r["run"]: r for r in csv.DictReader(f)}
    models = {task: checker.scene() for task, (_, checker) in TASKS.items()}
    if not labels:
        verify_paced(models)
        verify_solves()
        verify_threads()
        verify_windows()
        verify_torques()
        verify_flash(models["bowls"], geometry)
    records, presets = [], set()
    for row in rows:
        trial, task, mode, seed = (row[k] for k in ("trial", "task", "mode", "seed"))
        final = re.fullmatch(r"stable[123]", trial)
        screening = re.fullmatch(r"final[123]", trial)
        if labels and not final and trial not in labels:
            continue
        key = f"{trial}/{task}/{mode}/{seed}"
        folder = RUNS / key
        data = json.loads((folder / "metrics.json").read_text())
        assert data == catalog[key], key
        args = {
            "bake_jacobian": False,
            "early_implicit": False,
            "parallel_export": False,
            "cache_patches": False,
            "fold_iterations": False,
            "no_progress": False,
            "contact_terms": False,
            "cone_threads": None,
            "branches": None,
            "alternate_warm": False,
            **data["args"],
        }
        path = next(folder.glob("*.npz"))
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        matrix = re.fullmatch(r"(stable|fresh|keep|quick|terms|fold|baked|fixedRt|convexRepeat)[123]", trial)
        if matrix or row.get("depth_max_mm"):
            sample = geometry[key]
            assert sample["sha256_npz"] == digest and sample["sign"] == "winding", key
            assert int(sample["poses"]) == 1 + round(data["sim_s"] / PERIOD)
            peak = float(sample["max_mm"])
            assert float(row["depth_max_mm"]) == peak and 0 <= float(row["depth_p95_mm"]) <= peak
            assert peak == 0 or abs(float(sample["verified_peak_mm"]) - peak) <= 0.001
        if row.get("grip_max_mm"):
            sample = grip[key]
            peak = float(sample["grip_max_mm"])
            assert digest == sample["sha256_npz"] and float(row["grip_max_mm"]) == peak
            assert 0 <= float(row["grip_p95_mm"]) <= peak
            assert peak == 0 or abs(float(sample["verified_peak_mm"]) - peak) <= 0.001
            if task != "l1":
                assert 0 <= float(row["table_p95_mm"]) <= float(row["table_max_mm"])
        check = TASKS[task][1].assess(models[task], path)
        assert check == data["audit"] and (check["passed"] and data["valid"]) == data["passed"], key
        if task == "bowls":
            assert json.loads(row["failed_at_s"]) == [
                i * 6 for i, part in enumerate(check["details"], 1) if not part["stacked"]
            ], key
        n = round(data["sim_s"] / PERIOD)
        if row.get("slowest_second_rtf"):
            periods = np.load(folder / "period_ms.npy")
            seconds = np.convolve(periods, np.ones(round(1 / PERIOD)), mode="valid")
            assert len(periods) == n and np.min(periods) > 0
            np.testing.assert_allclose(1000 / seconds.max(), float(row["slowest_second_rtf"]))
            np.testing.assert_allclose(np.percentile(periods, 99), float(row["p99_period_ms"]))
            np.testing.assert_allclose(
                float(row["cycle_gap_ms"]), data["wall_s"] * 1000 - periods.sum(), atol=1e-8
            )
            for name, budget in (("peak_lag_08_ms", 6.25), ("peak_lag_10_ms", 5.0)):
                lag = peak = 0.0
                for ms in periods:
                    lag = max(0.0, lag + ms - budget)
                    peak = max(peak, lag)
                np.testing.assert_allclose(peak, float(row[name]), atol=1e-8)
            np.testing.assert_allclose(np.mean(periods > 6.25) * 100, float(row["over_6_25ms_pct"]))
        with np.load(path) as tr:
            stats = tr["stats"]
            assert len(stats) == n and np.isfinite(stats).all()
            if task == "bowls":
                verify_heights(row, tr)
            if row.get("peak_period_ms"):
                peak_tick = periods.argmax()
                assert periods[peak_tick] == float(row["peak_period_ms"])
                assert stats[peak_tick, 0] == float(row["gpu_at_peak_ms"])
                assert int(row["late_ticks"]) == (periods > 6.25).sum()
                assert int(row["late_gpu_ticks"]) == (stats[:, 0] > 6.25).sum()
                np.testing.assert_allclose((periods - stats[:, 0]).max(), float(row["outside_graph_max_ms"]))
            for col, metric in ((1, "peak_raw"), (3, "peak_used"), (4, "peak_rows")):
                assert stats[:, col].max() <= data[metric], key
        substeps = np.full(n, args["steps"])
        if args.get("fine_release"):
            if args["fine_release"] == "motion":
                from realtime import Impact

                watch = Impact()
                with np.load(path) as tr:
                    for i, (pose, touch) in enumerate(zip(tr["body"][1:], tr["touch"], strict=True)):
                        substeps[i] *= 1 + int(watch.left > 0)
                        watch(pose, touch)
            else:
                substeps *= [release_multiplier(t) for t in range(n)]
            np.testing.assert_array_equal(substeps, np.load(folder / "substeps.npy"))
        assert data["steps"] == substeps.sum()
        # The earliest reference runs predate per-step collision counters.
        if final or "collision_updates" in data:
            assert data["steps"] == data["collision_updates"] * args["refresh"]
        assert np.repeat(PERIOD / substeps, substeps).astype("f").cumsum()[-1] == data["device_s"]
        assert abs(float(row["rtf"]) * float(row["wall_s"]) - data["sim_s"]) < 1e-7
        holdout_ref = trial in {"ref", "shape", "repeat1"} and 301 <= int(seed) <= 316
        if trial in {"fresh1", "fresh2", "fresh3"} or holdout_ref:
            replay = [trial, task, "--mode", mode, "--seed", seed]
            if mode == "convex":
                replay.append("--rings" if task == "bowls" else "--swept")
            assert args == vars(parse_args(replay))
            assert data["steps"] == data["collision_updates"] == n * 10
            if holdout_ref:
                assert data["valid"] and data["overflow"] == 0 and data["peak_iterations"] < 30
        strict = trial in {"strict1", "strict2", "strict3"}
        keep = trial in {"keep1", "keep2", "keep3"}
        terms = re.fullmatch(r"terms([123]|Check)", trial)
        fold = re.fullmatch(r"fold([123]|Check)", trial)
        baked = re.fullmatch(r"baked([123]|Check)", trial)
        fast = re.fullmatch(r"(quick|fastset)[123]", trial)
        impact = trial == "motionCheck" or re.fullmatch(r"(motion|motionReduce|timer|eight|nine)[123]", trial)
        paired = re.fullmatch(r"(branch|pair)(Strict|Quiet|Reduce)?[123]|seven[123]", trial)
        extra = trial.startswith(
            (
                "proof",
                "pace",
                "cone",
                "hold",
                "terms",
                "mix",
                "rawTerm",
                "fold",
                "swift",
                "silent",
                "motionFold",
                "confirm",
                "bake",
                "patch",
                "stress",
                "pipeline",
                "fixedRt",
                "convexRepeat",
            )
        )
        if (
            final
            or screening
            or strict
            or fast
            or keep
            or impact
            or paired
            or extra
            or trial in {"latency1", "hold", "holdC", "holdC9", "holdS", "fast", "fixedCheck", "branchCheck"}
        ):
            assert data["valid"] and data["peak_iterations"] < args["iterations"] == 30
            # Unoptimized stress trials inherit the scene limit in Trial.capture.
            capacity = args["capacity"] if args["capacity"] is not None else (768 if task == "bowls" else 512)
            assert data["overflow"] == 0 and data["peak_raw"] < capacity
            assert args["refresh"] == 1 and abs(data["tolerance"] - 1e-6) < 1e-12
            assert dict(args, preset=False) == vars(parse_args(shlex.split(row["command"])[2:]))
            assert data["peak_used"] < capacity and data["peak_rows"] < 3 * capacity + 80
            for contact in ("sdf", "hydro"):
                peaks, limits = data[f"{contact}_peaks"], data[f"{contact}_limits"]
                assert all(x <= y for x, y in zip(peaks, limits, strict=True)), key
            if mode == "convex":
                assert data["convex_queues"]["valid"] and data["convex_queues"]["refreshes"] == data["steps"]
            if (
                final
                or screening
                or strict
                or trial in {"hold", "holdC", "holdC9", "holdS", "fixedCheck", "branchCheck"}
            ):
                replay = [trial, task, "--mode", mode, "--seed", seed, "--preset"]
                if strict:
                    replay.extend(["--steps", "10"])
                if (screening or trial == "holdC") and task == "bowls" and mode == "convex":
                    replay.extend(["--steps", "7"])
                if trial in {"fixedCheck", "branchCheck"}:
                    replay.extend(["--steps", "10", "--reduction", "adaptive"])
                if trial == "branchCheck":
                    replay.append("--branches")
                assert args == vars(parse_args(replay)), key
            if fast or trial == "fast" or trial.endswith("Quick") or trial.startswith("silent"):
                cfg = ["--low-latency"]
                if trial.startswith("silent"):
                    cfg.append("--no-progress")
                if trial.startswith("fastset") and task == "l2" and mode == "hydro":
                    cfg = ["--preset", "--steps", "6"]
                replay = [trial, task, "--mode", mode, "--seed", seed, *cfg]
                assert args == vars(parse_args(replay)), key
            if (
                keep
                or trial == "coneQuietCheck"
                or terms
                or fold
                or trial.startswith(("termsBase", "foldBase"))
            ):
                replay = [trial, task, "--mode", mode, "--seed", seed, "--keep-dt"]
                if terms or trial.startswith("foldBase"):
                    replay.append("--contact-terms")
                if fold:
                    if mode != "hydro":
                        replay.extend(["--branches", "--cone-threads", "384"])
                    replay.append("--fold-iterations")
                assert args == vars(parse_args(replay)), key
            if trial.startswith("motionFold"):
                flags = (
                    "--preset --steps 5 --fine-release motion --branches --cone-threads 384 --fold-iterations"
                )
                assert args == vars(parse_args([trial, task, "--seed", seed, *flags.split()])), key
            if trial.startswith(("fixedRt", "convexRepeat")):
                candidate = re.fullmatch(r"(fixedRt|convexRepeat)([123]|Check)", trial)
                assert candidate, key
                if candidate[2] == "Check":
                    assert 301 <= int(seed) <= 316
                else:
                    assert seed == "3"
                if candidate[1] == "convexRepeat" or candidate[2] == "Check":
                    assert task == "bowls" and mode == "convex"
                flag = "--fixed-rt" if candidate[1] == "fixedRt" else "--baked"
                assert args == vars(parse_args([trial, task, "--mode", mode, "--seed", seed, flag])), key
                assert args["reduction"] == "off" and data["steps"] == data["collision_updates"] == n * 10
            if trial.startswith("pipeline"):
                pipe = re.fullmatch(r"pipeline(Base)?([123]|Check)", trial)
                assert pipe and task == "bowls" and mode == "hydro", key
                if pipe[2] == "Check":
                    assert 200 <= int(seed) <= 207 or 301 <= int(seed) <= 316
                else:
                    assert seed == "3"
                replay = [trial, task, "--seed", seed, "--baked", "--cache-patches"]
                if not pipe[1]:
                    replay.append("--pipeline-dynamics")
                assert args == vars(parse_args(replay)), key
                assert data["steps"] == data["collision_updates"] == n * 10
            if trial.startswith("stress"):
                stress = re.fullmatch(
                    r"stress(Base|Bake|Cache|Reduce|Nine|Eight|Pipe|MixPipe|Quick|Six)[1-6]", trial
                )
                assert stress and task == "bowls" and mode == "hydro" and int(seed) in (3, 200, 201, 203), key
                arm = stress[1]
                count = {"Nine": 9, "Eight": 8, "Quick": 4, "Six": 6}.get(arm, 10)
                replay = [trial, task, "--mode", mode, "--seed", seed]
                flags = {
                    "Base": "",
                    "Bake": "--baked",
                    "Cache": "--baked --cache-patches",
                    "Reduce": "--baked --cache-patches --reduction adaptive",
                    "Nine": "--baked --cache-patches --steps 9",
                    "Eight": "--baked --cache-patches --steps 8",
                    "Pipe": "--fixed-rt",
                    "MixPipe": "--baked --cache-patches --reduction adaptive --pipeline-dynamics",
                    "Quick": "--low-latency",
                    "Six": "--baked --cache-patches --steps 6 --pipeline-dynamics",
                }
                replay.extend(flags[arm].split())
                assert args == vars(parse_args(replay)), key
                assert data["steps"] == data["collision_updates"] == n * count
            if trial.startswith("patch"):
                assert task == "bowls" and mode == "hydro"
                count = 9 if "Nine" in trial else 8 if "Eight" in trial else 6 if "Six" in trial else 10
                if count == 6 or trial.startswith("patchMixPipe"):
                    extra = "--steps 6" if count == 6 else "--reduction adaptive"
                    flags = f"--baked --cache-patches {extra} --pipeline-dynamics"
                    assert args == vars(parse_args([trial, task, "--seed", seed, *flags.split()])), key
                assert data["steps"] == data["collision_updates"] == n * count
                assert args["steps"] == count
                assert args["cache_patches"] == ("Base" not in trial)
                assert args["reduction"] == ("adaptive" if "Mix" in trial else "off")
                assert args["fold_iterations"] and args["parallel_export"] and args["alternate_warm"]
                assert args["bake_jacobian"] and args["early_implicit"]
            if baked:
                replay = [trial, task, "--mode", mode, "--seed", seed, "--baked"]
                assert args == vars(parse_args(replay)), key
                assert data["steps"] == data["collision_updates"] == n * 10
                assert args["reduction"] == "off" and args["bake_jacobian"] and args["early_implicit"]
                assert args["parallel_export"] == (mode == "hydro")
            if trial.startswith("confirm"):
                assert trial.startswith(f"confirm{seed}r")
                assert args == vars(parse_args([trial, task, "--seed", seed, "--preset", "--steps", "10"])), (
                    key
                )
            if trial.startswith("swift"):
                replay = [
                    trial,
                    task,
                    "--mode",
                    mode,
                    "--preset",
                    "--branches",
                    "--cone-threads",
                    "384",
                    "--fold-iterations",
                ]
                assert args == vars(parse_args(replay)), key
            if final and seed == "3":
                presets.add((task, mode, trial))
        if row.get("control") and trial.startswith(("fixedRt", "pipeline", "patchMixPipe")):
            ref = RUNS / row["control"] / task / mode / seed / path.name
            assert json.loads(ref.with_name("metrics.json").read_text())["passed"]
            for k, value in compare(task, ref, path).items():
                if value is not None:
                    assert abs(float(row["matched_" + k]) - value) < 1e-8, (key, k)
        if row.get("reference"):
            ref = RUNS / row["reference"] / task / mode / seed / path.name
            for k, value in compare(task, ref, path).items():
                if value is not None:
                    assert abs(float(row[k]) - value) < 1e-8, (key, k)
        records.append(
            {
                "run": key,
                "passed": data["passed"],
                "rtf": data["rtf"],
                "steps": data["steps"],
                "collision_updates": data.get("collision_updates"),
                "sha256_npz": digest,
            }
        )
        print(key, data["passed"], round(data["rtf"], 4), flush=True)
    assert records, "No matching completed trials"
    if presets and not labels:
        assert presets == set(product(TASKS, ("sdf", "convex", "hydro"), ("stable1", "stable2", "stable3")))
        (OUT / "verified.json").write_text(json.dumps(records, indent=2) + "\n")
    print(
        "Rechecked",
        len(records),
        "trials,",
        sum(r["passed"] for r in records),
        "passed,",
        sum(r["steps"] for r in records),
        "steps",
    )


if __name__ == "__main__":
    verify({"ref", "shape", *sys.argv[1:]} if sys.argv[1:] else set())
