"""Select actual median-RTF runs and export their measured states for the project site."""

import csv
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parent
POSES = ROOT / "realtime/replay_poses.npz"
MEDIA = ROOT.parent / "blog/replays"
TASKS = ("bowls", "l1", "l2")
MODES = ("hydro", "sdf", "convex")
HZ = 200
FPS = 25
PHASES = {
    "伸手": "Reach", "下降": "Lower", "抓持": "Grasp", "抬升": "Lift", "搬运": "Carry",
    "放置": "Place", "释放": "Release", "撤手": "Retract", "静置": "Settle",
    "接近": "Approach", "抓取": "Grasp", "对中": "Align", "捏合": "Pinch",
    "旋拧": "Turn", "复位": "Reset", "起扣": "Engage",
}


def pairs():
    with (ROOT / "realtime/measurements.csv").open() as f:
        rows = list(csv.DictReader(f))
    for task in TASKS:
        for mode in MODES:
            choice = []
            for label in ("fresh", "fixedRt"):
                names = {label + str(i) for i in (1, 2, 3)}
                matches = [
                    r
                    for r in rows
                    if r["task"] == task and r["mode"] == mode and r["trial"] in names and r["seed"] == "3"
                ]
                assert {r["trial"] for r in matches} == names and len(matches) == 3
                assert all(
                    r["passed"] == "True"
                    and r["reduction"] == "off"
                    and np.isclose(float(r["dt_ms"]), 0.5)
                    and r["steps"] == r["collision_updates"]
                    and int(r["overflow"]) == 0
                    for r in matches
                )
                choice.append(sorted(matches, key=lambda r: float(r["rtf"]))[1])
            yield task, mode, choice


def key(row):
    return "/".join(row[k] for k in ("trial", "task", "mode", "seed"))


def clock(periods, row):
    """Recorded end times per control update, then the end of the timed loop."""
    ms = periods["rt/" + key(row)]
    end = np.cumsum(ms) / 1000
    wall = float(row["wall_s"])
    assert 0 <= wall - end[-1] < 0.01 and np.all(ms > 0)
    assert len(end) == round(float(row["sim_s"]) * HZ)
    np.testing.assert_allclose(float(row["rtf"]), len(end) / HZ / wall)
    return np.r_[0, end]


def nut_center(q):
    return q[:, -7:-4] + Rotation.from_quat(q[:, -4:]).apply([0, 0, 0.028])


def readings(task, q):
    if task == "bowls":
        return q[:, 57:].reshape(len(q), 5, 7)[:, :, 2] * 1000
    if task == "l1":
        return np.c_[-q[:, -1] / (2 * np.pi), -1000 * q[:, -2]]
    height = nut_center(q)[:, 2] * 1000
    matrices = Rotation.from_quat(q[:, -4:]).as_matrix()
    yaw = np.unwrap(np.arctan2(matrices[:, 1, 0], matrices[:, 0, 0]))
    start = round(2.4 * HZ)
    return np.c_[(yaw[start] - yaw) / (2 * np.pi), height[start] - height, height]


def status(task, tick, values, *, english=False):
    t = tick / HZ
    if task == "bowls":
        j = min(tick // 1200, 3)
        phase = ("伸手", "下降", "抓持", "抬升", "搬运", "放置", "释放", "撤手", "静置")[
            np.searchsorted([1.38, 2.02, 2.62, 3.32, 4.86, 5.30, 5.61, 6.0], t - 6 * j)
        ]
        if english:
            return f"{j + 1}/4 · {PHASES[phase]}", f"Height {values[j + 1]:.1f} mm"
        return f"第  {j + 1} / 4  轮      {phase}", f"目标碗心高度   {values[j + 1]:.1f} mm"
    start = 480 if task == "l2" else 0
    if tick < start:
        phase = ("接近", "抓取", "抬升", "搬运", "对中")[np.searchsorted([0.38, 0.63, 1.2, 1.92], t)]
        if english:
            return f"Pick · {PHASES[phase]}", f"Height {values[2]:.1f} mm"
        return f"取料      {phase}", f"螺母中心高度   {values[2]:.1f} mm"
    j = min((tick - start) // 320, 13)
    u = (tick - start - 320 * j) / HZ
    phase = ("接近", "捏合", "旋拧", "释放", "复位")[np.searchsorted([0.2, 0.33, 1, 1.16], u)]
    if task == "l2" and j == 0 and u < 0.33:
        phase = "起扣"
    if english:
        return f"{j + 1}/14 · {PHASES[phase]}", f"{values[0]:.2f} rev · {values[1]:.2f} mm"
    return f"第  {j + 1:02d} / 14  轮      {phase}", f"{values[0]:.2f} 圈     进给   {values[1]:.2f} mm"


def poster_frame(task, aligned, optimized_ends):
    moment = {"bowls": 3.9, "l1": 0.68, "l2": 1.56}[task]
    # Posters are actual frames, including all plotted timestamps.
    return (
        round(moment * FPS)
        if aligned
        else round(optimized_ends[round((10.1 if task == "bowls" else moment) * HZ)] * FPS)
    )


def differences(task, a, b):
    if task == "bowls":
        xyz = (a[:, 57:] - b[:, 57:]).reshape(len(a), 5, 7)[:, :, :3]
        distance = np.linalg.norm(xyz, axis=2) * 1000
        carry = np.concatenate([distance[1200 * i + 664 : 1200 * i + 972, i + 1] for i in range(4)])
        return distance.max(axis=1), carry
    if task == "l1":
        mm = np.abs(a[:, -2] - b[:, -2]) * 1000
    else:
        mm = np.linalg.norm(nut_center(a) - nut_center(b), axis=1) * 1000
    return mm, mm


def collect():
    poses = {}
    for task, mode, runs in pairs():
        for row in runs:
            folder = ROOT / "results/rt" / key(row)
            with np.load(folder / f"{mode}.npz") as f:
                q = f["joint"]
                if task == "bowls":
                    np.testing.assert_allclose(q[:, 57:].reshape(len(q), 5, 7), f["body"][:, -5:], atol=1e-6)
                elif task == "l1":
                    np.testing.assert_allclose(q[:, -2] + 0.04325, f["body"][:, -1, 2], atol=1e-6)
                else:
                    np.testing.assert_allclose(q[:, -7:], f["body"][:, -1], atol=2e-6)
            metrics = json.loads((folder / "metrics.json").read_text())
            assert metrics["wall_s"] == float(row["wall_s"]) and metrics["passed"]
            poses[key(row)] = q
    np.savez_compressed(POSES, **poses)


def export():
    data, labels, strings = {}, {}, {}
    with np.load(POSES) as poses, np.load(ROOT / "results/rt/periods.npz") as periods:
        for task, mode, runs in pairs():
            a, b = [poses[key(row)].astype(float) for row in runs]
            np.testing.assert_array_equal(a[0], b[0])
            error, samples = differences(task, a, b)
            clips = []
            clocks = [clock(periods, row) for row in runs]
            captions = {"wall": [], "sync": []}
            for q, row, ends in zip((a, b), runs, clocks):
                assert len(ends) == len(a) == len(b) and np.isfinite(error).all()
                # Use the last completed control tick at each video frame, just as in the renderer.
                frame_times = np.arange(np.ceil(float(row["wall_s"]) * FPS) + 1) / FPS
                ticks = np.searchsorted(ends, frame_times, side="right") - 1
                clips.append(
                    {
                        "trial": row["trial"],
                        "wall": float(row["wall_s"]),
                        "rtf": float(row["rtf"]),
                        "p95": float(row["p95_period_ms"]),
                        "times": np.rint(ends[::10] * 1000).astype(int).tolist(),
                        "frameMs": (ticks * (1000 // HZ)).tolist(),
                    }
                )
                # The English player overlays the original text bands. Share repeated labels across clips.
                values = readings(task, q)
                for view, indices in (("wall", ticks), ("sync", range(0, len(q), HZ // FPS))):
                    frames = []
                    for tick in indices:
                        label = status(task, int(tick), values[tick], english=True)
                        frames.append(strings.setdefault(label, len(strings)))
                    captions[view].append(frames)
            captions["poster"] = {view: poster_frame(task, view == "sync", clocks[1]) for view in captions}
            labels[f"{task}-{mode}"] = captions
            # Each bin keeps its 200 Hz peak, including the final state in its own bin.
            maxima = np.maximum.reduceat(error, np.arange(0, len(error), 10))
            data[f"{task}-{mode}"] = {
                "sim": float(runs[0]["sim_s"]),
                "runs": clips,
                "rms": np.sqrt(np.mean(samples**2)),
                "peak": error.max(),
                "at": int(error.argmax()) / HZ,
                "error": maxima.round(5).tolist(),
                "frameError": error[:: HZ // FPS].round(3).tolist(),
            }
    MEDIA.mkdir(exist_ok=True)
    labels["text"] = list(strings)
    (MEDIA / "labels.js").write_text(
        "window.hybridLabels = " + json.dumps(labels, separators=(",", ":"), ensure_ascii=False) + ";\n"
    )
    (MEDIA / "runs.js").write_text(
        "window.hybridRuns = " + json.dumps(data, separators=(",", ":"), allow_nan=False) + ";\n"
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--collect", action="store_true", help="Extract poses from the original local trial folders"
    )
    if parser.parse_args().collect:
        collect()
    export()
