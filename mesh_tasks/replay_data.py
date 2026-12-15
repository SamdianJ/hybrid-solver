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
    data = {}
    with np.load(POSES) as poses, np.load(ROOT / "results/rt/periods.npz") as periods:
        for task, mode, runs in pairs():
            a, b = [poses[key(row)].astype(float) for row in runs]
            np.testing.assert_array_equal(a[0], b[0])
            error, samples = differences(task, a, b)
            clips = []
            for row in runs:
                ends = clock(periods, row)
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
