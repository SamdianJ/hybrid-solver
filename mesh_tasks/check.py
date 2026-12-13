"""Success is assessed on states, independently of runtime or contact count."""

import numpy as np


def evaluate(task, t, body, joint):
    if task == "factory":
        turns = -joint[:, 1] / (2 * np.pi)
        depth = -1000 * joint[:, 0]
        # Offset due to the lead-in disappears once the first turn has engaged.
        first = np.searchsorted(t, 0.8)
        pitch = (depth[-1] - depth[first]) / max(turns[-1] - turns[first], 1e-6)
        passed = turns[-1] > 2 and 4.6 < depth[-1] < 6 and abs(pitch - 2.5) < 0.25
        return {
            "passed": bool(passed),
            "turns": float(turns[-1]),
            "feed_mm": float(depth[-1]),
            "late_pitch_mm": float(pitch) if turns[-1] - turns[first] > 0.25 else None,
        }

    n = 5 if task == "wuji" else 12
    bowls = body[:, -n:]
    end = bowls[-1]
    upright = 1 - 2 * np.square(end[:, 3:5]).sum(axis=1)
    xy = np.linalg.norm(end[:, :2], axis=1)
    spacing = np.diff(end[:, 2])
    drift = np.linalg.norm(bowls[t >= t[-1] - 0.25, :, :3] - end[:, :3], axis=-1).max()
    passed = (
        xy.max() < 0.025
        and upright.min() > 0.96
        and np.all((spacing > 0.007) & (spacing < 0.026))
        and drift < 0.002
        and abs(end[0, 2] - 0.0377) < 0.002
    )
    result = {
        "max_offset_mm": float(1000 * xy.max()),
        "mean_spacing_mm": float(1000 * spacing.mean()),
        "drift_mm": float(1000 * drift),
        "min_up": float(upright.min()),
    }
    if task == "wuji":
        lifted = sum(bowls[(t >= 4.6 * i) & (t < 4.6 * i + 3.6), i + 1, 2].max() > 0.18 for i in range(4))
        result["lifted"] = int(lifted)
        passed = passed and lifted == 4 and body[-1, [0, 26], 2].min() > 0.37
    result["passed"] = bool(passed)
    return result


if __name__ == "__main__":
    import json
    from pathlib import Path

    out = Path(__file__).resolve().parent / "results"
    for task in ("stack", "wuji", "factory"):
        for mode in ("convex", "sdf", "hydro"):
            path = out / f"{task}_{mode}"
            info = json.loads(path.with_suffix(".json").read_text())
            with np.load(path.with_suffix(".npz")) as data:
                time, body, joint, stats = (data[k] for k in ("t", "body", "joint", "stats"))
                assert all(np.isfinite(a).all() for a in (time, body, joint, stats, data["command"]))
                assert len(body) == len(joint) == len(time) == len(stats) + 1
                np.testing.assert_allclose(time[-1], info["steps"] * info["dt"])
                if mode == "convex":
                    initial = body[0], joint[0], time, data["labels"]
                    commands = data["command"]
                else:
                    for expected, actual in zip(initial, (body[0], joint[0], time, data["labels"])):
                        np.testing.assert_array_equal(expected, actual)
                    if task == "wuji":
                        np.testing.assert_array_equal(commands, data["command"])
                peaks = stats[:, 1:].max(axis=0)
                keys = ("peak_contacts", "peak_hydro", "peak_mjw_contacts", "peak_nefc", "peak_iterations")
                np.testing.assert_array_equal(peaks, [info[k] for k in keys])
                assert peaks[2] > 0 and (peaks[1] > 0) == (mode == "hydro")
                result = evaluate(task, time, body, joint)
                for key, value in result.items():
                    if value is None:
                        assert info[key] is None
                    else:
                        np.testing.assert_allclose(value, info[key], atol=1e-5)
                print(path.name, "consistent", "PASS" if result["passed"] else "FAIL")
