"""Check bilateral grasp, post-release stacking and final stability on measured trajectories."""

import json

import mujoco as mj
import numpy as np

from bowl_plan import (
    ACTIVE,
    CYCLE,
    OUT,
    PERIOD,
    TABLE,
    TOP_CENTER,
    TOP_HALF,
    layout,
    scene,
)


def assess(m, path):
    info = json.loads(path.with_suffix(".json").read_text())
    stations = layout(info["seed"])
    assert np.all(np.linalg.norm(stations, axis=1) <= 0.436)
    assert min(np.linalg.norm(x - y) for i, x in enumerate(stations) for y in stations[i + 1 :]) > 0.176
    assert (np.abs(stations - TOP_CENTER[:2]) + 0.070 < TOP_HALF[:2]).all()
    with np.load(path) as a:
        np.testing.assert_allclose(a["stations"], stations)
        q, body, stats, touch, targets, labels = (
            a[k] for k in ("joint", "body", "stats", "touch", "targets", "labels")
        )
    cycles = info["cycles"]
    assert list(labels[:69]) == [m.body(i).name for i in range(14, 83)]
    assert all(np.isfinite(v).all() for v in (q, body, stats, touch, targets))
    assert len(q) == len(body) == len(stats) + 1 and targets.shape == (len(stats), 57)
    assert (
        stats[:, 1].max() < 768 and stats[:, 3].max() > 0 and (stats[:, 2].max() > 0) == (info["mode"] == "hydro")
    )
    assert q.shape[1] == 92 and body.shape[1:] == (74, 7)
    np.testing.assert_allclose(q[:, 57:].reshape(-1, 5, 7), body[:, -5:], atol=1e-6)
    np.testing.assert_allclose(body[0, -5:, :2], stations, atol=1e-6)
    d = mj.MjData(m)
    lo, hi = m.jnt_range[ACTIVE].T
    margin = min((q[:, :57] - lo).min(), (hi - q[:, :57]).min())
    fk = 0.0
    for state, pose in zip(q, body):
        d.qpos[ACTIVE] = state[:57]
        mj.mj_forward(m, d)
        fk = max(fk, np.abs(d.xpos[14:83] - [0.0, 0.0, TABLE] - pose[:69, :3]).max())
    assert fk < 1e-5
    bowls = body[:, -5:]

    def stack_ok(end):
        spacing = np.diff(end[:, 2])
        up = 1 - 2 * np.square(end[:, 3:5]).sum(axis=1)
        radius = np.linalg.norm(end[:, :2] - stations[0], axis=1)
        return (
            radius.max() < 0.025
            and up.min() > 0.96
            and np.all((spacing > 0.007) & (spacing < 0.026))
            and abs(end[0, 2] - 0.0377) < 0.002
        )

    records = []
    for i in range(cycles):
        start = i * CYCLE
        carry = slice(round((start + 3.32) / PERIOD), round((start + 4.86) / PERIOD))
        release = slice(round((start + 5.8) / PERIOD), round((start + 6) / PERIOD))
        j = i + 1
        height = bowls[carry, j, 2]
        grip = (touch[carry, :, j] > 0).all(axis=1).mean()
        free = not touch[release].any()
        end = bowls[round((start + CYCLE) / PERIOD), : j + 1]
        other = touch[round(start / PERIOD) : round((start + CYCLE) / PERIOD), :, j + 1 :]
        ok = not other.any() and height.min() > 0.18 and grip > 0.9 and free and stack_ok(end)
        records.append(
            {
                "bowl": j,
                "min_height_mm": float(1000 * height.min()),
                "bilateral_fraction": float(grip),
                "released": free,
                "waiting_bowl_contacts": int(other.sum()),
                "stacked": bool(ok),
            }
        )
    end = bowls[-1, : cycles + 1]
    drift = np.linalg.norm(bowls[-51:, : cycles + 1, :3] - end[:, :3], axis=-1).max()
    waiting_drift = max(
        np.linalg.norm(bowls[: round((i * CYCLE + 2.02) / PERIOD), i + 1, :2] - stations[i + 1], axis=1).max()
        for i in range(cycles)
    )
    done = sum(x["stacked"] for x in records)
    passed = (
        cycles == done == 4
        and waiting_drift < 0.002
        and margin > 0
        and drift < 0.002
        and stack_ok(end)
        and not touch[-50:].any()
    )
    if info["opened"]:
        passed = not touch.any() and bowls[:, :, 2].max() < 0.045
    return {
        "seed": info["seed"],
        "passed": bool(passed),
        "transfers": done,
        "max_offset_mm": float(1000 * np.linalg.norm(end[:, :2] - stations[0], axis=1).max())
        if done == cycles
        else None,
        "spacing_mm": (np.diff(end[:, 2].astype(float)) * 1000).round(3).tolist() if done == cycles else None,
        "waiting_drift_mm": float(waiting_drift * 1000),
        "drift_mm": float(drift * 1000),
        "fk_max_mm": fk * 1000,
        "joint_margin_rad": float(margin),
        "peak_mjw_contacts": int(stats[:, 3].max()),
        "peak_hydro": int(stats[:, 2].max()),
        "hand_table_peak": int(stats[:, 6].max()),
        "details": records,
    }


if __name__ == "__main__":
    model = scene()
    reports = {}
    for f in sorted(OUT.glob("*.npz")):
        result = assess(model, f)
        reports[f.stem] = result
        print(f.stem, json.dumps(result))
    (OUT / "checks.json").write_text(json.dumps(reports, indent=2) + "\n")
    if not reports or not all(r["passed"] for r in reports.values()):
        raise SystemExit("One or more bowl checks did not pass")
