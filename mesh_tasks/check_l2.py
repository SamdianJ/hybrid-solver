"""Offline task audit at 200 Hz. All positions below refer to the nut centre."""

import json

import mujoco as mj
import numpy as np

from l2_plan import OUT, SOURCE, TRANSFER, nut_pose
from sharpa import ACTIVE, BASE, CYCLE, PERIOD, scene


def measures(body):
    p, r = nut_pose(body[:, -1])
    yaw = np.unwrap(np.arctan2(r.as_matrix()[:, 1, 0], r.as_matrix()[:, 0, 0]))
    tilt = np.rad2deg(np.arccos(np.clip(r.as_matrix()[:, 2, 2], -1, 1)))
    return p * 1000, yaw, tilt


def assess(m, path):
    info = json.loads(path.with_suffix(".json").read_text())
    with np.load(path) as a:
        q, body, stats, touch, links, targets = (
            a[k] for k in ("joint", "body", "stats", "touch", "links", "targets")
        )
    assert all(np.isfinite(v).all() for v in (q, body, stats, touch, targets))
    first = round(TRANSFER / PERIOD)
    stride = round(CYCLE / PERIOD)
    n = info["cycles"]
    assert q.shape == (first + n * stride + 1, 36) and targets.shape == (len(q) - 1, 29)
    np.testing.assert_allclose(q[:, -7:], body[:, -1], atol=2e-6)
    np.testing.assert_allclose(np.linalg.norm(q[:, -4:], axis=1), 1.0, atol=1e-5)
    assert stats[:, 1].max() < 512 and stats[:, 3].max() > 0
    assert (stats[:, 2].max() > 0) == (info["mode"] == "hydro")
    p, yaw, tilt = measures(body)
    h = p[:, 2]
    xy = np.linalg.norm(p[:, :2], axis=1)
    dist = np.linalg.norm(p[:, :2] - SOURCE * 1000, axis=1)
    fingers = np.array(
        [touch[:, np.char.startswith(links, "left_" + f + "_")].sum(1) > 0 for f in ["thumb", "index", "middle"]]
    ).sum(0)
    d = mj.MjData(m)
    lo, hi = m.jnt_range[ACTIVE].T
    margin = min((q[:, :29] - lo).min(), (hi - q[:, :29]).min())
    fk = 0.0
    for state, pose in zip(q, body):
        d.qpos[ACTIVE] = state[:29]
        mj.mj_forward(m, d)
        fk = max(fk, np.abs(d.xpos[17:47] - BASE - pose[:30, :3]).max())
    assert fk < 1e-5
    carry = slice(round(1.2 / PERIOD), round(1.92 / PERIOD))
    pick = (
        stats[:70, 7].max() > 0
        and h[carry].min() > 85
        and (fingers[carry] >= 2).mean() > 0.90
        and not stats[carry, 7].any()
    )
    aligned = xy[first] < 1.0 and tilt[first] < 4 and 69 < h[first] < 74
    steps = first + stride * np.arange(n + 1)
    turns = (yaw[first] - yaw[steps]) / (2 * np.pi)
    feed = h[first] - h[steps]
    mid = n // 2
    late = turns[-1] - turns[mid]
    pitch = (feed[-1] - feed[mid]) / late if late > 0.25 else None
    window = touch[first:].reshape(n, stride, len(links))[:, 260:310]
    released = (window.sum(axis=(1, 2)) == 0) & (
        touch[first:].reshape(n, stride, -1)[:, 70:195].sum(axis=(1, 2)) > 0
    )
    engaged = stats[first:, 6].reshape(n, stride)[:, 260:310].max(1) > 0
    hold = (fingers[first:].reshape(n, stride)[:, 70:195] >= 2).mean(1)
    passed = (
        pick
        and aligned
        and margin > 0
        and released.all()
        and engaged.all()
        and hold.min() > 0.8
        and xy[steps].max() < 1
        and tilt[steps].max() < 4
        and turns[-1] > 2
        and 4.6 < feed[-1] < 6.5
        and pitch is not None
        and abs(pitch - 2.5) < 0.25
        and (np.diff(feed[mid:]) > 0).all()
    )
    if info["open_hand"]:
        passed = not touch.any() and dist.max() < 1 and h.max() < 9
    # A fall can look like several centimetres of axial feed. Only measure a retained nut.
    retained = aligned and engaged.all() and xy[steps].max() < 1 and tilt[steps].max() < 4
    return {
        "passed": bool(passed),
        "pickup": bool(pick),
        "aligned": bool(aligned),
        "rise_mm": h[:first].max() - h[50],
        "transport_mm": dist[first],
        "carry_grip_fraction": float((fingers[carry] >= 2).mean()),
        "initial_error_mm": xy[first],
        "initial_tilt_deg": tilt[first],
        "turns": turns[-1] if retained else None,
        "feed_mm": feed[-1] if retained else None,
        "pitch_mm": pitch if retained else None,
        "final_error_mm": xy[-1],
        "final_tilt_deg": tilt[-1],
        "release_count": int(released.sum()),
        "supported_releases": int((engaged & released).sum()),
        "min_two_finger_fraction": float(hold.min()),
        "fk_error_mm": fk * 1000,
        "joint_margin_rad": margin,
        "peak_contacts": int(stats[:, 3].max()),
        "peak_hydro": int(stats[:, 2].max()),
        "release_xy_mm": xy[steps[1:]].round(4).tolist(),
        "release_tilt_deg": tilt[steps[1:]].round(4).tolist(),
        "release_turns": turns[1:].round(4).tolist() if retained else None,
        "release_feed_mm": feed[1:].round(4).tolist() if retained else None,
    }


if __name__ == "__main__":
    m = scene()
    reports = {}
    for f in sorted(OUT.glob("*.npz")):
        report = assess(m, f)
        reports[f.stem] = report
        print(f.stem, json.dumps({k: v for k, v in report.items() if not isinstance(v, list)}))
    (OUT / "checks.json").write_text(json.dumps(reports, indent=2) + "\n")
