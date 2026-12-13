"""Recompute task metrics from the achieved states and sampled contact pairs."""

import json

import mujoco as mj
import numpy as np

from sharpa import ACTIVE, BASE, CYCLE, PERIOD, ROOT, scene

OUT = ROOT / "results/sharpa"


def assess(m, path):
    info = json.loads(path.with_suffix(".json").read_text())
    with np.load(path) as a:
        q, body, targets, stats, touch, links = (
            a[k] for k in ("joint", "body", "targets", "stats", "touch", "links")
        )
    assert all(np.isfinite(k).all() for k in (q, body, targets, stats))
    stride = round(CYCLE / PERIOD)
    assert len(q) == info["cycles"] * stride + 1 == len(stats) + 1
    assert np.all(stats[:, 1] < 512) and stats[:, 3].max() > 0
    assert (stats[:, 2].max() > 0) == (info["mode"] == "hydro")
    np.testing.assert_allclose(body[:, -1, 2], q[:, -2] + 0.04325, atol=1e-6)
    lo, hi = m.jnt_range[ACTIVE].T
    margin = min((q[:, :29] - lo).min(), (hi - q[:, :29]).min())
    d = mj.MjData(m)
    error = 0.0
    self_collisions = 0
    for state, pose in zip(q, body):
        d.qpos[ACTIVE] = state[:29]
        mj.mj_forward(m, d)
        error = max(error, np.abs(d.xpos[17:47] - BASE - pose[:30, :3]).max())
        self_collisions += int(d.ncon > 0)
    assert error < 1e-5
    fingers = np.array(
        [
            touch[:, np.char.startswith(links, "left_" + name + "_")].sum(1) > 0
            for name in ("thumb", "index", "middle")
        ]
    ).T
    grip = fingers.reshape(-1, stride, 3)[:, 70:195]
    hold = (grip.sum(-1) >= 2).mean(1)
    release = touch.reshape(-1, stride, len(links))[:, 260:310].sum(axis=(1, 2)) == 0
    turns = -q[::stride, -1].astype(float) / (2 * np.pi)
    feed = -q[::stride, -2].astype(float) * 1000
    mid = len(turns) // 2
    late = turns[-1] - turns[mid]
    pitch = (feed[-1] - feed[mid]) / late if late > 0.25 else None
    np.testing.assert_allclose([turns[-1], feed[-1]], [info["turns"], info["feed_mm"]], atol=1e-5)
    passed = (
        margin > 0
        and release.all()
        and hold.min() > 0.8
        and turns[-1] > 2
        and 4.6 < feed[-1] < 6
        and pitch is not None
        and abs(pitch - 2.5) < 0.25
        and np.all(np.diff(feed[mid:]) > 0)
    )
    if info["open_hand"]:
        passed = not touch.any() and abs(turns[-1]) < 0.02
    return {
        "passed": bool(passed),
        "late_pitch_mm": pitch,
        "release_count": int(release.sum()),
        "min_two_finger_fraction": float(hold.min()),
        "tripod_fraction": float(grip.all(-1).mean()),
        "joint_margin_rad": float(margin),
        "fk_max_mm": float(error * 1000),
        "self_contact_samples": self_collisions,
        "peak_contacts": int(stats[:, 3].max()),
        "peak_hydro": int(stats[:, 2].max()),
        "hand_bolt_peak": int(stats[:, 7].max()),
        "feed_after_release_mm": feed[1:].round(4).tolist(),
        "turns_after_release": turns[1:].round(4).tolist(),
    }


if __name__ == "__main__":
    m = scene()
    results = {}
    for path in sorted(OUT.glob("*.npz")):
        results[path.stem] = assess(m, path)
        print(path.stem, results[path.stem])
    (OUT / "checks.json").write_text(json.dumps(results, indent=2) + "\n")
