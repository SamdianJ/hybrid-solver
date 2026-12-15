"""CPU diagnostic of radial interference along the M20 helical insertion path."""

import json
from pathlib import Path

import numpy as np
import trimesh as tr
from scipy.spatial import ConvexHull

from convex_threads import PITCH, paired

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results/convex_explore"


def coacd(name):
    path = "factory_bolt_m20_loose" if name == "bolt" else "nut"
    with np.load(ROOT / "assets" / f"{path}.npz") as parts:
        return [parts[f"{i}_v"] * 1000 for i in range(len(parts.files) // 2)]


def radial_grid(parts, part, theta, z):
    """Cast inward from outside the shaft, or outward from inside the bore."""
    if parts:
        # Each hull is closed. The first hit is the envelope of their union.
        obj = tr.util.concatenate(
            [tr.Trimesh(p, ConvexHull(p).simplices, process=False) for p in parts[part]]
        )
    else:
        path = "factory_bolt_m20_loose" if part == "bolt" else "nut"
        obj = tr.load(ROOT / "assets" / f"{path}.obj", force="mesh")
        obj.apply_scale(1000.0)
        obj.merge_vertices(merge_tex=True, merge_norm=True)
        assert obj.is_volume
    t, h = np.meshgrid(theta, z, indexing="ij")
    origins = np.zeros((t.size, 3))
    origins[:, 2] = h.ravel()
    radial = np.c_[np.cos(t.ravel()), np.sin(t.ravel()), np.zeros(t.size)]
    if part == "bolt":
        origins += radial * 15.0
    rays = -radial if part == "bolt" else radial
    loc, ids, _ = obj.ray.intersects_location(origins, rays, multiple_hits=False)
    # A ray that crosses the axis without hitting the bolt indicates a void.
    r = np.full(t.size, np.nan)
    r[ids] = np.sum(loc * radial[ids], axis=1)
    r[r <= 0] = np.nan
    return r.reshape(t.shape)


def grid(parts, n=240, phase=43.632):
    theta = (np.arange(n) + 0.123) * 2 * np.pi / n
    dz = PITCH / n
    # Avoid a coplanar ray on the nut's bottom face.
    z0 = 20.00001 + phase
    z_b = z0 + np.arange(-round(n * 2.5), int((65.0 - z0) / dz) + 1) * dz
    z_n = 20.00001 + np.arange(len(z_b)) * dz
    return np.asarray([radial_grid(parts, k, theta, z) for k, z in (("bolt", z_b), ("nut", z_n))])


def diagnose(bolt, nut):
    n = len(bolt)
    rows = []
    for turn in np.arange(0, 2.51, 1.0 / 12):
        offset = round(turn * n)
        active = bolt[:, round(n * 2.5) - offset :]
        gap = np.roll(nut, -offset, axis=0)[:, : active.shape[1]] - active
        rows.append((turn, np.nanmin(gap), (gap < -0.025).mean(), np.nanmean(np.clip(-gap, 0, None))))
    return np.asarray(rows)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    stats = {}
    obj = grid(None)
    assert np.isfinite(obj).all()
    for name, parts in [
        ("obj", None),
        ("coacd", {k: coacd(k) for k in ("bolt", "nut")}),
        ("swept", paired()),
    ]:
        data = grid(parts) if parts else obj
        rows = diagnose(*data)
        if name == "swept":
            assert np.isfinite(data).all() and rows[:, 1].min() > 0
        print(
            name,
            "min gap",
            rows[:, 1].min(),
            rows[:, 1].max(),
            "max penetration fraction",
            rows[:, 2].max(),
            "mean overlap",
            rows[:, 3].mean(),
            flush=True,
        )
        np.savetxt(
            OUT / f"{name}.csv",
            rows,
            delimiter=",",
            header="turns,min_gap_mm,interference_25um_fraction,mean_overlap_mm",
            comments="",
        )
        stats[name] = {
            "min_gap_mm": rows[:, 1].min(),
            "worst_fraction_beyond_25um": rows[:, 2].max(),
            "missed_rays": dict(zip(("bolt", "nut"), np.isnan(data).sum(axis=(1, 2)).tolist())),
            "radial_rmse_mm": dict(zip(("bolt", "nut"), np.sqrt(np.nanmean((data - obj) ** 2, axis=(1, 2))))),
            "radial_abs_peak_mm": dict(zip(("bolt", "nut"), np.nanmax(np.abs(data - obj), axis=(1, 2)))),
        }
    (OUT / "clearance.json").write_text(json.dumps(stats, indent=2) + "\n")
