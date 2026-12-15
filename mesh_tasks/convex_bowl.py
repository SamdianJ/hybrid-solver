"""Convex Bowl016 rings and offline geometry checks. All construction uses mm."""

import itertools
from pathlib import Path
from unittest.mock import patch

import numpy as np
import trimesh as tr
from scipy.spatial import ConvexHull

from convex_threads import mesh

ROOT = Path(__file__).resolve().parent


def original():
    obj = tr.load(ROOT / "assets/Bowl016.obj", force="mesh")
    obj.merge_vertices(merge_tex=True, merge_norm=True)
    obj.apply_scale(1000.0)
    assert obj.is_volume
    return obj


def profile():
    # Start at the lip, follow the exterior down to the foot and return inside.
    c = original().section([0, 1, 0], [0, 0, 0]).discrete[0][:-1, [0, 2]]
    p = c[c[:, 0] > 0]
    p = np.roll(p, -p[:, 1].argmax(), axis=0)
    if p[1, 0] < p[-1, 0]:
        p = np.vstack((p[0], p[:0:-1]))
    assert p.shape == (55, 2)
    np.testing.assert_allclose(
        p[[0, 18, 25, 36], 0], [69.58693, 28.05491, 20.835635, 24.59142], atol=0.001
    )
    return p


def sweep(section, steps):
    theta = np.asarray(steps)[:, None] * np.pi / 36.0
    r, z = section.T
    return np.stack(
        (
            r * np.cos(theta),
            r * np.sin(theta),
            np.broadcast_to(z, (len(theta), len(z))),
        ),
        axis=2,
    ).reshape(-1, 3)


def pieces():
    p = profile()
    # A 15 degree inner chord spans three 5 degree facets. Make its middle
    # tangent to the OBJ's middle facet, without moving the outer wall.
    p[36:, 0] *= np.cos(np.pi / 72) / np.cos(np.pi / 24)
    # One continuous support surface avoids a seam of table contacts at the axis.
    yield sweep(p[[18, 20, 21, 22, 23, 24, 25, 36]], np.arange(72))
    # Each pair joins an outer and inner vertex on the original cross-section.
    seams = [(0, 54), (3, 51), (6, 47), (8, 45), (11, 42), (13, 40), (15, 38), (18, 36)]
    for (a, b), (c, d) in itertools.pairwise(seams):
        section = p[np.r_[a : c + 1, d : b + 1]]
        for k in range(0, 72, 3):
            yield sweep(section, np.arange(k, k + 4))


def shapes(name, mode):
    assert name == "bowl" and mode == "convex"
    return [mesh(part) for part in pieces()]


def first_hit(obj, origins, directions):
    loc, ids, _ = obj.ray.intersects_location(origins, directions, multiple_hits=False)
    xyz = np.full_like(origins, np.nan)
    xyz[ids] = loc
    return xyz


def measure(obj):
    # Project the top and bottom of the solid at common XY locations. The
    # maximum difference gives the limiting separation on axial insertion.
    angle = np.deg2rad(np.arange(360) + 0.023)
    radial = np.c_[np.cos(angle), np.sin(angle), np.zeros(len(angle))]
    r = np.r_[np.arange(0.1, 64, 0.5), np.arange(64, 70, 0.025)]
    xy = (radial[:, None, :] * r[None, :, None]).reshape(-1, 3)
    up = np.zeros_like(xy)
    up[:, 2] = 1.0
    lo, hi = [first_hit(obj, xy - d * 55, d)[:, 2].reshape(360, -1) for d in (up, -up)]
    nesting = np.asarray([np.nanmax(hi - np.roll(lo, k, axis=0)) for k in range(360)])
    z = np.linspace(-33.21, 37.65, 240)
    pts = np.zeros((len(z) * len(angle), 3))
    pts[:, 2] = np.tile(z, len(angle))
    dirs = np.repeat(radial, len(z), axis=0)
    inner = (first_hit(obj, pts, dirs) * dirs).sum(1)
    outer = (first_hit(obj, pts + dirs * 85, -dirs) * dirs).sum(1)
    # A ray that crosses the axis found the opposite wall through a hole.
    outer[outer <= 0] = np.nan
    return nesting, {
        "inner": inner,
        "outer": outer,
        "rim": inner[pts[:, 2] > 31],
        "foot": lo[:, r <= 27],
        "floor": hi[:, r <= 24],
    }


def candidate_counts(provider, nesting, base_z):
    """Five bowls at matched 50 um axial approach past first touch. No integration."""
    import newton as nt
    import warp as wp

    import convex_certify
    import convex_filter
    import convex_support
    import meshbench
    import run_bowls
    from convex_replay import collide, enable_split

    wp.config.log_level = wp.LOG_WARNING
    wp.init()
    wp.set_device("cpu")
    with patch.object(meshbench, "shapes", provider):
        m, _ = convex_support.bowls(
            run_bowls.scene(), "convex", np.zeros(57), run_bowls.layout(3)
        )
    pipe = nt.CollisionPipeline(
        m, reduce_contacts=True, broad_phase="sap", rigid_contact_max=4096
    )
    state = m.state()
    comp = pipe, state, pipe.contacts()
    n = pipe.narrow_phase
    native = enable_split(pipe)
    baseline = n.launch_custom_write
    convex_filter.install(pipe, tiled=True)
    audit = convex_certify.install(pipe)
    filtered = n.launch_custom_write
    body = state.body_q.numpy().copy()
    body[:] = [-1, 0, 1, 0, 0, 0, 1]  # Keep both hands clear of the table.
    body[-5:, :2] = [0.23, -0.04]
    rows = []
    for k in range(15):
        yaw = np.deg2rad(k) * np.arange(5)
        body[-5:, 5] = np.sin(yaw / 2)
        body[-5:, 6] = np.cos(yaw / 2)
        body[-5:, 2] = (base_z - 0.04 + np.arange(5) * (nesting[k] - 0.05)) * 0.001
        n.narrow_phase_mpr_kernel = native
        n.launch_custom_write = baseline
        before = collide(comp, body)
        broad = int(pipe.broad_phase_pair_count.numpy()[0])
        n.narrow_phase_mpr_kernel = convex_certify.certify_mpr
        n.launch_custom_write = filtered
        after = collide(comp, body)
        np.testing.assert_array_equal(before, after)
        rows.append(
            [
                broad,
                n.gjk_candidate_pairs_count.numpy()[0],
                n.split_gjk_work_count.numpy()[0],
                len(after),
            ]
        )
    assert audit.report()["valid"]
    print(
        "SAP, MPR, GJK, contacts",
        np.mean(rows, axis=0).round(2),
        "peak",
        np.max(rows, axis=0),
        flush=True,
    )


if __name__ == "__main__":
    import meshbench

    reference, ref = measure(original())
    print("OBJ nesting mm", np.percentile(reference, [0, 50, 100]))
    for name, provider in (("CoACD", meshbench.shapes), ("rings", shapes)):
        points = [s.vertices.astype(float) * 1000 for s in provider("bowl", "convex")]
        hulls = [ConvexHull(v) for v in points]
        centers = [0.5 * (v.min(0) + v.max(0)) for v in points]
        seed = np.asarray(
            [
                (h.equations[:, :3] @ c + h.equations[:, 3]).max()
                for h, c in zip(hulls, centers)
            ]
        )
        print(
            name,
            len(points),
            "seeds outside",
            sum(seed > 0),
            "max signed mm",
            seed.max(),
        )
        obj = tr.util.concatenate(
            [tr.Trimesh(v, h.simplices, process=False) for v, h in zip(points, hulls)]
        )
        spacing, env = measure(obj)
        print(
            name,
            "nesting mm",
            np.percentile(spacing, [0, 50, 100]),
            "max error",
            abs(spacing - reference).max(),
        )
        for key, v in env.items():
            d = v - ref[key]
            print(
                key,
                "RMSE, p95 mm",
                np.sqrt(np.nanmean(d**2)),
                np.nanpercentile(abs(d), 95),
                "misses",
                np.isnan(d).sum(),
            )
        if name == "rings":
            assert (
                len(points) == 169
                and seed.max() < 0
                and np.max(abs(spacing - reference)) < 0.5
            )
            assert all(np.isfinite(v).all() for v in env.values())
        candidate_counts(provider, spacing, -obj.bounds[0, 2])
