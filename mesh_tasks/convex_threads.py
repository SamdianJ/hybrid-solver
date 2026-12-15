"""M20 loose convex collision proxy swept from Factory thread sections (millimetres)."""

from functools import lru_cache
from itertools import pairwise

import numpy as np
from scipy.spatial import ConvexHull

PITCH = 2.5
NUT_MINOR, NUT_MAJOR = 8.871, 10.382
BOLT_MINOR, BOLT_MAJOR = 7.99947, 9.8115


def clip(poly, planes):
    """Intersect a section in (radius, z) with linear chamfers and end planes."""
    for a, b, c in planes:
        out = []
        for (r, z), (s, t) in zip(poly, poly[1:] + poly[:1]):
            start, end = a * r + b * z + c, a * s + b * t + c
            if start >= 0:
                out.append((r, z))
            if start * end < 0:
                f = start / (start - end)
                out.append((r + f * (s - r), z + f * (t - z)))
        poly = out
    return poly


def radial(turns, section):
    points = []
    for t in turns:
        theta = 2 * np.pi * t
        points.extend((r * np.cos(theta), r * np.sin(theta), z) for r, z in section(t))
    return np.asarray(points)


def nut_points(sectors):
    # Exact six exterior wrench faces. Internal material overlaps the thread roots.
    for i in range(6):
        yield radial(
            [(i - 0.5) / 6, (i + 0.5) / 6],
            lambda _: [(r / np.cos(np.pi / 6), z) for r in (NUT_MAJOR, 15.0) for z in (20.0, 36.0)],
        )
    # Circumscribe the bore so a chord does not cut through mating teeth.
    t = np.linspace(7.5, 14.9, round(7.4 * sectors) + 1)
    chord = np.cos(np.pi * (t[1] - t[0]))

    def section(turn):
        z = PITCH * turn
        shoulder = NUT_MAJOR / chord
        crest = NUT_MINOR / chord
        profile = [
            (12.5, z - 1.25),
            (shoulder, z - 1.25),
            (crest, z - 0.3778),
            (crest, z + 0.3778),
            (shoulder, z + 1.25),
            (12.5, z + 1.25),
        ]
        return clip(profile, [(0, 1, -20.0), (0, -1, 36.0), (chord, 1, -30.382), (chord, -1, 25.618)])

    for start, stop in pairwise(t):
        yield radial((start, stop), section)


def bolt_points(size):
    for r, z0, z1 in [(15.0, 0.0, 20.0), (BOLT_MINOR, 20.0, 65.0)]:
        yield radial(np.arange(30) / 30.0, lambda _, edge=((r, z0), (r, z1)): edge)
    # Use the finest sweep on the portion reached by a 14-cycle task. Preserve
    # the underlying thread on the remaining shank and the full first runout.
    active = 45
    start = 5
    for t0, t1, n in ((8.0, 9.0, start), (9.0, 22.0, size - 2 - active - start), (22.0, 26.5, active)):

        def section(turn, t0=t0):
            z = PITCH * turn
            root = 20.0 if t0 == 8.0 else z - 1.25
            crest = 20.0 if t0 == 8.0 else z - 0.2038
            return clip(
                [(BOLT_MINOR, root), (BOLT_MAJOR, crest), (BOLT_MAJOR, z + 0.2038), (BOLT_MINOR, z + 1.25)],
                [(1, 0, -BOLT_MINOR), (0, -1, 65.0), (-1, -1, 65.0 + BOLT_MINOR)],
            )

        t = np.linspace(t0, t1, n + 1)
        slices = int(np.ceil((t1 - t0) * 36 / n))
        for start, stop in pairwise(t):
            yield radial(np.linspace(start, stop, slices + 1), section)


@lru_cache
def paired(sectors=15):
    nut = list(nut_points(sectors))
    bolt = list(bolt_points(len(nut)))
    assert len(bolt) == len(nut)
    return {"nut": nut, "bolt": bolt}


def mesh(points):
    """Use only hull vertices and orient each facet outward for Newton."""
    import newton as nt

    hull = ConvexHull(points)
    faces = hull.simplices.copy()
    tri = points[faces]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    flip = (n * hull.equations[:, :3]).sum(1) < 0
    faces[flip] = faces[flip, ::-1]
    remap = np.zeros(len(points), int)
    remap[hull.vertices] = np.arange(len(hull.vertices))
    return nt.Mesh(
        (points[hull.vertices] * 0.001).astype("f"), remap[faces].flatten().astype("i"), compute_inertia=False
    )


def shapes(name, mode):
    assert mode == "convex"
    return [mesh(part) for part in paired()[name]]
