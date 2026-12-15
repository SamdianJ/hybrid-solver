"""Enable Newton's directional support lookup on unchanged hand vertices."""

from unittest.mock import patch

import numpy as np
from newton._src.sim import builder as nt_builder

from convex_threads import mesh
from run_bowls import build as build_bowls
from run_sharpa import robot as build_robot


def robot(builder, model, mode):
    assert mode == "convex"
    links = build_robot(builder, model, mode)
    assert len(links) == len(builder.shape_source)
    for i, source in enumerate(builder.shape_source):
        # Rounding an existing double-precision hull to float32 can invalidate
        # supporting triangles. Rebuild only if all vertices stay in the same order.
        hull = mesh(np.asarray(source.vertices, dtype=float) * 1000.0)
        if np.array_equal(hull.vertices, source.vertices):
            builder.shape_source[i] = hull
    return links


def bowls(model, mode, initial, stations):
    assert mode == "convex"
    # The 247/248-vertex fingertips just miss Newton's default cutoff of 256.
    # Only change preprocessing. All original CoACD bowl hulls are below both thresholds.
    with patch.object(nt_builder, "_CONVEX_SUPPORT_MIN_VERTICES", 240):
        return build_bowls(model, mode, initial, stations)
