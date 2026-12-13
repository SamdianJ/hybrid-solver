"""Offline CoACD collision proxies, in original body-local metres."""

import sys
from pathlib import Path

import coacd
import numpy as np
import trimesh as tr


def decompose(path, threshold, limit):
    obj = tr.load(path, force="mesh", process=True)
    obj.merge_vertices(merge_tex=True, merge_norm=True)
    print(path, len(obj.faces), obj.is_volume, flush=True)
    coacd.set_log_level("error")
    parts = coacd.run_coacd(
        coacd.Mesh(obj.vertices, obj.faces),
        threshold=threshold,
        max_convex_hull=limit,
        preprocess_mode="off",
        resolution=3000,
        mcts_iterations=60,
        decimate=True,
        max_ch_vertex=64,
        seed=0,
    )
    np.savez_compressed(
        path.with_suffix(".npz"), **{f"{i}_{k}": a for i, p in enumerate(parts) for k, a in zip(("v", "f"), p)}
    )
    print(path, len(parts), flush=True)


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        decompose(Path(arg), 0.01, 176 if "Bowl" in arg else 180)
