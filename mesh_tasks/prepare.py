import itertools
from pathlib import Path

import numpy as np
import trimesh as tr

# Restore shared edges on the flat hex faces. Factory splits each rim into 8 edges on only one side.
src = Path("assets")
a = tr.load(next(src.glob("factory_nut_*.obj")), force="mesh")
a.merge_vertices(merge_tex=True, merge_norm=True)
boundary = a.edges_unique[np.bincount(a.edges_unique_inverse) == 1]
v = a.vertices.copy()
faces = a.faces.tolist()
for u, w in boundary:
    if np.linalg.norm(v[u] - v[w]) < 0.01:
        continue
    f = next(f for f in faces if u in f and w in f)
    faces.remove(f)
    if f[(f.index(u) + 1) % 3] != w:
        u, w = w, u
    opp = next(x for x in f if x not in (u, w))
    ids = [np.argmin(np.linalg.norm(v - x, axis=1)) for x in np.linspace(v[u], v[w], 9)]
    for i, j in itertools.pairwise(ids):
        faces.append([i, j, opp])
nut = tr.Trimesh(v, faces)
nut.update_faces(nut.nondegenerate_faces())
print(nut.is_volume, nut.volume, nut.euler_number, nut.bounds)
assert nut.is_volume and nut.euler_number == 0
nut.export(src / "nut.obj")

# Flatten OBJ groups so MuJoCo renders the threaded shank as well as the base.
bolt = tr.load(src / "factory_bolt_m20_loose.obj", force="mesh")
bolt.merge_vertices(merge_tex=True, merge_norm=True)
assert bolt.is_volume
tr.Trimesh(bolt.vertices, bolt.faces).export(src / "bolt.obj")
