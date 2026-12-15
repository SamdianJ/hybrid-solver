"""Check vertex penetration against the source OBJ surfaces, outside the timed simulation."""

import csv
import hashlib
import sys
from itertools import permutations

import numpy as np
import trimesh
import warp as wp
from scipy.spatial.transform import Rotation

from meshbench import ROOT, load


@wp.kernel(enable_backward=False)
def _depth(
    vertices: wp.array[wp.vec3],
    target: wp.uint64,
    lo: wp.vec3,
    hi: wp.vec3,
    transforms: wp.array[wp.transform],
    peaks: wp.array[float],
):
    i, j = wp.tid()
    p = wp.transform_point(transforms[i], vertices[j])
    for axis in range(3):
        if p[axis] < lo[axis] or p[axis] > hi[axis]:
            return
    q = wp.mesh_query_point_sign_winding_number(target, p, 0.1, 2.0, 0.5)
    if q.result and q.sign < 0.0:
        hit = wp.mesh_eval_position(target, q.face, q.u, q.v)
        wp.atomic_max(peaks, i, wp.length(p - hit))


def collider(obj):
    assert obj.is_volume
    mesh = wp.Mesh(
        points=wp.array(obj.vertices, dtype=wp.vec3),
        indices=wp.array(obj.faces.ravel(), dtype=int),
        support_winding_number=True,
    )
    return mesh, wp.vec3(*obj.bounds[0]), wp.vec3(*obj.bounds[1])


def query(vertices, target, relative):
    peaks = wp.zeros(len(relative), dtype=float)
    mesh, lo, hi = target
    wp.launch(
        _depth,
        dim=(len(relative), len(vertices)),
        inputs=[vertices, mesh.id, lo, hi, wp.array(relative, dtype=wp.transform), peaks],
    )
    return peaks.numpy() * 1000.0


def check_box():
    # The first point is 1 mm below the +x face. The second is outside.
    target = collider(trimesh.creation.box(extents=[0.02, 0.02, 0.02]))
    pts = wp.array([[0.009, 0.001, 0.002], [0.02, 0.003, 0.001]], dtype=wp.vec3)
    pose = np.array([[x, 0, 0, 0, 0, 0, 1] for x in [0, 0.01, -0.009]])
    np.testing.assert_allclose(query(pts, target, pose), [1.0, 0.0, 8.0], atol=1e-4)


def check_peak(vertices, target, relative, peak):
    """Find the deepest sampled vertex and check it against all target triangles in fp64."""
    points = Rotation.from_quat(relative[3:]).apply(vertices) + relative[:3]
    poses = np.zeros((len(points), 7))
    poses[:, :3], poses[:, -1] = points, 1
    index = query(wp.zeros(1, dtype=wp.vec3), target, poses).argmax()
    point = points[index]
    mesh = target[0]
    triangles = mesh.points.numpy().astype(float)[mesh.indices.numpy().reshape(-1, 3)]
    a, b, c = (triangles - point).transpose(1, 0, 2)
    x, y, z = (np.linalg.norm(v, axis=1) for v in (a, b, c))

    def dot(a, b):
        return (a * b).sum(axis=1)

    denominator = x * y * z + dot(a, b) * z + dot(b, c) * x + dot(c, a) * y
    winding = np.arctan2(dot(a, np.cross(b, c)), denominator).sum() / (2 * np.pi)
    assert abs(winding - 1.0) < 1e-5, winding
    near = trimesh.triangles.closest_point(1000 * triangles, np.tile(1000 * point, (len(triangles), 1)))
    depth = np.linalg.norm(near - 1000 * point, axis=1).min()
    np.testing.assert_allclose(depth, peak, atol=0.001)
    return depth


def evaluate(task, body, meshes):
    if task == "bowls":
        poses = body[:, -5:]
        ids = ["bowl"] * 5
    else:
        # Both tasks place the bolt OBJ at the world origin.
        fixed = np.zeros_like(body[:, -1])
        fixed[:, -1] = 1
        poses = np.stack((fixed, body[:, -1]), axis=1)
        ids = ["bolt", "nut"]
    positions = poses[:, :, :3].astype(float)
    rotations = [Rotation.from_quat(poses[:, i, 3:]) for i in range(len(ids))]
    peaks = np.zeros(len(body))
    witness = None
    for i, j in permutations(range(len(ids)), 2):
        inv = rotations[j].inv()
        p = inv.apply(positions[:, i] - positions[:, j])
        q = (inv * rotations[i]).as_quat()
        source = meshes[ids[i]][0].points
        relative = np.column_stack((p, q))
        result = query(source, meshes[ids[j]], relative)
        if result.max() > peaks.max():
            witness = source, meshes[ids[j]], relative[result.argmax()]
        peaks = np.maximum(peaks, result)
    if witness is None:
        return peaks, None
    source, target, relative = witness
    return peaks, check_peak(source.numpy(), target, relative, peaks.max())


def main(labels):
    root = ROOT / "results"
    if labels == ["all"]:
        labels = ["flash", *sorted(p.name for p in (root / "rt").iterdir() if p.is_dir())]
    report = ROOT / "realtime/depth.csv"
    rows = {}
    if report.exists():
        with report.open() as f:
            rows = {r["run"]: r for r in csv.DictReader(f) if r.get("sign") == "winding"}
    check_box()
    meshes = {name: collider(load(name)) for name in ("bowl", "bolt", "nut")}
    # The factory nut starts 43.25 mm above the origin, slightly clear of the thread.
    first = np.array([[0, 0, 0.04325, 0, 0, 0, 1]])
    assert query(meshes["nut"][0].points, meshes["bolt"], first)[0] < 0.001
    for trial in labels:
        paths = (
            root.glob("flash/*/overlap/*/bowls/hydro/*/hydro*.npz")
            if trial == "flash"
            else (root / "rt" / trial).glob("*/*/*/*.npz")
        )
        for path in sorted(paths):
            if not path.with_name("metrics.json").exists():
                continue
            key = str(path.parent.relative_to(root if trial == "flash" else root / "rt"))
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if rows.get(key, {}).get("sha256_npz") == digest:
                continue
            task = path.parts[-4]
            with np.load(path) as data:
                peaks, verified = evaluate(task, data["body"], meshes)
            assert np.isfinite(peaks).all() and peaks[0] < 0.001
            row = {
                "run": key,
                "sign": "winding",
                "poses": len(peaks),
                "p95_mm": np.percentile(peaks, 95),
                "max_mm": peaks.max(),
                "verified_peak_mm": verified,
                "time_s": peaks.argmax() * 0.005,
                "end_mm": peaks[-1],
                "sha256_npz": digest,
            }
            print(row, flush=True)
            rows[key] = row
        # Save after each label so a long audit can resume without losing completed groups.
        if rows:
            with report.with_suffix(".tmp").open("w", newline="") as f:
                writer = csv.DictWriter(f, list(next(iter(rows.values()))), lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows[k] for k in sorted(rows))
            report.with_suffix(".tmp").replace(report)


if __name__ == "__main__":
    wp.config.log_level = wp.LOG_WARNING
    wp.init()
    wp.set_device("cuda:0")
    main(sys.argv[1:])
