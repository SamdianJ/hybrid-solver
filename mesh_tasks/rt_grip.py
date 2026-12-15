"""Measure overlaps between the hands and the handled object at recorded poses."""

import csv
import hashlib
import sys
from functools import cache

import numpy as np
import trimesh
import warp as wp
from scipy.spatial.transform import Rotation

import bowl_plan
import sharpa
import wuji
from rt_depth import ROOT, check_peak, collider, load, query


@wp.kernel(enable_backward=False)
def _floor(
    vertices: wp.array[wp.vec3],
    poses: wp.array2d[wp.transform],
    bowls: bool,
    depth: wp.array[float],
):
    i, j, k = wp.tid()
    p = wp.transform_point(poses[i, j], vertices[k])
    if bowls and (p[0] < 0.14 or p[0] > 0.70 or wp.abs(p[1]) > 0.5):
        return
    if p[2] < 0.0:
        wp.atomic_max(depth, i, -p[2])


def parts(bowls):
    # Match Newton body order and the closed meshes used to construct the SDF.
    if bowls:
        m = bowl_plan.scene()
        first = m.jnt_bodyid[12]
        for i in range(first, m.nbody):
            name = m.body(i).name
            if "palm" in name or "finger" in name:
                side, key = name.split("_", 1)
                yield i - first, name, trimesh.load(wuji.DIR / "meshes" / side / f"{key}_collision.STL")
    else:
        m = sharpa.scene()
        for g in np.flatnonzero(m.geom_contype > 0):
            i = m.geom_bodyid[g]
            mid = m.geom_dataid[g]
            v = m.mesh_vert[m.mesh_vertadr[mid] : m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
            f = m.mesh_face[m.mesh_faceadr[mid] : m.mesh_faceadr[mid] + m.mesh_facenum[mid]]
            rot = Rotation.from_quat(m.geom_quat[g, [1, 2, 3, 0]])
            yield i - m.jnt_bodyid[15], m.body(i).name, trimesh.Trimesh(rot.apply(v) + m.geom_pos[g], f)


def shape(obj):
    if not obj.is_volume:
        obj = obj.convex_hull
    if not obj.is_volume:
        # Four Sharpa MP hulls omit one sliver. Close just that triangle for
        # the winding-number query, without changing any simulated geometry.
        edges = obj.edges[trimesh.grouping.group_rows(obj.edges_sorted, require_count=1)]
        assert len(edges) == len(np.unique(edges)) == 3
        a, b = edges[0]
        (c,) = set(edges.flat) - {a, b}
        obj.faces = np.vstack((obj.faces, [b, a, c]))
        assert obj.is_volume and obj.area_faces[-1] < 1e-12
    center = obj.bounds.mean(0)
    return collider(obj), center, np.linalg.norm(obj.vertices - center, axis=1).max()


@cache
def assets(bowls):
    links = [(i, name, shape(obj)) for i, name, obj in parts(bowls)]
    assert len(links) == (52 if bowls else 26)
    return links, shape(load("bowl" if bowls else "nut"))


def world(pose, mesh):
    geo, center, radius = mesh
    pos = pose[:, :3].astype(float)
    rot = Rotation.from_quat(pose[:, 3:])
    return geo, pos, rot, pos + rot.apply(center), radius


def evaluate(task, body):
    bowls = task == "bowls"
    links, mesh = assets(bowls)
    poses = np.ascontiguousarray(body[:, -5:] if bowls else body[:, -1:])
    objects = [world(q, mesh) for q in poses.transpose(1, 0, 2)]
    peaks = np.zeros(len(body))
    peak_link, verified, witness = "", None, None
    for i, name, link in links:
        hand = world(body[:, i], link)
        for obj in objects:
            # Bounding spheres only exclude pairs with disjoint meshes.
            frames = np.flatnonzero(np.linalg.norm(hand[3] - obj[3], axis=1) <= hand[4] + obj[4] + 1e-5)
            if not len(frames):
                continue
            for source, target in ((hand, obj), (obj, hand)):
                inv = target[2][frames].inv()
                p = inv.apply(source[1][frames] - target[1][frames])
                relative = np.column_stack((p, (inv * source[2][frames]).as_quat()))
                vertices = source[0][0].points
                values = query(vertices, target[0], relative)
                if values.max() > peaks.max():
                    peak_link = name
                    witness = vertices, target[0], relative[values.argmax()]
                peaks[frames] = np.maximum(peaks[frames], values)
    if witness:
        vertices, target, pose = witness
        verified = check_peak(vertices.numpy(), target, pose, peaks.max())
    result = {
        "grip_max_mm": peaks.max(),
        "grip_p95_mm": np.percentile(peaks, 95),
        "grip_time_s": peaks.argmax() * sharpa.PERIOD,
        "peak_link": peak_link,
        "verified_peak_mm": verified,
        "table_max_mm": None,
        "table_p95_mm": None,
    }
    if task != "l1":
        table = wp.zeros(len(body), dtype=float)
        vertices = mesh[0][0].points
        wp.launch(
            _floor,
            dim=(*poses.shape[:2], len(vertices)),
            inputs=[vertices, wp.array(poses, dtype=wp.transform), bowls, table],
        )
        depth = table.numpy() * 1000.0
        result.update(table_max_mm=depth.max(), table_p95_mm=np.percentile(depth, 95))
    return result


def main(labels):
    root = ROOT / "results/rt"
    if labels == ["all"]:
        labels = ["flash", *sorted(p.name for p in root.iterdir() if p.is_dir())]
    out = ROOT / "realtime/grip.csv"
    data = {}
    if out.exists():
        with out.open() as f:
            data = {r["run"]: r for r in csv.DictReader(f)}
    for trial in labels:
        paths = root.glob(f"{trial}/*/*/*/*.npz")
        if trial == "flash":
            paths = root.parent.glob("flash/*/overlap/*/bowls/hydro/*/hydro*.npz")
        for path in sorted(paths):
            if not path.with_name("metrics.json").exists():
                continue
            key = str(path.parent.relative_to(root.parent if trial == "flash" else root))
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if data.get(key, {}).get("sha256_npz") == digest:
                continue
            with np.load(path) as tr:
                values = evaluate(path.parts[-4], tr["body"])
            data[key] = {"run": key, **values, "sha256_npz": digest}
            print(key, values, flush=True)
        if data:
            with out.with_suffix(".tmp").open("w", newline="") as f:
                writer = csv.DictWriter(f, list(next(iter(data.values()))), lineterminator="\n")
                writer.writeheader()
                writer.writerows(data[k] for k in sorted(data))
            out.with_suffix(".tmp").replace(out)


if __name__ == "__main__":
    wp.config.log_level = wp.LOG_WARNING
    wp.init()
    wp.set_device("cuda:0")
    main(sys.argv[1:])
