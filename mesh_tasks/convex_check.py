"""Replay M20 poses in Newton CPU and independently check for lost MuJoCo pairs."""

import json

import mujoco as mj
import newton as nt
import numpy as np
import warp as wp
from scipy.spatial.transform import Rotation

import convex_threads
import meshbench
from convex_filter import install
from convex_sections import OUT, ROOT


def reference(parts, count):
    # Work in millimetres to keep very small hulls well conditioned.
    assets, geoms = [], []
    for i, points in enumerate(parts):
        text = " ".join(map(str, points.ravel()))
        assets.append(f'<mesh name="p{i}" vertex="{text}"/>')
        geoms.append(f'<geom type="mesh" mesh="p{i}"/>')
    xml = f"""<mujoco><option gravity="0 0 0" ccd_tolerance="1e-8"/>
        <asset>{"".join(assets)}</asset><worldbody>{"".join(geoms[:count])}
        <body><freejoint/>{"".join(geoms[count:])}</body></worldbody></mujoco>"""
    return mj.MjModel.from_xml_string(xml)


def poses():
    for mode in ("sdf", "convex"):
        for task in ("sharpa", "l2"):
            with np.load(ROOT / "results/profile" / task / f"{mode}.npz") as trace:
                sample = trace["body"][:, -1]
            # Sample more densely around first engagement of the free nut.
            if mode == "convex" and task == "l2":
                sample = sample[560:800:2]
            else:
                sample = sample[::40]
            yield f"{task}_{mode}", sample
    rng = np.random.default_rng(3)
    # Tilt around the nut's COM instead of the OBJ origin, 28 mm lower.
    rot = Rotation.from_euler("xyz", rng.uniform([-4, -4, -180], [4, 4, 180], (256, 3)), degrees=True)
    center = rng.uniform([-1, -1, 65], [1, 1, 72], (256, 3))
    yield "tilted", np.c_[(center - rot.apply([0, 0, 28])) * 0.001, rot.as_quat()]


def run(shapes):
    b = nt.ModelBuilder()
    for part in ("bolt", "nut"):
        body = (
            -1
            if part == "bolt"
            else b.add_body(mass=0.06357, inertia=wp.diag(wp.vec3(6.8e-6, 6.8e-6, 1.1e-5)))
        )
        meshbench.add(b, "convex", body, shapes(part, "convex"), 0.09)
    model = b.finalize()
    geom = reference([m.vertices * 1000 for m in model.shape_source], model.shape_count // 2)
    d = mj.MjData(geom)
    pipe = nt.CollisionPipeline(model, reduce_contacts=True, broad_phase="sap", rigid_contact_max=2048)
    state, contacts = model.state(), pipe.contacts()
    original = pipe.narrow_phase.launch_custom_write
    install(pipe)
    filtered = pipe.narrow_phase.launch_custom_write

    def collide(fn):
        pipe.narrow_phase.launch_custom_write = fn
        pipe.collide(state, contacts)
        n = contacts.rigid_contact_count.numpy()[0]
        assert n < contacts.rigid_contact_max
        # Compare complete point and normal data, allowing only a different write order.
        fields = (
            "shape0",
            "shape1",
            "point0",
            "point1",
            "normal",
            "offset0",
            "offset1",
            "margin0",
            "margin1",
        )
        values = [getattr(contacts, f"rigid_contact_{field}").numpy()[:n] for field in fields]
        return sorted(map(tuple, np.column_stack(values)))

    metrics = {}
    for task, sample in poses():
        rows = []
        distances = []
        for pose in sample:
            state.body_q.assign(pose.reshape(1, 7).astype("f"))
            raw = collide(original)
            new = collide(filtered)
            n = pipe.broad_phase_pair_count.numpy()[0]
            if not n:
                continue
            pairs = pipe.broad_phase_shape_pairs.numpy()[:n]
            retained = pairs[pairs[:, 0] >= 0]
            d.qpos[:3] = pose[:3] * 1e3
            d.qpos[3:] = pose[[6, 3, 4, 5]]
            mj.mj_fwdPosition(geom, d)
            reference_pairs = set(map(tuple, np.sort(d.contact.geom, axis=1)))
            kept = set(map(tuple, np.sort(retained, axis=1)))
            for a, b, *_ in set(raw) - set(new):
                distances.append(mj.mj_geomDistance(geom, d, int(a), int(b), 5.0, None))
            depth = -float(min(d.contact.dist, default=0.0))
            rows.append(
                [
                    n,
                    len(retained),
                    len(reference_pairs),
                    depth,
                    len(reference_pairs - kept),
                    len(raw),
                    len(raw) - len(new),
                    int(raw != new),
                ]
            )
        v = np.array(rows)
        metrics[task] = {
            "poses": len(rows),
            "mean_aabb": v[:, 0].mean(),
            "mean_kept": v[:, 1].mean(),
            "fraction_culled": 1.0 - v[:, 1].sum() / v[:, 0].sum(),
            "detected_pairs": int(v[:, 2].sum()),
            "peak_overlap_mm": v[:, 3].max(),
            "missing_mujoco_pairs": int(v[:, 4].sum()),
            "removed_gap_mm": [min(distances), max(distances)] if distances else [],
            "newton_contacts": int(v[:, 5].sum()),
            "removed_newton_contacts": int(v[:, 6].sum()),
            "mismatch_frames": int(v[:, 7].sum()),
        }
        print(task, metrics[task], flush=True)
    return metrics


if __name__ == "__main__":
    wp.config.log_level = wp.LOG_WARNING
    wp.init()
    wp.set_device("cpu")
    OUT.mkdir(exist_ok=True, parents=True)
    results = {"swept": run(convex_threads.shapes), "coacd": run(meshbench.shapes)}
    (OUT / "filter.json").write_text(json.dumps(results, indent=2) + "\n")
    for tasks in results.values():
        for case in tasks.values():
            assert case["missing_mujoco_pairs"] == 0 and case["mismatch_frames"] == 0
