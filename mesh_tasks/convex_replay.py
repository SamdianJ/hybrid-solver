"""Replay complete G1 snapshots without integration, on Newton CPU."""

import argparse
import json
from unittest.mock import patch

import newton as nt
import numpy as np
import warp as wp
from newton._src.sim.collide import write_contact

import convex_certify
import convex_filter
import convex_support
import convex_threads
import meshbench
import run_sharpa
from convex_sections import OUT, ROOT


def pipeline(task, robot):
    b = nt.ModelBuilder()
    robot(b, run_sharpa.scene(), "convex")
    if task == "l1":
        with patch.object(meshbench, "shapes", convex_threads.shapes):
            meshbench.factory(b, "convex")
    else:
        b.add_ground_plane(cfg=nt.ModelBuilder.ShapeConfig(mu=0.6, ke=2e6, kd=2500, gap=0))
        meshbench.add(b, "convex", -1, convex_threads.shapes("bolt", "convex"), 0.09)
        nut = b.add_body(
            label="nut",
            mass=0.06357,
            com=wp.vec3(0.0, 0.0, 0.028),
            inertia=wp.diag(wp.vec3(6.8e-6, 6.8e-6, 1.1e-5)),
            lock_inertia=True,
        )
        meshbench.add(b, "convex", nut, convex_threads.shapes("nut", "convex"), 0.09)
    model = b.finalize()
    pipe = nt.CollisionPipeline(model, reduce_contacts=True, broad_phase="sap", rigid_contact_max=512)
    convex_filter.install(pipe)
    return pipe, model.state(), pipe.contacts()


def collide(components, body):
    pipe, state, contacts = components
    state.body_q.assign(body)
    n = pipe.narrow_phase
    if n.split_gjk_mpr:
        n.split_manifold_work_count.zero_()
        n.split_gjk_work_count.zero_()
    pipe.collide(state, contacts)
    n = contacts.rigid_contact_count.numpy()[0]
    assert n < contacts.rigid_contact_max
    fields = ("shape0", "shape1", "point0", "point1", "normal", "offset0", "offset1", "margin0", "margin1")
    points = np.column_stack([getattr(contacts, f"rigid_contact_{f}").numpy()[:n] for f in fields])
    return np.asarray(sorted(map(tuple, points))).reshape(points.shape)


def enable_split(pipe):
    """Exercise the same MPR/GJK/manifold queues Newton normally reserves for CUDA."""
    n = pipe.narrow_phase
    api = convex_certify.narrow
    n.split_gjk_mpr = True
    n.split_query_results = wp.zeros(n.max_candidate_pairs, dtype=api.ConvexQueryResult)
    for name in ("split_manifold", "split_gjk"):
        setattr(n, name + "_work_items", wp.zeros(n.max_candidate_pairs, dtype=int))
        setattr(n, name + "_work_count", wp.zeros(1, dtype=int))
    support = (
        api.support_map_lean_accelerated
        if pipe.model._convex_support_lut.shape[0] > 1
        else api.support_map_lean
    )
    n.narrow_phase_mpr_kernel, n.narrow_phase_gjk_kernel, n.narrow_phase_manifold_kernel = (
        api.create_narrow_phase_kernels_gjk_mpr_split(
            n.external_aabb, write_contact, support, api.post_process_minkowski_only
        )
    )
    return n.narrow_phase_mpr_kernel


def check_queues(lut, bodies, finger_lut=None):
    native = enable_split(lut[0])
    narrow = lut[0].narrow_phase
    scalar = narrow.launch_custom_write
    narrow.launch_custom_write = type(narrow).launch_custom_write.__get__(narrow)
    convex_filter.install(lut[0], tiled=True)
    tiled = narrow.launch_custom_write
    audit = convex_certify.install(lut[0])
    measured = narrow.launch_custom_write
    before, after, diffs = 0, 0, 0
    pairs, kept, plane_diffs, lut_diffs = 0, 0, 0, 0
    for body in bodies:
        narrow.narrow_phase_mpr_kernel = native
        narrow.launch_custom_write = scalar
        base = collide(lut, body)
        pairs += int(narrow.gjk_candidate_pairs_count.numpy()[0])
        narrow.launch_custom_write = tiled
        original = collide(lut, body)
        kept += int(narrow.gjk_candidate_pairs_count.numpy()[0])
        plane_diffs += int(not np.array_equal(base, original))
        before += int(narrow.split_gjk_work_count.numpy()[0])
        narrow.narrow_phase_mpr_kernel = convex_certify.certify_mpr
        narrow.launch_custom_write = measured
        certified = collide(lut, body)
        after += int(narrow.split_gjk_work_count.numpy()[0])
        diffs += int(not np.array_equal(original, certified))
        if finger_lut is not None:
            lut_diffs += int(not np.array_equal(certified, collide(finger_lut, body)))
    return {
        "pairs_before": pairs,
        "pairs_after": kept,
        "plane_mismatches": plane_diffs,
        "gjk_before": before,
        "gjk_after": after,
        "certificate_mismatches": diffs,
        "fingertip_mismatches": lut_diffs,
        "queues": audit.report(),
    }


def benchmark(task):
    with np.load(ROOT / "results/rt/swept6" / task / "convex/3/convex.npz") as trace:
        bodies = trace["body"]
    ref = pipeline(task, run_sharpa.robot)
    lut = pipeline(task, convex_support.robot)
    a, b = ref[0].model, lut[0].model
    for x, y in zip(a.shape_source, b.shape_source, strict=True):
        if x is not None:
            np.testing.assert_array_equal(x.vertices, y.vertices)
    sizes = np.array([len(x.vertices) for x in a.shape_source[:26]])
    slow = b._shape_support_data.numpy()[:26, 3] == 0
    print(task, "LUT", np.sum(a._shape_support_data.numpy()[:26, 3] > 0), np.sum(~slow), flush=True)
    n, changed, changed_ids = 0, 0, 0
    max_pos, max_normal = 0.0, 0.0
    exposed = []
    for body in bodies:
        raw = collide(ref, body)
        new = collide(lut, body)
        count = lut[0].broad_phase_pair_count.numpy()[0]
        pairs = lut[0].broad_phase_shape_pairs.numpy()[:count]
        ids = pairs[(pairs[:, 0] >= 0) & (pairs[:, 0] < 26), 0]
        exposed.append(np.bincount(ids, minlength=26))
        n += len(raw)
        if not np.array_equal(raw, new):
            changed += 1
            if not np.array_equal(raw[:, :2], new[:, :2]):
                changed_ids += 1
            else:
                max_pos = max(max_pos, np.max(np.abs(raw[:, 2:8] - new[:, 2:8])))
                max_normal = max(max_normal, np.max(np.abs(raw[:, 8:11] - new[:, 8:11])))
    totals = np.sum(exposed, axis=0)
    return dict(
        poses=len(bodies),
        contacts=n,
        changed=changed,
        changed_ids=changed_ids,
        max_pos_mm=max_pos * 1000,
        max_normal=max_normal,
        **check_queues(lut, bodies),
        hand_candidates=totals.tolist(),
        unaccelerated_candidates=int(totals[slow].sum()),
        hand_candidate_vertices=int(totals @ sizes),
        unaccelerated_vertices=int(totals[slow] @ sizes[slow]),
    )


def check_broad(model, bodies):
    """Compare broad phases before the narrow phase can invalidate any pair."""
    state = model.state()
    cases = []
    for mode in ("sap", "explicit"):
        pipe = nt.CollisionPipeline(model, broad_phase=mode, rigid_contact_max=384)
        pipe.narrow_phase.launch_custom_write = lambda **kw: None
        cases.append((pipe, pipe.contacts()))

    def pairs(pipe, contacts):
        pipe.collide(state, contacts)
        n = int(pipe.broad_phase_pair_count.numpy()[0])
        ids = pipe.broad_phase_shape_pairs.numpy()[:n]
        return np.sort(ids[:, 0] * model.shape_count + ids[:, 1])

    total, peak = 0, 0
    for body in bodies:
        state.body_q.assign(body)
        a, b = (pairs(*case) for case in cases)
        np.testing.assert_array_equal(a, b)
        peak = max(peak, len(a))
        total += len(a)
    return {"poses": len(bodies), "static_pairs": len(model.shape_contact_pairs), "peak": peak, "total": total}


def bowls(interval=1, rings=False, broad=False):
    import run_bowls

    trajectory = "rt/rim6/bowls/convex/3" if rings else "profile/table_bowls"
    with np.load(ROOT / "results" / trajectory / "convex.npz") as trace:
        bodies = trace["body"][::interval]
        args = run_bowls.scene(), "convex", trace["joint"][0, :57], trace["stations"]
        accelerated, _ = convex_support.bowls(*args)
        if broad:
            return check_broad(accelerated, bodies)
        model, _ = run_bowls.build(*args)
    for a, b in zip(model.shape_source, accelerated.shape_source, strict=True):
        if a is not None:
            np.testing.assert_array_equal(a.vertices, b.vertices)
            np.testing.assert_array_equal(a.indices, b.indices)
    pipe = nt.CollisionPipeline(model, reduce_contacts=True, broad_phase="sap", rigid_contact_max=768)
    parts = pipe, model.state(), pipe.contacts()
    fast = nt.CollisionPipeline(accelerated, reduce_contacts=True, broad_phase="sap", rigid_contact_max=768)
    enable_split(fast)
    convex_filter.install(fast, tiled=True)
    audit = convex_certify.install(fast)
    result = check_queues(parts, bodies, (fast, accelerated.state(), fast.contacts()))
    return dict(poses=len(bodies), lut_queues=audit.report(), **result)


if __name__ == "__main__":
    wp.config.log_level = wp.LOG_WARNING
    wp.init()
    wp.set_device("cpu")
    parser = argparse.ArgumentParser()
    parser.add_argument("--bowls", action="store_true")
    parser.add_argument("--rings", action="store_true", help="Check sectional bowl hulls on the rim6 rollout")
    parser.add_argument("--broad", action="store_true", help="Compare SAP with fixed pairs on the rim6 rollout")
    args = parser.parse_args()
    if args.broad:
        args.rings = True
    results = {}
    for task in ("bowls",) if args.bowls or args.rings else ("l1", "l2"):
        if args.rings:
            import convex_bowl

            with patch.object(meshbench, "shapes", convex_bowl.shapes):
                results[task] = bowls(rings=True, broad=args.broad)
        else:
            results[task] = bowls() if task == "bowls" else benchmark(task)
        print(task, results[task], flush=True)
    OUT.mkdir(exist_ok=True, parents=True)
    name = "broad" if args.broad else "rings" if args.rings else "bowls" if args.bowls else "lut"
    (OUT / f"{name}.json").write_text(json.dumps(results, indent=2) + "\n")
    for case in results.values():
        if args.broad:
            continue
        assert case.get("changed", 0) == case["plane_mismatches"] == case["certificate_mismatches"] == 0
        assert case["fingertip_mismatches"] == 0
        assert case["queues"]["valid"] and case["queues"]["gjk_total"] == case["gjk_after"]
