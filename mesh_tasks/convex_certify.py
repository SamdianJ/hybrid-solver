# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Modified Newton split MPR queue. Prove separation before scheduling GJK."""

import numpy as np
import warp as wp
from newton._src.geometry import narrow_phase as narrow

_maps = narrow.create_support_map_function(narrow.support_map_lean_accelerated, use_precomputed_center=True)
_mpr = narrow.create_solve_mpr(narrow.support_map_lean_accelerated, _support_funcs=_maps)
_support = _maps[1]
_prepare = narrow.create_prepare_convex_pair(external_aabb=True)


@wp.kernel(enable_backward=False)
def certify_mpr(
    pairs: wp.array[wp.vec2i],
    count: wp.array[int],
    types: wp.array[int],
    data: wp.array[wp.vec4],
    transforms: wp.array[wp.transform],
    sources: wp.array[wp.uint64],
    support_data: wp.array[wp.vec4i],
    lut: wp.array[int],
    offsets: wp.array[int],
    neighbors: wp.array[int],
    gap: wp.array[float],
    radius: wp.array[float],
    lower: wp.array[wp.vec3],
    upper: wp.array[wp.vec3],
    local_lower: wp.array[wp.vec3],
    local_upper: wp.array[wp.vec3],
    stride: int,
    results: wp.array[narrow.ConvexQueryResult],
    gjk_queue: wp.array[int],
    gjk_count: wp.array[int],
    manifold_queue: wp.array[int],
    manifold_count: wp.array[int],
):
    provider = narrow.AcceleratedSupportMapDataProvider()
    provider.shape_support_data = support_data
    provider.support_lut = lut
    provider.support_vertex_offsets = offsets
    provider.support_neighbors = neighbors
    # Distribute the first few hundred pairs across independent warp blocks.
    work = wp.min(results.shape[0], wp.min(pairs.shape[0], count[0]))
    blocks = stride // wp.block_dim()
    first = wp.tid() // wp.block_dim() + (wp.tid() % wp.block_dim()) * blocks
    for i in range(first, work, stride):
        valid, q = _prepare(
            pairs[i], types, data, transforms, sources, gap, radius, lower, upper, local_lower, local_upper
        )
        if not valid:
            continue
        hit, p, r, normal, depth = wp.static(_mpr.core)(
            q.geom_a, q.geom_b, q.relative_orientation_b, q.relative_position_b, q.enlarge, provider
        )
        if hit:
            distance = -depth + q.enlarge
            if distance <= q.contact_threshold:
                result = narrow.ConvexQueryResult()
                result.point_a = p - normal * (0.5 * q.enlarge)
                result.point_b = r + normal * (0.5 * q.enlarge)
                result.normal = normal
                result.signed_distance = distance
                results[i] = result
                narrow._append_work_index_compacted(True, i, manifold_queue, manifold_count)
        else:
            # MPR can fail on degenerate portals. Its final direction is only
            # a hint until a fresh, uninflated projection proves separation.
            separated = bool(False)  # noqa: UP018 - mutable Warp loop variable
            if q.type_a == narrow.GeoType.CONVEX_MESH and q.type_b == narrow.GeoType.CONVEX_MESH:
                axis = wp.normalize(normal)
                witness = _support(
                    q.geom_a, q.geom_b, axis, q.relative_orientation_b, q.relative_position_b, 0.0, provider
                )
                separated = wp.dot(witness.BtoA, axis) < -q.contact_threshold - q.enlarge - 1.0e-5
            narrow._append_work_index_compacted(not separated, i, gjk_queue, gjk_count)


@wp.kernel(enable_backward=False)
def record(
    broad: wp.array[int],
    pairs: wp.array[int],
    gjk: wp.array[int],
    manifold: wp.array[int],
    counts: wp.array[int],
):
    # One thread per collision refresh. No host synchronization during the rollout.
    counts[0] += 1
    counts[1] = wp.max(counts[1], broad[0])
    counts[2] = wp.max(counts[2], pairs[0])
    counts[3] = wp.max(counts[3], gjk[0])
    counts[4] = wp.max(counts[4], manifold[0])
    counts[5] += gjk[0]
    if pairs[0] > broad[0] or gjk[0] > pairs[0] or manifold[0] > pairs[0]:
        counts[6] += 1


class QueueAudit:
    def __init__(self, pipe):
        n = pipe.narrow_phase
        threads = n.split_convex_total_num_threads
        lanes = n.split_convex_block_dim
        assert threads % lanes == 0
        # Verify the first wave is a permutation. Later waves add exactly threads.
        tid = np.arange(threads)
        first = tid // lanes + tid % lanes * (threads // lanes)
        np.testing.assert_array_equal(np.sort(first), tid)
        self.threads = threads
        self.capacity = [
            pipe.broad_phase_shape_pairs.shape[0],
            min(n.gjk_candidate_pairs.shape[0], n.split_query_results.shape[0]),
            n.split_gjk_work_items.shape[0],
            n.split_manifold_work_items.shape[0],
        ]
        self.counts = wp.zeros(7, dtype=int, device=pipe.model.device)

    def report(self):
        refreshes, *peaks, total, invalid = map(int, self.counts.numpy())
        keys = ("broad", "mpr", "gjk", "manifold")
        return {
            "valid": refreshes > 0 and not invalid and all(x <= y for x, y in zip(peaks, self.capacity)),
            "threads": self.threads,
            "refreshes": refreshes,
            "gjk_total": total,
            "invalid_counts": invalid,
            "peaks": dict(zip(keys, peaks)),
            "capacity": dict(zip(keys, self.capacity)),
        }


def install(pipe):
    n = pipe.narrow_phase
    assert n.split_gjk_mpr and n.external_aabb and not pipe._speculative_enabled and not n.sparse_gjk_pairs
    # Meshes without precomputed support tables use Newton's exhaustive path.
    assert not n.has_meshes and pipe.model._shape_support_data.shape[0] == pipe.model.shape_count
    n.narrow_phase_mpr_kernel = certify_mpr
    audit = QueueAudit(pipe)
    original = n.launch_custom_write

    def measured(**kw):
        original(**kw)
        wp.launch(
            record,
            1,
            inputs=[
                kw["candidate_pair_count"],
                n.gjk_candidate_pairs_count,
                n.split_gjk_work_count,
                n.split_manifold_work_count,
                audit.counts,
            ],
            device=pipe.model.device,
        )

    n.launch_custom_write = measured
    return audit
