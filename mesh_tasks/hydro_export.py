# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Export all winning faces in parallel for Newton's non-deterministic, anchor-free hydroelastic reducer."""

import warp as wp
from newton._src.geometry import contact_reduction_hydroelastic as cr
from newton._src.geometry.contact_reduction_global import GlobalContactReducerData as Buffer
from newton._src.sim.collide import ContactWriterData, write_contact


@wp.func
def _winner(data: Buffer, key: int, slot: int):
    word = data.ht_values[slot * data.ht_capacity + key]
    if word == wp.uint64(0):
        return -1
    idx = cr._unpack_contact_id_fast(word)
    # Deduplicate within a key only. A winner of two distinct keys contributes twice.
    for j in range(wp.static(cr.VALUES_PER_KEY - 1)):
        if j < slot:
            earlier = data.ht_values[j * data.ht_capacity + key]
            if earlier != wp.uint64(0) and cr._unpack_contact_id_fast(earlier) == idx:
                return -1
    return idx


@wp.kernel(enable_backward=False)
def _sum_depth(data: Buffer, stride: int):
    n = data.ht_active_slots[data.ht_capacity]
    for i in range(wp.tid(), n * wp.static(cr.VALUES_PER_KEY), stride):
        key = data.ht_active_slots[i // wp.static(cr.VALUES_PER_KEY)]
        idx = _winner(data, key, i % wp.static(cr.VALUES_PER_KEY))
        if idx < 0:
            continue
        depth = data.position_depth[idx][3]
        if depth < 0.0:
            kind = int((data.ht_keys[key] >> wp.uint64(55)) & cr.BIN_MASK)
            group = key if kind < wp.static(cr.NUM_NORMAL_BINS) else data.contact_nbin_entry[idx]
            if group >= 0:
                normal = cr.decode_oct(data.normal[idx])
                wp.atomic_add(data.total_depth_reduced, group, -depth)
                wp.atomic_add(data.total_normal_reduced, group, -depth * normal)


@wp.func
def _reliable(data: Buffer, group: int):
    return wp.length(data.agg_depth_volume[group]) > wp.static(cr.EPS_LARGE) and wp.length(
        data.agg_force[group]
    ) > wp.static(cr.EPS_SMALL)


@wp.kernel(enable_backward=False)
def _export(
    data: Buffer,
    kh: wp.array[float],
    gap: wp.array[float],
    pose: wp.array[wp.transform],
    output: ContactWriterData,
    margin_area: float,
    stride: int,
):
    n = data.ht_active_slots[data.ht_capacity]
    for i in range(wp.tid(), n * wp.static(cr.VALUES_PER_KEY), stride):
        key = data.ht_active_slots[i // wp.static(cr.VALUES_PER_KEY)]
        idx = _winner(data, key, i % wp.static(cr.VALUES_PER_KEY))
        if idx < 0:
            continue
        pair = data.shape_pairs[idx]
        a, b = pair[0], pair[1]
        pd = data.position_depth[idx]
        depth = pd[3]
        normal = cr.decode_oct(data.normal[idx])
        stiffness = wp.float32(0.0)
        if depth < 0.0:
            group = key if _reliable(data, key) else data.contact_nbin_entry[idx]
            if group >= 0:
                force = data.agg_force[group]
                mag = wp.length(force)
                total = data.total_normal_reduced[group]
                if _reliable(data, group):
                    rot = cr._compute_normal_matching_rotation(total, force, mag)
                    normal = wp.normalize(wp.quat_rotate(rot, normal))
                effective = wp.length(total)
                if effective < wp.static(cr.EPS_LARGE):
                    effective = data.total_depth_reduced[group]
                if mag > wp.static(cr.EPS_SMALL) and effective > 0.0:
                    stiffness = mag / effective
            if stiffness == 0.0:
                stiffness = (
                    data.contact_area[idx]
                    * data.contact_pressure[idx]
                    / wp.max(-depth, wp.static(cr.EPS_SMALL))
                )
        else:
            stiffness = margin_area * cr._effective_stiffness(kh[a], kh[b])
        point = cr.ContactData()
        point.shape_a = a
        point.shape_b = b
        point.contact_point_center = wp.transform_point(pose[b], wp.vec3(pd[0], pd[1], pd[2]))
        point.contact_normal_a_to_b = wp.transform_vector(pose[b], normal)
        point.contact_distance = depth
        point.gap_sum = gap[a] + gap[b]
        point.contact_stiffness = stiffness
        point.contact_friction_scale = 1.0
        point.sort_sub_key = data.contact_fingerprints[idx]
        write_contact(point, output, -1)


def install(h, stride=1024, block=32):
    reducer = h.contact_reduction
    cfg = reducer.config
    assert reducer.enable_reduction and not reducer.deterministic and cfg.normal_matching
    assert not (cfg.anchor_contact or cfg.moment_matching)
    data = reducer.get_data_struct()

    def emit(shape_material_k_hydro, shape_gap, shape_transform, writer_data, grid_size):
        wp.launch(
            _sum_depth, stride, inputs=[data, stride], block_dim=block, device=h.device, record_tape=False
        )
        wp.launch(
            _export,
            stride,
            inputs=[
                data,
                shape_material_k_hydro,
                shape_gap,
                shape_transform,
                writer_data,
                cfg.margin_contact_area,
                stride,
            ],
            block_dim=block,
            device=h.device,
            record_tape=False,
        )

    reducer.export = emit
