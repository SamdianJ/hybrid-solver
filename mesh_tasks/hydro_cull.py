# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Ordered compaction for Newton's four hydroelastic refinement levels."""

import numpy as np
import warp as wp
from newton._src.geometry import sdf_hydroelastic as hydro

BLOCK = 256


@wp.func
def _sample(s: hydro.TextureSDFData, p: wp.vec3, coord: wp.vec3i, size: int):
    if size == 1:
        return hydro._texture_sample_sdf_zfiltered(s, p)
    v = coord + wp.vec3i(size // 2)
    return hydro._texture_sample_sdf_at_voxel_paired(s, v[0], v[1], v[2])


@wp.kernel(enable_backward=False)
def _fill(
    textures: wp.array[hydro.TextureSDFData],
    index: int,
    size: int,
    nx: int,
    ny: int,
    offset: int,
    values: wp.array[float],
):
    i = wp.tid()
    coord = wp.vec3i(i % nx, (i // nx) % ny, i // (nx * ny)) * size
    s = textures[index]
    center = wp.vec3(coord) + wp.vec3(0.5 * float(size))
    p = s.sdf_box_lower + wp.cw_mul(center, s.voxel_size)
    values[offset + i] = _sample(s, p, coord, size)


def _cache(model, device):
    # One copy per texture, shared by all instances of the same rigid mesh.
    ids = model._shape_sdf_index.numpy()
    assert np.all(model._texture_sdf_data.numpy()["subgrid_size"][ids[ids >= 0]] == 8)
    slots = np.zeros((4, len(ids), 3), dtype=np.int32)
    jobs = []
    offset = 0
    for index, tex in enumerate(model._texture_sdf_coarse_textures):
        if tex is None:
            continue
        for level, size in enumerate((8, 4, 2, 1)):
            nx, ny, nz = [(v - 1) * (8 // size) for v in (tex.width, tex.height, tex.depth)]
            n = nx * ny * nz
            slots[level, ids == index] = [nx, ny, offset]
            jobs.append((n, index, size, nx, ny, offset))
            offset += n
    assert offset < 2**31
    values = wp.empty(offset, dtype=float, device=device)
    for n, *job in jobs:
        wp.launch(
            _fill, dim=n, inputs=[model._texture_sdf_data, *job, values], device=device, record_tape=False
        )
    return wp.array(slots, dtype=wp.vec3i, device=device), values


@wp.func
def _child(record: wp.vec3ui, candidate: int, size: int):
    origin = wp.vec3i(hydro.unpack_hydro_voxel_coords(record))
    if size == 8:
        return origin
    return origin + wp.vec3i(candidate & 1, (candidate >> 1) & 1, (candidate >> 2) & 1) * size


def _select_kernel(bake, integer_center):
    @wp.kernel(enable_backward=False)
    def _select(
        stride: int,
        count: wp.array[int],
        parents: wp.array[wp.vec3ui],
        pairs: wp.array[wp.vec2i],
        sdf: wp.array[hydro.TextureSDFData],
        data: wp.array[wp.vec4],
        pose: wp.array[wp.transform],
        inv: wp.array[wp.transform],
        pressure: hydro.LinearPressureData,
        gap: wp.array[float],
        level: int,
        size: int,
        children: int,
        slots: wp.array2d[wp.vec3i],
        values: wp.array[float],
        lanes: wp.array[wp.uint8],
        totals: wp.array[int],
    ):
        block, lane = wp.tid()
        width = wp.block_dim()
        n = wp.min(count[0], parents.shape[0]) * children
        for start in range(block * width, n, stride * width):
            i = start + lane
            keep = False
            if i < n:
                record = parents[i // children]
                pair = pairs[wp.int32(record[2])]
                a, b = pair[0], pair[1]
                other, s = sdf[a], sdf[b]
                gap_sum = gap[a] + gap[b]
                r = float(size) * s.voxel_radius
                relative = wp.transform_multiply(inv[a], pose[b])
                coord = _child(record, i, size)
                center = wp.vec3(coord) + wp.vec3(0.5 * float(size))
                p = s.sdf_box_lower + wp.cw_mul(center, s.voxel_size)
                q = wp.transform_point(relative, p)
                if wp.static(bake):
                    slot = slots[level, b]
                    x, y, z = coord[0] >> (3 - level), coord[1] >> (3 - level), coord[2] >> (3 - level)
                    vb = values[slot[2] + x + slot[0] * (y + slot[1] * z)]
                elif wp.static(integer_center):
                    v = coord + wp.vec3i(size // 2)
                    vb = hydro._texture_sample_sdf_at_voxel_paired(s, v[0], v[1], v[2])
                else:
                    vb = hydro._texture_sample_sdf_zfiltered(s, p)
                va = hydro._texture_sample_sdf_zfiltered(other, q)
                da, db = va - data[a][3], vb - data[b][3]
                if not (wp.isnan(vb) or wp.isnan(va)) and da + db <= 2.0 * r + gap_sum:
                    lo_a = hydro.linear_pressure(da + r, a, pressure)
                    hi_a = hydro.linear_pressure(da - r, a, pressure)
                    lo_b = hydro.linear_pressure(db + r, b, pressure)
                    hi_b = hydro.linear_pressure(db - r, b, pressure)
                    keep = not (hi_a < lo_b or hi_b < lo_a)
            # One byte per survivor. Scanning parents in order preserves the
            # voxel indices used by Newton as marching-cubes face fingerprints.
            ranks = wp.tile_scan_inclusive(wp.tile(int(keep)))
            rank = wp.untile(ranks)
            if keep:
                lanes[start + rank - 1] = wp.uint8(lane)
            if lane == width - 1:
                totals[start // width] = rank

    return _select


@wp.kernel(enable_backward=False)
def _pack_masks(
    stride: int,
    count: wp.array[int],
    limit: int,
    children: int,
    mask: wp.array[wp.uint8],
    lanes: wp.array[wp.uint8],
    totals: wp.array[int],
):
    block, lane = wp.tid()
    width = wp.block_dim()
    n = wp.min(count[0], limit) * children
    for start in range(block * width, n, stride * width):
        i = start + lane
        keep = False
        if i < n:
            keep = ((int(mask[i // children]) >> (i % children)) & 1) != 0
        rank = wp.untile(wp.tile_scan_inclusive(wp.tile(int(keep))))
        if keep:
            lanes[start + rank - 1] = wp.uint8(lane)
        if lane == width - 1:
            totals[start // width] = rank


@wp.kernel(enable_backward=False)
def _prefix(
    count: wp.array[int],
    capacity: int,
    children: int,
    group_size: int,
    values: wp.array[int],
    offsets: wp.array[int],
    total: wp.array[int],
):
    _, lane = wp.tid()
    n = (wp.min(count[0], capacity) * children + group_size - 1) // group_size
    carry = wp.int32(0)
    for start in range(0, n, wp.block_dim()):
        i = start + lane
        v = wp.int32(0)
        if i < n:
            v = values[i]
        ranks = wp.tile_scan_inclusive(wp.tile(v))
        if i < n:
            offsets[i] = carry + wp.untile(ranks) - v
        carry += wp.tile_extract(ranks, wp.block_dim() - 1)
    if lane == 0:
        total[0] = carry


@wp.kernel(enable_backward=False)
def _emit(
    stride: int,
    count: wp.array[int],
    parents: wp.array[wp.vec3ui],
    size: int,
    children: int,
    width: int,
    lanes: wp.array[wp.uint8],
    totals: wp.array[int],
    offsets: wp.array[int],
    output: wp.array[wp.vec3ui],
):
    n = wp.min(count[0], parents.shape[0]) * children
    for t in range(wp.tid(), n, stride):
        block, lane = t // width, t % width
        dest = offsets[block] + lane
        if lane < totals[block] and dest < output.shape[0]:
            i = block * width + wp.int32(lanes[t])
            record = parents[i // children]
            xyz = wp.vec3us(_child(record, i, size))
            output[dest] = hydro.pack_hydro_voxel_record(xyz, wp.int32(record[2]))


def install(pipe, *, bake=False, native=False):
    """Install before graph capture. Reuse the stock counters, bounds and MC pass."""
    h = pipe.narrow_phase.hydroelastic_sdf
    assert h.paired_samples and h.pressure_func is hydro.linear_pressure
    device = h.device
    width = 1 if wp.get_device(device).is_cpu else BLOCK
    capacity = max(h.input_sizes[0], 8 * max(h.input_sizes[1:]))
    lanes = wp.empty(capacity, dtype=wp.uint8, device=device)
    totals = wp.empty((capacity + width - 1) // width, dtype=int, device=device)
    offsets = wp.empty_like(totals)
    if not native:
        select = _select_kernel(bake, True)
        voxel = select if bake else _select_kernel(False, False)
    grid = h.grid_size
    blocks = max(1, grid // BLOCK)
    if bake:
        slots, values = _cache(pipe.model, device)
    else:
        slots = wp.empty((0, 0), dtype=wp.vec3i, device=device)
        values = wp.empty(0, dtype=float, device=device)

    def prefix(count, limit, children, group, values, starts, result):
        wp.launch_tiled(
            _prefix,
            dim=(1,),
            inputs=[count, limit, children, group, values, starts, result],
            block_dim=512,
            device=device,
            record_tape=False,
        )

    def broad(sdf, pose, pairs, count):
        wp.launch(
            hydro.broadphase_collision_pairs_count,
            dim=h.max_num_shape_pairs,
            inputs=[pose, sdf, pairs, count, h.num_blocks_per_pair, h.normalized_shape_pairs],
            device=device,
            record_tape=False,
        )
        total, starts = h.block_broad_collide_count, h.block_start_prefix
        prefix(count, h.max_num_shape_pairs, 1, 1, h.num_blocks_per_pair, starts, total)
        buffers = h.max_num_blocks_broad, h.block_broad_collide_records
        wp.launch(
            hydro.broadphase_collision_pairs_scatter,
            dim=grid,
            inputs=[grid, total, starts, h.normalized_shape_pairs, count, sdf, *buffers],
            device=device,
            record_tape=False,
        )

    def refine(sdf, data, pose, inv, gap):
        shapes = h.normalized_shape_pairs, sdf, data, pose, inv, h.pressure_data, gap
        scratch = slots, values, lanes, totals
        cache = getattr(h, "patch_cache", None)
        if cache is not None:
            assert native
            cache.update(h, pose, inv)
        for level, size in enumerate((8, 4, 2, 1)):
            children = 1 if size == 8 else 8
            count = h.iso_buffer_counts[level]
            parents = h.iso_buffer_records[level]
            if native:
                # Preserve the exact compiled texture/transform arithmetic of Newton's count pass.
                mask = h.iso_subblock_idx_scratch[level]
                dim = hydro.HYDRO_COUNT_BLOCK_DIM
                count_grid = grid if size == 8 else max(dim, (grid // dim) * dim)
                inputs = [
                    count_grid,
                    count,
                    sdf,
                    data,
                    pose,
                    inv,
                    h.pressure_data,
                    parents,
                    shapes[0],
                    gap,
                    size,
                ]
                count_kernel = h.count_iso_voxel_children_integer_kernel
                if size == 8:
                    count_kernel = h.count_iso_voxels_block_integer_kernel
                    inputs.append(1)
                elif size == 1:
                    count_kernel = h.count_iso_voxel_children_kernel
                wp.launch(
                    count_kernel,
                    dim=count_grid,
                    inputs=[*inputs, h.input_sizes[level]],
                    outputs=[h.iso_buffer_num_scratch[level], mask],
                    block_dim=dim,
                    device=device,
                    record_tape=False,
                )
                if cache is not None:
                    cache.filter(level, count, parents, mask)
                kernel = _pack_masks
                work = [blocks, count, parents.shape[0], children, mask, lanes, totals]
            else:
                kernel = voxel if size == 1 else select
                work = [blocks, count, parents, *shapes, level, size, children, *scratch]
            wp.launch_tiled(
                kernel, dim=(blocks,), inputs=work, block_dim=BLOCK, device=device, record_tape=False
            )
            prefix(count, parents.shape[0], children, width, totals, offsets, h.iso_buffer_counts[level + 1])
            output = h.iso_buffer_records[level + 1]
            wp.launch(
                _emit,
                dim=grid,
                inputs=[grid, count, parents, size, children, width, lanes, totals, offsets, output],
                device=device,
                record_tape=False,
            )

    h._broadphase_sdfs = broad
    h._find_iso_voxels = refine
