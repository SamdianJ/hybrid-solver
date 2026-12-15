"""Compare Newton and ordered compaction on the same Wuji texture queries."""

import argparse
from itertools import combinations, product
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import newton as nt
import numpy as np
import warp as wp
from newton._src.geometry import _sdf_cache as cache
from newton._src.geometry import sdf_texture
from newton._src.sim.collide import write_contact

import hydro_cull
import run_bowls
from hydro_cull import hydro

ROOT = Path(__file__).resolve().parent


def texture(mesh, bowl):
    band = 0.003 if bowl else 0.002
    key = cache.hash_inputs(
        vertices=mesh.vertices,
        indices=mesh.indices.reshape(-1),
        is_solid=mesh.is_solid,
        narrow_band_range=(-band, band),
        target_voxel_size=None,
        max_resolution=192 if bowl else 64,
        margin=0.002,
        texture_format="uint16",
        sign_method_resolved="parity" if mesh.is_watertight else "winding",
        winding_threshold=0.5,
        scale=None,
    )
    data = cache.try_load_sparse_data(ROOT / "cache", key)
    assert data is not None, key
    return sdf_texture.create_sparse_sdf_textures(data, device=wp.get_device())


def faces(h, *args):
    h._generate_contacts(*args)
    r = h.contact_reduction.reducer
    n = int(r.contact_count.numpy()[0])
    assert n < r.capacity and r.ht_insert_failures.numpy()[0] == 0
    fields = (
        r.contact_fingerprints,
        r.shape_pairs,
        r.position_depth,
        r.normal,
        r.contact_area,
        r.contact_pressure,
    )
    out = np.column_stack([field.numpy()[1 : n + 1] for field in fields])
    # Atomic appends need not arrive in fingerprint order on CUDA.
    return out[np.argsort(out[:, 0])]


def aggregates(h):
    # The MC kernel accumulates all penetrating faces before its local pruning.
    r = h.contact_reduction.reducer
    slots = r.hashtable.active_slots.numpy()
    ids = np.sort(slots[: slots[-1]])
    terms = r.agg_force, r.agg_depth_volume, r.weighted_pos_sum, r.weight_sum
    return np.column_stack([ids, *(term.numpy()[ids] for term in terms)])


def serial_reference(h):
    # Warp CPU uses one thread per tile. Use Newton's serial sibling kernel
    # with two children per dimension in place of the eight-lane count.
    final = hydro.create_count_iso_voxels_block_kernel(hydro.linear_pressure, False, True)
    counts = h.iso_buffer_counts
    records = h.iso_buffer_records

    def refine(sdf, data, pose, inv, gap):
        shapes = sdf, data, pose, inv, h.pressure_data
        for i, size in enumerate((8, 4, 2, 1)):
            size_limit = h.input_sizes[i]
            nblock = 1 if i == 0 else 2
            num = h.iso_buffer_num_scratch[i]
            mask = h.iso_subblock_idx_scratch[i]
            starts = h.iso_buffer_prefix_scratch[i]
            parent = records[i], h.normalized_shape_pairs, gap, size
            wp.launch(
                h.count_iso_voxels_block_integer_kernel if size > 1 else final,
                h.grid_size,
                inputs=[h.grid_size, counts[i], *shapes, *parent, nblock, size_limit, num, mask],
            )
            hydro.scan_with_total(num, starts, counts[i], counts[i + 1], scratch=h.iso_scan_scratch[i])
            output = h.iso_max_dims[i], records[i + 1]
            wp.launch(
                hydro.scatter_iso_subblock,
                h.grid_size,
                inputs=[h.grid_size, counts[i], starts, mask, records[i], size, size_limit, *output],
            )

    return refine


def check_blocks():
    # CPU tile width is one. Feed the same prefix and scatter kernels a
    # synthetic 256-lane layout with empty, full, and partial blocks.
    width = hydro_cull.BLOCK
    n = 16391
    i = np.arange(8 * n)
    selected = np.flatnonzero((i >= width) & ((i < 2 * width) | (i % 5 < 3)))
    block = selected // width
    totals = np.bincount(block)
    rank = np.arange(len(selected)) - (np.cumsum(totals) - totals)[block]
    lanes = np.zeros(len(i), np.uint8)
    lanes[block * width + rank] = selected % width
    parents = np.zeros((n, 3), np.uint32)
    parents[:, 2] = np.arange(n)
    # Deliberately limit both the parent reads and child writes.
    count = wp.array([n + 1], dtype=int)
    counts = wp.array(totals, dtype=int)
    offsets = wp.empty_like(counts)
    total = wp.empty(1, dtype=int)
    wp.launch_tiled(
        hydro_cull._prefix, dim=(1,), inputs=[count, n, 8, width, counts, offsets, total], block_dim=512
    )
    output = wp.empty(len(selected) - 1, dtype=wp.vec3ui)
    args = 32768, count, wp.array(parents, dtype=wp.vec3ui), 1, 8, width, wp.array(lanes, dtype=wp.uint8)
    wp.launch(hydro_cull._emit, 32768, inputs=[*args, counts, offsets, output])
    expected = np.c_[(selected & 1) + ((selected & 2) << 15), (selected >> 2) & 1, selected >> 3]
    assert total.numpy()[0] == len(selected)
    np.testing.assert_array_equal(output.numpy(), expected[:-1])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--compare-fused", action="store_true", help="Check the experimental texture kernels")
    args = parser.parse_args()
    wp.config.log_level = wp.LOG_WARNING
    wp.init()
    wp.set_device(args.device)
    check_blocks()
    with np.load(ROOT / "results/rt/both10/bowls/hydro/3/hydro.npz") as trace:
        # Read the builder's mesh order before CUDA-specific model finalization.
        with (
            patch.object(nt.Mesh, "build_sdf", return_value=None),
            patch.object(nt.ModelBuilder, "finalize", lambda b: b),
        ):
            m, _ = run_bowls.build(run_bowls.scene(), "sdf", trace["joint"][0, :57], trace["stations"])
        bodies = trace["body"][:, m.shape_body]
    assert not any(m.shape_gap) and not any(m.shape_margin)
    assert all(list(t) == [0, 0, 0, 0, 0, 0, 1] for i, t in enumerate(m.shape_transform) if i != 52)
    textures = [texture(m.shape_source[i], i == 53) for i in [*range(52), 53]]
    sdf = wp.array([t[0] for t in textures[:52] + [textures[-1]] * 6], dtype=hydro.TextureSDFData)
    kh = wp.full(58, 2.0e11, dtype=float)
    h = hydro.HydroelasticSDF(270, 240000, 2000, kh, 58, device=wp.get_device(), writer_func=write_contact)
    h.grid_size = 32768
    broad = h._broadphase_sdfs
    reference = serial_reference(h) if wp.get_device().is_cpu else h._find_iso_voxels
    model = SimpleNamespace(
        _texture_sdf_data=wp.array([t[0] for t in textures], dtype=hydro.TextureSDFData),
        _texture_sdf_coarse_textures=[t[1] for t in textures],
        _shape_sdf_index=wp.array([*range(52), -1, *[52] * 5], dtype=int),
    )
    pipe = SimpleNamespace(model=model, narrow_phase=SimpleNamespace(hydroelastic_sdf=h))
    variants = {}
    if wp.get_device().is_cuda:
        hydro_cull.install(pipe, native=True)
        variants["native"] = h._find_iso_voxels
    if wp.get_device().is_cpu or args.compare_fused:
        for bake in (False, True):
            hydro_cull.install(pipe, bake=bake)
            variants["baked" if bake else "ordered"] = h._find_iso_voxels
    gap = wp.zeros(58, dtype=float)
    data = wp.zeros(58, dtype=wp.vec4)
    inv = wp.empty(58, dtype=wp.transform)
    # Include all ten bowl pairs and all 260 hand/bowl pairs. No distance gate.
    pairs = [*combinations(range(53, 58), 2), *product(range(52), range(53, 58))]
    pair_buffers = wp.array(pairs, dtype=wp.vec2i), wp.array([len(pairs)], dtype=int)
    counts = h.iso_buffer_counts
    records = h.iso_buffer_records
    n_faces = 0
    for idx in (0, 600, 1086, 1110, 1720, 2300, 3505, 4140, 4690, 4705, 4920):
        q = bodies[idx]
        pose = wp.array(q, dtype=wp.transform)
        wp.launch(hydro.cache_shape_transform_inverse_kernel, 58, inputs=[pose, inv])
        broad(sdf, pose, *pair_buffers)
        inputs = sdf, data, pose, inv, gap
        reference(*inputs)
        refs = [r.numpy()[: c.numpy()[0]].copy() for r, c in zip(records, counts)]
        assert all(len(r) < p.shape[0] for r, p in zip(refs, records))
        expected = faces(h, *inputs)
        if wp.get_device().is_cpu:
            sums = aggregates(h)
        n_faces += len(expected)
        for name, refine in variants.items():
            for r in records:
                r.zero_()
            h._broadphase_sdfs(sdf, pose, *pair_buffers)
            refine(*inputs)
            for lev, (r, c, ref) in enumerate(zip(records, counts, refs)):
                np.testing.assert_array_equal(
                    r.numpy()[: c.numpy()[0]], ref, err_msg=f"{name} frame {idx} level {lev}"
                )
            np.testing.assert_array_equal(faces(h, *inputs), expected)
            if wp.get_device().is_cpu:
                np.testing.assert_array_equal(aggregates(h), sums)
        print(idx, [len(r) for r in refs], len(expected), flush=True)
    assert n_faces > 0
    print("All records and", n_faces, "faces match.")


if __name__ == "__main__":
    main()
