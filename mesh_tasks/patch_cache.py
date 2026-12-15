"""Conservative, pose-guarded voxel masks for pairs of Bowl016 textures."""

import numpy as np
import warp as wp
from newton._src.geometry import sdf_hydroelastic as hydro
from newton._src.geometry import sdf_texture as tex

CAP = 0.0022


@wp.kernel(enable_backward=False)
def gather(textures: wp.array[tex.TextureSDFData], n: int, field: wp.array3d[float], invalid: wp.array[int]):
    z, y, x = wp.tid()
    sdf = textures[n]
    coarse = sdf.subgrid_start_slots[x >> 3, y >> 3, z >> 3] >= tex.SLOT_LINEAR
    p = wp.vec3(float(x) + 0.5, float(y) + 0.5, float(z) + 0.5)
    corners, _u, _v, _w = tex._read_cell_corners(sdf, p)
    for i in range(8):
        d = corners[i]
        if not wp.isfinite(d) or (coarse and d < CAP):
            wp.atomic_add(invalid, 0, 1)
        if d < CAP:
            wp.atomic_min(field, z + (i >> 2), y + ((i >> 1) & 1), x + (i & 1), d)


def read(textures, n):
    data = textures.numpy()[n]
    lo, hi, step = (data[k].astype(float) for k in ("sdf_box_lower", "sdf_box_upper", "voxel_size"))
    assert data["subgrid_size"] == 8
    np.testing.assert_allclose((hi - lo) / step, [192, 192, 112], rtol=1e-6)
    out = wp.full((113, 193, 193), CAP, dtype=float)
    invalid = wp.zeros(1, dtype=int)
    wp.launch(gather, (112, 192, 192), inputs=[textures, n, out, invalid])
    assert int(invalid.numpy()[0]) == 0
    a = out.numpy()
    assert a.min() > -CAP + 1.5e-5
    return a, lo, step


N8 = 24 * 24 * 14
STRIDE = 8192


@wp.func
def displacement(a: wp.transform, b: wp.transform):
    # For a unit rotation, the action on a point of radius R changes by at most 2R ||dq||.
    p = wp.transform_get_translation(a) - wp.transform_get_translation(b)
    q = wp.transform_get_rotation(a) - wp.transform_get_rotation(b)
    return wp.length(p) + 0.25 * wp.length(q)


@wp.kernel(enable_backward=False)
def choose(
    pairs: wp.array[wp.vec2i],
    blocks: wp.array[int],
    poses: wp.array[wp.transform],
    inverse: wp.array[wp.transform],
    last: wp.array[wp.transform],
    origin: wp.array[wp.transform],
    choice: wp.array[int],
    active: wp.array[int],
    eps: float,
):
    i = wp.tid()
    active[i] = -1
    if blocks[i] == 0:
        return
    a, b = pairs[i][0] - 53, pairs[i][1] - 53
    if a < 0 or b < 0:
        return
    key = a * 5 + b
    t = wp.transform_multiply(inverse[a + 53], poses[b + 53])
    # With two norms within 2 ppm of unit, radial roundoff accounts for < 3 um
    # of the 15 um field allowance at the monitored 90 mm radius.
    if wp.abs(wp.length(wp.transform_get_rotation(t)) - 1.0) > 2e-6:
        return
    if displacement(t, origin[key]) <= eps:
        active[i] = key
    elif displacement(t, last[key]) <= eps * 0.125:
        # At most one rebuild per step. All misses use the complete original traversal.
        wp.atomic_min(choice, 0, key)
    last[key] = t


@wp.kernel(enable_backward=False)
def begin(
    last: wp.array[wp.transform],
    origin: wp.array[wp.transform],
    choice: wp.array[int],
    bits: wp.array2d[int],
):
    key = choice[0]
    if key < 25:
        if wp.tid() == 0:
            origin[key] = last[key]
        for i in range(wp.tid(), bits.shape[1], STRIDE):
            bits[key, i] = 0


@wp.func
def lower(a: wp.array3d[float], p: wp.vec3, dx: wp.vec3):
    # The clamped lower field has slopes <= 1.01 per axis. Outside, Newton adds distance to the box.
    q = wp.min(wp.max(p, wp.vec3(0.0)), wp.vec3(192.0, 192.0, 112.0))
    x, y, z = wp.min(int(q[0]), 191), wp.min(int(q[1]), 191), wp.min(int(q[2]), 111)
    u, v, w = q[0] - float(x), q[1] - float(y), q[2] - float(z)
    a0 = wp.lerp(a[z, y, x], a[z, y, x + 1], u)
    a1 = wp.lerp(a[z, y + 1, x], a[z, y + 1, x + 1], u)
    b0 = wp.lerp(a[z + 1, y, x], a[z + 1, y, x + 1], u)
    b1 = wp.lerp(a[z + 1, y + 1, x], a[z + 1, y + 1, x + 1], u)
    return wp.lerp(wp.lerp(a0, a1, v), wp.lerp(b0, b1, v), w) + wp.length(wp.cw_mul(p - q, dx))


@wp.func
def index(x: int, y: int, z: int, shift: int):
    w = 192 >> shift
    start = wp.where(shift == 3, 0, wp.where(shift == 2, N8, 9 * N8))
    return start + (x >> shift) + w * ((y >> shift) + w * (z >> shift))


@wp.func
def child(x: int, y: int, z: int, bit: int):
    j = ((x >> bit) & 1) + 2 * ((y >> bit) & 1) + 4 * ((z >> bit) & 1)
    return 1 << j


@wp.kernel(enable_backward=False)
def build(
    corners: wp.array[wp.vec4],
    field: wp.array3d[float],
    lo: wp.vec3,
    step: wp.vec3,
    origin: wp.array[wp.transform],
    choice: wp.array[int],
    bits: wp.array2d[int],
    tol: float,
):
    key = choice[0]
    if key == 25:
        return
    t = origin[key]
    for i in range(wp.tid(), corners.shape[0], STRIDE):
        d = corners[i]
        idx = wp.vec3(d[0], d[1], d[2])
        p = wp.transform_point(t, lo + wp.cw_mul(step, idx))
        # A marching cubes face needs a corner with phi_A + phi_B <= 0.
        if lower(field, wp.cw_div(p - lo, step), step) + d[3] > tol:
            continue
        for offset in range(8):
            x = wp.clamp(int(d[0]) - (offset & 1), 0, 191)
            y = wp.clamp(int(d[1]) - ((offset >> 1) & 1), 0, 191)
            z = wp.clamp(int(d[2]) - ((offset >> 2) & 1), 0, 111)
            wp.atomic_or(bits, key, index(x, y, z, 3), child(x, y, z, 2))
            if bits.shape[1] > N8:
                wp.atomic_or(bits, key, index(x, y, z, 2), child(x, y, z, 1))
            if bits.shape[1] > 9 * N8:
                wp.atomic_or(bits, key, index(x, y, z, 1), child(x, y, z, 0))


@wp.kernel(enable_backward=False)
def prune(
    count: wp.array[int],
    parents: wp.array[wp.vec3ui],
    mask: wp.array[wp.uint8],
    active: wp.array[int],
    bits: wp.array2d[int],
    level: int,
):
    n = wp.min(count[0], parents.shape[0])
    for i in range(wp.tid(), n, STRIDE):
        if mask[i] == wp.uint8(0):
            continue
        record = parents[i]
        key = active[int(record[2])]
        if key >= 0:
            c = wp.vec3i(hydro.unpack_hydro_voxel_coords(record))
            j = index(c[0], c[1], c[2], wp.min(3, 4 - level))
            m = bits[key, j]
            if level > 0:
                mask[i] &= wp.uint8(m)
            elif m == 0:
                mask[i] = wp.uint8(0)


class Cache:
    def __init__(self, h, geometry, levels=2, eps=4e-05):
        a, lo, step = geometry
        assert max(np.max(abs(np.diff(a, axis=i))) / step[2 - i] for i in range(3)) < 1.01
        z, y, x = np.nonzero(a < CAP)
        pts = np.column_stack((x, y, z, a[z, y, x]))
        assert np.linalg.norm(lo + pts[:, :3] * step, axis=1).max() < 0.09
        self.source = (
            wp.array(pts.astype("f"), dtype=wp.vec4),
            wp.array(a.astype("f")),
            wp.vec3(*lo),
            wp.vec3(*step),
        )
        self.choice = wp.zeros(1, dtype=int)
        self.active = wp.zeros(h.max_num_shape_pairs, dtype=int)
        self.last, self.origin = (wp.zeros(25, dtype=wp.transform) for _ in range(2))
        self.bits = wp.zeros((25, (1, 9, 73)[levels - 1] * N8), dtype=int)
        self.levels = levels
        self.eps = eps

    def update(self, h, pose, inv):
        self.choice.fill_(25)
        state = [self.last, self.origin, self.choice]
        wp.launch(
            choose,
            h.max_num_shape_pairs,
            inputs=[
                h.normalized_shape_pairs,
                h.num_blocks_per_pair,
                pose,
                inv,
                *state,
                self.active,
                self.eps,
            ],
        )
        wp.launch(begin, STRIDE, inputs=[*state, self.bits])
        wp.launch(
            build,
            STRIDE,
            inputs=[*self.source, self.origin, self.choice, self.bits, self.eps * 1.75 + 0.000015],
        )

    def filter(self, level, count, parents, mask):
        if level <= self.levels:
            wp.launch(prune, STRIDE, inputs=[count, parents, mask, self.active, self.bits, level])


def install(pipe):
    m = pipe.model
    h = pipe.narrow_phase.hydroelastic_sdf
    if pipe._speculative_enabled or m.shape_count != 58:
        raise ValueError("Expected the Wuji hand pair, table and five bowls without speculative contact")
    ids = m._shape_sdf_index.numpy()[53:]
    if len(np.unique(ids)) != 1 or ids[0] < 0:
        raise ValueError("The five bowls must have the same SDF texture")
    if m.shape_gap.numpy()[53:].any() or m.shape_margin.numpy()[53:].any():
        raise ValueError("Expected zero gap and zero margin on all bowls")
    h.patch_cache = Cache(h, read(m._texture_sdf_data, int(ids[0])))
