"""Velocity-aware Hydroelastic patches for the G1 + Wuji five-bowl scene."""

from copy import copy

import warp as wp

# Hand shapes 0..51, table 52, bowls 53..57. Separate both contact orders.
HAND_BINS = 52 * 5 * 2 * 3 * 4
BINS = HAND_BINS + 5 * 5 * 2 * 3 * 12


@wp.struct
class Points:
    a: wp.array[int]
    p: wp.array[wp.vec3]
    q: wp.array[wp.vec3]
    n: wp.array[wp.vec3]
    k: wp.array[float]


@wp.func
def point_velocity(twist: wp.spatial_vector, offset: wp.vec3):
    return wp.spatial_top(twist) + wp.cross(wp.spatial_bottom(twist), offset)


@wp.func
def rim_speed(twist: wp.spatial_vector):
    return wp.length(wp.spatial_top(twist)) + 0.07 * wp.length(wp.spatial_bottom(twist))


@wp.func
def pack(v: wp.vec3, w: float):
    return wp.vec4(v[0], v[1], v[2], w)


@wp.kernel(enable_backward=False)
def group(
    count: wp.array[int],
    generation: wp.array[int],
    previous: wp.array[int],
    src: Points,
    other: wp.array[int],
    bodies: wp.array[int],
    com: wp.array[wp.vec3],
    poses: wp.array[wp.transform],
    twists: wp.array[wp.spatial_vector],
    keep_fingers: bool,
    keys: wp.array[int],
    sums: wp.array2d[wp.vec4],
    dst: Points,
):
    i = wp.tid()
    if i >= count[0]:
        return
    if generation[0] == previous[0]:
        keys[i] = -2
        return
    a, b = src.a[i], other[i]
    k, n = src.k[i], src.n[i]
    keys[i] = -1
    dst.a[i] = a
    dst.p[i] = src.p[i]
    dst.q[i] = src.q[i]
    dst.k[i] = k
    dst.n[i] = n
    lo, hi = wp.min(a, b), wp.max(a, b)
    if lo < 0 or lo == 52 or hi < 53 or k <= 0.0 or (keep_fingers and lo < 52):
        return
    ia, ib = bodies[a], bodies[b]
    va, vb = twists[ia], twists[ib]
    if lo >= 53 and wp.max(rim_speed(va), rim_speed(vb)) > 0.006:
        # An impact can propagate through the entire stack in one solve.
        wp.atomic_add(sums, BINS, 0, wp.vec4(1.0, 0.0, 0.0, 0.0))
        return
    p = wp.transform_point(poses[ia], src.p[i])
    q = wp.transform_point(poses[ib], src.q[i])
    depth = wp.dot(p - q, n)
    if depth <= 0.0:
        return
    center = 0.5 * (p + q)
    local = wp.where(a > b, src.p[i], src.q[i])
    slope = int(n[2] > -0.55) + int(n[2] > 0.55)
    pair = (lo * 5 + hi - 53) * 2 + int(a > b)
    if lo < 52:
        # Finger and bowl may travel rapidly together. Protect local slip and acquisition.
        u = point_velocity(va, center - wp.transform_point(poses[ia], com[ia]))
        v = point_velocity(vb, center - wp.transform_point(poses[ib], com[ib]))
        if wp.length(u - v) > 0.012:
            return
        sector = 2 * int(local[0] > 0.0) + int(local[1] > 0.0)
        key = (pair * 3 + slope) * 4 + sector
    else:
        sector = int((wp.atan2(local[1], local[0]) + wp.pi) * (6.0 / wp.pi)) % 12
        key = HAND_BINS + ((pair - 53 * 5 * 2) * 3 + slope) * 12 + sector
    w = k * depth
    f = w * n
    keys[i] = key
    old = wp.atomic_add(sums, key, 0, pack(w * center, w))
    if old[3] > 0.0:
        dst.a[i] = -1
    wp.atomic_add(sums, key, 1, pack(f, k))
    wp.atomic_add(sums, key, 2, pack(wp.cross(center, f), 1.0))


@wp.func
def xyz(v: wp.vec4):
    return wp.vec3(v[0], v[1], v[2])


@wp.kernel(enable_backward=False)
def merge(
    count: wp.array[int],
    generation: wp.array[int],
    previous: wp.array[int],
    src: Points,
    other: wp.array[int],
    bodies: wp.array[int],
    poses: wp.array[wp.transform],
    keys: wp.array[int],
    sums: wp.array2d[wp.vec4],
    dst: Points,
):
    i = wp.tid()
    if i == 0:
        previous[0] = generation[0]
    if i >= count[0] or keys[i] < 0:
        return
    key = keys[i]
    center_w, force_k, moment_n = sums[key, 0], sums[key, 1], sums[key, 2]
    if moment_n[3] == 1.0:
        return
    force = xyz(force_k)
    if sums[BINS, 0][0] > 0.0 or wp.length(force) < 0.98 * center_w[3]:
        dst.a[i] = src.a[i]
        return
    if dst.a[i] < 0:
        return
    center = xyz(center_w) / center_w[3]
    # Align the resultant with the original moment perpendicular to the force.
    residual = xyz(moment_n) - wp.cross(center, force)
    center += wp.cross(force, residual) / wp.dot(force, force)
    delta = 0.5 * force / force_k[3]
    dst.p[i] = wp.transform_point(wp.transform_inverse(poses[bodies[src.a[i]]]), center + delta)
    dst.q[i] = wp.transform_point(wp.transform_inverse(poses[bodies[other[i]]]), center - delta)
    dst.n[i] = wp.normalize(force)
    dst.k[i] = force_k[3]


def points(c):
    out = Points()
    out.a, out.p, out.q = c.rigid_contact_shape0, c.rigid_contact_point0, c.rigid_contact_point1
    out.n, out.k = c.rigid_contact_normal, c.rigid_contact_stiffness
    return out


def reduced_conversion(convert, capacity=768, *, keep_fingers=False):
    """Create one wrapper per contacts buffer, including both halves of a captured step."""
    previous = wp.full(1, -1, dtype=int)
    sums = wp.empty((BINS + 1, 3), dtype=wp.vec4)
    # Allocate before capture so the timing and regular graphs can share buffers.
    keys = wp.empty(capacity, dtype=int)
    fields = {
        "shape0": wp.empty(capacity, dtype=int),
        "point0": wp.empty(capacity, dtype=wp.vec3),
        "point1": wp.empty(capacity, dtype=wp.vec3),
        "normal": wp.empty(capacity, dtype=wp.vec3),
        "stiffness": wp.empty(capacity, dtype=float),
    }
    selected = None

    def reuse(engine, model, state, contacts):
        assert selected.contact_generation is contacts.contact_generation
        convert(engine, model, state, selected)

    def wrapped(engine, model, state, contacts):
        nonlocal selected
        assert model.shape_count == 58
        size = contacts.rigid_contact_max
        assert size <= capacity
        if selected is None:
            selected = copy(contacts)
            for field, buf in fields.items():
                setattr(selected, "rigid_contact_" + field, buf[:size])
        args = [
            contacts.rigid_contact_count,
            contacts.contact_generation,
            previous,
            points(contacts),
            contacts.rigid_contact_shape1,
            model.shape_body,
        ]
        tail = [keys, sums, points(selected)]
        sums.zero_()
        wp.launch(group, size, inputs=[*args, model.body_com, state.body_q, state.body_qd, keep_fingers, *tail])
        wp.launch(merge, size, inputs=[*args, state.body_q, *tail])
        reuse(engine, model, state, contacts)

    wrapped.reuse = reuse
    return wrapped
