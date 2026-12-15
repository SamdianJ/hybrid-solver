"""Merge Hydroelastic points of the same shape pair before MJWarp conversion."""

from copy import copy

import warp as wp

# This scene has 52 hand shapes, table 52 and bowls 53..57.
SECTORS = 12
BINS = 58 * 5 * 2 * SECTORS * 3


@wp.kernel
def group(
    count: wp.array[int],
    shape0: wp.array[int],
    shape1: wp.array[int],
    bodies: wp.array[int],
    poses: wp.array[wp.transform],
    point0: wp.array[wp.vec3],
    point1: wp.array[wp.vec3],
    normals: wp.array[wp.vec3],
    stiffness: wp.array[float],
    keys: wp.array[int],
    mask: wp.array[int],
    forces: wp.array[wp.vec3],
    centers: wp.array[wp.vec3],
    weights: wp.array[float],
    spring: wp.array[float],
):
    i = wp.tid()
    if i >= count[0]:
        return
    a, b = shape0[i], shape1[i]
    mask[i] = a
    keys[i] = -1
    k = stiffness[i]
    if k <= 0.0 or a == 52 or b == 52 or wp.max(a, b) < 53:
        return
    p = wp.transform_point(poses[bodies[a]], point0[i])
    q = wp.transform_point(poses[bodies[b]], point1[i])
    n = normals[i]
    depth = wp.dot(p - q, n)
    if depth <= 0.0:
        return
    # Partition the rim in bowl coordinates, keeping opposite normal slopes separate.
    local = wp.where(a > b, point0[i], point1[i])
    sector = int((wp.atan2(local[1], local[0]) + wp.pi) * float(SECTORS) / (2.0 * wp.pi)) % SECTORS
    slope = int(n[2] > -0.55) + int(n[2] > 0.55)
    pair = (wp.min(a, b) * 5 + wp.max(a, b) - 53) * 2 + int(a > b)
    key = (pair * SECTORS + sector) * 3 + slope
    w = k * depth
    keys[i] = key
    if wp.atomic_add(weights, key, w) > 0.0:
        mask[i] = -1
    wp.atomic_add(forces, key, w * n)
    wp.atomic_add(centers, key, (0.5 * w) * (p + q))
    wp.atomic_add(spring, key, k)


@wp.kernel
def merge(
    count: wp.array[int],
    shape0: wp.array[int],
    shape1: wp.array[int],
    bodies: wp.array[int],
    poses: wp.array[wp.transform],
    point0: wp.array[wp.vec3],
    point1: wp.array[wp.vec3],
    normals: wp.array[wp.vec3],
    stiffness: wp.array[float],
    keys: wp.array[int],
    mask: wp.array[int],
    forces: wp.array[wp.vec3],
    centers: wp.array[wp.vec3],
    weights: wp.array[float],
    spring: wp.array[float],
):
    i = wp.tid()
    if i >= count[0]:
        return
    key = keys[i]
    if key < 0:
        return
    # Do not collapse a patch with mutually cancelling normals.
    if wp.length(forces[key]) < 0.95 * weights[key]:
        mask[i] = shape0[i]
        return
    if mask[i] < 0 or stiffness[i] == spring[key]:
        return
    center = centers[key] / weights[key]
    delta = 0.5 * forces[key] / spring[key]
    point0[i] = wp.transform_point(wp.transform_inverse(poses[bodies[shape0[i]]]), center + delta)
    point1[i] = wp.transform_point(wp.transform_inverse(poses[bodies[shape1[i]]]), center - delta)
    normals[i] = wp.normalize(forces[key])
    stiffness[i] = spring[key]


def reduced_conversion(convert):
    keys, mask = [wp.empty(768, dtype=int) for _ in range(2)]
    sums = [wp.empty(BINS, dtype=t) for t in (wp.vec3, wp.vec3, float, float)]

    def wrapped(engine, model, state, contacts):
        assert model.shape_count == 58 and contacts.rigid_contact_max == 768
        for buf in sums:
            buf.zero_()
        args = [
            contacts.rigid_contact_count,
            contacts.rigid_contact_shape0,
            contacts.rigid_contact_shape1,
            model.shape_body,
            state.body_q,
            contacts.rigid_contact_point0,
            contacts.rigid_contact_point1,
            contacts.rigid_contact_normal,
            contacts.rigid_contact_stiffness,
            keys,
            mask,
            *sums,
        ]
        wp.launch(group, 768, inputs=args)
        wp.launch(merge, 768, inputs=args)
        # The converter skips -1. Preserve original pair IDs for the task's touch diagnostics.
        selected = copy(contacts)
        selected.rigid_contact_shape0 = mask
        convert(engine, model, state, selected)

    return wrapped
