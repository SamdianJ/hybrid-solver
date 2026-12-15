"""Conservative separating-face prefilter for the convex M20 and Bowl016 scenes."""

import numpy as np
import warp as wp
from scipy.spatial import ConvexHull


@wp.func
def separated(
    a: int,
    b: int,
    transforms: wp.array[wp.transform],
    vertices: wp.array2d[wp.vec3],
    planes: wp.array2d[wp.vec4],
    sizes: wp.array[wp.vec2i],
    tolerance: float,
    start: int,
    step: int,
):
    # B's vertices must all lie strictly outside the same supporting plane of A.
    rel = wp.transform_inverse(transforms[a]) * transforms[b]
    t, q = wp.transform_get_translation(rel), wp.transform_get_rotation(rel)
    for i in range(start, sizes[a][1], step):
        plane = planes[a, i]
        n = wp.vec3(plane[0], plane[1], plane[2])
        local = wp.quat_rotate_inv(q, n)
        limit = plane[3] + tolerance - wp.dot(n, t)
        outside = bool(True)  # noqa: UP018 - mutable Warp loop variable
        for j in range(sizes[b][0]):
            if wp.dot(local, vertices[b, j]) <= limit:
                outside = False
                break
        if outside:
            return True
    return False


@wp.kernel(enable_backward=False)
def filter_pairs(
    pairs: wp.array[wp.vec2i],
    count: wp.array[int],
    transforms: wp.array[wp.transform],
    vertices: wp.array2d[wp.vec3],
    planes: wp.array2d[wp.vec4],
    sizes: wp.array[wp.vec2i],
    gap: wp.array[float],
    margin: wp.array[float],
    first_bolt: int,
    first_nut: int,
    stride: int,
):
    for i in range(wp.tid(), wp.min(count[0], pairs.shape[0]), stride):
        pair = pairs[i]
        a, b = wp.max(pair[0], pair[1]), wp.min(pair[0], pair[1])
        if b < first_bolt or b >= first_nut or a < first_nut:
            continue
        # Newton collision_convex inflates by 100 um for these zero-margin parts.
        # Keep the entire MPR search shell plus its 10 um convergence tolerance.
        tol = gap[a] + gap[b] + margin[a] + margin[b] + 1.1e-4
        if separated(a, b, transforms, vertices, planes, sizes, tol, 0, 1) or separated(
            b, a, transforms, vertices, planes, sizes, tol, 0, 1
        ):
            # Newton primitive routing explicitly skips invalid pairs.
            pairs[i] = wp.vec2i(-1, -1)


@wp.kernel(enable_backward=False)
def filter_planes(
    pairs: wp.array[wp.vec2i],
    count: wp.array[int],
    transforms: wp.array[wp.transform],
    vertices: wp.array2d[wp.vec3],
    planes: wp.array2d[wp.vec4],
    sizes: wp.array[wp.vec2i],
    gap: wp.array[float],
    margin: wp.array[float],
    first_piece: int,
    stride: int,
):
    block, lane = wp.tid()
    for i in range(block, wp.min(count[0], pairs.shape[0]), stride):
        pair = pairs[i]
        a, b = wp.max(pair[0], pair[1]), wp.min(pair[0], pair[1])
        if b < 0 or a < first_piece:
            continue
        hand = b < first_piece
        if sizes[b][1] == 0:
            continue
        tol = gap[a] + gap[b] + margin[a] + margin[b] + 1.1e-4
        # One warp tests 32 finger planes, or 16 planes in each workpiece frame.
        # On CPU Warp uses a single lane, which walks all the planes.
        rejected = int(0)  # noqa: UP018, RUF046 - mutable Warp loop variable
        for j in range(lane, 32, wp.block_dim()):
            u, v, k = b, a, j
            if not hand and j >= 16:
                u, v, k = a, b, j - 16
            if separated(u, v, transforms, vertices, planes, sizes, tol, k, 32):
                rejected = 1
        drop = wp.tile_max(wp.tile(rejected))[0]
        if lane == 0 and drop > 0:
            pairs[i] = wp.vec2i(-1, -1)


def support_arrays(meshes, first, device, fingers=()):
    size = first + len(meshes)
    vertices = np.zeros((size, max(map(len, meshes)), 3), "f")
    planes = np.zeros((size, 32 if fingers else 16, 4), "f")
    sizes = np.zeros((size, 2), "i")
    if fingers:
        # Fibonacci sphere. Exact support values give an outer approximation
        # without evaluating thousands of fingertip vertices each step.
        k = np.arange(32) + 0.5
        z = 1.0 - 2.0 * k / 32
        a = np.pi * (np.sqrt(5.0) - 1.0) * k
        r = np.sqrt(1.0 - z * z)
        dirs = np.c_[np.cos(a) * r, np.sin(a) * r, z]
        for i, finger in enumerate(fingers):
            planes[i, :, :3] = dirs
            planes[i, :, 3] = (dirs @ finger.T).max(axis=1)
            sizes[i, 1] = len(dirs)
    for i, v in enumerate(meshes, first):
        hull = ConvexHull(v)
        tri = v[hull.simplices]
        areas = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
        normals = hull.equations[np.argsort(-areas), :3]
        _, ids = np.unique(normals.round(4), axis=0, return_index=True)
        n = normals[np.sort(ids)[:16]]
        # Computing supports over every vertex is conservative even for rounded planes.
        vertices[i, : len(v)] = v
        planes[i, : len(n), :3] = n
        planes[i, : len(n), 3] = (n @ v.T).max(axis=1)
        sizes[i] = (len(v), len(n))
    return [
        wp.array(x, dtype=t, device=device)
        for x, t in [(vertices, wp.vec3), (planes, wp.vec4), (sizes, wp.vec2i)]
    ]


def install(pipe, *, tiled=False):
    """Install once after creating the Newton collision pipeline and before graph capture."""
    model = pipe.model
    bodies = model.shape_body.numpy()
    if model.joint_dof_count == 87:
        # Two Wuji hands, tabletop, then the convex pieces of all five bowls.
        assert tiled and bodies[52] == -1 and np.unique(bodies[53:]).size == 5
        finger_count, first_piece = 52, 53
    else:
        first_nut = int(np.flatnonzero(bodies == model.body_count - 1)[0])
        first_piece = first_nut - (model.shape_count - first_nut)
        assert (bodies[first_piece:first_nut] == -1).all()
        assert (bodies[first_nut:] == model.body_count - 1).all()
        finger_count = 26
    scales = model.shape_scale.numpy()
    meshes = [
        np.asarray(m.vertices) * scales[i]
        for i, m in enumerate(model.shape_source[first_piece:], first_piece)
    ]
    fingers = []
    if tiled:
        assert first_piece in (finger_count, finger_count + 1)
        fingers = [m.vertices * scales[i] for i, m in enumerate(model.shape_source[:finger_count])]
    if model.joint_dof_count == 87:
        # For 36 of 176 thin bowl pieces the AABB center used to seed MPR lies
        # outside the hull. Enclose that seed in the *filter only*, so skipping
        # a pair cannot remove the native solver's near contacts there.
        centers = 0.5 * (model.shape_collision_aabb_lower.numpy() + model.shape_collision_aabb_upper.numpy())
        meshes = [np.vstack((v, centers[i])) for i, v in enumerate(meshes, first_piece)]
        fingers = [np.vstack((v, centers[i])) for i, v in enumerate(fingers)]
    support = support_arrays(meshes, first_piece, model.device, fingers)
    layout = [first_piece] if tiled else [first_piece, first_nut]
    original = pipe.narrow_phase.launch_custom_write
    stride = 1024

    def filtered(**kw):
        launch = wp.launch_tiled if tiled else wp.launch
        launch(
            filter_planes if tiled else filter_pairs,
            dim=stride,
            inputs=[
                kw["candidate_pair"],
                kw["candidate_pair_count"],
                kw["shape_transform"],
                *support,
                kw["shape_gap"],
                model.shape_margin,
                *layout,
                stride,
            ],
            device=model.device,
            block_dim=32 if tiled else 256,
        )
        original(**kw)

    pipe.narrow_phase.launch_custom_write = filtered
