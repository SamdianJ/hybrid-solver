"""Bake the elimination order, never the numerical values of the moving mass matrix."""

from contextlib import contextmanager
from unittest.mock import patch

import numpy as np
import warp as wp
from mujoco_warp._src import forward, smooth, types


@wp.func_native(
    r"""
    constexpr int width = WP_TILE_BLOCK_DIM;
    #ifdef __CUDA_ARCH__
    __shared__
    #endif
    float A[768], b[96];
    for (int i = lane; i < mass.shape[0]; i += width) A[i] = wp::index(mass,i);
    for (int i = lane; i < rhs.shape[0]; i += width) b[i] = wp::index(rhs,i);
    WP_TILE_SYNC();
    if (implicit) {
        for (int i = lane; i < rhs.shape[0]; i += width)
            A[wp::index(adr,i+1)-1] += dt*wp::index(damping,i);
        WP_TILE_SYNC();
    }
    // Equal-depth pivots live on separate branches. Only ancestor writes overlap.
    for (int d = levels.shape[0]-2; d > 0; --d) {
        int start = wp::index(levels,d), count = wp::index(levels,d+1)-start;
        for (int t = lane; t < count*d; t += width) {
            int k = wp::index(order,start+t/d), j = t%d;
            int off = wp::index(adr,k), i = wp::index(col,off+j);
            float f = A[off+j]/A[off+d];
            if (f == 0.0f) continue;
            auto sub = [](float *p, float v) {
                #ifdef __CUDA_ARCH__
                atomicAdd(p,-v);
                #else
                *p -= v;
                #endif
            };
            sub(&b[i], f*b[k]);
            for (int c = 0; c <= j; ++c) sub(&A[wp::index(adr,i)+c], f*A[off+c]);
        }
        WP_TILE_SYNC();
    }
    for (int d = 0; d < levels.shape[0]-1; ++d) {
        for (int j = wp::index(levels,d)+lane; j < wp::index(levels,d+1); j += width) {
            int k = wp::index(order,j), off = wp::index(adr,k);
            float v = b[k];
            for (int i = 0; i < d; ++i) v -= A[off+i]*b[wp::index(col,off+i)];
            b[k] = v/A[off+d];
            wp::index(out,k) = b[k];
        }
        WP_TILE_SYNC();
    }
    """
)
def _solve(
    mass: wp.array[float],
    rhs: wp.array[float],
    out: wp.array[float],
    adr: wp.array[int],
    col: wp.array[int],
    order: wp.array[int],
    levels: wp.array[int],
    damping: wp.array[float],
    dt: float,
    implicit: bool,
    lane: int,
): ...


@wp.kernel(enable_backward=False, grid_stride=False)
def _inverse(
    mass: wp.array2d[float],
    rhs: wp.array2d[float],
    out: wp.array2d[float],
    adr: wp.array[int],
    col: wp.array[int],
    order: wp.array[int],
    levels: wp.array[int],
    damping: wp.array[float],
    dt: wp.array[float],
    implicit: bool,
):
    _, lane = wp.tid()
    _solve(mass[0], rhs[0], out[0], adr, col, order, levels, damping, dt[0], implicit, lane)


@wp.kernel(enable_backward=False, grid_stride=False)
def _project(
    inv_t: wp.array2d[float],
    rhs: wp.array2d[float],
    out: wp.array2d[float],
):
    j, i = wp.tid()
    v = wp.float32(0.0)
    for k in range(i, rhs.shape[1], wp.block_dim()):
        v += inv_t[k, j] * rhs[0, k]
    z = wp.tile_sum(wp.tile(v))
    if i == 0:
        out[0, j] = z[0]


@wp.kernel(enable_backward=False, grid_stride=False)
def _prepare(
    m: wp.array2d[float],
    rhs: wp.array2d[float],
    x: wp.array2d[float],
    adr: wp.array[int],
    col: wp.array[int],
    order: wp.array[int],
    levels: wp.array[int],
    damping: wp.array[float],
    dt: wp.array[float],
    eye: wp.array2d[float],
    inv_t: wp.array2d[float],
    free_blocks: int,
):
    block, lane = wp.tid()
    if block < free_blocks:
        _solve(m[0], rhs[0], x[0], adr, col, order, levels, damping, dt[0], False, lane)
    else:
        k = block - free_blocks
        _solve(m[0], eye[k], inv_t[k], adr, col, order, levels, damping, dt[0], True, lane)


def prepare(m, d, inertia, early, *, free):
    # The prediction graph has no free solve. Both graphs still need a fresh damped inverse.
    assert d.nworld == 1 and d.M.shape == (1, len(inertia[1]))
    wp.launch_tiled(
        _prepare,
        dim=m.nv + int(free),
        inputs=[d.M, d.qfrc_smooth, d.qacc_smooth, *inertia, m.opt.timestep, *early, int(free)],
        block_dim=128,
    )


def workspace(inertia):
    # Both arrays are referenced by the captured graph across control ticks.
    device = inertia[0].device
    eye = wp.array(np.eye(len(inertia[-1]), dtype="f"), device=device)
    return eye, wp.empty_like(eye)


def plan(adr, col, damping, device):
    n = len(damping)
    if not 0 < n <= 96 or len(col) > 768 or len(adr) != n or adr[0] != 0:
        raise ValueError("Tree solve requires up to 96 DOFs and 768 stored inertia entries")
    adr = np.append(adr, len(col)).astype("i")
    depth = np.diff(adr) - 1
    for i in range(n):
        path = col[adr[i] : adr[i + 1]]
        assert len(path) and path[-1] == i
        if len(path) > 1:
            parent = path[-2]
            assert 0 <= parent < i and np.array_equal(path[:-1], col[adr[parent] : adr[parent + 1]])
    levels = np.r_[0, np.bincount(depth).cumsum()]
    arrays = (adr, col, np.argsort(depth, kind="stable"), levels)
    return [wp.array(a.astype("i"), device=device) for a in arrays] + [
        wp.array(damping.astype("f"), device=device)
    ]


def setup(m):
    # A single joint servo with constant gain and linear damping per actuated hinge.
    assert m.opt.integrator == types.IntegratorType.IMPLICITFAST and m.opt.solver == types.SolverType.NEWTON
    assert not m.opt.disableflags & (types.DisableBit.DAMPER | types.DisableBit.ACTUATION)
    assert not (m.ntendon or m.has_fluid or m.na or m.sensor_rne_postconstraint or m.neq)
    assert (m.actuator_trntype.numpy() == types.TrnType.JOINT).all()
    assert (m.actuator_dyntype.numpy() == types.DynType.NONE).all()
    assert (m.actuator_gaintype.numpy() == types.GainType.FIXED).all()
    assert (m.actuator_biastype.numpy() == types.BiasType.AFFINE).all()
    assert not m.actuator_forcelimited.numpy().any() and not m.dof_dampingpoly.numpy().any()
    joint = m.actuator_trnid.numpy()[:, 0]
    assert np.unique(joint).size == m.nu and (m.jnt_type.numpy()[joint] == types.JointType.HINGE).all()
    np.testing.assert_array_equal(m.actuator_gear.numpy()[0, :, 0], 1.0)
    damping = m.dof_damping.numpy()[0].copy()
    damping[m.jnt_dofadr.numpy()[joint]] -= m.actuator_biasprm.numpy()[0, :, 2]
    return plan(m.M_rowadr.numpy(), m.M_colind.numpy(), damping, m.M_rowadr.device)


@wp.func_native(
    r"""
    constexpr int width = WP_TILE_BLOCK_DIM;
    #ifdef __CUDA_ARCH__
    __shared__
    #endif
    float x[960];
    for (int i = lane; i < values.shape[0]; i += width) x[i] = wp::index(values,i);
    WP_TILE_SYNC();
    for (int l = levels.shape[0]-2; l >= 0; --l) {
        int first = wp::index(levels,l), n = wp::index(levels,l+1)-first;
        for (int t = lane; t < n*dim; t += width) {
            int child = wp::index(order,first+t/dim), parent = wp::index(parents,child);
            if (child == 0 || (skip_root && parent == 0)) continue;
            float v = x[child*dim+t%dim];
            #ifdef __CUDA_ARCH__
            atomicAdd(&x[parent*dim+t%dim],v);
            #else
            x[parent*dim+t%dim] += v;
            #endif
        }
        WP_TILE_SYNC();
    }
    for (int i = lane; i < values.shape[0]; i += width) wp::index(values,i) = x[i];
    """
)
def _accumulate(
    values: wp.array[float],
    parents: wp.array[int],
    order: wp.array[int],
    levels: wp.array[int],
    dim: int,
    skip_root: bool,
    lane: int,
): ...


@wp.kernel(enable_backward=False, grid_stride=False)
def _reduce(
    values: wp.array[float],
    parents: wp.array[int],
    order: wp.array[int],
    levels: wp.array[int],
    dim: int,
    skip_root: bool,
):
    _, lane = wp.tid()
    _accumulate(values, parents, order, levels, dim, skip_root, lane)


def body_plan(m):
    if m.nbody > 96:
        raise ValueError("Subtree reduction supports at most 96 bodies")
    device = m.body_parentid.device
    tree = [row.numpy().ravel() for row in m.body_tree]
    order = np.concatenate(tree)
    levels = np.r_[0, np.cumsum([len(row) for row in tree])]
    return [wp.array(a.astype("i"), device=device) for a in (order, levels)]


@contextmanager
def tree_solve(model, schedule, early=None, *, prepared=False):
    inertia, body = schedule
    launch = wp.launch
    dims = {smooth._subtree_com_acc: 3, smooth._crb_accumulate: 10, smooth._cfrc_backward: 6}

    def dispatch(*args, **kwargs):
        # All three stock loops run in reverse depth order. Replace just the
        # reduction launches, keeping all other MJWarp kernels in stock order.
        kernel = args[0] if args else kwargs["kernel"]
        if kernel not in dims:
            return launch(*args, **kwargs)
        parents, values, group = kwargs["inputs"]
        assert parents is model.body_parentid and values is kwargs["outputs"][0]
        if group is model.body_tree[-1]:
            buf = values.view(dtype=float).flatten()
            dim = dims[kernel]
            if len(buf) != dim * model.nbody or not values.is_contiguous:
                raise ValueError("Unexpected subtree buffer layout")
            wp.launch_tiled(
                _reduce,
                dim=1,
                inputs=[buf, parents, *body, dim, kernel is smooth._crb_accumulate],
                block_dim=128,
            )

    def apply(m, d, x, y, implicit):
        if m is not model or d.nworld != 1 or d.M.shape != (1, len(inertia[1])) or y.shape != (1, m.nv):
            raise ValueError("Tree solve requires matching single-world mass and force buffers")
        wp.launch_tiled(
            _inverse, dim=1, inputs=[d.M, y, x, *inertia, m.opt.timestep, implicit], block_dim=128
        )

    def free(m, d, M, L, D, x, y):
        # No downstream consumer of qLD for this Newton/implicitfast path.
        assert M is d.M
        if early is None or prepared:
            # The FlashNeRD fallback already prepared this step's implicit inverse.
            apply(m, d, x, y, False)
        else:
            # Recompute the damped inertia from this step's M and timestep.
            assert m is model and x is d.qacc_smooth and y is d.qfrc_smooth
            prepare(m, d, inertia, early, free=True)

    def advance(m, d):
        x = wp.empty_like(d.qacc)
        if early is None:
            apply(m, d, x, d.efc.Ma, True)
        else:
            wp.launch_tiled(_project, dim=m.nv, inputs=[early[1], d.efc.Ma, x], block_dim=128)
        forward._advance(m, d, x)

    with (
        patch.object(smooth, "factor_solve_i", free),
        patch.object(forward, "implicit", advance),
        patch.object(wp, "launch", dispatch),
    ):
        yield
