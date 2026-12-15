"""Single-block LDLᵀ search direction for the 87-DOF bowl model.

The two 27-DOF branches have no common descendants and the Wuji collision
group (-2) excludes hand-hand contacts. Check the actual Hessian each time.
"""

from contextlib import contextmanager
from unittest.mock import patch

import warp as wp
from mujoco_warp._src import solver, types


@wp.func_native(
    r"""
    // Reverse each 27-DOF arm to eliminate fingers first. Bowls precede the waist.
    auto perm = [](int i) { return i < 27 ? 29-i : i < 54 ? 83-i : i < 84 ? i+3 : i-84; };
    constexpr int threads = WP_TILE_BLOCK_DIM;
    constexpr int width = threads == 1 ? 1 : 32;
    const int group = tid / width, lane = tid % width;
    #ifdef __CUDA_ARCH__
    __shared__
    #endif
    float a[87][89], x[87];  // upper triangle, augmented RHS and one bank-skew column
    bool cross = false;
    for (int i = group; i < 87; i += threads/width) {
        const int r = perm(i);
        for (int j = i+lane; j < 87; j += width) {
            const int c = perm(j);
            float v = r < c ? wp::index(h,r,c) : wp::index(h,c,r);
            a[i][j] = v;
            cross |= i < 27 && j >= 27 && j < 54 && v != 0.0f;
        }
        if (lane == 0) a[i][87] = wp::index(g,r);
    }
    #ifdef __CUDA_ARCH__
    cross = __syncthreads_or(cross);
    #endif
    // Any nonzero inter-arm entry selects ordinary, fully coupled elimination.
    const int stages = cross ? 87 : 60;
    WP_PRAGMA_NO_UNROLL
    for (int s = 0; s < stages; ++s) {
        const bool pair = !cross && s < 27;
        const int p = cross || pair ? s : s+27;
        const int q = pair ? p+27 : p;
        for (int i = p+1+group; i < 87; i += threads/width) {
            if (pair && i >= 27 && i <= q) continue;
            const int k = i < 27 ? p : q;
            float f = a[k][i];
            float b = pair && i >= 54 ? a[p][i] : 0.0f;
            if (f == 0.0f && b == 0.0f) continue;
            f /= a[k][k];
            if (b != 0.0f) b /= a[p][p];
            // A single group owns each Schur row and accumulates both arm updates.
            for (int j = i+lane; j < 88; j += width)
                a[i][j] = (a[i][j] - f*a[k][j]) - b*a[p][j];
        }
        WP_TILE_SYNC();
    }
    WP_PRAGMA_NO_UNROLL
    for (int s = stages-1; s >= 0; --s) {
        const bool pair = !cross && s < 27;
        const int p = cross || pair ? s : s+27;
        const int q = pair ? p+27 : p;
        if (tid == p%threads) x[p] = a[p][87] / a[p][p];
        if (pair && tid == q%threads) x[q] = a[q][87] / a[q][q];
        WP_TILE_SYNC();
        for (int i = tid; i < q; i += threads) {
            if (i < p) a[i][87] -= a[i][p]*x[p];
            else if (i >= 27) a[i][87] -= a[i][q]*x[q];
        }
    }
    float norm = 0.0f, decrement = 0.0f;
    for (int i = tid; i < 87; i += threads) {
        wp::index(search,perm(i)) = -x[i];
        norm += x[i]*x[i];
        decrement += x[i]*wp::index(g,perm(i));
    }
    return wp::vec_t<2, wp::float32>(norm, decrement);
    """
)
def _direction(h: wp.array2d[float], g: wp.array[float], search: wp.array[float], tid: int) -> wp.vec2: ...


@wp.kernel(enable_backward=False, grid_stride=False)
def _solve(
    done: wp.array[bool],
    h: wp.array3d[float],
    grad: wp.array2d[float],
    search: wp.array2d[float],
    search_dot: wp.array[float],
    decrement: wp.array[float],
):
    world, tid = wp.tid()
    if done[world]:
        return
    local = _direction(h[world], grad[world], search[world], tid)
    sums = wp.tile_reduce(wp.add, wp.tile(local, preserve_type=True))
    if tid == 0:
        search_dot[world] = sums[0][0]
        decrement[world] = sums[0][1]


@contextmanager
def arrow_direction(m, threads=256):
    assert (m.nv, m.nv_pad) == (87, 96) and threads in (128, 256, 512, 1024)
    assert m.opt.solver == types.SolverType.NEWTON and m.opt.cone == types.ConeType.ELLIPTIC

    def factor(model, d, ctx):
        assert model is m
        wp.launch_tiled(
            _solve,
            dim=d.nworld,
            inputs=[ctx.done, ctx.h, ctx.grad],
            outputs=[ctx.search, ctx.search_dot, ctx.newton_decrement],
            block_dim=threads,
        )

    with patch.object(solver, "_cholesky_factorize_solve", factor):
        yield


if __name__ == "__main__":
    from types import SimpleNamespace

    import numpy as np

    wp.init()
    wp.set_device("cpu")
    model = SimpleNamespace(
        nv=87,
        nv_pad=96,
        opt=SimpleNamespace(cone=types.ConeType.ELLIPTIC, solver=types.SolverType.NEWTON),
    )
    # Two uncoupled arms, a single cross-arm entry, dense, and already done.
    rng = np.random.default_rng(314)
    j = rng.normal(size=(4, 87, 87))
    j[:2, :27, 30:57] = 0
    j[:2, 27:, 3:30] = 0
    h = (j.transpose(0, 2, 1) @ j + 5 * np.eye(87)).astype(np.float32)
    h[1, 3, 56] = h[1, 56, 3] = 0.5
    assert not h[0, 3:30, 30:57].any()
    padded = np.full((4, 96, 96), np.nan, np.float32)
    r, c = np.triu_indices(87)
    padded[:, r, c] = h[:, r, c]
    grad = np.full((4, 96), np.nan, np.float32)
    grad[:, :87] = rng.normal(size=(4, 87))
    ctx = SimpleNamespace(
        done=wp.array(np.array([False, False, False, True])),
        h=wp.array(padded),
        grad=wp.array(grad),
        search=wp.zeros((4, 87), dtype=float),
        search_dot=wp.zeros(4, dtype=float),
        newton_decrement=wp.zeros(4, dtype=float),
    )
    original = solver._cholesky_factorize_solve
    with arrow_direction(model):
        solver._cholesky_factorize_solve(model, SimpleNamespace(nworld=4), ctx)
    assert solver._cholesky_factorize_solve is original
    np.testing.assert_array_equal(ctx.h.numpy(), padded)
    g = grad[:, :87].astype(float)
    solution = np.linalg.solve(h.astype(float), g[:, :, None])[:, :, 0]
    solution[-1] = 0
    for name, expected in (
        ("search", -solution),
        ("search_dot", (solution**2).sum(axis=1)),
        ("newton_decrement", (solution * g).sum(axis=1)),
    ):
        actual = getattr(ctx, name).numpy()
        np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=1e-6)
        print(name, "maximum absolute error", np.max(np.abs(actual - expected)))
