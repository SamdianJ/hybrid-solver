"""Register-panel Gauss-Jordan and Schur updates on the 87 active bowl DOFs."""

from contextlib import contextmanager
from unittest.mock import patch

import warp as wp
from mujoco_warp._src import solver, types


@wp.func_native(
    r"""
    #ifdef __CUDA_ARCH__
    constexpr int threads = WP_TILE_BLOCK_DIM, cols = 8;
    static_assert(threads >= 256, "8 warps cover 59 right-hand sides");
    __shared__ float a[87][89];  // full, padded to avoid stride-32 bank conflicts
    const int group = tid/32, i = tid%32;
    for (int t=tid; t<87*88; t+=threads) {
        int r=t/88, c=t%88;
        a[r][c] = c==87 ? wp::index(g,r) : r<c ? wp::index(h,r,c) : wp::index(h,c,r);
    }
    WP_TILE_SYNC();
    // Each warp solves a batch of RHS columns, with one row per lane.
    WP_PRAGMA_NO_UNROLL
    for (int base=0; base<87; base+=29) {
        int end=base+29, start=end+cols*group;
        if (start < 88) {
            float d[29], b[cols], scale=0.f;
            #pragma unroll
            for (int k=0; k<29; ++k) d[k]=i<29 ? a[base+i][base+k] : 0.f;
            #pragma unroll
            for (int j=0; j<cols; ++j) b[j]=i<29 && start+j<88 ? a[base+i][start+j] : 0.f;
            #pragma unroll
            for (int k=0; k<29; ++k) {
                float inv=1.f/__shfl_sync(0xffffffff,d[k],k);
                float f=i==k ? 0.f : -d[k]*inv;
                if (i==k) scale=inv;
                #pragma unroll
                for (int j=0; j<29; ++j) {
                    if (j>k) {
                        float p = __shfl_sync(0xffffffff,d[j],k);
                        d[j] += f*p;
                    }
                }
                #pragma unroll
                for (int j=0; j<cols; ++j)
                    b[j] += f*__shfl_sync(0xffffffff,b[j],k);
            }
            if (i<29) {
                #pragma unroll
                for (int j=0; j<cols; ++j)
                    if (start+j<88) a[base+i][start+j] = b[j]*scale;
            }
        }
        WP_TILE_SYNC();
        if (end==87) break;
        int nc=88-end;
        for (int t=tid; t<(87-end)*nc; t+=threads) {
            int r=end+t/nc, c=end+t%nc;
            float v=a[r][c];
            #pragma unroll
            for (int j=0; j<29; ++j) v -= a[r][base+j]*a[base+j][c];
            a[r][c]=v;
        }
        WP_TILE_SYNC();
    }
    // Solve the two remaining block rows in reverse order.
    for (int base=29; base>=0; base-=29) {
        for (int n=group; n<29; n+=threads/32) {
            float sum=0.f;
            for (int c=base+29+i; c<87; c+=32) sum+=a[base+n][c]*a[c][87];
            for (int k=16; k>0; k/=2) sum+=__shfl_down_sync(0xffffffff,sum,k);
            if (i==0) a[base+n][87]-=sum;
        }
        WP_TILE_SYNC();
    }
    if (tid<87) {
        float v=a[tid][87];
        wp::index(search,tid)=-v;
        return wp::vec_t<2, wp::float32>(v*v, v*wp::index(g,tid));
    }
    #endif
    return wp::vec_t<2, wp::float32>(0.f,0.f);
    """
)
def _panels(h: wp.array2d[float], g: wp.array[float], search: wp.array[float], tid: int) -> wp.vec2: ...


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
    local = _panels(h[world], grad[world], search[world], tid)
    sums = wp.tile_reduce(wp.add, wp.tile(local, preserve_type=True))
    if tid == 0:
        search_dot[world] = sums[0][0]
        decrement[world] = sums[0][1]


@contextmanager
def panel_direction(m, threads=256):
    assert (m.nv, m.nv_pad) == (87, 96) and threads in (256, 512)
    assert m.opt.solver == types.SolverType.NEWTON and m.opt.cone == types.ConeType.ELLIPTIC
    assert wp.get_device().is_cuda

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
    import numpy as np

    wp.config.log_level = wp.LOG_WARNING
    wp.init()
    wp.set_device("cuda:0")
    rng = np.random.default_rng(3102)
    n = 512
    a = rng.normal(size=(n, 87, 87))
    m = a.transpose(0, 2, 1) @ a + 5 * np.eye(87)
    scale = 10 ** rng.uniform(-2.5, 0.5, size=(n, 87))
    m = (m * scale[:, None, :] * scale[:, :, None]).astype("f")
    h = np.full((n + 1, 96, 96), np.nan, "f")
    r, c = np.triu_indices(87)
    h[:n, r, c] = m[:, r, c]
    g = np.full((n + 1, 96), np.nan, "f")
    g[:n, :87] = rng.normal(size=(n, 87)).astype("f") * scale
    inps = [wp.array(np.arange(n + 1) == n), wp.array(h), wp.array(g)]
    sol = np.linalg.solve(m.astype("d"), g[:n, :87, None].astype("d"))[:, :, 0]
    ref = (-sol, (sol * sol).sum(1), (sol * g[:n, :87]).sum(1))
    for block in [256, 512]:
        out = [wp.zeros((n + 1, 87), dtype=float), wp.zeros(n + 1, dtype=float), wp.zeros(n + 1, dtype=float)]
        wp.launch_tiled(_solve, dim=n + 1, inputs=inps, outputs=out, block_dim=block)
        for i, r in enumerate(ref):
            got = out[i].numpy()
            assert np.all(got[-1] == 0)
            x, y = r.reshape(n, -1), got[:-1].reshape(n, -1)
            rel = np.linalg.norm(x - y, axis=1) / np.linalg.norm(x, axis=1)
            print(block, i, np.min(rel), np.median(rel), np.max(rel))
            assert np.max(rel) < 3e-5
