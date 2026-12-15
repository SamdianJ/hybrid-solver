"""Solve the 87-DoF bowl Hessian by eliminating independent fingers, then arms.

A cross-link in either group switches to ordinary sequential panels.
"""

from contextlib import contextmanager
from unittest.mock import patch

import warp as wp
from mujoco_warp._src import solver, types


@wp.func_native(
    r"""
    #ifdef __CUDA_ARCH__
    constexpr int threads=WP_TILE_BLOCK_DIM;
    __shared__ float a[87][89];
    // Fingers first, then arms, then waist and free bodies.
    auto perm=[](int r) {
        if (r<40) return r<20 ? r+10 : r+17;
        if (r<54) return r<47 ? r-37 : r-17;
        return r<57 ? r-54 : r;
    };
    bool coupled=false;
    for (int t=tid;t<87*88;t+=threads) {
        int i=t/88, j=t%88, r=perm(i), c=perm(j);
        float v=j==87 ? wp::index(g,r) : r<c ? wp::index(h,r,c) : wp::index(h,c,r);
        a[i][j]=v;
        if (i<40 && j<40 && i/4!=j/4 && v!=0.f) coupled=true;
        if (i<40 && 40<=j && j<54 && i/20!=(j-40)/7 && v!=0.f) coupled=true;
        if (40<=i && i<47 && 47<=j && j<54 && v!=0.f) coupled=true;
    }
    coupled=__syncthreads_or(coupled);
    // Diagonal blocks are SPD. Keep the lower triangle as a copy of the
    // cross terms, and overwrite the upper with the solved RHS columns.
    // Gauss-Jordan in subwarps. One register panel per RHS.
    auto stage=[&](auto &tag, int base, int groups) {
        constexpr int n=sizeof(tag)/sizeof(float);
        constexpr int width=n<=4 ? 4 : n<=8 ? 8 : n<=16 ? 16 : 32;
        int end=base+n*groups, cols=88-end, row=tid%width;
        for (int t=tid/width; t<((groups*cols+32/width-1)/(32/width))*(32/width); t+=threads/width) {
            int first=base+t/cols*n, j=end+t%cols;
            bool valid=t<groups*cols && row<n;
            float b=valid ? a[first+row][j] : 0.f, d[n], scale=0.f;
            #pragma unroll
            for (int k=0;k<n;++k) d[k]=valid ? a[first+row][first+k] : (k==row ? 1.f : 0.f);
            #pragma unroll
            for (int k=0;k<n;++k) {
                float inv=1.f/__shfl_sync(0xffffffff,d[k],k,width);
                float f=row==k ? 0.f : -d[k]*inv;
                if (row==k) scale=inv;
                #pragma unroll
                for (int l=0;l<n;++l) if (l>k) d[l]+=f*__shfl_sync(0xffffffff,d[l],k,width);
                b+=f*__shfl_sync(0xffffffff,b,k,width);
            }
            if (valid) a[first+row][j]=b*scale;
        }
        WP_TILE_SYNC();
        for (int t=tid;t<(87-end)*cols;t+=threads) {
            int i=end+t/cols, j=end+t%cols;
            if (i>j) continue;
            float v=a[i][j];
            #pragma unroll
            for (int k=0;k<n*groups;++k) v-=a[i][base+k]*a[base+k][j];
            a[i][j]=v;
            if (j<87) a[j][i]=v;
        }
        WP_TILE_SYNC();
    };
    float d4[4],d7[7],d16[16],d17[17];
    if (coupled) {
        WP_PRAGMA_NO_UNROLL
        for(int b=0;b<40;b+=4) stage(d4,b,1);
        WP_PRAGMA_NO_UNROLL
        for(int b=40;b<54;b+=7) stage(d7,b,1);
    } else {
        stage(d4,0,10);
        stage(d7,40,2);
    }
    stage(d16,54,1);
    stage(d17,70,1);
    auto back=[&](int start,int end) {
        for (int i=start+tid/32;i<end;i+=threads/32) {
            float v=0.f;
            for (int j=end+tid%32;j<87;j+=32) v+=a[i][j]*a[j][87];
            #pragma unroll
            for (int j=16;j>0;j>>=1) v+=__shfl_down_sync(0xffffffff,v,j);
            if (tid%32==0) a[i][87]-=v;
        }
        WP_TILE_SYNC();
    };
    back(54,70);
    if (coupled) {
        for(int b=47;b>=40;b-=7) back(b,b+7);
        for(int b=36;b>=0;b-=4) back(b,b+4);
    } else {
        back(40,54); back(0,40);
    }
    if (tid<87) {
        float x=a[tid][87];
        wp::index(search,perm(tid))=-x;
        return wp::vec_t<2, wp::float32>(x*x,x*wp::index(g,perm(tid)));
    }
    #endif
    return wp::vec_t<2, wp::float32>(0.f,0.f);
    """
)
def _blocks(h: wp.array2d[float], g: wp.array[float], search: wp.array[float], tid: int) -> wp.vec2: ...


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
    local = _blocks(h[world], grad[world], search[world], tid)
    sums = wp.tile_reduce(wp.add, wp.tile(local, preserve_type=True))
    if tid == 0:
        search_dot[world] = sums[0][0]
        decrement[world] = sums[0][1]


@contextmanager
def block_direction(m, threads=1024):
    assert (m.nv, m.nv_pad) == (87, 96) and threads in (512, 1024)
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

    with (
        patch.object(solver, "_BLOCK_CHOLESKY_DIM", 96),
        patch.object(solver, "_cholesky_factorize_solve", factor),
    ):
        yield


if __name__ == "__main__":
    import numpy as np

    wp.config.log_level = wp.LOG_WARNING
    wp.init()
    wp.set_device("cuda:0")
    # 448 sparse test systems, 64 dense fallbacks and one inactive world.
    rng = np.random.default_rng(3102)
    n = 512
    a = np.zeros((n, 87, 87))
    for side in range(2):
        for k in range(5):
            arm = 3 + 27 * side
            finger = arm + 7 + 4 * k
            cols = [*range(3), *range(arm, arm + 7), *range(finger, finger + 4), *range(57, 87)]
            row = 20 * side + 4 * k
            a[:, row : row + 4, cols] = rng.normal(size=(n, 4, len(cols)))
    a[:, 40:, 57:] = rng.normal(size=(n, 47, 30))
    a[-64:] = rng.normal(size=(64, 87, 87))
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
    for block in [512, 1024]:
        out = [wp.zeros((n + 1, 87), dtype=float), wp.zeros(n + 1, dtype=float), wp.zeros(n + 1, dtype=float)]
        wp.launch_tiled(_solve, dim=n + 1, inputs=inps, outputs=out, block_dim=block)
        for i, r in enumerate(ref):
            got = out[i].numpy()
            assert np.all(got[-1] == 0)
            x, y = r.reshape(n, -1), got[:-1].reshape(n, -1)
            rel = np.linalg.norm(x - y, axis=1) / np.linalg.norm(x, axis=1)
            print(block, i, np.min(rel), np.median(rel), np.max(rel))
            assert np.max(rel) < 3e-5
