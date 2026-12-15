# SPDX-License-Identifier: Apache-2.0
"""Fuse the repeated update and stop test for the single-world 87-DOF Newton solve."""

import warp as wp
from mujoco_warp._src import solver, types

from block_direction import _blocks
from contact_terms import update
from group_search import grouped


@wp.kernel(enable_backward=False)
def _multiply(
    adr: wp.array[int],
    col: wp.array[int],
    idx: wp.array[int],
    elem: wp.array2d[int],
    mass: wp.array2d[float],
    nefc: wp.array[int],
    nnz: wp.array2d[int],
    start: wp.array2d[int],
    cols: wp.array3d[int],
    jac: wp.array3d[float],
    ref: wp.array2d[float],
    initial: bool,
    v: wp.array2d[float],
    mv: wp.array2d[float],
    jv: wp.array2d[float],
    qacc: wp.array2d[float],
    force: wp.array2d[float],
    h: wp.array3d[float],
):
    i = wp.tid()
    base = 96 + nnz.shape[1]
    if i >= base:
        r, c = (i - base) // 87, (i - base) % 87
        if r <= c:
            k = elem[c, r]
            val = wp.float32(0.0)
            if k >= 0:
                val = mass[0, k]
            h[0, r, c] = val
        return
    val = wp.float32(0.0)
    if i < 87:
        force[0, i] = 0.0
        if initial:
            qacc[0, i] = v[0, i]
        for k in range(adr[i], adr[i + 1]):
            val += mass[0, idx[k]] * v[0, col[k]]
        mv[0, i] = val
    elif i >= 96:
        row = i - 96
        if row < nefc[0]:
            for k in range(nnz[0, row]):
                t = start[0, row] + k
                val += jac[0, 0, t] * v[0, cols[0, 0, t]]
            if initial:
                val -= ref[0, row]
            jv[0, row] = val


@wp.kernel(enable_backward=False, grid_stride=False)
def _direction(
    initial: bool,
    tolerance: wp.array[float],
    limit: int,
    inertia: wp.array[float],
    gain: wp.array[float],
    ma: wp.array2d[float],
    smooth: wp.array2d[float],
    force: wp.array2d[float],
    h: wp.array3d[float],
    grad: wp.array2d[float],
    search: wp.array2d[float],
    norm: wp.array[float],
    it: wp.array[int],
    done: wp.array[bool],
    overflow: wp.array[int],
    solving: wp.array[int],
):
    world, lane = wp.tid()
    g = wp.float32(0.0)
    if lane < 87:
        g = ma[0, lane] - smooth[0, lane] - force[0, lane]
        grad[0, lane] = g
    # This block reduction also synchronizes all writers before _blocks reads grad.
    grad2 = wp.tile_sum(wp.tile(g * g))[0]
    if not initial:
        # MJWarp stops if any of these three tests succeeds. In the first two
        # cases the final force is complete and the next direction goes unused.
        gain_ok = solver._rescale(87, inertia[0], gain[0]) < tolerance[0]
        gradient_ok = solver._rescale(87, inertia[0], wp.sqrt(grad2)) < tolerance[0]
        if gain_ok or gradient_ok:
            if lane == 0:
                it[0] += 1
                done[0] = True
                solving[0] = 0
            return
    vec = _blocks(h[world], grad[world], search[world], lane)
    totals = wp.tile_reduce(wp.add, wp.tile(vec, preserve_type=True))
    if lane == 0:
        norm[0] = totals[0][0]
        if initial:
            it[0] = 0
            done[0] = False
            solving[0] = 1
        else:
            it[0] += 1
            converged = solver._rescale(87, inertia[0], 0.5 * totals[0][1]) < tolerance[0]
            if converged or it[0] == limit:
                if not converged:
                    wp.atomic_or(overflow, 0, wp.static(types.OverflowType.ITERATIONS))
                done[0] = True
                solving[0] = 0


def step(m, d, ctx, solving, initial=False):
    e = d.efc
    v = (d.qacc_warmstart, e.Ma, ctx.Jaref) if initial else (ctx.search, ctx.mv, ctx.jv)
    wp.launch(
        _multiply,
        dim=96 + e.J_rownnz.shape[1] + 87 * 87,
        inputs=[
            m.M_mulm_rowadr,
            m.M_mulm_col,
            m.M_mulm_madr,
            m.M_elemid,
            d.M,
            d.nefc,
            e.J_rownnz,
            e.J_rowadr,
            e.J_colind,
            e.J,
            e.aref,
            initial,
            *v,
            d.qacc,
            d.qfrc_constraint,
            ctx.h,
        ],
    )
    if not initial:
        grouped(m, d, ctx, False, threads=384)
    update(m, d, ctx, reset=False)
    wp.launch_tiled(
        _direction,
        dim=1,
        block_dim=1024,
        inputs=[
            initial,
            m.opt.tolerance,
            m.opt.iterations,
            m.stat.meaninertia,
            ctx.improvement,
            e.Ma,
            d.qfrc_smooth,
            d.qfrc_constraint,
            ctx.h,
            ctx.grad,
            ctx.search,
            ctx.search_dot,
            d.solver_niter,
            ctx.done,
            d.overflow,
            solving,
        ],
    )


def solve(m, d, ctx, compact=False):
    assert not compact and d.nworld == 1 and m.nv == 87 and m.nv_pad == 96
    assert m.opt.graph_conditional and m.opt.iterations > 0 and m.is_sparse
    assert not m.opt.disableflags & types.DisableBit.WARMSTART
    assert m.opt.solver == types.SolverType.NEWTON and m.opt.cone == types.ConeType.ELLIPTIC
    solving = wp.empty(1, dtype=int)
    step(m, d, ctx, solving, True)
    wp.capture_while(solving, while_body=step, m=m, d=d, ctx=ctx, solving=solving)
