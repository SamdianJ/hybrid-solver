"""Fused matrix assembly and sparse products for unbatched elliptic Newton."""

from contextlib import contextmanager, nullcontext
from functools import partial
from unittest.mock import patch

import warp as wp
from mujoco_warp._src import solver, types


@wp.kernel(enable_backward=False)
def _products(
    nv: int,
    adr: wp.array[int],
    col: wp.array[int],
    idx: wp.array[int],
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
):
    # Separate the M and J walks on a warp boundary.
    i = wp.tid()
    acc = wp.float32(0.0)
    if i < nv:
        for k in range(adr[i], adr[i + 1]):
            acc += mass[0, idx[k]] * v[0, col[k]]
        mv[0, i] = acc
    elif i >= 96:
        row = i - 96
        if row < nefc[0]:
            for k in range(nnz[0, row]):
                t = start[0, row] + k
                acc += jac[0, 0, t] * v[0, cols[0, 0, t]]
            if initial:
                acc -= ref[0, row]
            jv[0, row] = acc


def multiply(m, d, ctx, initial):
    e = d.efc
    mass = m.nv, m.M_mulm_rowadr, m.M_mulm_col, m.M_mulm_madr, d.M
    jac = d.nefc, e.J_rownnz, e.J_rowadr, e.J_colind, e.J, e.aref
    vectors = (d.qacc, e.Ma, ctx.Jaref) if initial else (ctx.search, ctx.mv, ctx.jv)
    wp.launch(_products, dim=d.njmax + 96, inputs=[*mass, *jac, initial, *vectors])


def linesearch(m, d, ctx):
    multiply(m, d, ctx, False)
    solver._linesearch_iterative(m, d, ctx, False)


def init(m, d, ctx, grad=True, compact=False):
    assert d.nworld == 1 and not compact and grad
    wp.launch(solver._solve_init_efc, 1, outputs=[d.solver_niter, ctx.search_dot, ctx.done])
    multiply(m, d, ctx, True)
    solver._update_constraint(m, d, ctx)
    solver._update_gradient(m, d, ctx)


@wp.kernel(enable_backward=False)
def _assemble(
    nv: int,
    elem: wp.array2d[int],
    mass: wp.array2d[float],
    ma: wp.array2d[float],
    smooth: wp.array2d[float],
    force: wp.array2d[float],
    h: wp.array3d[float],
    grad: wp.array2d[float],
    dot: wp.array[float],
    scale: wp.array[float],
    reuse: wp.array[bool],
):
    # The first block owns the gradient and norm. All other blocks initialize
    # the upper triangle, including the identity padding for Cholesky.
    block, lane = wp.tid()
    if block == 0:
        g = wp.float32(0.0)
        if lane < nv:
            g = ma[0, lane] - smooth[0, lane] - force[0, lane]
            grad[0, lane] = g
        total = wp.tile_sum(wp.tile(g * g))
        if lane == 0:
            dot[0] = total[0]
            scale[0] = 1.0
            reuse[0] = False
    else:
        width = h.shape[1]
        t = (block - 1) * wp.block_dim() + lane
        i, j = t // width, t % width
        if i <= j and i < width:
            v = wp.float32(0.0)
            if j < nv:
                index = elem[j, i]
                if index >= 0:
                    v = mass[0, index]
            elif i == j:
                v = 1.0
            h[0, i, j] = v


def gradient(m, d, ctx, compact=False, *, preassembled=False):
    assert d.nworld == 1 and not compact
    e = d.efc
    mass = m.nv, m.M_elemid, d.M, e.Ma, d.qfrc_smooth, d.qfrc_constraint
    accum = ctx.h, ctx.grad, ctx.grad_dot, ctx.grad_scale, ctx.search_unchanged
    wp.launch_tiled(
        _assemble,
        dim=1 if preassembled else 1 + (m.nv_pad**2 + 127) // 128,
        inputs=[*mass, *accum],
        block_dim=128,
    )
    if not preassembled:
        # Stock elliptic curvature, one warp per group, with a grid-stride loop.
        slots = min(256, d.njmax)
        groups = e.id, e.jtdaj_adr, e.jtdaj_nrow, e.jtdaj_nblock
        jac = e.J_rownnz, e.J_rowadr, e.J_colind, e.J, e.D, e.state
        contact = m.opt.impratio_invsqrt, d.contact.friction, d.contact.dim
        wp.launch(
            solver._JTDACJ_sparse(False, m.opt.cone, max(3, int(m.nmaxcondim))),
            dim=(1, slots, 32),
            block_dim=32,
            inputs=[*contact, *groups, *jac, d.dof_cdof, ctx.Jaref, ctx.done, slots, ctx.h],
        )
    if m.nv <= solver._BLOCK_CHOLESKY_DIM:
        solver._cholesky_factorize_solve(m, d, ctx)
    else:
        wp.launch_tiled(
            solver._update_gradient_cholesky_blocked(types.TILE_SIZE_JTDAJ_DENSE, m.nv_pad, m.nv),
            dim=1,
            block_dim=m.block_dim.update_gradient_cholesky_blocked,
            inputs=[
                ctx.done,
                ctx.grad.reshape((1, ctx.grad.shape[1], 1)),
                ctx.h,
                ctx.hfactor,
                ctx.search.reshape((1, m.nv, 1)),
                ctx.search_dot,
                ctx.newton_decrement,
            ],
        )


@contextmanager
def fused(m, contact_terms=False):
    assert m.opt.solver == types.SolverType.NEWTON and m.opt.cone == types.ConeType.ELLIPTIC
    assert m.is_sparse and m.nv <= 96 and m.opt.graph_conditional and wp.get_device().is_cuda
    assert not m.opt.enableflags & types.EnableBit.SLEEP
    force = nullcontext()
    if contact_terms:
        from contact_terms import update

        force = patch.object(solver, "_update_constraint", update)
    with (
        force,
        patch.object(solver, "_linesearch", linesearch),
        patch.object(solver, "init_context", init),
        patch.object(solver, "_update_gradient", partial(gradient, preassembled=contact_terms)),
    ):
        yield
