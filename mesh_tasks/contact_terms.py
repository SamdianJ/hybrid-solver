# SPDX-License-Identifier: Apache-2.0
"""Fuse the sparse force and Hessian contributions of each three-row contact."""

import warp as wp
from mujoco_warp._src import math, solver, types


@wp.kernel(enable_backward=False)
def _reset(
    nv: int,
    elem: wp.array2d[int],
    mass: wp.array2d[float],
    force: wp.array2d[float],
    h: wp.array3d[float],
):
    lane = wp.tid()
    width = h.shape[1]
    if lane < nv:
        force[0, lane] = 0.0
    i, j = lane // width, lane % width
    if i <= j:
        v = wp.float32(0.0)
        if j < nv:
            index = elem[j, i]
            if index >= 0:
                v = mass[0, index]
        elif i == j:
            v = 1.0
        h[0, i, j] = v


@wp.kernel(enable_backward=False)
def _terms(
    inv: wp.array[float],
    friction: wp.array[types.vec5],
    nf: wp.array[int],
    count: wp.array[int],
    head: wp.array2d[int],
    sizes: wp.array2d[int],
    ids: wp.array2d[int],
    kind: wp.array2d[int],
    d: wp.array2d[float],
    loss: wp.array2d[float],
    u: wp.array2d[float],
    nnz: wp.array2d[int],
    adr: wp.array2d[int],
    col: wp.array3d[int],
    jac: wp.array3d[float],
    force: wp.array2d[float],
    state: wp.array2d[int],
    generalized: wp.array2d[float],
    h: wp.array3d[float],
    overflow: wp.array[int],
):
    group, lane = wp.tid()
    if group >= count[0]:
        return
    r, nr = head[0, group], sizes[0, group]
    if r < 0 or nr < 1 or r + nr > d.shape[1]:
        wp.atomic_or(overflow, 0, wp.static(types.OverflowType.NEFC))
        return
    cone = kind[0, r] == types.ConstraintType.CONTACT_ELLIPTIC
    if nr != wp.where(cone, 3, 1):
        wp.atomic_or(overflow, 0, wp.static(types.OverflowType.NEFC))
        return
    begin = adr[0, r]
    n = nnz[0, r]
    a, b, x, y = wp.float32(0.0), wp.float32(0.0), wp.float32(0.0), wp.float32(0.0)
    mu, tt = wp.float32(0.0), wp.float32(0.0)
    if cone:
        f = friction[ids[0, r]]
        a, b = f[0], f[1]
        mu = a * inv[0]
        x = a * u[0, r + 1]
        y = b * u[0, r + 2]
        tt = x * x + y * y
    out = solver._eval_constraint(
        False, r < nf[0], cone, u[0, r], d[0, r], loss[0, r], r, r, u[0, r], d[0, r], mu, 0.0, tt
    )
    s = int(out[1])
    sliding = s == types.ConstraintState.CONE
    g = wp.vec3(out[0], 0.0, 0.0)
    if cone:
        if sliding:
            scale = -math.safe_div(out[0], wp.sqrt(tt))
            g[1] = scale * (a * x)
            g[2] = scale * (b * y)
        elif s == types.ConstraintState.QUADRATIC:
            g[1] = -d[0, r + 1] * u[0, r + 1]
            g[2] = -d[0, r + 2] * u[0, r + 2]
    if lane < nr:
        force[0, r + lane] = g[lane]
        state[0, r + lane] = s
    if s == types.ConstraintState.SATISFIED:
        return
    # As in MJWarp's sparse JTDACJ, rows in a cone have the same ordered support.
    for i in range(lane, n, 32):
        index = col[0, 0, begin + i]
        w = jac[0, 0, begin + i] * g[0]
        if cone:
            w += jac[0, 0, begin + n + i] * g[1]
            w += jac[0, 0, begin + 2 * n + i] * g[2]
        wp.atomic_add(generalized, 0, index, w)
    if not sliding and s != types.ConstraintState.QUADRATIC:
        return
    dm, mt, mt3, diag = wp.float32(0.0), wp.float32(0.0), wp.float32(0.0), wp.float32(0.0)
    if sliding:
        normal = mu * u[0, r]
        t = wp.max(wp.sqrt(tt), types.MJ_MINVAL)
        dm = math.safe_div(d[0, r], mu * mu * (1.0 + mu * mu))
        mt = math.safe_div(mu, t)
        mt3 = mu * math.safe_div(normal, wp.max(t * t * t, types.MJ_MINVAL))
        diag = mu * mu - normal * mt
    for entry in range(lane, n * (n + 1) // 2, 32):
        j = int((wp.sqrt(float(8 * entry + 1)) - 1.0) * 0.5)
        i = entry - j * (j + 1) // 2
        ci, cj = col[0, 0, begin + i], col[0, 0, begin + j]
        p, q0 = jac[0, 0, begin + i], jac[0, 0, begin + j]
        v = p * d[0, r] * q0
        if cone:
            t1, t2 = jac[0, 0, begin + n + i], jac[0, 0, begin + n + j]
            t3, t4 = jac[0, 0, begin + 2 * n + i], jac[0, 0, begin + 2 * n + j]
            if sliding:
                z1, z2 = t1 * a, t2 * a
                z3, z4 = t3 * b, t4 * b
                v = solver._elliptic_hessian_entry_from_projections(
                    dm, mt, mt3, diag, mu * p, mu * q0, x * z1 + y * z3, x * z2 + y * z4, z1 * z2 + z3 * z4
                )
            else:
                v += t1 * d[0, r + 1] * t2
                v += t3 * d[0, r + 2] * t4
        if v != 0.0:
            wp.atomic_add(h, 0, wp.min(ci, cj), wp.max(ci, cj), v)


def update(m, d, ctx, track_changes=False, stable_fast=False, *, reset=True):
    assert not track_changes and not stable_fast and d.nworld == 1
    assert m.nmaxcondim == 3 and m.neq == 0 and m.ntendon == 0
    e = d.efc
    if reset:
        wp.launch(_reset, dim=m.nv_pad**2, inputs=[m.nv, m.M_elemid, d.M, d.qfrc_constraint, ctx.h])
    wp.launch(
        _terms,
        dim=(d.njmax, 32),
        block_dim=128,
        inputs=[
            m.opt.impratio_invsqrt,
            d.contact.friction,
            d.nf,
            e.jtdaj_nblock,
            e.jtdaj_adr,
            e.jtdaj_nrow,
            e.id,
            e.type,
            e.D,
            e.frictionloss,
            ctx.Jaref,
            e.J_rownnz,
            e.J_rowadr,
            e.J_colind,
            e.J,
            e.force,
            e.state,
            d.qfrc_constraint,
            ctx.h,
            d.overflow,
        ],
    )
