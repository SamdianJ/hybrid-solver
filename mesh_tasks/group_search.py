# SPDX-FileCopyrightText: Copyright 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Single-world sparse elliptic line search, one lane per contact or scalar row.

Adapted from MJWarp's iterative line search. Keep the three quadratic coefficients
in registers throughout bracketing, reusing the original objective functions.
"""

import warp as wp
from mujoco_warp._src import math, solver, types


@wp.func
def _tighten(p: wp.vec3, x: float, a: wp.vec3, u: float, b: wp.vec3, v: float, c: wp.vec3, w: float):
    changed = False
    if solver._in_bracket(p, a):
        p, x, changed = a, u, True
    if solver._in_bracket(p, b):
        p, x, changed = b, v, True
    if solver._in_bracket(p, c):
        p, x, changed = c, w, True
    return p, x, changed


@wp.kernel(enable_backward=False, grid_stride=False)
def _line(
    nv: int,
    tolerance: wp.array[float],
    ls_tolerance: wp.array[float],
    scale: wp.array[float],
    inv: wp.array[float],
    friction: wp.array[types.vec5],
    nf: wp.array[int],
    nrow: wp.array[int],
    count: wp.array[int],
    head: wp.array2d[int],
    kind: wp.array2d[int],
    ids: wp.array2d[int],
    D: wp.array2d[float],
    loss: wp.array2d[float],
    smooth: wp.array2d[float],
    norm: wp.array[float],
    search: wp.array2d[float],
    mv: wp.array2d[float],
    jv: wp.array2d[float],
    done: wp.array[bool],
    jaref: wp.array2d[float],
    qacc: wp.array2d[float],
    ma: wp.array2d[float],
    gain: wp.array[float],
    result: wp.array[float],
    overflow: wp.array[int],
):
    world, lane = wp.tid()
    if done[world]:
        return
    if count[0] > wp.block_dim() or nrow[0] > D.shape[1]:
        if lane == 0:
            wp.atomic_or(overflow, 0, wp.static(types.OverflowType.NEFC))
            gain[0] = 0.0
        return

    r, typ = wp.int32(0), wp.int32(0)
    u, v = wp.float32(0.0), wp.float32(0.0)
    f = types.vec5(0.0)
    q, q1, q2 = wp.vec3(), wp.vec3(), wp.vec3()
    zero = wp.vec3()
    active = lane < count[0]
    if active:
        r = head[0, lane]
        typ = kind[0, r]
        u = jaref[0, r]
        v = jv[0, r]
        if typ == types.ConstraintType.CONTACT_ELLIPTIC:
            f = friction[ids[0, r]]
            mu = f[0] * inv[0]
            d = D[0, r]
            q = wp.vec3(0.5 * u * u * d, v * d * u, 0.5 * v * (v * d))
            uu, uv, vv = wp.float32(0.0), wp.float32(0.0), wp.float32(0.0)
            for j in range(wp.static(2)):
                a = jaref[0, r + j + 1]
                b = jv[0, r + j + 1]
                k = D[0, r + j + 1]
                q += wp.vec3(0.5 * a * (k * a), b * (k * a), 0.5 * b * k * b)
                x, y = a * f[j], b * f[j]
                uu += x * x
                uv += x * y
                vv += y * y
            q1 = wp.vec3(u * mu, v * mu, uu)
            q2 = wp.vec3(uv, vv, d / ((mu * mu) * (1.0 + mu * mu)))
        zero = solver._compute_efc_eval_pt_alpha_zero_elliptic(
            r, 0, nf[0], inv[0], typ, D[0], loss[0], u, v, q, f, r, q1, q2
        )

    g = wp.vec3()
    if lane < nv:
        s = search[0, lane]
        g = wp.vec3(0.0, s * (ma[0, lane] - smooth[0, lane]), 0.5 * s * mv[0, lane])
    gauss = wp.tile_reduce(wp.add, wp.tile(g, preserve_type=True))[0]
    initial = wp.tile_reduce(wp.add, wp.tile(zero, preserve_type=True))[0]
    p = wp.vec3(0.0, gauss[1] + initial[1], 2.0 * gauss[2] + initial[2])
    tol = wp.max(1.0e-6, tolerance[0] * ls_tolerance[0] * wp.sqrt(norm[0]) * (scale[0] * float(nv)))
    alpha = -math.safe_div(p[1], p[2])
    contribution = wp.vec3()
    if active:
        contribution = solver._compute_efc_eval_pt_elliptic(
            r, alpha, 0, nf[0], inv[0], typ, D[0], loss[0], u, v, q, f, r, q1, q2
        )
    delta = (
        solver._eval_pt(gauss, alpha) + wp.tile_reduce(wp.add, wp.tile(contribution, preserve_type=True))[0]
    )
    improvement = -delta[0]
    converged = wp.abs(delta[1]) < tol and improvement > 0.0
    if not converged:
        lo, hi, left, right = p, delta, wp.float32(0.0), alpha
        if delta[1] < p[1]:
            lo, hi, left, right = delta, p, alpha, 0.0
        alpha, improvement = wp.float32(0.0), wp.float32(0.0)
        for _ in range(50):
            l = left - math.safe_div(lo[1], lo[2])
            h = right - math.safe_div(hi[1], hi[2])
            m = 0.5 * (left + right)
            pts = wp.mat33()
            if active:
                pl, ph, pm = solver._compute_efc_eval_pt_3alphas_elliptic(
                    r, l, h, m, 0, nf[0], inv[0], typ, D[0], loss[0], u, v, q, f, r, q1, q2
                )
                pts = wp.mat33(pl[0], pl[1], pl[2], ph[0], ph[1], ph[2], pm[0], pm[1], pm[2])
            total = wp.tile_reduce(wp.add, wp.tile(pts, preserve_type=True))[0]
            low = solver._eval_pt(gauss, l) + total[0]
            high = solver._eval_pt(gauss, h) + total[1]
            mid = solver._eval_pt(gauss, m) + total[2]
            lo, left, move_l = _tighten(lo, left, low, l, mid, m, high, h)
            hi, right, move_h = _tighten(hi, right, high, h, mid, m, low, l)
            if lo[0] < 0.0 or hi[0] < 0.0:
                alpha = wp.where(lo[0] < hi[0], left, right)
                improvement = -wp.min(lo[0], hi[0])
            if (
                (not move_l and not move_h)
                or (lo[0] < 0.0 and -tol < lo[1] < 0.0)
                or (hi[0] < 0.0 and 0.0 < hi[1] < tol)
            ):
                converged = True
                break
    if lane < nv:
        qacc[0, lane] += alpha * search[0, lane]
        ma[0, lane] += alpha * mv[0, lane]
    for i in range(lane, nrow[0], wp.block_dim()):
        jaref[0, i] += alpha * jv[0, i]
    if lane == 0:
        gain[0] = improvement
        result[0] = alpha
        if not converged:
            wp.atomic_or(overflow, 0, wp.static(types.OverflowType.LS_ITERATIONS))


def grouped(m, d, ctx, fuse_jv, threads=384):
    assert m.is_sparse and not fuse_jv and d.nworld == 1 and m.nv <= threads
    assert m.opt.solver == types.SolverType.NEWTON and m.opt.cone == types.ConeType.ELLIPTIC
    assert m.nmaxcondim == 3 and m.neq == 0 and m.ntendon == 0 and m.opt.ls_iterations == 50
    e = d.efc
    wp.launch_tiled(
        _line,
        dim=1,
        block_dim=threads,
        inputs=[
            m.nv,
            m.opt.tolerance,
            m.opt.ls_tolerance,
            m.stat.meaninertia,
            m.opt.impratio_invsqrt,
            d.contact.friction,
            d.nf,
            d.nefc,
            e.jtdaj_nblock,
            e.jtdaj_adr,
            e.type,
            e.id,
            e.D,
            e.frictionloss,
            d.qfrc_smooth,
            ctx.search_dot,
            ctx.search,
            ctx.mv,
            ctx.jv,
            ctx.done,
            ctx.Jaref,
            d.qacc,
            e.Ma,
            ctx.improvement,
            ctx.alpha,
            d.overflow,
        ],
    )
