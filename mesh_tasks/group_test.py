"""Compare the sparse elliptic line search with MJWarp on 2,048 CPU problems."""

from types import SimpleNamespace as NS

import numpy as np
import warp as wp
from mujoco_warp._src import solver, types

from group_search import grouped


def cases():
    # A CPU tile has one lane, sufficient for one three-component contact or one scalar constraint.
    def f(x):
        return wp.array(np.array(x, dtype="f"))

    def i(x):
        return wp.array(np.array(x, dtype="i"))

    opts = NS(
        solver=types.SolverType.NEWTON,
        cone=types.ConeType.ELLIPTIC,
        ls_iterations=50,
        tolerance=f([1e-6]),
        ls_tolerance=f([0.01]),
        impratio_invsqrt=f([5**-0.5]),
        warn_overflow=False,
    )
    m = NS(
        opt=opts,
        stat=NS(meaninertia=f([0.02])),
        nv=1,
        nmaxcondim=3,
        is_sparse=True,
        ntendon=0,
        neq=0,
        block_dim=NS(linesearch_iterative=1),
    )
    friction = wp.array([[0.9, 0.6, 0.0, 0.0, 0.0]], dtype=types.vec5)
    con = NS(friction=friction, dim=i([3]), efc_address=i([[0, 1, 2]]))
    e = NS(
        J_rownnz=i([[0]]),
        J_rowadr=i([[0]]),
        J_colind=i([[[0]]]),
        J=f([[[0]]]),
        D=f([[1, 1, 1]]),
        id=i([[0, 0, 0]]),
        Ma=f([[0]]),
        jtdaj_nblock=i([1]),
        jtdaj_adr=i([[0]]),
        frictionloss=f([[0.2, 0.2, 0.2]]),
    )
    d = NS(
        efc=e,
        contact=con,
        ne=i([0]),
        nf=i([0]),
        nefc=i([3]),
        nworld=1,
        qfrc_smooth=f([[0]]),
        qacc=f([[0]]),
        overflow=i([0]),
        njmax=3,
        nacon=i([1]),
    )
    ctx = NS(
        Jaref=f([[0, 0, 0]]),
        jv=f([[0, 0, 0]]),
        search=f([[1]]),
        mv=f([[1]]),
        alpha=f([0]),
        improvement=f([0]),
        quad=wp.zeros((1, 3), dtype=wp.vec3),
        search_dot=f([1]),
        done=wp.zeros(1, dtype=bool),
        search_unchanged=wp.zeros(1, dtype=bool),
        ls_exhausted=wp.zeros(1, dtype=bool),
    )

    def solve(method, residual):
        e.Ma.zero_()
        d.qacc.zero_()
        d.overflow.zero_()
        ctx.Jaref.numpy()[:] = residual
        method(m, d, ctx, False)
        return np.concatenate(
            [x.numpy().flatten() for x in (ctx.alpha, ctx.improvement, ctx.Jaref, e.Ma, d.qacc, d.overflow)]
        )

    rng = np.random.default_rng(2026)
    for kind, n, c in [
        (types.ConstraintType.CONTACT_ELLIPTIC, 3, 0),
        (types.ConstraintType.LIMIT_JOINT, 1, 0),
        (types.ConstraintType.FRICTION_DOF, 1, 1),
        (types.ConstraintType.LIMIT_JOINT, 0, 0),
    ]:
        e.type = i([[int(kind)] * 3])
        e.jtdaj_nblock.fill_(int(n > 0))
        d.nf.fill_(c)
        d.nefc.fill_(n)
        for _ in range(512):
            e.D.numpy()[:] = np.exp(rng.normal(size=3))
            r, v = rng.normal(size=(2, 3))
            ctx.jv.numpy()[:] = v
            d.qfrc_smooth.fill_(float(rng.uniform(0.2, 4.0)))

            a = solve(solver._linesearch_iterative, r)
            b = solve(grouped, r)
            np.testing.assert_allclose(b, a, rtol=1e-5, atol=1e-6)
        print("passed", kind, n, c)
    d.overflow.zero_()
    e.jtdaj_nblock.fill_(2)
    grouped(m, d, ctx, False, threads=1)
    assert d.overflow.numpy()[0] & types.OverflowType.NEFC
    print("guard passed")


if __name__ == "__main__":
    wp.config.log_level = wp.LOG_WARNING
    with wp.ScopedDevice("cpu"):
        cases()
