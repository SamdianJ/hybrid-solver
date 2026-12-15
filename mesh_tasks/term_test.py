"""Confirm exact classification, friction, curvature and generalized force."""

from types import SimpleNamespace as NS

import numpy as np
import warp as wp
from mujoco_warp._src import solver, types

import contact_terms as pt


def cases(seed, ncontacts=128, nfrict=5, nlimits=5, nv=87):
    rng = np.random.default_rng(seed)

    def f(x):
        return wp.array(np.array(x, dtype="f"))

    def i(x):
        return wp.array(np.array(x, dtype="i"))

    def z(n):
        return np.zeros(n)

    scalar = nfrict + nlimits
    n = ncontacts * 3 + scalar
    sizes = np.array([1] * scalar + [3] * ncontacts)
    kinds = (
        [types.ConstraintType.FRICTION_DOF] * nfrict
        + [types.ConstraintType.LIMIT_JOINT] * nlimits
        + [types.ConstraintType.CONTACT_ELLIPTIC] * (3 * ncontacts)
    )
    r = np.cumsum(sizes) - sizes
    nnz = np.array([1] * scalar + list(rng.integers(3, nv + 1, size=ncontacts)))
    members = np.repeat(nnz, sizes)
    cols = []
    for g, width in enumerate(nnz):
        cols.extend(sorted(rng.choice(nv, width, replace=False)) * sizes[g])
    c = NS(
        friction=wp.array(rng.uniform(0.1, 2.5, (ncontacts, 5)), dtype=types.vec5),
        dim=i([3] * ncontacts),
        efc_address=i(np.arange(scalar, n).reshape(-1, 3)),
    )
    e = NS(
        J=f(rng.normal(size=(1, 1, len(cols)))),
        J_rownnz=i([members]),
        J_rowadr=i([members.cumsum() - members]),
        J_colind=i([[cols]]),
        id=i([[0] * scalar + list(np.repeat(np.arange(ncontacts), 3))]),
        jtdaj_nblock=i([len(r)]),
        jtdaj_adr=i([r]),
        jtdaj_nrow=i([sizes]),
        type=i([kinds]),
        state=i([z(n)]),
        force=f([z(n)]),
        frictionloss=f(rng.uniform(0.1, 1, (1, n))),
        D=f(np.exp(rng.normal(size=(1, n)))),
    )
    pad = 16 * ((nv + 15) // 16)
    # Use nonzero mass, structural zeros and identity padding in the reference.
    mass = np.eye(pad, dtype="f")
    mass[:nv, :nv] = np.triu(np.diag(rng.uniform(1, 3, nv)) + np.diag(rng.normal(0, 0.02, nv - 1), 1))
    elem = np.full((nv, nv), -1)
    row, column = np.nonzero(mass[:nv, :nv])
    elem[column, row] = np.arange(len(row))
    ctx = NS(
        compact_d_full=None,
        done=wp.zeros(1, dtype=bool),
        ls_exhausted=wp.zeros(1, dtype=bool),
        Jaref=f(rng.normal(size=(1, n))),
        h=f(mass[None]),
        quad_changed_count=i([0]),
        quad_changed_ids=i([z(n)]),
        state_changed_count=i([0]),
    )
    m = NS(
        opt=NS(impratio_invsqrt=f([0.447])),
        nv=nv,
        nv_pad=pad,
        ntendon=0,
        neq=0,
        is_sparse=True,
        nmaxcondim=3,
        M_elemid=i(elem),
    )
    data = NS(
        efc=e,
        ne=i([0]),
        nf=i([nfrict]),
        nefc=i([n]),
        contact=c,
        nacon=i([ncontacts]),
        njmax=n,
        nworld=1,
        M=f(mass[row, column][None]),
        qfrc_constraint=f([z(nv)]),
        dof_cdof=i([z(nv)]),
        overflow=i([0]),
    )
    solver._update_constraint(m, data, ctx)
    # CPU tile width is one. Reference one lane per whole contact.
    wp.launch(
        solver._JTDACJ_sparse(False, types.ConeType.ELLIPTIC, 3),
        dim=(1, len(r), 1),
        block_dim=1,
        inputs=[
            m.opt.impratio_invsqrt,
            c.friction,
            c.dim,
            e.id,
            e.jtdaj_adr,
            e.jtdaj_nrow,
            e.jtdaj_nblock,
            e.J_rownnz,
            e.J_rowadr,
            e.J_colind,
            e.J,
            e.D,
            e.state,
            data.dof_cdof,
            ctx.Jaref,
            ctx.done,
            len(r),
            ctx.h,
        ],
    )
    out = [e.state, e.force, data.qfrc_constraint, ctx.h]
    expected = [x.numpy().copy() for x in out]
    for x in out:
        x.zero_()
    pt.update(m, data, ctx)
    assert not data.overflow.numpy().any()
    for j, (a, b) in enumerate(zip(expected, out, strict=True)):
        actual = b.numpy()
        if j == 0:
            np.testing.assert_array_equal(a, actual)
        if j == 1:
            np.testing.assert_allclose(a, actual, rtol=1e-6, atol=1e-6)
        assert np.linalg.norm(actual - a) < 2e-6 * np.linalg.norm(a) + 1e-6, (j, np.max(abs(actual - a)))
    if seed == 0:
        # Invalid and truncated groups set NEFC before any out-of-bounds access.
        for head, width in [(-1, 1), (n, 0), (n - 1, 3), (0, 2), (scalar, 1)]:
            data.overflow.zero_()
            e.jtdaj_nblock = i([1])
            e.jtdaj_adr = i([[head]])
            e.jtdaj_nrow = i([[width]])
            pt.update(m, data, ctx)
            assert data.overflow.numpy()[0] == int(types.OverflowType.NEFC)
    return np.bincount(expected[0][0], minlength=5)


if __name__ == "__main__":
    wp.config.log_level = wp.LOG_WARNING
    with wp.ScopedDevice("cpu"):
        for nv in (31, 35, 87):
            print(nv, np.sum([cases(k, nv=nv) for k in range(16)], axis=0))
