"""Try MJWarp's single-tile Newton direction on the 87-DOF elliptic bowl scene."""

from contextlib import contextmanager
from unittest.mock import patch

from mujoco_warp._src import solver, types


@contextmanager
def fast_direction(m, threads=128):
    """Use the active upper triangle directly, bypassing 96-row padding and hfactor."""
    assert (m.nv, m.nv_pad) == (87, 96)
    assert m.opt.solver == types.SolverType.NEWTON and m.opt.cone == types.ConeType.ELLIPTIC
    # The 87 x 87 fp32 tile occupies 30,276 bytes. The elliptic path always
    # refactorizes and never reuses a factor from the blocked incremental path.
    with (
        patch.object(solver, "_BLOCK_CHOLESKY_DIM", m.nv),
        patch.object(m.block_dim, "update_gradient_cholesky", threads),
    ):
        yield


if __name__ == "__main__":
    from types import SimpleNamespace

    import numpy as np
    import warp as wp

    wp.init()
    wp.set_device("cpu")
    m = SimpleNamespace(
        nv=87,
        nv_pad=96,
        block_dim=SimpleNamespace(update_gradient_cholesky=64),
        opt=SimpleNamespace(cone=types.ConeType.ELLIPTIC, solver=types.SolverType.NEWTON),
    )
    d = SimpleNamespace(nworld=4, nefc=wp.full(4, 189, dtype=int))
    rng = np.random.default_rng(314)
    x = rng.normal(size=(4, 87, 87))
    h = (x.transpose(0, 2, 1) @ x + 5 * np.eye(87)).astype(np.float32)
    # Only the active upper triangle and the first 87 gradient entries are valid.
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
    threshold = solver._BLOCK_CHOLESKY_DIM
    with fast_direction(m):
        solver._cholesky_factorize_solve(m, d, ctx)
    assert solver._BLOCK_CHOLESKY_DIM == threshold and m.block_dim.update_gradient_cholesky == 64
    np.testing.assert_array_equal(ctx.h.numpy(), padded)
    g = grad[:, :87].astype(float)
    solution = np.linalg.solve(h.astype(float), g[:, :, None])[:, :, 0]
    solution[-1] = 0.0  # The completed world must be skipped.
    for name, expected in (
        ("search", -solution),
        ("search_dot", (solution**2).sum(axis=1)),
        ("newton_decrement", (solution * g).sum(axis=1)),
    ):
        actual = getattr(ctx, name).numpy()
        np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=1e-6)
        print(name, "maximum absolute error", np.max(np.abs(actual - expected)))
