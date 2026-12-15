# SPDX-License-Identifier: Apache-2.0
"""Joint-sparse 3D elliptic contacts. Bake the column pattern, evaluate J at the current pose."""

from contextlib import contextmanager
from unittest.mock import patch

import numpy as np
import warp as wp
from mujoco_warp._src import constraint, types


def plan(m):
    assert m.is_sparse and m.opt.cone == types.ConeType.ELLIPTIC and m.opt.solver == types.SolverType.NEWTON
    assert not m.nflex and m.nmaxcondim == 3 and np.all(m.geom_condim.numpy() == 3)
    # The relative Jacobian omits common ancestors. Positive indices refer to
    # the second body, negative to the first, using one-based DOF numbers.
    ancestors = m.body_isdofancestor.numpy()[:, : m.nv].astype(bool)
    paths = np.zeros((m.nbody, m.nbody, 32), dtype=np.int32)
    for a, left in enumerate(ancestors):
        for b, right in enumerate(ancestors):
            active = np.flatnonzero(left != right)[::-1]
            if len(active) > 31:
                raise ValueError("Too many contact Jacobian columns for one warp")
            paths[a, b, 31] = len(active)
            paths[a, b, : len(active)] = np.where(right[active], 1, -1) * (active + 1)
    return wp.array(paths, device=m.body_weldid.device)


@wp.func_native("""
#ifdef __CUDA_ARCH__
    return __shfl_sync(0xffffffff,x,0);
#else
    return x;
#endif
""")
def _share(x: int) -> int: ...


@wp.func_native("""
#ifdef __CUDA_ARCH__
    __shared__ float data[4][32];
    data[0][lane]=x;
    data[1][lane]=y;
    data[2][lane]=z;
    data[3][lane]=speed;
    __syncwarp();
    if (lane<3) {
        float value=0.f;
        for (int k=0;k<nnz;++k) value+=data[lane][k]*data[3][k];
        wp::index(result,0,first+lane)=value;
    }
#endif
""")
def _velocity(
    x: float, y: float, z: float, speed: float, lane: int, nnz: int, first: int, result: wp.array2d[float]
): ...


@wp.kernel(enable_backward=False, grid_stride=False)
def _contacts(
    paths: wp.array3d[int],
    weld: wp.array[int],
    geom: wp.array[int],
    root: wp.array[int],
    nacon: wp.array[int],
    pair: wp.array[wp.vec2i],
    kind: wp.array[int],
    dist: wp.array[float],
    margin: wp.array[float],
    pos: wp.array[wp.vec3],
    frame: wp.array[wp.mat33],
    com: wp.array2d[wp.vec3],
    cdof: wp.array2d[wp.spatial_vector],
    qvel: wp.array2d[float],
    addr: wp.array2d[int],
    nefc: wp.array[int],
    nnz: wp.array[int],
    block: wp.array[int],
    blkadr: wp.array2d[int],
    nrow: wp.array2d[int],
    ids: wp.array2d[int],
    rowadr: wp.array2d[int],
    rowlen: wp.array2d[int],
    cols: wp.array3d[int],
    jac: wp.array3d[float],
    vel: wp.array2d[float],
    overflow: wp.array[int],
):
    c, lane = wp.tid()
    if c >= nacon[0] or not (kind[c] & types.ContactType.CONSTRAINT) or not (dist[c] - margin[c] < 0.0):
        return
    g = pair[c]
    a, b = weld[geom[g[0]]], weld[geom[g[1]]]
    width = paths[a, b, 31]
    first, base = wp.int32(0), wp.int32(0)
    if lane == 0:
        base = wp.atomic_add(nnz, 0, 3 * width)
        # Publish only complete rows, even when the caller has exhausted sparse storage.
        if base + 3 * width > jac.shape[2]:
            wp.atomic_or(overflow, 0, wp.static(types.OverflowType.NJMAX_NNZ))
            first = -1
        else:
            first = wp.atomic_add(nefc, 0, 3)
            if first + 3 > rowadr.shape[1]:
                wp.atomic_sub(nefc, 0, 3)
                wp.atomic_or(overflow, 0, wp.static(types.OverflowType.NEFC))
                first = -1
        if first < 0:
            for i in range(3):
                addr[c, i] = -1
    first, base = _share(first), _share(base)
    if first < 0:
        return
    if lane == 0:
        group = wp.atomic_add(block, 0, 1)
        blkadr[0, group] = first
        nrow[0, group] = 3
        for i in range(3):
            addr[c, i] = first + i
            ids[0, first + i] = c
            rowadr[0, first + i] = base + i * width
            rowlen[0, first + i] = width
    ds = wp.vec3()
    value = wp.vec3()
    v = wp.float32(0.0)
    for t in range(lane, width, wp.block_dim()):
        index = paths[a, b, t]
        j = wp.abs(index) - 1
        body = wp.where(index > 0, b, a)
        offset = pos[c] - com[0, root[body]]
        screw = cdof[0, j]
        p = wp.spatial_bottom(screw) + wp.cross(wp.spatial_top(screw), offset)
        if index < 0:
            p = -p
        value = wp.vec3()
        for i in range(3):
            for k in range(3):
                value[i] += frame[c][i, k] * p[k]
            cols[0, 0, base + i * width + t] = j
            jac[0, 0, base + i * width + t] = value[i]
        v = qvel[0, j]
        if wp.block_dim() == 1:
            ds += value * v
    if wp.block_dim() == 1:
        for i in range(3):
            vel[0, first + i] = ds[i]
    else:
        _velocity(value[0], value[1], value[2], v, lane, width, first, vel)


@contextmanager
def bake(m, d, paths):
    """Replace exactly the two stock sparse kernels during CUDA graph capture."""
    assert d.nworld == 1 and d.njmax == d.efc.J_rowadr.shape[1] and d.efc.J.shape[2] == d.njmax_nnz
    init = constraint._efc_contact_init(m.opt.cone, True, True)
    jac = constraint._efc_contact_jac_sparse(m.opt.cone)
    launch = wp.launch
    building = done = False

    def dispatch(kernel, *args, **kw):
        nonlocal building, done
        if kernel is jac:
            assert building
            building, done = False, True
            return
        if kernel is not init:
            return launch(kernel, *args, **kw)
        assert not building and kw["inputs"][7] is d.nacon
        building = True
        nnz = kw["outputs"][-1]
        c, e = d.contact, d.efc
        wp.launch_tiled(
            _contacts,
            dim=d.naconmax,
            block_dim=32,
            inputs=[
                paths,
                m.body_weldid,
                m.geom_bodyid,
                m.body_rootid,
                d.nacon,
                c.geom,
                c.type,
                c.dist,
                c.includemargin,
                c.pos,
                c.frame,
                d.subtree_com,
                d.cdof,
                d.qvel,
                c.efc_address,
                d.nefc,
                nnz,
                e.jtdaj_nblock,
                e.jtdaj_adr,
                e.jtdaj_nrow,
                e.id,
                e.J_rowadr,
                e.J_rownnz,
                e.J_colind,
                e.J,
                e.Jqvel,
                d.overflow,
            ],
        )

    with patch.object(wp, "launch", dispatch):
        yield
    assert done and not building
