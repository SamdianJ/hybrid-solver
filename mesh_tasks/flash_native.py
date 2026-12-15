"""Native single-world MuJoCo stages for external MJWarp contacts, compiled in a temporary directory."""

import ctypes
import subprocess
import tempfile
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation


def inertia_tensor(principal, orientation):
    rotation = Rotation.from_quat(orientation[..., [1, 2, 3, 0]]).as_matrix()
    return (rotation * principal[..., None, :]) @ np.swapaxes(rotation, -1, -2)


def sync_model(engine):
    """Validate the one-world model before capture. Equivalent principal axes can be permuted."""
    m, w = engine.mj_model, engine.mjw_model
    assert (m.nbody, m.nq, m.nv, m.nu) in {(75, 92, 87, 57), (32, 31, 31, 29), (32, 36, 35, 29)}
    n = 5 if m.nv == 87 else 1
    actual = inertia_tensor(w.body_inertia.numpy()[0, -n:], w.body_iquat.numpy()[0, -n:])
    template = inertia_tensor(m.body_inertia[-n:], m.body_iquat[-n:])
    np.testing.assert_allclose(actual, template, atol=1e-8)
    np.testing.assert_allclose(actual, engine.model.body_inertia.numpy()[-n:], atol=1e-8)
    engine._sync_mjw_inertias_to_mjc_cpu()
    # Unbounded joints use different placeholder ranges in the two representations.
    m.jnt_range[:] = w.jnt_range.numpy()[0]
    m.jnt_actfrcrange[:] = w.jnt_actfrcrange.numpy()[0]
    for key in (
        "body_mass",
        "body_ipos",
        "body_inertia",
        "body_iquat",
        "body_gravcomp",
        "dof_armature",
        "dof_damping",
        "dof_frictionloss",
        "dof_solref",
        "dof_solimp",
        "jnt_solref",
        "jnt_solimp",
        "jnt_stiffness",
        "actuator_gainprm",
        "actuator_biasprm",
        "actuator_gear",
        "qpos0",
    ):
        values = getattr(w, key).numpy()[0]
        np.testing.assert_allclose(getattr(m, key), values, rtol=1e-5, atol=1e-7, err_msg=key)
    m.opt.gravity[:] = w.opt.gravity.numpy()[0]
    mj.mj_setConst(m, mj.MjData(m))
    np.testing.assert_allclose(m.body_invweight0[-n:], w.body_invweight0.numpy()[0, -n:], rtol=2.0e-4)
    print("Manipulated object inertia verified", actual[-1].diagonal())
    return m


_SOURCE = r"""
#include <mujoco/mujoco.h>
#include <math.h>

// This runs while the GPU produces contacts. Model contact masks must first be cleared.
void prepare(const mjModel* m, mjData* d) {
    mj_fwdPosition(m, d);
    mj_fwdVelocity(m, d);
    mj_fwdActuation(m, d);
    mj_fwdAcceleration(m, d);
}

// Same COM linear and angular velocities as Newton eval_fk, after the integrated pose update.
void velocities(const mjModel* m, mjData* d, float* twists) {
    mj_comPos(m, d);
    mj_comVel(m, d);
    for (int b = 1; b < m->nbody; ++b) {
        mjtNum v[6];
        mj_objectVelocity(m, d, mjOBJ_BODY, b, v, 0);
        for (int j = 0; j < 6; ++j) twists[(b-1)*6+j] = v[(j+3)%6];
    }
}

// Buffer layout matches flash_hybrid.pack(). Every contact goes through mj_addContact.
int finish(const mjModel* m, mjData* d, const float* data, float* poses, float* twists, long long* stats) {
    if (d->ncon) return -1;
    int count = (int)data[0];
    int capacity = (int)data[2];
    if ((capacity != 512 && capacity != 768) || count < 0 || count >= capacity || data[1] >= capacity) return -2;
    for (int i = 0; i < count; ++i) {
        const float* a = data + (i+1)*32;
        mjContact c = {0};
        c.dist = a[0];
        c.includemargin = a[1];
        c.dim = (int)a[2];
        c.geom1 = c.geom[0] = (int)a[3];
        c.geom2 = c.geom[1] = (int)a[4];
        if (c.geom1 < 0 || c.geom2 < 0 || c.geom1 >= m->ngeom || c.geom2 >= m->ngeom) return -3;
        for (int j=0; j<3; ++j) c.pos[j] = a[5+j];
        for (int j=0; j<9; ++j) c.frame[j] = a[8+j];
        for (int j=0; j<5; ++j) {
            c.friction[j] = a[17+j];
            c.solimp[j] = a[22+j];
        }
        for (int j=0; j<2; ++j) {
            c.solref[j] = a[27+j];
            c.solreffriction[j] = a[29+j];
            c.flex[j] = c.elem[j] = c.vert[j] = -1;
        }
        c.exclude = (c.dist >= c.includemargin);
        c.efc_address = -1;
        if (mj_addContact(m, d, &c)) return -4;
    }
    mj_makeConstraint(m, d);
    mj_island(m, d);
    mj_projectConstraint(m, d);
    // The GPU work overlapped mj_fwdVelocity, so fill the new contact reference velocities.
    mj_referenceConstraint(m, d);
    if (d->ncon != count || (data[1] > 0 && count == 0) || count > data[1]) return -5;
    mj_fwdConstraint(m, d);
    mj_implicit(m, d);

    int peak = 0;
    for (int i=0; i<mjNISLAND; ++i) {
        if (d->solver_niter[i] > peak) peak = d->solver_niter[i];
    }
    stats[0]++;
    if (peak > stats[1]) stats[1] = peak;
    if (peak >= m->opt.iterations) stats[2]++;
    for (int i=0; i<mjNWARNING; ++i) {
        if (d->warning[i].number) stats[3] |= 1LL << i;
    }
    if (data[1] > stats[4]) stats[4] = (int)data[1];
    if (count > stats[5]) stats[5] = count;
    if (d->nefc > stats[6]) stats[6] = d->nefc;
    stats[7] += count;
    stats[8] += peak;
    stats[9] += (int)data[1];
    for (int i=0; i<m->nv; ++i) if (!isfinite(d->qvel[i])) return -6;
    for (int i=0; i<m->nq; ++i) if (!isfinite(d->qpos[i])) return -7;


    // The pose upload for the next step needs the integrated state, not the pre-step transforms.
    mj_kinematics(m, d);
    velocities(m, d, twists);
    for (int b = 1; b < m->nbody; ++b) {
        float* pose = poses + (b-1)*7;
        for (int j=0; j<3; ++j) {
            pose[j] = d->xpos[b*3+j];
            pose[j+3] = d->xquat[b*4+j+1];
        }
        pose[6] = d->xquat[b*4];
    }
    return count;
}
"""


def native():
    folder = Path(mj.__file__).parent
    with tempfile.TemporaryDirectory(prefix="flash_wuji_") as path:
        library = Path(path) / "stages.so"
        subprocess.run(
            [
                "cc",
                "-shared",
                "-O3",
                "-fPIC",
                "-I",
                str(folder / "include"),
                "-x",
                "c",
                "-",
                "-x",
                "none",
                str(next(folder.glob("libmujoco.so.*"))),
                "-o",
                str(library),
            ],
            input=_SOURCE,
            text=True,
            check=True,
        )
        lib = ctypes.CDLL(str(library))
    lib.prepare.argtypes = [ctypes.c_void_p] * 2
    lib.prepare.restype = None
    lib.velocities.argtypes = [ctypes.c_void_p] * 3
    lib.velocities.restype = None
    lib.finish.argtypes = [ctypes.c_void_p] * 6
    lib.finish.restype = ctypes.c_int
    return lib
