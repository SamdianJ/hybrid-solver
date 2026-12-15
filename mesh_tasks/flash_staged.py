"""Scene-specific FlashNeRD ablation replacing MJWarp velocity, actuation and free acceleration stages."""

import argparse
import json
from unittest.mock import patch

import mujoco as mj
import mujoco_warp as mjw
import numpy as np
import warp as wp
from mujoco_warp._src import forward

import realtime
import run_bowls
import run_sharpa
from bowl_plan import KD, KP
from flash_native import inertia_tensor, sync_model
from flash_run import OUT, checkpoint
from flash_warp import Streaming


@wp.kernel
def servo(
    q: wp.array2d[float],
    v: wp.array2d[float],
    target: wp.array2d[float],
    ratio: wp.array[float],
    error: wp.array2d[float],
):
    j = wp.tid()
    error[0, j] = target[0, j] - q[0, j] - ratio[j] * v[0, j]


@wp.kernel
def free(
    proposal: wp.array[float],
    q: wp.array2d[float],
    v: wp.array2d[float],
    gravity: wp.vec3,
    com: wp.vec3,
    inertia: wp.vec3,
    smooth: wp.array2d[float],
):
    j = wp.tid()
    if j < 57:
        smooth[0, j] = proposal[j]
        return
    # Torque-free, unconstrained rigid bodies. Angular velocities are body-local.
    a = 57 + (j - 57) * 7
    b = 57 + (j - 57) * 6
    rot = wp.quat(q[0, a + 4], q[0, a + 5], q[0, a + 6], q[0, a + 3])
    omega = wp.vec3(v[0, b + 3], v[0, b + 4], v[0, b + 5])
    alpha = wp.cw_div(wp.cross(wp.cw_mul(inertia, omega), omega), inertia)
    linear = gravity - wp.quat_rotate(rot, wp.cross(alpha, com) + wp.cross(omega, wp.cross(omega, com)))
    for i in range(3):
        smooth[0, b + i] = linear[i]
        smooth[0, b + i + 3] = alpha[i]


@wp.kernel
def detect_risk(
    count: wp.array[int],
    a: wp.array[int],
    b: wp.array[int],
    features: wp.array[float],
    proposal: wp.array[float],
    dt: float,
    state: wp.array[int],
):
    i = wp.tid()
    # Hand shapes are 0..51. Bowl-table support persists even when the hand is well clear.
    risk = i < count[0] and wp.min(a[i], b[i]) < 52
    if i < 228 and (not wp.isfinite(features[i]) or wp.abs(features[i]) >= 4.5):
        risk = True
    if i < 57 and (not wp.isfinite(proposal[i]) or wp.abs(proposal[i]) * dt >= 1.0):
        risk = True
    if risk:
        wp.atomic_max(state, 0, int(0.30 / dt) + 1)


@wp.kernel
def select_solver(state: wp.array[int], use_analytic: wp.array[int]):
    use_analytic[0] = int(state[0] > 0)
    state[0] = wp.max(0, state[0] - 1)
    state[1] += use_analytic[0]


def bowl_constants(m):
    assert (m.nv, m.nq, m.nu, m.nbody, m.na, m.ntendon) == (87, 92, 57, 75, 0, 0)
    assert m.opt.integrator == mj.mjtIntegrator.mjINT_IMPLICITFAST
    assert m.opt.solver == mj.mjtSolver.mjSOL_NEWTON and not m.actuator_forcelimited.any()
    assert not (m.opt.density or m.opt.viscosity or m.body_gravcomp[-5:].any())
    assert not (m.dof_damping[-30:].any() or m.dof_armature[-30:].any())
    inertia = inertia_tensor(m.body_inertia[-5:], m.body_iquat[-5:])
    diagonal = np.diag(inertia[-1])
    np.testing.assert_allclose(inertia, np.tile(np.diag(diagonal), (5, 1, 1)), atol=1.0e-8)
    np.testing.assert_allclose(m.body_ipos[-5:], np.tile(m.body_ipos[-1], (5, 1)))
    return wp.vec3(*m.opt.gravity), wp.vec3(*m.body_ipos[-1]), wp.vec3(*diagonal)


class Servo(Streaming):
    def __init__(self, adaptive4=False):
        super().__init__(checkpoint("servo4.npz" if adaptive4 else "servo.npz"))
        self.ratio = wp.array(KD / KP, dtype=float)
        self.error = wp.empty((1, 57), dtype=float)

    def predict(self, q, v, target, force):
        wp.launch(servo, 57, inputs=[q, v, target, self.ratio, self.error])
        return super().predict(q, v, self.error, force)


def run(args):
    model = Servo(args.adaptive4)
    out = OUT / args.trial / ("staged_guard" if args.guard else "staged")
    dt = 0.00125 if args.adaptive4 else 0.0005
    state, use_analytic = wp.zeros(2, dtype=int), wp.zeros(1, dtype=int)
    contacts = None
    cls = run_bowls.nt.solvers.SolverMuJoCo

    pipeline = run_sharpa.pipeline
    constants = None

    def checked_pipeline(*args, **kwargs):
        nonlocal constants, contacts
        parts = pipeline(*args, **kwargs)
        contacts = parts[2]
        constants = bowl_constants(sync_model(parts[1]))
        return parts

    def staged(engine):
        m, d = engine.mjw_model, engine.mjw_data
        assert not m.sensor_rne_postconstraint and d.nworld == 1
        assert constants is not None
        forward.fwd_position(m, d, factorize=False)
        proposal = model.predict(d.qpos, d.qvel, d.ctrl, d.qfrc_applied)

        def analytical():
            forward.fwd_velocity(m, d)
            forward.fwd_actuation(m, d)
            forward.fwd_acceleration(m, d, factorize=True)

        def learned():
            wp.launch(free, 62, inputs=[proposal, d.qpos, d.qvel, *constants, d.qacc_smooth])
            mjw.mul_m(m, d, d.qfrc_smooth, d.qacc_smooth)

        if args.guard:
            wp.launch(
                detect_risk,
                contacts.rigid_contact_max,
                inputs=[
                    contacts.rigid_contact_count,
                    contacts.rigid_contact_shape0,
                    contacts.rigid_contact_shape1,
                    model.x,
                    proposal,
                    dt,
                    state,
                ],
            )
            wp.launch(select_solver, 1, inputs=[state, use_analytic])
            wp.capture_if(use_analytic, on_true=analytical, on_false=learned)
        else:
            learned()
        forward.solver.solve(m, d)
        forward.implicit(m, d)

    with (
        patch.object(run_sharpa, "pipeline", checked_pipeline),
        patch.object(realtime, "OUT", out),
        patch.object(cls, "_mujoco_warp_step", staged),
    ):
        # Match the route4 and io10 controls, including all substep audits.
        flags = (
            "adaptive4 bowls --steps 4 --reduction adaptive" if args.adaptive4 else "full10 bowls --steps 10"
        )
        flags += " --capacity 384 --batch --broad explicit --hydro-routes --grid 32768"
        config = realtime.parse_args([*flags.split(), "--seed", str(args.seed)])
        result = realtime.experiment(config, save_metrics=False)
    assert int(model.step.numpy()[0]) == result["steps"]
    result["flash_model"] = "servo4" if args.adaptive4 else "servo"
    result["flash_guard"] = args.guard
    result["analytical_steps"] = int(state.numpy()[1])
    result["learned_fraction"] = 1 - result["analytical_steps"] / result["steps"]
    print("Learned fraction", result["learned_fraction"])
    path = out / config.trial / "bowls" / "hydro" / str(args.seed) / "metrics.json"
    path.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("trial")
    p.add_argument("--seed", type=int, default=3)
    p.add_argument("--adaptive4", action="store_true")
    p.add_argument(
        "--guard",
        action="store_true",
        help="Use full analytic free dynamics for hand contact and large inputs",
    )
    wp.config.log_level = wp.LOG_WARNING
    wp.init()
    wp.set_device("cuda:0")
    run(p.parse_args())
