"""CPU checks of the bowl equations and the robot's closed-loop approach before first hand contact."""

import argparse
import json

import mujoco as mj
import numpy as np
import warp as wp

import run_bowls
from bowl_plan import PERIOD
from flash_native import sync_model
from flash_run import OUT, checkpoint
from flash_staged import Servo, bowl_constants, free
from flash_warp import Streaming
from run_sharpa import pipeline
from sharpa import ROOT


def main(seed):
    scene = run_bowls.scene()
    stations = run_bowls.layout(seed)
    command = run_bowls.planner(scene, stations)
    robot, _ = run_bowls.build(scene, "convex", command(0)[0], stations)
    # Exercise the same Newton-to-MJWarp template and principal-axis check as the GPU scripts.
    _, engine, *_ = pipeline(robot, "convex", 768)
    m = sync_model(engine)
    m.opt.disableflags |= int(mj.mjtDisableBit.mjDSBL_CONTACT)
    constants = bowl_constants(m)
    d = mj.MjData(m)
    arrays = [wp.empty((1, n), dtype=float) for n in (92, 87, 57, 87, 87)]
    q, v, ctrl, force, acc = [a.numpy()[0] for a in arrays]
    pred = wp.zeros(57, dtype=float)
    rng = np.random.default_rng(12)
    max_err = 0.0
    for _ in range(128):
        d.qvel[57:] = rng.uniform(-10, 10, 30)
        quat = rng.normal(size=(5, 4))
        d.qpos[57:].reshape(5, 7)[:, 3:] = quat / np.linalg.norm(quat, axis=1, keepdims=True)
        q[:] = d.qpos
        v[:] = d.qvel
        mj.mj_forward(m, d)
        wp.launch(free, 62, inputs=[pred, arrays[0], arrays[1], *constants, arrays[4]])
        max_err = max(max_err, float(max(abs(acc[57:] - d.qacc_smooth[57:]))))
    assert max_err < 1.0e-4
    out = {"instances": 640, "bowl_accel_max_error": max_err}

    # Omit contact only in this preflight. Table support does not couple to the robot before grasp.
    cmd = np.array([command(i * PERIOD)[1] for i in range(420)], dtype="f")
    for mode, nerd, steps in [
        ("raw", Streaming(checkpoint("free.npz")), 10),
        ("servo", Servo(), 10),
        ("servo4", Servo(True), 4),
    ]:
        if seed != 3 and mode == "raw":
            continue
        teacher = "teacher_3_s4_adaptive" if steps == 4 else "teacher_3"
        trace_path = ROOT / "results/neural" / teacher / "hydro.npz"
        if seed != 3:
            # These saved layouts provide setpoints only. Compare to the same-step native free rollout.
            trace_path = ROOT / f"results/table_bowls/sdf_{seed}.npz"
        with np.load(trace_path) as trace:
            joint, targets = trace["joint"], trace["targets"]
            assert not trace["touch"][:420].any()
        m.opt.timestep = PERIOD / steps
        d = mj.MjData(m)
        truth = mj.MjData(m)
        d.qpos[:57] = truth.qpos[:57] = joint[0, :57]
        peak = 0.0
        errors = []
        for i in range(420 * steps):
            q[:] = d.qpos
            v[:] = d.qvel
            ctrl[:] = targets[i // steps]
            force[:57] = cmd[i // steps]
            force[57:] = 0
            d.ctrl[:] = ctrl
            d.qfrc_applied[:] = force
            if seed != 3:
                truth.ctrl[:] = ctrl
                truth.qfrc_applied[:] = force
                mj.mj_step(m, truth)
            mj.mj_fwdPosition(m, d)
            mj.mj_fwdVelocity(m, d)
            mj.mj_fwdActuation(m, d)
            mj.mj_fwdAcceleration(m, d)
            pred = nerd.predict(*arrays[:4])
            wp.launch(free, 62, inputs=[pred, arrays[0], arrays[1], *constants, arrays[4]])
            errors.append(np.sqrt(np.mean((d.qacc_smooth[:57] - acc[:57]) ** 2)))
            d.qacc_smooth[:] = acc
            mj.mj_mulM(m, d, d.qfrc_smooth, d.qacc_smooth)
            mj.mj_fwdConstraint(m, d)
            mj.mj_implicit(m, d)
            if (i + 1) % steps == 0:
                reference = joint[(i + 1) // steps, :57] if seed == 3 else truth.qpos[:57]
                err = float(max(abs(d.qpos[:57] - reference)))
                assert np.isfinite(err)
                peak = max(peak, err)
                if err > 0.1:
                    break
        out[mode] = {
            "steps": i + 1,
            "peak_q_error_rad": peak,
            "mean_accel_rmse_rad_s2": float(np.mean(errors)),
        }
        print(mode, out[mode])
        if mode != "raw":
            assert peak < 0.01 and i + 1 == 420 * steps
    name = "preflight.json" if seed == 3 else f"preflight_{seed}.json"
    (OUT / name).write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    wp.config.log_level = wp.LOG_WARNING
    wp.init()
    wp.set_device("cpu")
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, choices=(3, 101, 499), default=3)
    main(p.parse_args().seed)
