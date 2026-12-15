"""Train FlashNeRD on servo-error coordinates and perturbed free dynamics, using only transfers 1–3."""

import argparse
import json
import time

import mujoco as mj
import newton as nt
import numpy as np
import torch
import warp as wp
from newton_neural.models import FlashNeRD

from bowl_plan import CYCLE, KD, KP, PERIOD, scene
from flash_train import DT, OUT, N, assess, build, dataset, fit, model_from_robot


def error_features(frames):
    error = frames["joint_target_q"] - frames["joint_q"]
    error = error - torch.as_tensor(KD / KP, dtype=torch.float32) * frames["joint_qd"]
    return {**frames, "joint_target_q": error}


def augment(frames, stations, split, dt):
    # Perturb feedback coordinates independently, breaking correlations in the nominal trajectory.
    robot, _ = build(scene(), "convex", frames["joint_q"][0].numpy(), stations)
    engine = nt.solvers.SolverMuJoCo(
        robot, use_mujoco_cpu=True, use_mujoco_contacts=True, disable_sensors=True
    )
    m = engine.mj_model
    m.opt.timestep = dt
    m.opt.disableflags |= int(mj.mjtDisableBit.mjDSBL_CONTACT)
    d = mj.MjData(m)
    assert m.nu == N
    q, v, target, force = [x[:split].clone() for x in frames.values()]
    q += torch.randn_like(q) * torch.tensor(np.where(KP == 6, 0.004, 0.0004), dtype=torch.float32)
    v += torch.randn_like(v) * torch.tensor(np.where(KP == 6, 0.12, 0.03), dtype=torch.float32)
    y = np.empty(q.shape, dtype="f")
    for i, row in enumerate(zip(q.numpy(), v.numpy(), target.numpy(), force.numpy(), strict=True)):
        d.qpos[:N], d.qvel[:N], d.ctrl[:], d.qfrc_applied[:N] = row
        mj.mj_fwdPosition(m, d)
        mj.mj_fwdVelocity(m, d)
        mj.mj_fwdActuation(m, d)
        mj.mj_fwdAcceleration(m, d)
        y[i] = d.qacc_smooth[:N]
    extra = dict(zip(frames, [q, v, target, force], strict=True))
    return {k: torch.cat([x[:split], extra[k]]) for k, x in frames.items()}, torch.from_numpy(y)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--adaptive4", action="store_true")
    adaptive4 = parser.parse_args().adaptive4
    dt = PERIOD / 4 if adaptive4 else DT
    split = round(3 * CYCLE / dt)
    name = "servo4" if adaptive4 else "servo"
    torch.manual_seed(12)
    wp.config.log_level = wp.LOG_WARNING
    wp.init()
    wp.set_device("cpu")
    frames, smooth, stations = dataset(3, adaptive4)
    model = model_from_robot(frames["joint_q"][0].numpy(), stations, dt)
    data, jitter = augment(frames, stations, split, dt)
    start = time.perf_counter()
    fit(model, error_features(data), torch.cat([smooth[:split], jitter]), 3000)
    info = {
        "dt": dt,
        "train_seconds": time.perf_counter() - start,
        "updates": 3000,
        "train_samples": split,
        "additional_mujoco_perturbations": len(jitter),
    }
    model.save(OUT / f"{name}.pt")
    saved = FlashNeRD.load(OUT / f"{name}.pt", device="cpu").eval()
    np.savez(
        OUT / f"{name}.npz",
        **{
            k: v.numpy()
            for k, v in saved.state_dict().items()
            if k.startswith("network.") or k.endswith((".mean", ".std"))
        },
    )
    torch.set_num_threads(1)
    info["heldout"] = assess(
        saved, error_features({k: v[split:] for k, v in frames.items()}), smooth[split:], dt
    )
    print(info)
    (OUT / f"{name}.json").write_text(json.dumps(info, indent=2) + "\n")
