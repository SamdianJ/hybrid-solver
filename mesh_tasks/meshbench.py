import argparse
import json
import time
from pathlib import Path

import mujoco_warp
import newton as nt
import numpy as np
import trimesh as tr
import warp as wp

import wuji
from check import evaluate

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "assets"
FILES = {"bowl": "Bowl016.obj", "bolt": "factory_bolt_m20_loose.obj", "nut": "nut.obj"}


def load(name):
    a = tr.load(ASSETS / FILES[name], force="mesh")
    a.merge_vertices(merge_tex=True, merge_norm=True)
    return a


def shapes(name, mode):
    if mode == "convex":
        with np.load((ASSETS / FILES[name]).with_suffix(".npz")) as parts:
            return [
                nt.Mesh(parts[f"{i}_v"].astype("f"), parts[f"{i}_f"].astype("i").flatten(), compute_inertia=False)
                for i in range(len(parts.files) // 2)
            ]
    a = load(name)
    assert a.is_volume, name
    mesh = nt.Mesh(np.asarray(a.vertices, "f"), a.faces.flatten().astype("i"), compute_inertia=False)
    res = 192 if name == "bowl" else 256
    mesh.build_sdf(max_resolution=res, narrow_band_range=(-0.003, 0.003), margin=0.002, cache_dir=ROOT / "cache")
    return [mesh]


def add(builder, mode, idx, parts, mu):
    cfg = nt.ModelBuilder.ShapeConfig(
        density=0,
        mu=mu,
        ke=2e6,
        kd=2500,
        kh=2e11,
        mu_torsional=0,
        mu_rolling=0,
        is_hydroelastic=mode == "hydro",
        gap=0.0,
    )
    fn = builder.add_shape_convex_hull if mode == "convex" else builder.add_shape_mesh
    for part in parts:
        fn(body=idx, mesh=part, cfg=cfg)


def stack(b, mode, n, grasp):
    parts = shapes("bowl", mode)
    b.add_ground_plane(cfg=nt.ModelBuilder.ShapeConfig(mu=0.6, ke=2e6, kd=2500, gap=0))
    if grasp:
        wuji.build(b, "right", mode)
        wuji.build(b, "left", mode)
        n = len(wuji.PICK_Y) + 1
    for i in range(n):
        p = wp.vec3(0.0028 * np.sin(0.76 * i), 0.0028 * np.cos(0.76 * i), 0.039 + i * 0.033)
        q = wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), float(0.036 * np.sin(i * 0.81)))
        if grasp:
            p = wp.vec3(0.0, ([0] + wuji.PICK_Y)[i], 0.038)
            q = wp.quat_identity()
        add_bowl(b, mode, parts, i, p, q)
    print("parts", len(parts), flush=True)


def add_bowl(b, mode, parts, i, p, q):
    body = b.add_body(
        label=f"bowl{i}",
        xform=wp.transform(p, q),
        mass=0.5,
        com=wp.vec3(-0.000037, 0.000025, -0.023326),
        inertia=wp.diag(wp.vec3(0.00053747, 0.00053997, 0.0007292)),
        lock_inertia=True,
    )
    add(b, mode, body, parts, 0.55)


def factory(b, mode):
    add(b, mode, -1, shapes("bolt", mode), 0.09)
    z = 0.04325
    nut = b.add_link(
        label="nut",
        mass=0.06357,
        com=wp.vec3(0.0, 0.0, 0.028),
        inertia=wp.diag(wp.vec3(6.8e-6, 6.8e-6, 1.1e-5)),
        lock_inertia=True,
    )
    axis = nt.ModelBuilder.JointDofConfig
    j = b.add_joint_d6(
        -1,
        nut,
        parent_xform=wp.transform(wp.vec3(0.0, 0.0, z), wp.quat_identity()),
        linear_axes=[axis(axis=(0.0, 0.0, 1.0), damping=0.25)],
        angular_axes=[axis(axis=(0.0, 0.0, 1.0), armature=0.00004, damping=0.001)],
    )
    b.add_articulation([j])
    add(b, mode, nut, shapes("nut", mode), 0.09)


OUT = ROOT / "results"
MODES = ("convex", "sdf", "hydro")
TASKS = ("stack", "wuji", "factory")


def run(task, mode):
    b = nt.ModelBuilder()
    if task == "factory":
        factory(b, mode)
    else:
        stack(b, mode, 12, task == "wuji")
    model = b.finalize()
    mx = 768 if task == "stack" else 512
    pipe = nt.CollisionPipeline(model, reduce_contacts=True, broad_phase="sap", rigid_contact_max=mx)
    contacts = pipe.contacts()
    solver = nt.solvers.SolverMuJoCo(
        model,
        use_mujoco_contacts=False,
        use_mujoco_cpu=False,
        solver="newton",
        integrator="implicitfast",
        cone="elliptic",
        njmax=mx * 3 + 80,
        nconmax=mx,
        iterations=30,
        ls_iterations=50,
        impratio=5.0,
        disable_sensors=True,
    )
    s, t = model.state(), model.state()
    control = model.control()
    nt.eval_fk(model, model.joint_q, model.joint_qd, s)
    data = solver.mjw_data
    dt = 0.001 if task == "wuji" else 0.0005
    frames = {"stack": 200, "factory": 320, "wuji": 1900}[task]
    repeats = 10 if task == "stack" else 5
    interval = 2 * dt * repeats
    print("capture", task, mode, model.body_count, model.shape_count, flush=True)
    with wp.ScopedCapture() as cap:
        for src, dst in ((s, t), (t, s)):
            src.clear_forces()
            pipe.collide(src, contacts)
            solver.step(src, dst, control, contacts, dt)
    targets = control.joint_target_q.numpy().copy()
    events = [wp.Event(enable_timing=True) for _ in range(2)]
    body = [s.body_q.numpy().copy()]
    joint = [s.joint_q.numpy().copy()]
    stats = []
    commands = []
    start = time.perf_counter()
    for i in range(frames):
        if task == "factory":
            vel = s.joint_qd.numpy()[1]
            torque = np.clip(0.006 * (-9.0 - vel) - 0.009, -0.05, 0.05)
            control.joint_f.assign(np.array([0.0, torque], "f"))
            commands.append([torque])
        if task == "wuji":
            targets[:46] = np.r_[wuji.target(i * interval, "right"), wuji.target(i * interval, "left")]
            control.joint_target_q.assign(targets)
            commands.append(targets[:46].copy())
        wp.record_event(events[0])
        for _ in range(repeats):
            wp.capture_launch(cap.graph)
        wp.record_event(events[1])
        body.append(s.body_q.numpy().copy())
        joint.append(s.joint_q.numpy().copy())
        ms = wp.get_event_elapsed_time(*events)
        c = int(contacts.rigid_contact_count.numpy()[0])
        k = contacts.rigid_contact_stiffness
        nactive = int(np.count_nonzero(k.numpy()[:c] > 0)) if k is not None else 0
        stats.append(
            [
                ms,
                c,
                nactive,
                int(data.nacon.numpy()[0]),
                int(data.nefc.numpy()[0]),
                int(data.solver_niter.numpy()[0]),
            ]
        )
        if c >= mx or data.overflow.numpy().any() or not np.isfinite(body[-1]).all():
            raise RuntimeError(f"capacity or state error at {task} {mode} {i}")
    elapsed = time.perf_counter() - start
    timepoints = np.arange(frames + 1) * interval
    stats = np.asarray(stats)
    body = np.asarray(body)
    joint = np.asarray(joint)
    if stats[:, 3].max() == 0 or (mode == "hydro") != (stats[:, 2].max() > 0):
        raise RuntimeError("No MJWarp contacts or missing/unexpected hydroelastic stiffness")
    info = dict(
        task=task,
        mode=mode,
        device=wp.get_device().name,
        newton=nt.__version__,
        warp=wp.__version__,
        mujoco_warp=mujoco_warp.__version__,
        dt=dt,
        steps=frames * repeats * 2,
        shapes=model.shape_count,
        wall_s=elapsed,
        steps_per_s=round(2000 * repeats / stats[1:, 0].mean()),
        peak_contacts=int(stats[:, 1].max()),
        peak_hydro=int(stats[:, 2].max()),
        peak_mjw_contacts=int(stats[:, 3].max()),
        peak_nefc=int(stats[:, 4].max()),
        peak_iterations=int(stats[:, 5].max()),
        **evaluate(task, timepoints, body, joint),
    )
    print(json.dumps(info), flush=True)
    key = f"{task}_{mode}"
    OUT.mkdir(exist_ok=True)
    np.savez_compressed(
        OUT / f"{key}.npz",
        t=timepoints,
        body=body,
        joint=joint,
        command=commands,
        stats=stats,
        labels=model.body_label,
    )
    (OUT / f"{key}.json").write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=TASKS)
    parser.add_argument("--mode", choices=MODES)
    args = parser.parse_args()
    wp.config.log_level = wp.LOG_WARNING
    wp.init()
    wp.set_device("cuda:0")
    for task in [args.task] if args.task else TASKS:
        for mode in [args.mode] if args.mode else MODES:
            run(task, mode)
