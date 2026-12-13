"""G1 and two Wuji hands stacking five unrestrained Bowl016 objects."""

import argparse
import json
import time

import mujoco as mj
import newton as nt
import numpy as np
import warp as wp
from scipy.spatial.transform import Rotation as R

import meshbench as bench
import wuji
from bowl_plan import (
    CYCLE,
    DEFAULT_SEED,
    KD,
    KP,
    OUT,
    PERIOD,
    TABLE,
    TOP_CENTER,
    TOP_HALF,
    layout,
    planner,
    scene,
)
from run_sharpa import capture
from sharpa import DT


def build(m, mode, initial, stations):
    b = nt.ModelBuilder()
    d = mj.MjData(m)
    mj.mj_forward(m, d)
    ids = {}
    joints = []
    for i in range(m.jnt_bodyid[12], m.nbody):
        link = m.body(i)
        o = R.from_quat(link.iquat[[1, 2, 3, 0]]).as_matrix()
        tensor = o @ np.diag(link.inertia) @ o.T
        idx = b.add_link(
            label=link.name,
            mass=float(link.mass[0]),
            com=wp.vec3(*link.ipos),
            inertia=wp.mat33(*tensor.ravel()),
            lock_inertia=True,
        )
        ids[i] = idx
        parent = ids.get(int(link.parentid[0]), -1)
        pos, quat = (link.pos, link.quat) if parent != -1 else (d.xpos[i] - [0.0, 0.0, TABLE], d.xquat[i])
        frame = wp.transform(wp.vec3(*pos), wp.quat(*quat[[1, 2, 3, 0]]))
        j = int(link.jntadr[0])
        if j < 0:
            joints.append(b.add_joint_fixed(parent, idx, parent_xform=frame))
        else:
            k = j - 12
            joints.append(
                b.add_joint_revolute(
                    parent,
                    idx,
                    parent_xform=frame,
                    axis=wp.vec3(*m.jnt_axis[j]),
                    limit_lower=float(m.jnt_range[j, 0]),
                    limit_upper=float(m.jnt_range[j, 1]),
                    effort_limit=float(m.jnt_actfrcrange[j, 1]),
                    armature=0.00012 if KP[k] == 6 else 0.008,
                    target_ke=float(KP[k]),
                    target_kd=float(KD[k]),
                )
            )
        if "palm" in link.name or "finger" in link.name:
            side, key = link.name.split("_", 1)
            wuji.collider(b, idx, side, key, mode)
    b.add_articulation(joints, label="g1_wuji")
    b.joint_q[:] = initial.tolist()
    b.add_shape_box(
        body=-1,
        xform=wp.transform(wp.vec3(*TOP_CENTER), wp.quat_identity()),
        hx=TOP_HALF[0],
        hy=TOP_HALF[1],
        hz=TOP_HALF[2],
        cfg=nt.ModelBuilder.ShapeConfig(mu=0.6, ke=2e6, kd=2500, gap=0),
    )
    parts = bench.shapes("bowl", mode)
    for i, (x, y) in enumerate(stations):
        bench.add_bowl(b, mode, parts, i, wp.vec3(x, y, 0.038), wp.quat_identity())
    if mode == "convex":
        # Multiple convex pieces can contact the same rim simultaneously.
        b.shape_material_ke[53:] = [8e4] * (5 * len(parts))
        b.shape_material_kd[53:] = [520.0] * (5 * len(parts))
    model = b.finalize()
    assert model.joint_dof_count == 87 and model.shape_count == 53 + 5 * len(parts)
    return model, len(parts)


def run(mode, cycles, opened, seed):
    m = scene()
    stations = layout(seed)
    command = planner(m, stations, opened)
    initial = command(0)[0]
    model, parts = build(m, mode, initial, stations)
    mx = 768
    print("built", model.body_count, model.shape_count)
    _pipe, solver, contacts, ctrl, s, _t, cap = capture(model, mode, mx)
    data = solver.mjw_data
    joint = [s.joint_q.numpy().copy()]
    body = [s.body_q.numpy().copy()]
    targets = []
    stats = []
    touch = []
    ev = [wp.Event(enable_timing=True) for _ in range(2)]
    forces = np.zeros(model.joint_dof_count, "f")
    setpoints = np.zeros(ctrl.joint_target_q.shape, "f")
    last = initial
    start = time.perf_counter()
    for i in range(round((cycles * CYCLE + 0.6) / PERIOD)):
        target, gravity = command(min(i * PERIOD, cycles * CYCLE - 1e-5))
        lead = (target - last) * KD / KP / PERIOD
        last = target
        setpoints[:57] = target + np.clip(lead, -0.06, 0.06)
        targets.append(setpoints[:57].copy())
        forces[:57] = gravity
        ctrl.joint_target_q.assign(setpoints)
        ctrl.joint_f.assign(forces)
        wp.record_event(ev[0])
        for _ in range(round(PERIOD / DT / 2)):
            wp.capture_launch(cap.graph)
        wp.record_event(ev[1])
        joint.append(s.joint_q.numpy().copy())
        body.append(s.body_q.numpy().copy())
        ms = wp.get_event_elapsed_time(*ev)
        c = int(contacts.rigid_contact_count.numpy()[0])
        if c >= mx or data.overflow.numpy().any() or not np.isfinite(joint[-1]).all():
            raise RuntimeError((i, c))
        a, h = np.sort(
            [arr.numpy()[:c] for arr in (contacts.rigid_contact_shape0, contacts.rigid_contact_shape1)], axis=0
        )
        mask = (a < 52) & (h >= 53)
        touch.append(np.bincount((a[mask] // 26) * 5 + (h[mask] - 53) // parts, minlength=10).reshape(2, 5))
        k = contacts.rigid_contact_stiffness
        hydro = np.count_nonzero(k.numpy()[:c] > 0) if k is not None else 0
        stats.append(
            [
                ms,
                c,
                hydro,
                int(data.nacon.numpy()[0]),
                int(data.nefc.numpy()[0]),
                int(data.solver_niter.numpy()[0]),
                np.sum((a < 52) & (h == 52)),
                np.sum((a == 52) & (h >= 53)),
                np.sum(a >= 53),
            ]
        )
        if (i + 1) % 60 == 0:
            q = body[-1]
            print(
                round((i + 1) * PERIOD, 3),
                "z",
                (q[-5:, 2] * 1000).round(1),
                "contacts",
                touch[-1].sum(1),
                "palm",
                (np.linalg.norm(q[10, :3] - q[43, :3]) * 1000).round(1),
                "err",
                np.max(abs(target - joint[-1][:57])).round(3),
            )
    elapsed = time.perf_counter() - start
    stats = np.asarray(stats)
    key = mode + (f"_{seed}" if seed != DEFAULT_SEED else "") + ("_open" if opened else "")
    OUT.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(
        OUT / f"{key}.npz",
        stations=stations,
        body=body,
        joint=joint,
        stats=stats,
        touch=touch,
        targets=targets,
        labels=model.body_label,
    )
    info = {
        "mode": mode,
        "seed": seed,
        "stations_m": stations.tolist(),
        "cycles": cycles,
        "opened": opened,
        "dt": DT,
        "device": wp.get_device().name,
        "steps": round(len(stats) * PERIOD / DT),
        "wall_s": elapsed,
        "gpu_rtf": PERIOD * 1000 / stats[1:, 0].mean(),
        "rtf": len(stats) * PERIOD / elapsed,
    }
    print(info)
    (OUT / f"{key}.json").write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=bench.MODES, default="sdf")
    p.add_argument("--cycles", type=int, choices=range(1, 5), default=4)
    p.add_argument("--open", action="store_true")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = p.parse_args()
    wp.config.log_level = wp.LOG_WARNING
    wp.init()
    wp.set_device("cuda:0")
    run(args.mode, args.cycles, args.open, args.seed)
