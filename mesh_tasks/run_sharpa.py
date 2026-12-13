"""Run the contact-driven G1/Sharpa assembly with Newton and MJWarp."""

import argparse
import json
import time

import mujoco as mj
import newton as nt
import numpy as np
import trimesh as tr
import warp as wp
from scipy.spatial.transform import Rotation

import meshbench as bench
from sharpa import BASE, CYCLE, DT, PERIOD, ROOT, planner, scene

OUT = ROOT / "results/sharpa"


def robot(b, m, mode):
    d = mj.MjData(m)
    mj.mj_forward(m, d)
    ids = {}
    joints = []
    links = []
    for i in range(m.jnt_bodyid[15], m.jnt_bodyid[44]):
        link = m.body(i)
        orient = Rotation.from_quat(link.iquat[[1, 2, 3, 0]]).as_matrix()
        tensor = orient @ np.diag(link.inertia) @ orient.T
        idx = b.add_link(
            label=link.name,
            mass=float(link.mass[0]),
            com=wp.vec3(*link.ipos),
            inertia=wp.mat33(*tensor.ravel()),
            lock_inertia=True,
        )
        ids[i] = idx
        parent = ids.get(int(link.parentid[0]), -1)
        pos, quat = (link.pos, link.quat) if parent != -1 else (d.xpos[i] - BASE, d.xquat[i])
        frame = wp.transform(wp.vec3(*pos), wp.quat(*quat[[1, 2, 3, 0]]))
        j = int(link.jntadr[0])
        if j < 0:
            joints.append(b.add_joint_fixed(parent, idx, parent_xform=frame))
            continue
        k = j - 15
        if k < 7:
            kp = [2800, 2800, 1700, 1800, 600, 650, 460][k]
            kd = [53, 53, 27, 36, 8, 11, 6][k]
            arm = 0.008
            limit = m.jnt_actfrcrange[j, 1]
        else:
            kp = 15.0 if k < 20 else 7.0
            arm = m.dof_armature[j]
            kd = 1.85 * np.sqrt(kp * (arm + 0.00025))
            limit = 1.5
        joints.append(
            b.add_joint_revolute(
                parent,
                idx,
                parent_xform=frame,
                axis=wp.vec3(*m.jnt_axis[j]),
                limit_lower=float(m.jnt_range[j, 0]),
                limit_upper=float(m.jnt_range[j, 1]),
                effort_limit=float(limit),
                armature=float(arm),
                target_ke=float(kp),
                target_kd=float(kd),
            )
        )
    b.add_articulation(joints, label="G1_Sharpa")
    for g in np.where(m.geom_contype > 0)[0]:
        body = ids[int(m.geom_bodyid[g])]
        mid = m.geom_dataid[g]
        v = m.mesh_vert[m.mesh_vertadr[mid] : m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
        f = m.mesh_face[m.mesh_faceadr[mid] : m.mesh_faceadr[mid] + m.mesh_facenum[mid]]
        r = Rotation.from_quat(m.geom_quat[g, [1, 2, 3, 0]])
        obj = tr.Trimesh(r.apply(v) + m.geom_pos[g], f)
        if not obj.is_volume or mode == "convex":
            obj = obj.convex_hull
        mesh = nt.Mesh(np.array(obj.vertices, "f"), obj.faces.flatten().astype("i"), compute_inertia=False)
        cfg = nt.ModelBuilder.ShapeConfig(
            collision_group=-2,
            mu=1.4,
            ke=2e6,
            kd=2500.0,
            gap=0.0,
            density=0.0,
            is_hydroelastic=mode == "hydro",
            kh=2e11,
            mu_torsional=0.0,
            mu_rolling=0.0,
        )
        if mode == "convex":
            b.add_shape_convex_hull(body, mesh=mesh, cfg=cfg)
        else:
            mesh.build_sdf(
                max_resolution=64, narrow_band_range=(-0.002, 0.002), margin=0.002, cache_dir=ROOT / "cache"
            )
            b.add_shape_mesh(body, mesh=mesh, cfg=cfg)
        links.append(m.geom(g).name)
    return links


def capture(model, mode, mx):
    config = (
        nt.geometry.HydroelasticSDF.Config(buffer_fraction=0.12, buffer_mult_broad=9) if mode == "hydro" else None
    )
    pipe = nt.CollisionPipeline(
        model, sdf_hydroelastic_config=config, reduce_contacts=True, broad_phase="sap", rigid_contact_max=mx
    )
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
    with wp.ScopedCapture() as cap:
        for src, dst in ((s, t), (t, s)):
            src.clear_forces()
            pipe.collide(src, contacts)
            solver.step(src, dst, control, contacts, DT)
    return pipe, solver, contacts, control, s, t, cap


def run(mode, cycles, open_hand):
    m = scene()
    command = planner(m)
    b = nt.ModelBuilder()
    links = robot(b, m, mode)
    b.joint_q[:] = command(0, 0, cycles, open_hand)[0].tolist()
    first = len(links)
    bench.factory(b, mode)
    model = b.finalize()
    count = (model.shape_count - first) // 2
    assert model.joint_dof_count == 31
    print("robot", model.body_count, model.shape_count, len(links))
    mx = 512
    _pipe, solver, contacts, control, s, _t, cap = capture(model, mode, mx)
    data = solver.mjw_data
    body = [s.body_q.numpy().copy()]
    joint = [s.joint_q.numpy().copy()]
    targets = []
    stats = []
    touch = []
    ev = [wp.Event(enable_timing=True) for _ in range(2)]
    start = time.perf_counter()
    for i in range(round(CYCLE * cycles / PERIOD)):
        if i % round(CYCLE / PERIOD) == 0:
            height = joint[-1][-2]
        target, gravity = command(i * PERIOD, height, cycles, open_hand)
        targets.append(target)
        control.joint_target_q.assign(np.r_[target, 0, 0].astype("f"))
        control.joint_f.assign(np.r_[gravity, 0, 0].astype("f"))
        wp.record_event(ev[0])
        for _ in range(round(PERIOD / DT / 2)):
            wp.capture_launch(cap.graph)
        wp.record_event(ev[1])
        body.append(s.body_q.numpy().copy())
        joint.append(s.joint_q.numpy().copy())
        ms = wp.get_event_elapsed_time(*ev)
        c = int(contacts.rigid_contact_count.numpy()[0])
        if c >= mx or data.overflow.numpy().any() or not np.isfinite(joint[-1]).all():
            raise RuntimeError((i, c))
        a, bid = np.sort(
            [arr.numpy()[:c] for arr in (contacts.rigid_contact_shape0, contacts.rigid_contact_shape1)], axis=0
        )
        touch.append(np.bincount(a[(a < first) & (bid >= first + count)], minlength=first))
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
                np.sum(a >= first),
                np.sum((a < first) & (bid < first + count)),
            ]
        )
        if (i + 1) % 80 == 0:
            print(
                round((i + 1) * PERIOD, 3),
                np.round(joint[-1][-2:] * [-1000, -57.296], 3),
                c,
                [links[n] for n in np.flatnonzero(touch[-1])],
                np.max(abs(target - joint[-1][:29])).round(3),
            )
    elapsed = time.perf_counter() - start
    stats = np.array(stats)
    joint = np.array(joint)
    stem = mode + ("_open" if open_hand else "")
    OUT.mkdir(exist_ok=True)
    np.savez_compressed(
        OUT / f"{stem}.npz", joint=joint, body=body, targets=targets, touch=touch, links=links, stats=stats
    )
    info = {
        "mode": mode,
        "cycles": cycles,
        "device": wp.get_device().name,
        "dt": DT,
        "open_hand": open_hand,
        "wall_s": elapsed,
        "gpu_rtf": PERIOD * 1000 / stats[1:, 0].mean(),
        "rtf": cycles * CYCLE / elapsed,
        "turns": float(-joint[-1, -1] / (2 * np.pi)),
        "feed_mm": float(-joint[-1, -2] * 1000),
    }
    print(info)
    (OUT / f"{stem}.json").write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=bench.MODES, default="sdf")
    p.add_argument("--cycles", type=int, default=14)
    p.add_argument("--open", action="store_true")
    args = p.parse_args()
    wp.config.log_level = wp.LOG_WARNING
    wp.init()
    wp.set_device("cuda:0")
    run(args.mode, args.cycles, args.open)
