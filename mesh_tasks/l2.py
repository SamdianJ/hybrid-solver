"""Pick and thread an unconstrained six-DOF M20 nut with G1 and Sharpa Wave."""

import argparse
import json
import time

import newton as nt
import numpy as np
import warp as wp

import meshbench as bench
from l2_plan import OUT, SOURCE, TRANSFER, YAW, Arm, nut_pose
from run_sharpa import capture, robot
from sharpa import CYCLE, DT, PERIOD, scene


def run(mode, cycles, open_hand, l1_kh):
    m = scene()
    arm = Arm(m)
    b = nt.ModelBuilder()
    links = robot(b, m, mode)
    b.joint_q[:] = arm.command(0, None, open_hand)[0].tolist()
    table = len(links)
    b.add_ground_plane(cfg=nt.ModelBuilder.ShapeConfig(mu=0.6, ke=2e6, kd=2500, gap=0))
    bolt = bench.shapes("bolt", mode)
    bench.add(b, mode, -1, bolt, 0.09)
    first = table + 1 + len(bolt)
    start = wp.transform(
        wp.vec3(*SOURCE, -0.0198), wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), float(YAW - np.pi))
    )
    nut = b.add_body(
        label="nut",
        xform=start,
        mass=0.06357,
        com=wp.vec3(0.0, 0.0, 0.028),
        inertia=wp.diag(wp.vec3(6.8e-6, 6.8e-6, 1.1e-5)),
        lock_inertia=True,
    )
    bench.add(b, mode, nut, bench.shapes("nut", mode), 0.09)
    model = b.finalize()
    # The free nut slips with the softer L1 pressure field.
    kh = 2e11 if l1_kh else 2e13
    if mode == "hydro":
        model.shape_material_kh.fill_(kh)
    assert model.joint_dof_count == 35 and model.joint_coord_count == 36
    _pipe, solver, contacts, ctrl, s, _t, cap = capture(model, mode, 512)
    data = solver.mjw_data
    print("captured", mode, model.shape_count, ctrl.joint_target_q.shape)
    joint = [s.joint_q.numpy().copy()]
    body = [s.body_q.numpy().copy()]
    targets = []
    stats = []
    touch = []
    ev = [wp.Event(enable_timing=True) for _ in range(2)]
    forces = np.zeros(35, "f")
    setpoints = np.zeros(ctrl.joint_target_q.shape, "f")
    start = time.perf_counter()
    for i in range(round((TRANSFER + CYCLE * cycles) / PERIOD)):
        target, gravity = arm.command(i * PERIOD, body[-1][-1], open_hand)
        targets.append(target)
        forces[:29] = gravity
        setpoints[:29] = target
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
        if c >= 512 or data.overflow.numpy().any() or not np.isfinite(joint[-1]).all():
            raise RuntimeError((i, c))
        a, h = np.sort(
            [arr.numpy()[:c] for arr in (contacts.rigid_contact_shape0, contacts.rigid_contact_shape1)], axis=0
        )
        touch.append(np.bincount(a[(a < table) & (h >= first)], minlength=table))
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
                np.sum((a > table) & (h >= first)),
                np.sum((a == table) & (h >= first)),
                np.sum((a < table) & (h == table)),
                np.sum((a < table) & (h > table) & (h < first)),
            ]
        )
        if (i + 1) % (20 if i < 800 else 80) == 0:
            p, r = nut_pose(body[-1][-1])
            print(
                round((i + 1) * PERIOD, 3),
                (p * 1e3).round(2),
                r.as_euler("xyz", degrees=True).round(2),
                np.array(stats[-1][6:9]),
                np.flatnonzero(touch[-1]),
            )
    elapsed = time.perf_counter() - start
    stats = np.array(stats)
    stem = mode + ("_l1_kh" if l1_kh else "") + ("_open" if open_hand else "")
    OUT.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(
        OUT / f"{stem}.npz", joint=joint, body=body, targets=targets, touch=touch, links=links, stats=stats
    )
    info = {
        "mode": mode,
        "cycles": cycles,
        "open_hand": open_hand,
        "dt": DT,
        "kh": kh if mode == "hydro" else None,
        "device": wp.get_device().name,
        "wall_s": elapsed,
        "gpu_rtf": PERIOD * 1000 / stats[1:, 0].mean(),
        "rtf": len(stats) * PERIOD / elapsed,
    }
    print(info)
    (OUT / f"{stem}.json").write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=bench.MODES, default="sdf")
    p.add_argument("--cycles", type=int, default=14)
    p.add_argument("--open", action="store_true")
    p.add_argument("--l1-kh", action="store_true", help="Use L1 hydroelastic stiffness for the baseline")
    args = p.parse_args()
    if args.cycles < 1 or (args.l1_kh and args.mode != "hydro"):
        p.error("Use positive cycles and --l1-kh only with --mode hydro")
    wp.config.log_level = wp.LOG_WARNING
    wp.init()
    wp.set_device("cuda:0")
    run(args.mode, args.cycles, args.open, args.l1_kh)
