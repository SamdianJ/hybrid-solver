"""Wuji v1.0.2, full URDF link frames and drives on a pair of XYZ carriages."""

from pathlib import Path
from xml.etree import ElementTree as ET

import newton as nt
import numpy as np
import trimesh as tr
import warp as wp
from scipy.spatial.transform import Rotation

DIR = Path(__file__).resolve().parent / "assets/wuji"


def vector(node, attr="xyz"):
    return [float(x) for x in node.get(attr).split()]


def build(b, side, mode):
    urdf = ET.parse(DIR / "urdf" / f"{side}.urdf")
    joints = {j.find("child").get("link"): j for j in urdf.iter("joint")}
    bodies = {}
    articulation = []
    start = len(b.joint_q)
    for link in urdf.iter("link"):
        key = link.get("name")
        inertial = link.find("inertial")
        I = inertial.find("inertia")
        tensor = wp.mat33(*[float(I.get("i" + "".join(sorted([a, b])))) for a in "xyz" for b in "xyz"])
        body = b.add_link(
            label=f"{side}_{key}",
            mass=float(inertial.find("mass").get("value")),
            inertia=tensor,
            com=wp.vec3(*vector(inertial.find("origin"))),
            lock_inertia=True,
        )
        bodies[key] = body
        if key == "palm_link":
            rot = wp.quat(1.0, 0.0, 0.0, 0.0) if side == "right" else wp.quat(0.0, 1.0, 0.0, 0.0)
            drives = [
                nt.ModelBuilder.JointDofConfig(axis=a, target_ke=16000.0, target_kd=160.0) for a in np.eye(3)
            ]
            index = b.add_joint_d6(-1, body, linear_axes=drives, child_xform=wp.transform(wp.vec3(), rot))
        else:
            j = joints[key]
            parent = bodies[j.find("parent").get("link")]
            origin = j.find("origin")
            frame = wp.transform(
                wp.vec3(*vector(origin)), wp.quat(*Rotation.from_euler("xyz", vector(origin, "rpy")).as_quat())
            )
            if j.get("type") == "fixed":
                index = b.add_joint_fixed(parent, body, parent_xform=frame)
            else:
                lim = j.find("limit")
                index = b.add_joint_revolute(
                    parent,
                    body,
                    parent_xform=frame,
                    axis=wp.vec3(*vector(j.find("axis"))),
                    limit_lower=float(lim.get("lower")),
                    limit_upper=float(lim.get("upper")),
                    effort_limit=float(lim.get("effort")),
                    target_ke=6.0,
                    target_kd=0.055,
                    armature=0.00012,
                )
        articulation.append(index)
        collider(b, body, side, key, mode)
    b.add_articulation(articulation, label=side)
    b.joint_q[start : start + 23] = target(0, side).tolist()


def collider(b, body, side, key, mode):
    obj = tr.load(DIR / "meshes" / side / f"{key}_collision.STL")
    if not obj.is_volume or mode == "convex":
        obj = obj.convex_hull
    mesh = nt.Mesh(np.array(obj.vertices, "f"), obj.faces.flatten().astype("i"), compute_inertia=False)
    cfg = nt.ModelBuilder.ShapeConfig(
        collision_group=-2,
        mu=1.15,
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
            max_resolution=64,
            narrow_band_range=(-0.002, 0.002),
            margin=0.002,
            cache_dir=DIR.parents[1] / "cache",
        )
        b.add_shape_mesh(body, mesh=mesh, cfg=cfg)


# Four transfers into a receiving bowl. Start from the inner pair to clear the approach lanes.
PICK_Y = [-0.205, 0.205, -0.410, 0.410]
CYCLE = 4.6


def target(t, side):
    cycle = min(int(t / CYCLE), len(PICK_Y) - 1)
    t -= cycle * CYCLE
    source = PICK_Y[cycle]
    release = 0.256 + 0.020 * cycle
    keys = np.array(
        [
            [0, 0.116, 0, 0.394, 0],
            [0.77, 0.116, source, 0.394, 0],
            [1.23, 0.116, source, 0.207, 0],
            [1.63, 0.084, source, 0.197, 1],
            [1.78, 0.084, source, 0.197, 1],
            [2.42, 0.084, source, 0.382, 1],
            [3.36, 0.084, 0, 0.382, 1],
            [3.82, 0.084, 0, release, 1],
            [4.12, 0.116, 0, release, 0],
            [CYCLE, 0.116, 0, 0.394, 0],
        ]
    )
    i = min(np.searchsorted(keys[1:, 0], t), len(keys) - 2)
    a, b = keys[i : i + 2]
    x = np.clip((t - a[0]) / (b[0] - a[0]), 0, 1)
    _, width, y, z, g = a + (b - a) * x * x * (3 - 2 * x)
    sign = -1 if side == "right" else 1
    return np.r_[sign * width, y, z, hand_target(side, g)]


def hand_target(side, g):
    fingers = np.array(
        [[0.28, -0.12, 0.55, 0.22], [0.24, -0.02, 0.5, 0.22], [0.24, 0.05, 0.5, 0.22], [0.30, 0.16, 0.62, 0.25]]
    )
    sign = -1 if side == "right" else 1
    fingers[:, 1] *= -sign
    return np.r_[0.1, 0.05, 0.1, 0.1, fingers.flatten() * (0.36 + 0.64 * g)]
