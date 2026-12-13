"""Fixed-pelvis G1 with two Wuji hands and random bowl positions on a rectangular table."""

import itertools
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as R

ROOT = Path(__file__).resolve().parent
G1 = ROOT.parent / "mjwarp_tasks/unitree_g1"
HAND = ROOT / "assets/wuji"
OUT = ROOT / "results/table_bowls"
TABLE = 0.665
TOP_HALF = (0.28, 0.50, 0.019)
TOP_CENTER = (0.42, 0, -TOP_HALF[2])
DEFAULT_SEED = 3
CYCLE = 6.0
PERIOD = 0.005
SIDES = ("left", "right")
ACTIVE = slice(12, 69)
KP = np.array([9000, 9500, 9500] + ([3500, 3500, 2400, 2400, 920, 950, 750] + [6.0] * 20) * 2)
KD = np.array([210, 250, 250] + ([64, 64, 38, 45, 10, 14, 9] + [0.055] * 20) * 2)


def xyz(x):
    return " ".join(map(str, x))


def wrist(sign):
    return R.from_euler("YX", [np.pi / 2, sign * np.pi / 2])


def scene(decorate=None):
    xml = ET.parse(G1 / "mjcf/g1_29dof.xml").getroot()
    for tag in ("sensor", "visual", "statistic", "actuator"):
        el = xml.find(tag)
        if el is not None:
            xml.remove(el)
    xml.remove(xml.findall("asset")[1])
    xml.remove(xml.findall("worldbody")[1])
    xml.find("compiler").attrib.pop("meshdir")
    xml.find("compiler").set("balanceinertia", "true")
    xml.find("compiler").set("eulerseq", "XYZ")
    asset = xml.find("asset")
    for mesh in asset.findall("mesh"):
        mesh.set("file", str(G1 / "meshes" / mesh.get("file")))
    world = xml.find("worldbody")
    pelvis = world.find("body")
    pelvis.remove(pelvis.find("joint"))
    for body in world.iter("body"):
        for geom in body.findall("geom"):
            if geom.get("contype") != "0" or "rubber_hand" in geom.get("mesh", ""):
                body.remove(geom)
    for side, sign in zip(SIDES, [1, -1]):
        urdf = ET.parse(HAND / "urdf" / f"{side}.urdf")
        joints = {j.find("child").get("link"): j for j in urdf.iter("joint")}
        mount = next(b for b in world.iter("body") if b.get("name") == side + "_wrist_yaw_link")
        palm = R.from_euler("z", np.pi / 2) * R.from_euler("y" if sign > 0 else "x", np.pi)
        rot = wrist(sign).inv() * palm
        nodes = {}
        for link in urdf.iter("link"):
            key = link.get("name")
            name = side + "_" + key
            if key == "palm_link":
                body = ET.SubElement(
                    mount, "body", name=name, pos=".046 0 0", quat=xyz(rot.as_quat()[[3, 0, 1, 2]])
                )
            else:
                j = joints[key]
                parent = nodes[j.find("parent").get("link")]
                origin = j.find("origin")
                body = ET.SubElement(parent, "body", name=name, pos=origin.get("xyz"), euler=origin.get("rpy"))
                if j.get("type") != "fixed":
                    limit = j.find("limit")
                    effort = limit.get("effort")
                    ET.SubElement(
                        body,
                        "joint",
                        name=side + "_" + j.get("name"),
                        axis=j.find("axis").get("xyz"),
                        range=limit.get("lower") + " " + limit.get("upper"),
                        actuatorfrcrange=f"-{effort} {effort}",
                    )
            nodes[key] = body
            inert = link.find("inertial")
            full = " ".join(inert.find("inertia").get("i" + k) for k in ("xx", "yy", "zz", "xy", "xz", "yz"))
            ET.SubElement(
                body,
                "inertial",
                pos=inert.find("origin").get("xyz"),
                mass=inert.find("mass").get("value"),
                fullinertia=full,
            )
            if decorate:
                ET.SubElement(
                    asset, "mesh", name=name, file=str(HAND / "meshes" / side / f"{key}.STL"), inertia="shell"
                )
                color = ".10 .16 .20 1" if "tip" in key or "link1" in key else ".82 .87 .93 1"
                ET.SubElement(body, "geom", type="mesh", mesh=name, rgba=color, contype="0", conaffinity="0")
    if decorate:
        decorate(xml)
    return mj.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"))


def layout(seed):
    """Sample five reachable centres with room for both open hands, in metres."""
    rng = np.random.default_rng(seed)
    for _ in range(1000):
        points = rng.uniform([0.222, -0.38], [0.436, 0.38], (256, 2))
        points = points[np.linalg.norm(points, axis=1) <= 0.436]
        chosen = []
        while len(points):
            p = points[0]
            chosen.append(p)
            if len(chosen) == 5:
                return np.array(chosen)
            delta = points - p
            # Check each approach in its own radial / tangential frame.
            keep = np.linalg.norm(delta, axis=1) > 0.176
            for axis in (p, points):
                u = axis / np.linalg.norm(axis, axis=-1, keepdims=True)
                local = np.stack([(delta * u).sum(1), (delta * u[..., ::-1] * [1, -1]).sum(1)], axis=1)
                gap = np.maximum(abs(local) - [0.056, 0.138], 0)
                keep &= np.linalg.norm(gap, axis=1) > 0.080
            points = points[keep]
    raise ValueError(f"No feasible layout for seed {seed}")


def planner(m, stations, opened=False):
    """Solve the two wrist paths in the yaw frame, then interpolate each motion."""
    from wuji import hand_target

    d = mj.MjData(m)
    polar = np.column_stack((np.arctan2(stations[:, 1], stations[:, 0]), np.linalg.norm(stations, axis=1)))
    rest = np.array([-1.35, 0.5, -1.76, 0.4, -0.7, 0.85, -0.75])

    def error(q, arm, bod, r, p, ref):
        d.qpos[arm] = q
        mj.mj_kinematics(m, d)
        delta = (R.from_matrix(bod.xmat.reshape(3, 3)).inv() * r).as_rotvec()
        return np.concatenate((10 * (bod.xpos - p), delta, 0.01 * (q - ref)))

    def pose(theta, radius, w, h, g):
        d.qpos[12] = 0
        d.qpos[14] = 2.6 * (radius - 0.254)
        if opened:
            w, g = 0.116, 0
        for idx, side in enumerate(SIDES):
            sign = 1 - 2 * idx
            start = 15 + idx * 27
            arm = slice(start, start + 7)
            bod = d.body(side + "_wrist_yaw_link")
            r = wrist(sign)
            p = np.array([radius, sign * w, TABLE + h + 0.046])
            ref = rest * [1, sign, sign, 1, sign, 1, sign]

            fit = least_squares(error, ref, args=(arm, bod, r, p, ref), method="lm", ftol=1e-7)
            low, high = m.jnt_range[arm].T
            if np.linalg.norm(fit.fun[:6]) > 0.0005 or np.any((fit.x <= low) | (fit.x >= high)):
                raise ValueError((side, radius, w, h, fit.x, fit.fun))
            d.qpos[arm] = fit.x
            d.qpos[start + 7 : start + 27] = hand_target(side, g)
        d.qpos[12] = theta
        return d.qpos[ACTIVE].copy()

    base = polar[0]
    times = np.array([0, 1.38, 2.02, 2.46, 2.62, 3.32, 4.86, 5.30, 5.61, CYCLE])
    paths = []
    for cycle, source in enumerate(polar[1:]):
        release = 0.256 + 0.020 * cycle
        keys = np.array(
            [
                [*base, 0.116, 0.392, 0],
                [*source, 0.116, 0.392, 0],
                [*source, 0.116, 0.207, 0],
                [*source, 0.084, 0.197, 1],
                [*source, 0.084, 0.197, 1],
                [*source, 0.084, 0.382, 1],
                [*base, 0.084, 0.382, 1],
                [*base, 0.084, release, 1],
                [*base, 0.116, release, 0],
                [*base, 0.116, 0.392, 0],
            ]
        )
        knots = np.linspace(0, 1, 7)
        paths.append(
            [
                CubicSpline(knots, [pose(*p) for p in np.linspace(a, b, len(knots))])
                for a, b in itertools.pairwise(keys)
            ]
        )

    def target(t):
        cycle = min(int(t / CYCLE), 3)
        u = t - cycle * CYCLE
        k = min(np.searchsorted(times[1:], u), len(times) - 2)
        x = np.clip((u - times[k]) / (times[k + 1] - times[k]), 0, 1)
        d.qpos[ACTIVE] = paths[cycle][k](x * x * (3 - 2 * x))
        mj.mj_forward(m, d)
        return d.qpos[ACTIVE].copy(), d.qfrc_bias[ACTIVE].copy()

    return target
