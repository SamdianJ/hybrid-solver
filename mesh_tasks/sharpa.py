"""G1 left arm and Sharpa Wave, with a three-finger pinch around the Factory M20."""

import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.interpolate import RectBivariateSpline
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parent
G1 = ROOT.parent / "mjwarp_tasks/unitree_g1"
HAND = ROOT / "assets/sharpa"
BASE = np.array([0.36, 0.20, 0.65875])
CENTER = 0.07125
WRIST = "left_wrist_yaw_link"
CYCLE = 1.6
DT = 0.0005
PERIOD = 0.005


def scene(decorate=None):
    robot = ET.parse(G1 / "mjcf/g1_29dof.xml").getroot()
    hand = ET.parse(HAND / "left_sharpa_wave.xml").getroot()
    for tag in ("sensor", "visual", "statistic", "actuator"):
        node = robot.find(tag)
        if node is not None:
            robot.remove(node)
    robot.remove(robot.findall("asset")[1])
    robot.remove(robot.findall("worldbody")[1])
    robot.find("compiler").attrib.pop("meshdir")
    asset = robot.find("asset")
    for xml, folder in [(robot, G1), (hand, HAND)]:
        for mesh in xml.find("asset").findall("mesh"):
            mesh.set("file", str(folder / "meshes" / mesh.get("file")))
    asset.extend(hand.find("asset"))
    robot.append(hand.find("default"))
    robot.append(hand.find("contact"))
    world = robot.find("worldbody")
    pelvis = world.find("body")
    pelvis.remove(pelvis.find("joint"))
    for b in world.iter("body"):
        for geom in b.findall("geom"):
            if geom.get("contype") != "0" or geom.get("mesh") == "left_rubber_hand":
                b.remove(geom)
    palm = hand.find("worldbody/body")
    palm.set("pos", ".043 0 0")
    palm.set("quat", "1 0 1 0")
    next(b for b in world.iter("body") if b.get("name") == WRIST).append(palm)
    if decorate:
        decorate(robot)
    return mj.MjModel.from_xml_string(ET.tostring(robot, encoding="unicode"))


# Distal pad centres form a tripod around the six flats. The last two fingers stay clear.
PINCH = np.array(
    [
        1.544,
        0.251,
        -0.464,
        -0.289,
        0.06,
        0.954,
        -0.068,
        0.325,
        0.06,
        1.009,
        0.109,
        0.329,
        0.06,
        0.5,
        0.27,
        0.8,
        0.3,
        0.05,
        0.45,
        0.25,
        0.6,
        0.3,
    ]
)
CLOSE = np.zeros(22)
CLOSE[[1, 5, 6, 9, 10]] = [0.0084, 0.005, 0.009, 0.005, -0.009]
ARM = slice(15, 22)
ACTIVE = slice(15, 44)


def update_bias(m, d):
    """The setpoint controller only reads inverse dynamics, with no contact solve."""
    mj.mj_kinematics(m, d)
    mj.mj_comPos(m, d)
    mj.mj_comVel(m, d)
    mj.mj_rne(m, d, 0, d.qfrc_bias)


def planner(m):
    """Tabulate wrist IK in yaw and axial height, in the fixed bolt frame."""
    d = mj.MjData(m)
    wrist = d.body(WRIST)
    rest = np.array([-0.4, 0.2, 0.1, 0.6, -0.15, 0.2, 0.0])
    low, high = m.jnt_range[ARM].T
    yaw = np.deg2rad(np.linspace(-23, 39, 17))
    heights = np.linspace(-0.012, 0.065, 7)
    poses = np.empty((len(yaw), len(heights), 7))

    def error(q):
        d.qpos[ARM] = q
        mj.mj_kinematics(m, d)
        return np.r_[
            10 * (wrist.xpos - p),
            Rotation.from_matrix(wrist.xmat.reshape(3, 3).T @ r).as_rotvec(),
            0.005 * (q - rest),
        ]

    for i, angle in enumerate(yaw):
        r = Rotation.from_euler("ZY", [angle, 0.385]).as_matrix()
        for j, z in enumerate(heights):
            p = BASE + [0.0, 0.0, CENTER + z] - r @ [0.16836, -0.01892, -0.09336]
            fit = least_squares(error, rest, bounds=(low + 0.03, high - 0.03), ftol=1e-6, gtol=1e-7)
            if np.linalg.norm(fit.fun[:6]) > 0.001:
                raise ValueError((angle, z, fit.fun))
            poses[i, j] = fit.x
    curves = [RectBivariateSpline(yaw, heights, v) for v in poses.transpose(2, 0, 1)]

    def command(t, nut_z, cycles, open_hand=False):
        u = min(t, CYCLE * cycles - 1e-7) % CYCLE

        def ramp(a, b):
            s = min(1.0, max(0.0, (u - a) / (b - a)))
            return s * s * (3 - 2 * s)

        yaw = np.deg2rad(38 - 60 * (ramp(0.33, 0.99) - ramp(1.26, 1.6)))
        h = (
            nut_z
            - 0.0017 * ramp(0.33, 0.96)
            + (0.055 if t < CYCLE else 0.018) * (1 - ramp(0, 0.20))
            + 0.018 * ramp(1.16, 1.26)
        )
        squeeze = 0 if open_hand else ramp(0.20, 0.33) - ramp(1.0, 1.16)
        d.qpos[ARM] = [c.ev(yaw, h) for c in curves]
        d.qpos[22:44] = PINCH + CLOSE * (-9 + 12 * squeeze)
        update_bias(m, d)
        return d.qpos[ACTIVE].copy(), d.qfrc_bias[ACTIVE].copy()

    return command
