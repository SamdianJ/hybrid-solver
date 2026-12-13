"""Feedback on measured nut position and tilt acts only on the robot arm."""

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation as R

from sharpa import ACTIVE, ARM, BASE, CLOSE, CYCLE, PERIOD, PINCH, ROOT, WRIST

OUT = ROOT / "results/l2"
SOURCE = np.array([-0.05, 0.09])
TRANSFER = 2.4
YAW = np.deg2rad(38.0)
OFFSET = np.array([0.16836, -0.01892, -0.09336])


def nut_pose(q):
    rot = R.from_quat(q[..., 3:])
    return q[..., :3] + rot.apply([0.0, 0.0, 0.028]), rot


def ramp(t, a, b):
    u = np.clip((t - a) / (b - a), 0.0, 1.0)
    return u * u * (3 - 2 * u)


class Arm:
    def __init__(self, m):
        self.m = m
        self.d = mj.MjData(m)
        self.d.qpos[ARM] = [-0.15, 0.1, 0.39, 0.3, -0.2, 0.4, 0.3]
        self.wrist = self.d.body(WRIST)
        self.jac = np.empty((6, m.nv))
        self.correction = np.zeros(5)
        self.height = 0.071
        self.last = None

    def track(self, p, r, grip):
        d = self.d
        goal = BASE + p - r.apply(OFFSET)
        for _ in range(10 if self.last is None else 2):
            mj.mj_kinematics(self.m, d)
            mj.mj_comPos(self.m, d)
            mj.mj_jacBody(self.m, d, self.jac[:3], self.jac[3:], self.wrist.id)
            J = self.jac[:, ARM]
            delta = (r * R.from_matrix(self.wrist.xmat.reshape(3, 3)).inv()).as_rotvec()
            error = np.r_[goal - self.wrist.xpos, delta]
            d.qpos[ARM] += J.T @ np.linalg.solve(J @ J.T + np.eye(6) * 1e-6, error)
        d.qpos[22:44] = PINCH + grip * CLOSE
        mj.mj_forward(self.m, d)
        target = d.qpos[ACTIVE].copy()
        if self.last is not None:
            # Anticipate viscous servo lag along the trajectory.
            tau = np.array([53 / 2800, 53 / 2800, 27 / 1700, 36 / 1800, 8 / 600, 11 / 650, 6 / 460])
            lead = (target[:7] - self.last) * tau / PERIOD
            self.last = target[:7].copy()
            target[:7] += np.clip(lead, -0.08, 0.08)
        else:
            self.last = target[:7].copy()
        return target, d.qfrc_bias[ACTIVE].copy()

    def command(self, t, pose, open_hand):
        if pose is not None:
            center, rot = nut_pose(pose)
        yaw = YAW
        if t < TRANSFER:
            move = ramp(t, 1.20, 1.92)
            z = (
                0.0125
                + 0.055 * (1 - ramp(t, 0, 0.38))
                + 0.093 * ramp(t, 0.63, 1.19)
                - 0.0295 * ramp(t, 1.97, 2.38)
            )
            pos = np.r_[SOURCE * (1 - move), z]
            grip = -5 + 10 * ramp(t, 0.38, 0.58)
        else:
            u = round(t - TRANSFER, 5) % CYCLE
            if u > CYCLE - 1e-6:
                u = 0.0
            if u < 0.0025:
                self.height = np.clip(center[2], 0.064, 0.072)
            yaw -= np.pi / 3 * (ramp(u, 0.33, 0.99) - ramp(u, 1.26, 1.60))
            lead = 1 if t < TRANSFER + CYCLE else ramp(u, 0.2, 0.33)
            grip = -6 + 10 * (lead - ramp(u, 1.0, 1.16))
            lift = (0 if t < TRANSFER + CYCLE else 0.018) * (1 - ramp(u, 0, 0.2)) + 0.018 * ramp(u, 1.16, 1.26)
            if t < TRANSFER + CYCLE:
                pos = np.array([0.0, 0.0, 0.076 - 0.0011 * ramp(u, 0.33, 0.96) + lift])
            else:
                pos = np.array([0.0, 0.0, self.height + 0.0025 - 0.00065 * ramp(u, 0.33, 0.96) + lift])
        r = R.from_euler("ZY", [yaw, 0.385])
        if t >= 1.95 and grip > 0 and not open_hand:
            normal = rot.apply([0, 0, 1])
            delta = np.r_[-center[:2], 0.0, np.cross(normal, [0, 0, 1])[:2]]
            self.correction += np.clip(
                0.12 * delta, [-0.00018, -0.00018, 0.0, -0.008, -0.008], [0.00018, 0.00018, 0.0, 0.008, 0.008]
            )
            limit = np.array([0.005, 0.005, 0.0, 0.18, 0.18])
            self.correction = np.clip(self.correction, -limit, limit)
        elif grip <= 0:
            self.correction *= 0.88
        pos += self.correction[:3]
        r = R.from_rotvec(np.r_[self.correction[3:], 0.0]) * r
        return self.track(pos, r, -5 if open_hand else grip)
