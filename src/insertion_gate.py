"""Proprioceptive phase gate for the ViperX insertion workspace."""
from collections import deque
from pathlib import Path

import mujoco
import numpy as np

from robot import ARM_JOINTS


class InsertionGate:
    def __init__(self, settings):
        self.settings = settings
        # Only the static arm kinematic chain. No rollout model or scene data.
        arm = Path(__file__).resolve().parent / "scene/trossen_vx300s/vx300s.xml"
        self.model = mujoco.MjModel.from_xml_path(str(arm))
        self.data = mujoco.MjData(self.model)
        self.joints = [self.model.joint(joint).qposadr[0] for joint in ARM_JOINTS]
        self.reset()

    def reset(self):
        self.positions = deque(maxlen=6)
        self.carried = self.enabled = False
        self.dwell = self.release = 0

    def update(self, state, base):
        cfg = self.settings
        self.data.qpos[self.joints] = state[:6]
        mujoco.mj_kinematics(self.model, self.data)
        position = self.data.site("tcp").xpos.copy()
        self.positions.append(position)
        x, y, z = position
        closed = max(state[6], base[6]) <= cfg["closed_gripper"]
        if self.enabled:
            in_recovery_region = (x >= cfg["recovery_min_x_m"] and abs(y) <= cfg["recovery_max_abs_y_m"]
                                  and z <= cfg["recovery_max_z_m"])
            self.release = 0 if closed and in_recovery_region else self.release + 1
            if self.release >= cfg["release_steps"]:
                self.enabled = self.carried = False
                self.dwell = self.release = 0
            return self.enabled
        if not closed:
            self.carried = False
        elif z >= cfg["carry_height_m"] and x < cfg["min_x_m"]:
            self.carried = True
        settled = len(self.positions) == self.positions.maxlen and np.linalg.norm(
            (position - self.positions[0])[:2]) <= 0.1 * cfg["max_xy_speed_m_s"]
        near_insertion = (cfg["min_x_m"] <= x <= cfg["max_x_m"] and abs(y) <= cfg["max_abs_y_m"]
                          and z <= cfg["max_z_m"])
        self.dwell = self.dwell + 1 if closed and self.carried and settled and near_insertion else 0
        self.enabled = self.dwell >= cfg["enable_steps"]
        return self.enabled


def premature_activation(scorer):
    """Offline rollout audit. Its result never enters the controller or SAC input."""
    nearest = min(np.linalg.norm(scorer.peg_tip[:2] - center[:2]) for center in scorer.centers)
    return bool(not scorer.lifted or scorer.dropped or nearest > .030
                or scorer.peg_tip[2] > max(center[2] for center in scorer.centers) + .045)
