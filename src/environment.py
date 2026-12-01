from pathlib import Path

from collections.abc import Callable

import mujoco
import numpy as np


from robot import ARM_JOINTS


class Environment:
    control_dt = 0.020
    force_limit_n = 15.0

    @property
    def force_limit_exceeded(self) -> bool:
        return self.peak_contact_force_n > self.force_limit_n

    @property
    def gripper_target(self) -> float:
        """Return the current gripper command on the action's 0–1 scale."""
        low, high = self._ctrl_low[-1], self._ctrl_high[-1]
        return float(np.clip((self.data.ctrl[self._actuators[-1]] - low) / (high - low), 0, 1))

    def __init__(self):
        self.on_step: Callable[[], None] | None = None
        scene = Path(__file__).resolve().parent / "scene" / "scene.xml"
        self.model = mujoco.MjModel.from_xml_path(str(scene))
        self.data = mujoco.MjData(self.model)
        self._substeps = round(self.control_dt / self.model.opt.timestep)
        if self._substeps < 1 or not np.isclose(
            self._substeps * self.model.opt.timestep, self.control_dt, rtol=0, atol=1e-12
        ):
            raise ValueError("The physics timestep must divide the 20 ms control interval.")

        self._actuators = [
            self.model.actuator(name).id for name in (*ARM_JOINTS, "gripper")
        ]
        self._state_indices = [
            self.model.joint(name).qposadr[0] for name in (*ARM_JOINTS, "left_finger")
        ]
        self._ctrl_low, self._ctrl_high = self.model.actuator_ctrlrange[self._actuators].T
        self._peg_geom = self.model.geom("peg").id
        self._fixture_geoms = set(
            np.flatnonzero(self.model.geom_bodyid == self.model.body("fixture").id)
        )
        self._contact_wrench = np.empty(6)
        self.reset()

    def reset(self) -> dict:
        mujoco.mj_resetDataKeyframe(self.model, self.data, self.model.key("home").id)
        mujoco.mj_forward(self.model, self.data)
        self.peak_contact_force_n = 0.0
        self.interval_peak_contact_force_n = 0.0
        return self._observation(0.0)

    def step(self, action: np.ndarray) -> dict:
        """Hold six joint angles and a normalized gripper target for 20 ms."""
        targets = np.array(action, dtype=float, copy=True)
        if targets.shape != (7,) or not np.all(np.isfinite(targets)):
            raise ValueError("Expected seven finite position targets.")
        if not 0 <= targets[-1] <= 1:
            raise ValueError("The gripper target must be between 0 (closed) and 1 (open).")
        targets[-1] = self._ctrl_low[-1] + targets[-1] * (
            self._ctrl_high[-1] - self._ctrl_low[-1]
        )
        self.data.ctrl[self._actuators] = np.clip(targets, self._ctrl_low, self._ctrl_high)

        interval_peak = 0.0
        for _ in range(self._substeps):
            mujoco.mj_step(self.model, self.data)
            interval_peak = max(interval_peak, self._peg_fixture_normal_force())
        self.interval_peak_contact_force_n = interval_peak
        self.peak_contact_force_n = max(self.peak_contact_force_n, interval_peak)
        mujoco.mj_forward(self.model, self.data)
        observation = self._observation(interval_peak)
        if self.on_step is not None:
            self.on_step()
        return observation

    def _peg_fixture_normal_force(self) -> float:
        """Sum the normal forces of active peg–fixture contacts in this substep."""
        total = 0.0
        for index, contact in enumerate(self.data.contact):
            geom1, geom2 = contact.geom
            if (geom1 == self._peg_geom and geom2 in self._fixture_geoms) or (
                geom2 == self._peg_geom and geom1 in self._fixture_geoms
            ):
                mujoco.mj_contactForce(self.model, self.data, index, self._contact_wrench)
                total += self._contact_wrench[0]
        return total

    def _observation(self, interval_peak: float) -> dict:
        state = self.data.qpos[self._state_indices].astype(np.float32)
        state[-1] = np.clip(
            (state[-1] - self._ctrl_low[-1]) / (self._ctrl_high[-1] - self._ctrl_low[-1]),
            0.0,
            1.0,
        )
        return {
            "state": state,
            "time": self.data.time,
            "interval_peak_contact_force_n": interval_peak,
            "peak_contact_force_n": self.peak_contact_force_n,
            "force_limit_exceeded": self.force_limit_exceeded,
        }
