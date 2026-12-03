"""Privileged, bounded feedback controller for the closed-loop feasibility study."""
from collections import deque

import mujoco
import numpy as np
from scipy.optimize import lsq_linear

from src.demonstrator.demonstrator import FORCE_GUARD_N, SPIRAL_ENTRY_DEPTH, STALL_DURATION, STALL_PROGRESS, UP, spiral_offsets
from src.insertion_learning.insertion_gate import InsertionGate
from src.demonstrator.robot import ARM_COMMAND_LIMITS, ARM_JOINTS


class OraclePolicy:
    needs_state = True

    def __init__(self, vla, env, scorer, gate_settings, bound):
        self.vla, self.env, self.score, self.bound = vla, env, scorer, bound
        self.gate = InsertionGate(gate_settings)
        model = env.model
        self.tool = int(model.site("tcp").bodyid[0])
        self.dofs = [model.joint(name).dofadr[0] for name in ARM_JOINTS]
        self.gains = np.array([model.actuator(name).gainprm[0] for name in ARM_JOINTS])
        self.low, self.high = np.asarray(ARM_COMMAND_LIMITS).T
        self.jacp = np.empty((3, model.nv))
        self.jacr = np.empty((3, model.nv))
        self.clearance = env.scene["radial_clearance_mm"][scorer.target] / 1000
        self.reset()

    @property
    def needs_observation(self):
        return self.vla.needs_observation

    def reset(self):
        self.vla.reset()
        self.gate.reset()
        self.history = deque(maxlen=round(STALL_DURATION / self.env.control_dt) + 1)
        self.spiral = None
        self.recovery_steps = 0
        self.first_enabled_s = None
        self.previous_gate = False
        self.last = {}

    def act(self, obs):
        base = self.vla.act(obs)
        measured = obs["observation.state"]
        enabled = self.gate.update(measured, base)
        tip = self.score.peg_tip.copy()
        axis = self.score.peg.xmat.reshape(3, 3)[:, 2].copy()
        hole = self.score.centers[self.score.target_idx].copy()
        depth = hole[2] - tip[2]
        xy = np.linalg.norm(hole[:2] - tip[:2])
        tilt = np.degrees(np.arccos(np.clip(axis[2], -1, 1)))
        force = self.env.interval_peak_contact_force_n
        self.last = {"gate_enabled": enabled, "phase": "vla", "pre_time_s": self.env.data.time,
                     "pre_force_N": force, "pre_xy_mm": xy * 1000, "pre_tilt_deg": tilt,
                     "pre_signed_depth_mm": depth * 1000, "arm_residual_rad": np.zeros(6),
                     "vla_action": base.copy(), "command": base.copy(),
                     "measured_arm_rad": measured[:6].copy(), "saturated": False,
                     "desired_xy_mm": 0., "unreachable_xy_mm": 0., "unreachable_z_mm": 0.,
                     "unreachable_orientation_deg": 0., "vla_opposes_motion": False}
        if enabled and self.first_enabled_s is None:
            self.first_enabled_s = float(self.env.data.time)
        if not enabled or not self.previous_gate:
            self.spiral = None
            self.recovery_steps = 0
            self.history.clear()
        self.previous_gate = enabled
        if not enabled or not self.bound or self.score.dropped:
            return base

        # Use tip feedback and the same unloading guard and spiral geometry as the demonstrator.
        ref = hole.copy()
        entered = self.score.final_depth >= SPIRAL_ENTRY_DEPTH
        aligned = xy < max(.0006, 1.5 * self.clearance) and tilt < 3.
        near_rim = -.004 <= depth <= .003 and xy < .004 and tilt < 8.
        self.history.append(depth)
        stalled = len(self.history) == self.history.maxlen and depth - self.history[0] < STALL_PROGRESS
        if entered:
            self.spiral = None
        if force > FORCE_GUARD_N:
            self.recovery_steps = 8
        if self.recovery_steps:
            self.recovery_steps -= 1
            ref[:2] = tip[:2]
            ref[2] = tip[2] + .00045
            phase = "unload"
        elif not entered and near_rim and (stalled or self.spiral is not None):
            if self.spiral is None:
                self.spiral = spiral_offsets(self.env.control_dt)
                self.env.spiral_activated = True
            offset = next(self.spiral, None)
            if offset is None:
                self.spiral = None
                self.history.clear()
            else:
                ref[:2] += offset
            ref[2] = tip[2] - .00020
            phase = "spiral"
        elif entered or aligned:
            ref[2] = hole[2] - .022
            phase = "hold_depth" if depth >= .021 else "descend"
        else:
            ref[2] = max(hole[2] + .008, tip[2])
            phase = "center"

        delta = np.clip(.65 * (ref - tip), (-.001, -.001, -.00035), (.001, .001, .00050))
        angular = np.clip(.55 * np.cross(axis, UP), -.045, .045)
        data = self.env.data
        mujoco.mj_jac(self.env.model, data, self.jacp, self.jacr, tip, self.tool)
        linear = self.jacp[:, self.dofs]
        rotation = self.jacr[:, self.dofs]
        # Match the demonstrator's bias-force feedforward for position actuators.
        neutral = measured[:6] + data.qfrc_bias[self.dofs] / self.gains
        objective = np.vstack((linear, .055 * rotation, .004 * np.eye(6)))
        desired = np.r_[delta, .055 * angular, np.zeros(6)]
        base_arm = base[:6].astype(np.float64)
        absolute_lower = np.maximum(base_arm - self.bound, self.low)
        absolute_upper = np.minimum(base_arm + self.bound, self.high)
        lower = absolute_lower - neutral
        upper = absolute_upper - neutral
        solution = np.linalg.lstsq(objective, desired, rcond=None)[0]
        saturated = bool(np.any(solution < lower - 1e-8) or np.any(solution > upper + 1e-8))
        if saturated:
            solution = lsq_linear(objective, desired, bounds=(lower, upper), method="bvls").x
        command = np.r_[np.clip(neutral + solution, absolute_lower, absolute_upper), base[6]]
        correction = command[:6] - base_arm
        assert np.max(np.abs(correction)) <= self.bound + 1e-8 and command[6] == base[6]
        unmet = delta - linear @ solution
        vla_motion = linear @ (base[:6] - neutral)
        self.last.update(phase=phase, arm_residual_rad=correction, command=command.copy(),
                         constrained_solution=saturated,
                         saturated=bool(np.any(np.abs(correction) >= self.bound - 1e-6)),
                         desired_xy_mm=np.linalg.norm(delta[:2]) * 1000,
                         unreachable_xy_mm=np.linalg.norm(unmet[:2]) * 1000,
                         unreachable_z_mm=abs(unmet[2]) * 1000,
                         unreachable_orientation_deg=np.degrees(np.linalg.norm(angular - rotation @ solution)),
                         vla_opposes_motion=bool(np.dot(vla_motion, delta) < -1e-8))
        return command
