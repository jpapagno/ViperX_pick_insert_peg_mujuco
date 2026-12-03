"""Cumulative controller presets for the demonstrator study."""

import math
from collections import deque
from dataclasses import dataclass, replace

import mink
import numpy as np

from src.demonstrator.demonstrator import (
    FORCE_GUARD_N, RETRACT_SPEED, SPIRAL_ENTRY_DEPTH, SPIRAL_PRESS_DEPTH,
    STALL_DURATION, STALL_PROGRESS, TARGET_HOLES, UP,
    hole_position, peg_tip, should_stop, spiral_offsets,
)
from src.demonstrator.ik import compute_ik
from src.demonstrator.robot import ARM_JOINTS


@dataclass(frozen=True)
class Controller:
    bias_compensation: bool = False
    grasp_stability: bool = False
    force_guard: bool = False
    reduced_speeds: bool = False
    dynamic_offset: bool = False
    position_pi: bool = False
    orientation_pi: bool = False
    extended_settling: bool = False
    release: bool = False


ENHANCEMENTS = {
    "bias_compensation": "Dynamic bias compensation",
    "grasp_stability": "Grasp stability",
    "force_guard": "Force guard",
    "reduced_speeds": "Reduced movement speeds",
    "dynamic_offset": "Dynamic peg-to-TCP transformation",
    "position_pi": "Cartesian position PI feedback",
    "orientation_pi": "Peg orientation feedback",
    "extended_settling": "Extended pre-insertion settling",
    "release": "Final peg release",
}
CONTROLLERS = {"V0": Controller()}
MODIFICATIONS = {"V0": "Assignment baseline"}
for index, (field, label) in enumerate(ENHANCEMENTS.items(), start=1):
    variant = f"V{index}"
    CONTROLLERS[variant] = replace(CONTROLLERS[f"V{index - 1}"], **{field: True})
    MODIFICATIONS[variant] = label

REMOVALS = {f"V9-minus-{field}": replace(CONTROLLERS["V9"], **{field: False})
            for field in ENHANCEMENTS}
MODIFICATIONS.update({f"V9-minus-{field}": f"Remove {label.lower()}"
                      for field, label in ENHANCEMENTS.items()})


@dataclass
class Diagnostics:
    spiral_recovery_success: bool = False
    pre_insertion_xy_error_mm: float | None = None
    pre_insertion_peg_tilt_deg: float | None = None
    grasp_slip_mm: float | None = None
    force_guard_activations: int = 0


def execute_trial(env, target_hole, controller, *, scene=None, diagnostics=None):
    """Execute one preset. The environment's step callback supplies the scorer."""
    if target_hole not in TARGET_HOLES:
        raise ValueError(f"Unknown hole {target_hole!r}")
    env.reset(scene)
    if diagnostics is None:
        diagnostics = Diagnostics()
    tcp = env.data.site("tcp")
    peg = env.data.geom("peg")
    hole = hole_position(env, target_hole)
    dt = env.control_dt
    dofs = [env.model.joint(name).dofadr[0] for name in ARM_JOINTS]
    gains = np.array([env.model.actuator(name).gainprm[0] for name in ARM_JOINTS])

    def tcp_rotation():
        return mink.SO3.from_matrix(tcp.xmat.reshape(3, 3))

    def step(position, rotation):
        if should_stop(env):
            return
        target = mink.SE3.from_rotation_and_translation(rotation, position)
        joint = compute_ik(env.model, env.data.qpos, target)
        if controller.bias_compensation:
            joint += env.data.qfrc_bias[dofs] / gains
        env.step(np.append(joint, env.gripper_target))

    def travel(position, rotation, speed):
        start = tcp.xpos.copy()
        initial = tcp_rotation()
        delta = (initial.inverse() @ rotation).log()
        count = max(1, math.ceil(np.linalg.norm(position - start) / (speed * dt)))
        for index in range(1, count + 1):
            if should_stop(env):
                break
            fraction = index / count
            step(start + fraction * (position - start), initial @ mink.SO3.exp(fraction * delta))

    def hold(gripper, duration):
        command = np.array([env.data.actuator(name).ctrl[0] for name in ARM_JOINTS] + [gripper])
        for _ in range(round(duration / dt)):
            if should_stop(env):
                break
            env.step(command)

    def grasp_top():
        return peg.xpos + half_height * peg.xmat.reshape(3, 3)[:, 2]

    half_height = env.model.geom("peg").size[1]
    grasp_depth = 0.020 if controller.grasp_stability else 0.015
    lift_speed = 0.100 if controller.reduced_speeds else 0.150
    carry_speed = 0.080 if controller.reduced_speeds else 0.150
    top = grasp_top()
    down = mink.SO3.from_rpy_radians(0.0, math.pi / 2, math.atan2(top[1], top[0]))
    travel(top + 0.060 * UP, down, 0.150)
    grasp = grasp_top() - grasp_depth * UP
    travel(grasp, down, 0.030)
    if controller.grasp_stability:
        for _ in range(round(0.3 / dt)):
            step(grasp, down)
    hold(0.0, 0.5)
    travel(tcp.xpos + 0.080 * UP, down, lift_speed)
    if should_stop(env):
        return diagnostics
    lifted = peg_tip(env)[2] >= 0.045
    # The production grasp abort is part of the grasp-stability preset.
    if controller.grasp_stability and not lifted:
        env.grasp_failed = True
        return diagnostics

    # Local +X points downward at the fixed grasp orientation.
    fixed_offset = np.array([2 * half_height - grasp_depth, 0.0, 0.0])
    initial_offset = tcp_rotation().inverse().apply(peg_tip(env) - tcp.xpos)
    position_bias = np.zeros(3)
    angle_bias = np.zeros(3)

    def track(reference, *, integrate_z=True):
        tip = peg_tip(env)
        rotation = down
        if controller.orientation_pi:
            axis = peg.xmat.reshape(3, 3)[:, 2]
            tilt = np.cross(axis, UP)
            angle_bias[:] = np.clip(angle_bias + 4.0 * dt * tilt, -0.12, 0.12)
            rotation = mink.SO3.exp(angle_bias + 0.8 * tilt) @ down
        command = reference
        if controller.position_pi:
            error = reference - tip
            axes = slice(None) if integrate_z else slice(2)
            position_bias[axes] = np.clip(position_bias[axes] + 4.0 * dt * error[axes],
                                          -0.020, 0.020)
            command = reference + position_bias + 0.6 * error
        local_offset = (tcp_rotation().inverse().apply(tip - tcp.xpos)
                        if controller.dynamic_offset else fixed_offset)
        step(command - rotation.apply(local_offset), rotation)

    def carry_tip():
        if controller.dynamic_offset:
            return peg_tip(env)
        return tcp.xpos + tcp_rotation().apply(fixed_offset)

    def carry(destination):
        start = carry_tip()
        count = max(1, math.ceil(np.linalg.norm(destination - start) / (carry_speed * dt)))
        for index in range(1, count + 1):
            if should_stop(env):
                return
            track(start + (index / count) * (destination - start))

    preinsert = hole + 0.015 * UP
    carry(np.array([hole[0], hole[1], carry_tip()[2]]))
    carry(preinsert)
    settle = 1.5 if controller.extended_settling else 0.3
    for _ in range(round(settle / dt)):
        track(preinsert)
    if should_stop(env):
        return diagnostics
    tip = peg_tip(env)
    diagnostics.pre_insertion_xy_error_mm = float(1000 * np.linalg.norm(tip[:2] - hole[:2]))
    axis_z = peg.xmat.reshape(3, 3)[2, 2]
    diagnostics.pre_insertion_peg_tilt_deg = math.degrees(math.acos(float(np.clip(axis_z, -1, 1))))
    if lifted:
        # Net tip displacement in the TCP frame from lift completion to settling.
        final_offset = tcp_rotation().inverse().apply(tip - tcp.xpos)
        diagnostics.grasp_slip_mm = float(1000 * np.linalg.norm(final_offset - initial_offset))

    guarding = False

    def guard_active():
        nonlocal guarding
        active = controller.force_guard and env.interval_peak_contact_force_n > FORCE_GUARD_N
        # Count each continuous intervention once, including during the spiral.
        diagnostics.force_guard_activations += int(active and not guarding)
        guarding = active
        return active

    def search_spiral(reference):
        search_reference = peg_tip(env)
        center = search_reference[:2].copy()
        offsets = spiral_offsets(dt)
        position_bias[2] = 0.0
        while not should_stop(env):
            tip = peg_tip(env)
            if hole[2] - tip[2] >= SPIRAL_ENTRY_DEPTH:
                reference[:] = tip
                diagnostics.spiral_recovery_success = True
                return True
            if guard_active():
                search_reference[2] = tip[2] + RETRACT_SPEED * dt
            else:
                offset = next(offsets, None)
                if offset is None:
                    break
                search_reference[:2] = center + offset
                search_reference[2] = tip[2] - SPIRAL_PRESS_DEPTH
            track(search_reference, integrate_z=False)
        return False

    reference = preinsert.copy()
    depth_history = deque(maxlen=round(STALL_DURATION / dt) + 1)
    entered_hole = False
    # The slower production insertion profile permits 1 mm of reference overtravel.
    reference_limit = 0.023 if controller.reduced_speeds else 0.022
    while not should_stop(env):
        depth = hole[2] - peg_tip(env)[2]
        if depth >= 0.022:
            if controller.release:
                hold(1.0, 0.5)
            break
        entered_hole |= depth >= SPIRAL_ENTRY_DEPTH
        if not entered_hole:
            depth_history.append(depth)
            if len(depth_history) == depth_history.maxlen and depth - depth_history[0] < STALL_PROGRESS:
                env.spiral_activated = True
                if not search_spiral(reference):
                    break
                entered_hole = True
                continue

        if guard_active():
            reference[2] += RETRACT_SPEED * dt
        else:
            speed = 0.004 if controller.reduced_speeds and depth >= -0.002 else 0.010
            reference[2] = max(hole[2] - reference_limit, reference[2] - speed * dt)
        track(reference)
    return diagnostics
