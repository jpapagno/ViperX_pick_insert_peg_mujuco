"""Feedback controller for peg insertion into any target hole."""

import math
from collections import deque

import mink
import numpy as np

from src.demonstrator.environment import Environment
from src.demonstrator.ik import compute_ik
from src.demonstrator.robot import ARM_JOINTS



TARGET_HOLES = ("left", "middle", "right")
EPISODE_TIMEOUT = 30.0
FORCE_GUARD_N = 3.0
RETRACT_SPEED = 0.005
STALL_DURATION = 0.3
STALL_PROGRESS = 0.0005
SPIRAL_PITCH = 0.0005
SPIRAL_RADIUS = 0.003
SPIRAL_SPEED = 0.005
SPIRAL_PRESS_DEPTH = 0.002
SPIRAL_ENTRY_DEPTH = 0.002
UP = np.array([0.0, 0.0, 1.0])


def execute_trial(env: Environment, target_hole: str = "left", *, scene=None) -> list[dict]:
    """Run the shared feedback controller for the selected hole."""
    if target_hole not in TARGET_HOLES:
        raise ValueError(f"Unknown hole {target_hole!r}. Choose from {TARGET_HOLES}.")
    if scene is None:
        env.reset()
    else:
        env.reset(scene)
    return [env.step(action) for action, _ in demonstrator_commands(env, target_hole)]


def demonstrator_commands(env: Environment, target_hole: str, *, insertion_only=False):
    """Yield one command at a time, using the state left by the caller's last step."""
    tcp = env.data.site("tcp")
    peg = env.data.geom("peg")
    hole = hole_position(env, target_hole)
    dofs = [env.model.joint(name).dofadr[0] for name in ARM_JOINTS]
    gains = np.array([env.model.actuator(name).gainprm[0] for name in ARM_JOINTS])
    phase = "approach"
    last_arm = None

    def tcp_rotation():
        return mink.SO3.from_matrix(tcp.xmat.reshape(3, 3))

    def step(position, rotation):
        nonlocal last_arm
        if should_stop(env):
            return
        target = mink.SE3.from_rotation_and_translation(rotation, position)
        joint = compute_ik(env.model, env.data.qpos, target)
        joint += env.data.qfrc_bias[dofs] / gains
        last_arm = joint
        yield np.append(joint, env.gripper_target), phase

    def travel(position, rotation, speed):
        start = tcp.xpos.copy()
        initial = tcp_rotation()
        delta = (initial.inverse() @ rotation).log()
        count = max(1, math.ceil(np.linalg.norm(position - start) / (speed * env.control_dt)))
        for index in range(1, count + 1):
            if should_stop(env):
                break
            fraction = index / count
            yield from step(start + fraction * (position - start), initial @ mink.SO3.exp(fraction * delta))

    def hold(gripper, duration):
        arm = (last_arm if insertion_only and last_arm is not None
               else [env.data.actuator(name).ctrl[0] for name in ARM_JOINTS])
        command = np.append(arm, gripper)
        for _ in range(round(duration / env.control_dt)):
            if should_stop(env):
                break
            yield command, phase

    def grasp_top():
        return peg.xpos + env.model.geom("peg").size[1] * peg.xmat.reshape(3, 3)[:, 2]

    if insertion_only:
        # Reuse the insertion PI law, initialized from the VLA's actual grasp and wrist twist.
        axis = peg.xmat.reshape(3, 3)[:, 2]
        cross = np.cross(axis, UP)
        angle = math.atan2(np.linalg.norm(cross), np.dot(axis, UP))
        rotation = cross * (angle / np.linalg.norm(cross)) if np.linalg.norm(cross) > 1e-9 else (
            np.array([angle, 0., 0.]))
        down = mink.SO3.exp(rotation) @ tcp_rotation()
    else:
        top = grasp_top()
        down = mink.SO3.from_rpy_radians(0.0, math.pi / 2, math.atan2(top[1], top[0]))
        yield from travel(top + 0.060 * UP, down, 0.150)
        # Target 30 mm of exposed length below the TCP on the nominal 50 mm peg.
        grasp = grasp_top() - 0.020 * UP
        yield from travel(grasp, down, 0.030)
        for _ in range(15):
            yield from step(grasp, down)
        yield from hold(0.0, 0.5)
        yield from travel(tcp.xpos + 0.080 * UP, down, 0.100)
        if should_stop(env) or peg_tip(env)[2] < 0.045:
            env.grasp_failed = not should_stop(env)
            print(f"{target_hole.capitalize()} hole: grasp or lift failed.")
            return

    position_bias = np.zeros(3)
    angle_bias = np.zeros(3)

    def track(reference, *, integrate_z=True):
        tip = peg_tip(env)
        actual_rotation = tcp_rotation()
        axis = peg.xmat.reshape(3, 3)[:, 2]
        tilt = np.cross(axis, UP)
        error = reference - tip
        integrated_axes = slice(None) if integrate_z else slice(2)
        position_bias[integrated_axes] = np.clip(
            position_bias[integrated_axes] + 4.0 * env.control_dt * error[integrated_axes],
            -0.020,
            0.020,
        )
        angle_bias[:] = np.clip(angle_bias + 4.0 * env.control_dt * tilt, -0.12, 0.12)
        rotation = mink.SO3.exp(angle_bias + 0.8 * tilt) @ down
        offset = rotation.apply(actual_rotation.inverse().apply(tip - tcp.xpos))
        yield from step(reference + position_bias + 0.6 * error - offset, rotation)

    def carry(destination):
        start = peg_tip(env)
        count = max(1, math.ceil(np.linalg.norm(destination - start) / (0.080 * env.control_dt)))
        for index in range(1, count + 1):
            if should_stop(env):
                return
            yield from track(start + (index / count) * (destination - start))

    preinsert = hole + 0.015 * UP
    phase = "preinsert_center"
    yield from carry(np.array([hole[0], hole[1], peg_tip(env)[2]]))
    phase = "preinsert_approach"
    yield from carry(preinsert)
    phase = "settle"
    for _ in range(75):
        yield from track(preinsert)
    tip = peg_tip(env)
    print(f"{target_hole.capitalize()} hole: pre-insertion offset (mm)", 1000 * (tip - preinsert),
          "axis", peg.xmat.reshape(3, 3)[:, 2], "time", env.data.time)

    def search_spiral(reference):
        nonlocal phase
        search_reference = peg_tip(env)
        center = search_reference[:2].copy()
        offsets = spiral_offsets(env.control_dt)
        # Drop the accumulated downward correction while commanding contact.
        position_bias[2] = 0.0
        while not should_stop(env):
            tip = peg_tip(env)
            depth = hole[2] - tip[2]
            if depth >= SPIRAL_ENTRY_DEPTH:
                # Continue along the recovered insertion axis.
                reference[:] = tip
                print(f"Spiral entry at {depth * 1000:.3f} mm. Resuming insertion.")
                return True
            if env.interval_peak_contact_force_n > FORCE_GUARD_N:
                # Hold the XY reference and pause the spiral while unloading.
                search_reference[2] = tip[2] + RETRACT_SPEED * env.control_dt
                phase = "spiral_unload"
            else:
                offset = next(offsets, None)
                if offset is None:
                    print("Spiral reached its 3 mm search radius without entry.")
                    break
                search_reference[:2] = center + offset
                search_reference[2] = tip[2] - SPIRAL_PRESS_DEPTH
                phase = "spiral"
            yield from track(search_reference, integrate_z=False)
        return False

    reference = preinsert.copy()
    depth_history = deque(maxlen=round(STALL_DURATION / env.control_dt) + 1)
    entered_hole = False
    while not should_stop(env):
        depth = hole[2] - peg_tip(env)[2]
        if depth >= 0.022:
            phase = "hold_depth" if insertion_only else "release"
            print(f"{target_hole.capitalize()} hole: {phase} at depth (mm)", 1000 * depth)
            yield from hold(env.gripper_target if insertion_only else 1.0, 0.5)
            break
        entered_hole |= depth >= SPIRAL_ENTRY_DEPTH
        if not entered_hole:
            depth_history.append(depth)
            if len(depth_history) == depth_history.maxlen and depth - depth_history[0] < STALL_PROGRESS:
                print(f"Spiral activated at {env.data.time:.2f} s, depth {depth * 1000:.3f} mm.")
                env.spiral_activated = True
                if not (yield from search_spiral(reference)):
                    break
                entered_hole = True
                continue

        force = env.interval_peak_contact_force_n
        if force > FORCE_GUARD_N:
            reference[2] += RETRACT_SPEED * env.control_dt
            phase = "unload"
        else:
            speed = 0.010 if depth < -0.002 else 0.004
            reference[2] = max(hole[2] - 0.023, reference[2] - speed * env.control_dt)
            phase = "descend"
        yield from track(reference)


def spiral_offsets(control_dt: float):
    """Yield XY offsets separated by SPIRAL_SPEED * control_dt along the arc."""
    scale = SPIRAL_PITCH / math.tau
    max_angle = SPIRAL_RADIUS / scale

    def arc_length(angle):
        return 0.5 * scale * (angle * math.hypot(1.0, angle) + math.asinh(angle))

    max_length = arc_length(max_angle)
    step_length = SPIRAL_SPEED * control_dt
    angle = 0.0
    for index in range(1, math.ceil(max_length / step_length) + 1):
        distance = index * step_length
        if distance >= max_length:
            angle = max_angle
        else:
            low, high = angle, max_angle
            for _ in range(32):
                mid = (low + high) / 2
                if arc_length(mid) < distance:
                    low = mid
                else:
                    high = mid
            angle = (low + high) / 2
        radius = scale * angle
        yield radius * np.array([math.cos(angle), math.sin(angle)])


def should_stop(env: Environment) -> bool:
    return env.force_limit_exceeded or env.data.time >= EPISODE_TIMEOUT - 1e-9


def peg_tip(env: Environment) -> np.ndarray:
    return env.data.site("peg_tip").xpos.copy()


def hole_position(env: Environment, target_hole: str) -> np.ndarray:
    return env.data.site(f"hole_{target_hole}").xpos.copy()
