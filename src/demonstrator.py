import math

from collections import deque
from collections.abc import Callable

import mink
import numpy as np

from environment import Environment
from ik import compute_ik
from robot import ARM_JOINTS


TARGET_HOLES = ("left", "middle", "right")
APPROACH_SPEED = 0.15
GRASP_SPEED = 0.03
INSERT_SPEED = 0.01
CONTACT_INSERT_SPEED = 0.002
LIFT_HEIGHT = 0.08
PRE_INSERT_HEIGHT = 0.015
CARRY_SPEED = 0.08
CARRY_TOLERANCE = 0.002
CARRY_SETTLE_TIME = 0.3
CARRY_SETTLE_TIMEOUT = 4.0
CARRY_CORRECTION_LIMIT = 0.05
MAX_PEG_TILT_CORRECTION = math.radians(10)
INSERT_DEPTH = 0.022
STALL_DISTANCE = 0.0005
STALL_DURATION = 0.3
SPIRAL_PITCH = 0.0005
SPIRAL_RADIUS = 0.003
SPIRAL_SPEED = 0.005
SPIRAL_PRESS_DEPTH = 0.002
SPIRAL_FORCE_TARGET_N = 4.0
SPIRAL_FORCE_RESUME_N = 2.0
SPIRAL_PROBE_FORCE_N = 3.0
SPIRAL_UNLOADED_FORCE_N = 0.5
SPIRAL_HARD_FORCE_N = 15.0
SPIRAL_PRESS_LEAD = 0.0005
SPIRAL_RETRACT_MIN = 0.0002
SPIRAL_RETRACT_MAX = 0.005
SPIRAL_PROBE_SPACING = 0.00025
EPISODE_TIMEOUT = 30.0
DEFAULT_ROTATION = mink.SO3.from_rpy_radians(
    0.0, math.pi / 2, 0.0
)

class _TrialTerminated(Exception):
    """Stop the trial after recording the phase's observations."""


def execute_trial(env: Environment, target_hole: str = "left") -> list[dict]:
    """Reset the scene and return observations from the trial's motion phases."""
    if target_hole not in TARGET_HOLES:
        raise ValueError(f"Unknown hole {target_hole!r}. Choose from {TARGET_HOLES}.")
    if target_hole == 'right':
        from right_demonstrator import execute_right_trial

        return execute_right_trial(env)
    env.reset()
    observations = []

    def action(phase: Callable[[Environment], list[dict]]) -> None:
        observations.extend(phase(env))
        if should_stop(env):
            raise _TrialTerminated

    try:
        action(move_to_peg)
        action(close_gripper)
        action(lambda env: lift_peg(env, DEFAULT_ROTATION))
        carry_correction = np.zeros(3)
        action(lambda env: move_to_hole(env, target_hole, DEFAULT_ROTATION, correction=carry_correction))
        if not carry_target_reached(env, pre_insert_tip(env, target_hole)):
            print("Peg tip did not reach the pre-insertion waypoint.")
            return observations
        action(lambda env: insert_in_hole(env, target_hole, correction=carry_correction))
        action(lambda env: try_spiral_if_not_in_hole(env, target_hole, correction=carry_correction))
    except _TrialTerminated:
        if env.force_limit_exceeded:
            print(f"Trial stopped at the force limit ({env.peak_contact_force_n:.1f} N peak).")
        else:
            print("Trial stopped at the 30-second timeout.")
    return observations


def move_to_peg(env: Environment) -> list[dict]:
    """Move above the peg, then descend to the grasp height."""
    peg = env.data.geom("peg")
    half_height = env.model.geom("peg").size[1]
    peg_top = peg.xpos + half_height * peg.xmat.reshape(3, 3)[:, 2]
    position = peg_top + np.array([0.0, 0.0, 0.06])
    yaw = math.atan2(position[1], position[0])
    # The TCP's local +X points out of the gripper. +90° pitch points it down.
    observations = move_to_pose(
        env,
        position=tuple(position),
        rotation=mink.SO3.from_rpy_radians(0.0, math.pi / 2, yaw),
        site_name="tcp",
        speed_m_s=APPROACH_SPEED,
    )
    if should_stop(env):
        return observations

    # move down onto the peg
    peg_top = peg.xpos + half_height * peg.xmat.reshape(3, 3)[:, 2]
    grasp_position = peg_top - np.array([0.0, 0.0, 0.005])
    observations.extend(
        move_to_pose(
            env,
            position=tuple(grasp_position),
            rotation=mink.SO3.from_rpy_radians(
                0.0, math.pi / 2, math.atan2(grasp_position[1], grasp_position[0])
            ),
            site_name="tcp",
            speed_m_s=GRASP_SPEED,
        )
    )
    return observations


def close_gripper(env: Environment) -> list[dict]:
    return hold_gripper(env, target=0.0, duration_s=0.5)


def lift_peg(env: Environment, rotation: mink.SO3 | None = None) -> list[dict]:
    position = env.data.site("tcp").xpos + np.array([0.0, 0.0, LIFT_HEIGHT])
    return move_to_pose(
        env,
        position=tuple(position),
        rotation=tcp_rotation(env) if rotation is None else rotation,
        site_name="tcp",
    )


def should_stop(env: Environment) -> bool:
    return env.force_limit_exceeded or env.data.time >= EPISODE_TIMEOUT - 1e-9


def peg_tip(env: Environment) -> np.ndarray:
    return env.data.site("peg_tip").xpos.copy()


def hole_position(env: Environment, target_hole: str) -> np.ndarray:
    return env.data.site(f"hole_{target_hole}").xpos.copy()


def tip_near_hole_axis(env: Environment, tip: np.ndarray, hole: np.ndarray) -> bool:
    return np.linalg.norm(tip[:2] - hole[:2]) < env.model.geom("peg").size[0]


def tcp_rotation(env: Environment) -> mink.SO3:
    return mink.SO3.from_matrix(env.data.site("tcp").xmat.reshape(3, 3))


def tcp_target_for_tip(env: Environment, tip: np.ndarray, rotation: mink.SO3) -> np.ndarray:
    tcp = env.data.site("tcp")
    local_offset = tcp_rotation(env).inverse().apply(peg_tip(env) - tcp.xpos)
    return tip - rotation.apply(local_offset)

def step_to_peg_tip(env, tip, rotation):
    target = mink.SE3.from_rotation_and_translation(
        rotation=rotation,
        translation=tcp_target_for_tip(env, tip, rotation)
    )

    arm_targets = compute_ik(
        env.model, env.data.qpos, target, site_name="tcp"
    )

    current_joints = np.array([
        env.data.joint(name).qpos[0]
        for name in ARM_JOINTS
    ])

    previous_targets = np.array([
        env.data.actuator(name).ctrl[0]
        for name in ARM_JOINTS
    ])

    print("Joint position error (deg):",
          np.rad2deg(arm_targets - current_joints).round(3))

    print("Command change (deg):",
          np.rad2deg(arm_targets - previous_targets).round(3))

    return env.step(np.append(arm_targets, env.gripper_target))

def pre_insert_tip(env: Environment, target_hole: str) -> np.ndarray:
    target = hole_position(env, target_hole)
    target[2] += PRE_INSERT_HEIGHT
    return target


def carry_target_reached(env: Environment, target: np.ndarray) -> bool:
    return np.linalg.norm(target - peg_tip(env)) <= CARRY_TOLERANCE


def align_peg_vertical(env: Environment) -> mink.SO3:
    """Rotate the held peg toward upright using its measured cylinder axis."""
    peg_axis = env.data.geom("peg").xmat.reshape(3, 3)[:, 2]
    upright = np.array([0.0, 0.0, 1.0])
    axis = np.cross(peg_axis, upright)
    sine = np.linalg.norm(axis)
    tilt = math.atan2(sine, float(peg_axis @ upright))
    print(f"Peg tilt before lowering: {math.degrees(tilt):.1f} degrees.")
    rotation = tcp_rotation(env)
    if sine < 1e-8:
        return rotation
    correction_angle = min(tilt, MAX_PEG_TILT_CORRECTION)
    return mink.SO3.exp(axis * (correction_angle / sine)) @ rotation


def track_carry_waypoint(
    env: Environment, target: np.ndarray, rotation: mink.SO3, correction: np.ndarray
) -> list[dict]:
    start = peg_tip(env)
    displacement = target - start
    start_rotation = tcp_rotation(env)
    rotation_delta = (start_rotation.inverse() @ rotation).log()
    travel_steps = max(1, math.ceil(np.linalg.norm(displacement) / (CARRY_SPEED * env.control_dt)))
    settle_steps = math.ceil(CARRY_SETTLE_TIME / env.control_dt)
    settle_budget = math.ceil(CARRY_SETTLE_TIMEOUT / env.control_dt)
    settled = 0
    observations = []

    for step in range(1, travel_steps + settle_budget + 1):
        if should_stop(env):
            break
        fraction = min(step / travel_steps, 1.0)
        reference = start + fraction * displacement
        reference_rotation = start_rotation @ mink.SO3.exp(fraction * rotation_delta)
        error = reference - peg_tip(env)
        # Accumulate tracking error to compensate for steady actuator sag.
        correction[:] = np.clip(
            correction + 2.5 * error * env.control_dt,
            -CARRY_CORRECTION_LIMIT,
            CARRY_CORRECTION_LIMIT,
        )
        observations.append(
            step_to_peg_tip(env, reference + 0.5 * error + correction, reference_rotation)
        )
        if step >= travel_steps and carry_target_reached(env, target):
            settled += 1
            if settled >= settle_steps:
                return observations
        else:
            settled = 0
    return observations


def move_to_hole(
    env: Environment,
    target_hole: str,
    rotation: mink.SO3 | None = None,
    *,
    correction: np.ndarray | None = None,
) -> list[dict]:
    if rotation is None:
        rotation = tcp_rotation(env)

    descent_target = pre_insert_tip(env, target_hole)
    horizontal_target = descent_target.copy()
    horizontal_target[2] = peg_tip(env)[2]
    if correction is None:
        correction = np.zeros(3)
    observations = track_carry_waypoint(env, horizontal_target, rotation, correction)
    if should_stop(env) or not carry_target_reached(env, horizontal_target):
        return observations

    rotation = align_peg_vertical(env)
    observations.extend(track_carry_waypoint(env, descent_target, rotation, correction))
    peg_axis = env.data.geom("peg").xmat.reshape(3, 3)[:, 2]
    tilt = math.degrees(math.acos(float(np.clip(peg_axis[2], -1.0, 1.0))))
    print(f"Peg tilt at the pre-insertion waypoint: {tilt:.1f} degrees.")
    return observations


def insert_in_hole(
    env: Environment,
    target_hole: str,
    *,
    correction: np.ndarray | None = None,
    entry_command: np.ndarray | None = None,
    rotation: mink.SO3 | None = None,
) -> list[dict]:
    hole = hole_position(env, target_hole)
    if rotation is None:
        rotation = tcp_rotation(env)
    target_tip = peg_tip(env)
    stall_steps = math.ceil(STALL_DURATION / env.control_dt)
    depths = deque([hole[2] - target_tip[2]], maxlen=stall_steps + 1)
    target_tip[:2] = hole[:2]
    observations = []
    tracking_correction = np.zeros(3) if correction is None else correction.copy()
    contact_command = None if entry_command is None else entry_command.copy()
    unloading = False
    while not should_stop(env) and depths[-1] < INSERT_DEPTH:
        if contact_command is None:
            target_tip[2] = max(
                hole[2] - INSERT_DEPTH, target_tip[2] - INSERT_SPEED * env.control_dt
            )
            lateral_error = target_tip[:2] - peg_tip(env)[:2]
            tracking_correction[:2] = np.clip(
                tracking_correction[:2] + 2.5 * lateral_error * env.control_dt,
                -CARRY_CORRECTION_LIMIT,
                CARRY_CORRECTION_LIMIT,
            )
            command = target_tip + tracking_correction
            command[:2] += 0.5 * lateral_error
        else:
            force = env.interval_peak_contact_force_n
            unloading = force >= (SPIRAL_FORCE_RESUME_N if unloading else SPIRAL_FORCE_TARGET_N)
            if unloading:
                contact_command[2] += INSERT_SPEED * env.control_dt
            else:
                # Preserve the lateral command that found the opening.
                lowest_height = hole[2] - INSERT_DEPTH + tracking_correction[2]
                descent = CONTACT_INSERT_SPEED * env.control_dt
                contact_command[2] -= min(descent, max(0.0, contact_command[2] - lowest_height))
            command = contact_command
        observations.append(step_to_peg_tip(env, command, rotation))
        if env.force_limit_exceeded and contact_command is not None:
            print("Force limit exceeded after spiral entry.")
            break
        tip = peg_tip(env)
        depths.append(hole[2] - tip[2])
        # Release the peg once it is 15 mm inside.
        if depths[-1] >= 0.015 and not env.force_limit_exceeded:
            print("Releasing peg.")
            observations.extend(open_gripper(env))

            # Measure depth after opening the gripper.
            final_depth = hole[2] - peg_tip(env)[2]
            print(f"Final depth: {final_depth * 1000:.2f} mm")
            break
        
        # print(
        #     f"Peg tip: {tip.round(5)} | "
        #     f"Hole: {hole.round(5)} | "
        #     f"Depth: {depths[-1] * 1000:.2f} mm | "
        #     f"Force: {env.interval_peak_contact_force_n:.2f} N"
        # )
        if (
            len(depths) == depths.maxlen
            and depths[-1] < SPIRAL_PRESS_DEPTH
            and depths[-1] - depths[0] < STALL_DISTANCE
            and (
                env.interval_peak_contact_force_n > 0.0
                or target_tip[2] <= hole[2] - SPIRAL_PRESS_DEPTH
            )
        ):
            lateral_offset_mm = 1000 * np.linalg.norm(tip[:2] - hole[:2])
            print(
                f"Peg descent stalled. Depth: {1000 * depths[-1]:.1f} mm, "
                f"sideways offset: {lateral_offset_mm:.1f} mm."
            )
            break
    return observations


def spiral_arc_length(theta: float, scale: float) -> float:
    return 0.5 * scale * (theta * math.hypot(1.0, theta) + math.asinh(theta))


def try_spiral_if_not_in_hole(
    env: Environment, target_hole: str, *, correction: np.ndarray | None = None
) -> list[dict]:
    hole = hole_position(env, target_hole)
    center = peg_tip(env)
    depth = hole[2] - center[2]
    if should_stop(env) or depth >= SPIRAL_PRESS_DEPTH:
        return []
    # A tilted peg can contact the rim with its tip center above the opening.
    if depth < -SPIRAL_PRESS_DEPTH and env.interval_peak_contact_force_n <= 0.0:
        print(f"Spiral skipped: peg tip is {-1000 * depth:.1f} mm above the opening with no contact.")
        return []
    if not tip_near_hole_axis(env, center, hole):
        print("Spiral skipped: peg tip is too far from the selected hole.")
        return []

    rotation = tcp_rotation(env)
    scale = SPIRAL_PITCH / (2 * math.pi)
    max_theta = SPIRAL_RADIUS / scale
    max_distance = spiral_arc_length(max_theta, scale)
    dt = env.control_dt
    press_step = CONTACT_INSERT_SPEED * dt
    retract_step = INSERT_SPEED * dt
    lateral_step = SPIRAL_SPEED * dt
    stall_steps = math.ceil(STALL_DURATION / dt)
    # Seed the command from the measured pose. Carry correction is only used
    # before the search, so it cannot displace the first probe or its center.
    command = center.copy()
    waypoint = center[:2].copy()
    distance = 0.0

    phase = "retract"
    retract_start = center[2]
    retract_limit = center[2] + SPIRAL_RETRACT_MAX
    advance_waypoint = False

    heights = deque(maxlen=stall_steps + 1)
    observations = []
    print("Starting discrete spiral search.")

    while not should_stop(env):
        force = env.interval_peak_contact_force_n
        if not math.isfinite(force) or force >= SPIRAL_HARD_FORCE_N:
            print("Spiral stopped at its hard force guard.")
            break
        tip = peg_tip(env)

        if phase == "press":
            if (
                force < SPIRAL_PROBE_FORCE_N
                and hole[2] - tip[2] >= SPIRAL_PRESS_DEPTH
                and tip_near_hole_axis(env, tip, hole)
            ):
                print("Spiral found an entry. Resuming descent.")
                observations.extend(
                    insert_in_hole(env, target_hole, entry_command=command, rotation=rotation)
                )
                break
            heights.append(tip[2])
            stalled = len(heights) == heights.maxlen and heights[0] - heights[-1] < STALL_DISTANCE
            if force >= SPIRAL_PROBE_FORCE_N or stalled:
                phase = "retract"
                retract_start = tip[2]
                retract_limit = max(tip[2], command[2]) + SPIRAL_RETRACT_MAX
                advance_waypoint = True
            else:
                command[2] -= min(press_step, max(0.0, command[2] - tip[2] + SPIRAL_PRESS_LEAD))

        if phase == "move" and force >= SPIRAL_UNLOADED_FORCE_N:
            phase = "retract"
            retract_start = tip[2]
            retract_limit = max(tip[2], command[2]) + SPIRAL_RETRACT_MAX
            advance_waypoint = False

        if phase == "retract":
            if force < SPIRAL_UNLOADED_FORCE_N and tip[2] >= retract_start + SPIRAL_RETRACT_MIN:
                if advance_waypoint:
                    if distance >= max_distance:
                        print("Spiral reached its maximum search radius.")
                        break
                    distance = min(distance + SPIRAL_PROBE_SPACING, max_distance)
                    low, high = 0.0, max_theta
                    for _ in range(24):
                        theta = (low + high) / 2
                        if spiral_arc_length(theta, scale) < distance:
                            low = theta
                        else:
                            high = theta
                    theta = (low + high) / 2
                    waypoint = center[:2] + scale * theta * np.array([math.cos(theta), math.sin(theta)])
                phase = "move"
            elif command[2] < retract_limit:
                command[2] = min(command[2] + retract_step, retract_limit)

        if phase == "move":
            delta = waypoint - command[:2]
            remaining = np.linalg.norm(delta)
            if remaining > lateral_step:
                command[:2] += delta * (lateral_step / remaining)
            elif remaining > 0.0:
                command[:2] = waypoint
            elif np.linalg.norm(waypoint - tip[:2]) <= SPIRAL_PROBE_SPACING / 2:
                phase = "press"
                heights.clear()
        print(
            f"Phase: {phase} | "
            f"Force before: {env.interval_peak_contact_force_n:.2f} N | "
            f"Command offset (mm): "
            f"{((command - peg_tip(env)) * 1000).round(3)}"
        )

        observations.append(
            step_to_peg_tip(env, command.copy(), rotation)
        )

        print(
            f"Force after: {env.interval_peak_contact_force_n:.2f} N"
        )

        if env.force_limit_exceeded:
            print("Force limit exceeded during spiral search.")
            break
    return observations


def open_gripper(env: Environment) -> list[dict]:
    return hold_gripper(env, target=1.0, duration_s=0.5)


def hold_gripper(env: Environment, *, target: float, duration_s: float) -> list[dict]:
    action = np.array([env.data.actuator(name).ctrl[0] for name in ARM_JOINTS] + [target])
    observations = []
    for _ in range(math.ceil(duration_s / env.control_dt)):
        if should_stop(env):
            break
        observations.append(env.step(action))
    return observations


def move_to_pose(
    env: Environment,
    *,
    position: tuple[float, float, float],
    rotation: mink.SO3,
    speed_m_s: float = APPROACH_SPEED,
    site_name: str = "tcp",
) -> list[dict]:
    """Execute a Cartesian smoke-test move and return one observation per action."""
    if not math.isfinite(speed_m_s) or speed_m_s <= 0:
        raise ValueError("TCP speed must be positive and finite.")

    tcp = env.data.site(site_name)
    start_position = tcp.xpos.copy()
    start_rotation = mink.SO3.from_matrix(tcp.xmat.reshape(3, 3))
    target_position = np.asarray(position, dtype=float)
    displacement = target_position - start_position
    rotation_delta = (start_rotation.inverse() @ rotation).log()
    steps = max(1, math.ceil(np.linalg.norm(displacement) / (speed_m_s * env.control_dt)))

    gripper_target = env.gripper_target
    observations = []
    for step in range(1, steps + 1):
        if should_stop(env):
            break
        fraction = step / steps
        target = mink.SE3.from_rotation_and_translation(
            rotation=start_rotation @ mink.SO3.exp(fraction * rotation_delta),
            translation=start_position + fraction * displacement,
        )
        arm_targets = compute_ik(env.model, env.data.qpos, target, site_name=site_name)
        observation = env.step(np.append(arm_targets, gripper_target))
        observations.append(observation)

    print(f"{site_name} position error (m):", np.linalg.norm(tcp.xpos - target_position))
    print("Peak peg–fixture normal force (N):", env.peak_contact_force_n)
    return observations
