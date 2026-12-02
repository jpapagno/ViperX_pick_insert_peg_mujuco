"""Feedback controller for the 0.25 mm clearance right-hand hole."""

import math

import mink
import numpy as np

from ik import compute_ik
from robot import ARM_JOINTS


UP = np.array([0.0, 0.0, 1.0])


def execute_right_trial(env):
    from demonstrator import hole_position, peg_tip, should_stop

    env.reset()
    observations = []
    tcp = env.data.site("tcp")
    peg = env.data.geom("peg")
    hole = hole_position(env, "right")
    dofs = [env.model.joint(name).dofadr[0] for name in ARM_JOINTS]
    gains = np.array([env.model.actuator(name).gainprm[0] for name in ARM_JOINTS])

    def tcp_rotation():
        return mink.SO3.from_matrix(tcp.xmat.reshape(3, 3))

    def step(position, rotation):
        if should_stop(env):
            return
        target = mink.SE3.from_rotation_and_translation(rotation, position)
        joint = compute_ik(env.model, env.data.qpos, target)
        joint += env.data.qfrc_bias[dofs] / gains
        observations.append(env.step(np.append(joint, env.gripper_target)))

    def travel(position, rotation, speed):
        start = tcp.xpos.copy()
        initial = tcp_rotation()
        delta = (initial.inverse() @ rotation).log()
        count = max(1, math.ceil(np.linalg.norm(position - start) / (speed * env.control_dt)))
        for index in range(1, count + 1):
            if should_stop(env):
                break
            fraction = index / count
            step(start + fraction * (position - start), initial @ mink.SO3.exp(fraction * delta))

    def hold(gripper, duration):
        command = np.array([env.data.actuator(name).ctrl[0] for name in ARM_JOINTS] + [gripper])
        for _ in range(round(duration / env.control_dt)):
            if should_stop(env):
                break
            observations.append(env.step(command))

    def grasp_top():
        return peg.xpos + env.model.geom("peg").size[1] * peg.xmat.reshape(3, 3)[:, 2]

    top = grasp_top()
    down = mink.SO3.from_rpy_radians(0.0, math.pi / 2, math.atan2(top[1], top[0]))
    travel(top + 0.060 * UP, down, 0.150)
    grasp = grasp_top() - 0.015 * UP
    travel(grasp, down, 0.030)
    for _ in range(15):
        step(grasp, down)
    hold(0.0, 0.5)
    travel(tcp.xpos + 0.080 * UP, down, 0.100)
    if should_stop(env) or peg_tip(env)[2] < 0.045:
        print("Right hole: grasp or lift failed.")
        return observations

    position_bias = np.zeros(3)
    angle_bias = np.zeros(3)

    def track(reference):
        tip = peg_tip(env)
        actual_rotation = tcp_rotation()
        axis = peg.xmat.reshape(3, 3)[:, 2]
        tilt = np.cross(axis, UP)
        error = reference - tip
        position_bias[:] = np.clip(position_bias + 4.0 * env.control_dt * error, -0.020, 0.020)
        angle_bias[:] = np.clip(angle_bias + 4.0 * env.control_dt * tilt, -0.12, 0.12)
        rotation = mink.SO3.exp(angle_bias + 0.8 * tilt) @ down
        offset = rotation.apply(actual_rotation.inverse().apply(tip - tcp.xpos))
        step(reference + position_bias + 0.6 * error - offset, rotation)

    def carry(destination):
        start = peg_tip(env)
        count = max(1, math.ceil(np.linalg.norm(destination - start) / (0.080 * env.control_dt)))
        for index in range(1, count + 1):
            if should_stop(env):
                return
            track(start + (index / count) * (destination - start))

    preinsert = hole + 0.015 * UP
    carry(np.array([hole[0], hole[1], peg_tip(env)[2]]))
    carry(preinsert)
    for _ in range(75):
        track(preinsert)
    tip = peg_tip(env)
    print("Right hole: pre-insertion offset (mm)", 1000 * (tip - preinsert),
          "axis", peg.xmat.reshape(3, 3)[:, 2], "time", env.data.time)

    reference = preinsert.copy()
    while not should_stop(env):
        depth = hole[2] - peg_tip(env)[2]
        if depth >= 0.022:
            print("Right hole: releasing at depth (mm)", 1000 * depth)
            hold(1.0, 0.5)
            break
        force = env.interval_peak_contact_force_n
        if force > 3.0:
            reference[2] += 0.005 * env.control_dt
        else:
            speed = 0.010 if depth < -0.002 else 0.004
            reference[2] = max(hole[2] - 0.023, reference[2] - speed * env.control_dt)
        track(reference)
    return observations
