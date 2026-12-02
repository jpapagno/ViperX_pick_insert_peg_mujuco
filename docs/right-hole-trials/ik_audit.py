"""Measure IK and actuator tracking without altering the controller."""
import json

import mink
import mujoco
import numpy as np

from feedback_probe import run
from robot import ARM_JOINTS
import right_demonstrator as controller

solve = controller.compute_ik
samples = []
scratch = None


def audited_ik(model, qpos, target):
    global scratch
    if scratch is None:
        scratch = mujoco.MjData(model)
    joint = solve(model, qpos, target)
    indices = [model.joint(name).qposadr[0] for name in ARM_JOINTS]
    scratch.qpos[:] = qpos
    mujoco.mj_kinematics(model, scratch)
    actual = scratch.site("tcp").xpos.copy()
    scratch.qpos[indices] = joint
    mujoco.mj_kinematics(model, scratch)
    tcp = scratch.site("tcp")
    rotation = mink.SO3.from_matrix(tcp.xmat.reshape(3, 3))
    samples.append([
        1000 * np.linalg.norm(target.translation() - tcp.xpos),
        np.degrees(np.linalg.norm((rotation.inverse() @ target.rotation()).log())),
        1000 * np.linalg.norm(target.translation() - actual),
        np.max(np.abs(np.degrees(joint - qpos[indices]))),
    ])
    return joint


controller.compute_ik = audited_ik
result = run(None)
result["sample_count"] = len(samples)
result["metric_columns"] = [
    "ik_position_error_mm", "ik_orientation_error_deg",
    "command_to_measured_tcp_mm", "ik_to_measured_max_joint_deg",
]
result["median"] = np.median(samples, axis=0).tolist()
result["p95"] = np.percentile(samples, 95, axis=0).tolist()
result["max"] = np.max(samples, axis=0).tolist()
print(json.dumps(result))
