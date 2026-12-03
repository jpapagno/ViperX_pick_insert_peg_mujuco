import mink
import mujoco
import numpy as np

from src.demonstrator.robot import ARM_JOINTS


def compute_ik(
    model: mujoco.MjModel, qpos: np.ndarray, target: mink.SE3, *, site_name: str = "tcp"
) -> np.ndarray:
    """Return targets for the six arm joints in action order."""
    # MuJoCo's soft joint limits can allow slight overshoot. Start the IK
    # solve inside the hard bounds, including for joints we freeze below.
    scalar_joints = np.isin(
        model.jnt_type, (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE)
    )
    limited = scalar_joints & model.jnt_limited.astype(bool)
    indices = model.jnt_qposadr[limited]
    lower, upper = model.jnt_range[limited].T
    seed = qpos.copy()
    seed[indices] = np.clip(seed[indices], lower, upper)
    configuration = mink.Configuration(model, q=seed)
    ee_task = mink.FrameTask(
        frame_name=site_name, frame_type="site", position_cost=1.0, orientation_cost=1.0
    )
    ee_task.set_target(target)
    posture_task = mink.PostureTask(model=model, cost=1e-2)
    posture_task.set_target_from_configuration(configuration)

    arm = [model.joint(name) for name in ARM_JOINTS]
    arm_dofs = {joint.dofadr[0] for joint in arm}
    freeze = mink.DofFreezingTask(
        model=model, dof_indices=sorted(set(range(model.nv)) - arm_dofs)
    )
    dt = 0.01
    for _ in range(100):
        velocity = mink.solve_ik(
            configuration, [ee_task, posture_task], dt, solver="daqp", constraints=[freeze]
        )
        configuration.integrate_inplace(velocity, dt)

    return configuration.q[[joint.qposadr[0] for joint in arm]]
