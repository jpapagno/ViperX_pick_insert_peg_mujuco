"""Validate the production gripper with a free-space axial load."""

import argparse
import csv
import math
import re
import time
from contextlib import ExitStack
from pathlib import Path

import mink
import mujoco
import numpy as np

from src.demonstrator.environment import Environment
from src.demonstrator.ik import compute_ik
from src.demonstrator.robot import ARM_JOINTS
from src.paths import SCENE_DIR


def grasp_peg(env, grasp_depth):
    tcp = env.data.site("tcp")
    peg = env.data.geom("peg")
    dofs = [env.model.joint(name).dofadr[0] for name in ARM_JOINTS]
    gains = np.array([env.model.actuator(name).gainprm[0] for name in ARM_JOINTS])
    up = np.array([0.0, 0.0, 1.0])

    def top():
        return peg.xpos + env.model.geom("peg").size[1] * peg.xmat.reshape(3, 3)[:, 2]

    def move(destination, speed, gripper, settle=0):
        start = tcp.xpos.copy()
        start_rotation = mink.SO3.from_matrix(tcp.xmat.reshape(3, 3))
        rotation_delta = (start_rotation.inverse() @ down).log()
        steps = max(1, math.ceil(np.linalg.norm(destination - start) / (speed * env.control_dt)))
        for index in range(1, steps + settle + 1):
            fraction = min(index / steps, 1.0)
            position = start + fraction * (destination - start)
            rotation = start_rotation @ mink.SO3.exp(fraction * rotation_delta)
            target = mink.SE3.from_rotation_and_translation(rotation, position)
            joints = compute_ik(env.model, env.data.qpos, target)
            joints += env.data.qfrc_bias[dofs] / gains
            env.step(np.append(joints, gripper))

    peg_top = top()
    down = mink.SO3.from_rpy_radians(0.0, math.pi / 2, math.atan2(peg_top[1], peg_top[0]))
    move(peg_top + 0.060 * up, 0.150, 1.0)
    move(top() - grasp_depth * up, 0.030, 1.0, settle=15)
    closed = np.array([env.data.actuator(name).ctrl[0] for name in ARM_JOINTS] + [0.0])
    for _ in range(round(0.5 / env.control_dt)):
        env.step(closed)
    move(tcp.xpos + 0.080 * up, 0.100, 0.0)


def validate_tcp(env):
    """Distance to the midpoint of the distal edges of the fingertip pads."""
    forward = env.data.body("gripper_link").xmat.reshape(3, 3)[:, 0]
    tips = [
        env.data.geom(name).xpos + env.model.geom(name).size[0] * forward
        for name in ("left_finger_pad_2", "right_finger_pad_2")
    ]
    return 1000 * np.linalg.norm(env.data.site("tcp").xpos - np.mean(tips, axis=0))


def measure_grip_force(env):
    peg = env.model.geom("peg").id
    fingers = [env.model.body(name).id for name in ("left_finger_link", "right_finger_link")]
    forces = np.zeros(2)
    wrench = np.empty(6)
    for index, contact in enumerate(env.data.contact):
        first, second = contact.geom
        if peg not in (first, second):
            continue
        other = second if first == peg else first
        body = env.model.geom_bodyid[other]
        if body in fingers:
            mujoco.mj_contactForce(env.model, env.data, index, wrench)
            forces[fingers.index(body)] += wrench[0]
    return forces


def test_peg_retention(env, capture=None):
    model, data = env.model, env.data
    tcp = data.site("tcp")
    peg = data.body("peg")
    dt = model.opt.timestep

    def relative_position():
        return tcp.xmat.reshape(3, 3).T @ (peg.xpos - tcp.xpos)

    def advance(force):
        data.xfrc_applied[peg.id, :3] = force * peg.xmat.reshape(3, 3)[:, 2]
        mujoco.mj_step(model, data)
        mujoco.mj_forward(model, data)
        if capture is not None:
            capture()

    force_samples = []
    for step in range(round(1 / dt)):
        advance(0.0)
        if step >= round(0.8 / dt):
            force_samples.append(measure_grip_force(env))
    jaw_forces = np.mean(force_samples, axis=0)
    tcp_error = validate_tcp(env)
    fingers = {model.body(name).id for name in ("left_finger_link", "right_finger_link")}
    free_space = all(
        peg.id not in model.geom_bodyid[contact.geom]
        or bool(fingers.intersection(model.geom_bodyid[contact.geom]))
        for contact in data.contact
    )
    tip = data.site("peg_tip")
    lifted = tip.xpos[2] > 0.045 and free_space
    initial = relative_position()
    rows = [(0.0, 0.0, 0.0)]
    try:
        for force, duration in ((15.0, 2.0), (0.0, 1.0)):
            for _ in range(round(duration / dt)):
                advance(force)
                slip = np.linalg.norm(relative_position() - initial) * 1000
                rows.append((len(rows) * dt, force, slip))
    finally:
        data.xfrc_applied[peg.id] = 0

    peak = max(row[2] for row in rows if row[1] == 15.0)
    return {
        "tcp_error": tcp_error,
        "jaws": jaw_forces,
        "lifted": lifted,
        "peak": peak,
        "final": rows[-1][2],
        "rows": rows,
    }


def run_trial(gain=None, *, grasp_depth=0.020, video=None, visualize=False):
    env = Environment()
    if gain is not None:
        actuator = env.model.actuator("gripper")
        actuator.gainprm[0] = gain
        actuator.biasprm[1] = -gain
    if video is None and not visualize:
        grasp_peg(env, grasp_depth)
        return test_peg_retention(env)

    with ExitStack() as stack:
        camera = mujoco.MjvCamera()
        camera.lookat[:] = [0.25, -0.06, 0.17]
        camera.distance = 0.82
        camera.azimuth = 135
        camera.elevation = -23
        options = mujoco.MjvOption()
        options.geomgroup[3] = 0
        if video is not None:
            import imageio_ffmpeg

            renderer = stack.enter_context(mujoco.Renderer(env.model, height=480, width=640))
            frames = imageio_ffmpeg.write_frames(str(video), (640, 480), fps=25)
            next(frames)
            stack.callback(frames.close)
        if visualize:
            from mujoco.viewer import launch_passive

            viewer = stack.enter_context(launch_passive(env.model, env.data))
            with viewer.lock():
                viewer.cam.lookat[:] = camera.lookat
                viewer.cam.distance = camera.distance
                viewer.cam.azimuth = camera.azimuth
                viewer.cam.elevation = camera.elevation
                viewer.opt.geomgroup[3] = 0
        next_frame = 0.0

        def capture():
            nonlocal next_frame
            if env.data.time + 1e-9 < next_frame:
                return
            next_frame += 1 / 25
            if video is not None:
                renderer.update_scene(env.data, camera=camera, scene_option=options)
                frames.send(renderer.render())
            if visualize and viewer.is_running():
                viewer.sync()
                time.sleep(1 / 25)

        env.on_step = capture
        capture()
        grasp_peg(env, grasp_depth)
        return test_peg_retention(env, capture)


def generate_report(result, trial):
    left, right = result["jaws"]
    grip_pass = result["lifted"] and np.all(np.abs(result["jaws"] - 12.0) <= 0.25)
    retention_pass = result["lifted"] and result["peak"] < 1.0
    print(f"Trial {trial} | free-space grasp: {result['lifted']}")
    print(f"  TCP midpoint offset: {result['tcp_error']:.4f} mm")
    print(f"  Grip: left {left:.3f} N, right {right:.3f} N, total {left + right:.3f} N | "
          f"{'PASS' if grip_pass else 'FAIL'}")
    print(f"  15 N for 2 s: peak slip {result['peak']:.4f} mm, "
          f"post-recovery slip {result['final']:.4f} mm | {'PASS' if retention_pass else 'FAIL'}")
    return grip_pass and retention_pass


def calibrate_gripper_gain(grasp_depth):
    """Try gains in memory and persist a candidate only if full validation passes."""
    model = Environment().model
    original = model.actuator("gripper").gainprm[0]
    low, high = 0.5 * original, 1.5 * original
    gain = original
    for _ in range(7):
        result = run_trial(gain, grasp_depth=grasp_depth)
        print(f"Testing gripper kp={gain:.3f}")
        passed = generate_report(result, "calibration")
        if passed:
            if gain != original:
                path = SCENE_DIR / "trossen_vx300s/vx300s.xml"
                data = path.read_bytes()
                pattern = rb'(<position ctrlrange="0.021 0.057" kp=")[^"]+(")'
                updated, count = re.subn(
                    pattern, lambda m: m[1] + repr(float(gain)).encode() + m[2], data
                )
                if count != 1:
                    raise RuntimeError("Expected one gripper gain in the arm MJCF.")
                path.write_bytes(updated)
            print(f"Validated gripper kp={gain:.3f}.")
            return True
        if np.mean(result["jaws"]) < 12.0:
            low = gain
        else:
            high = gain
        gain = (low + high) / 2
    print(f"No tested gain passed all checks. Keeping MJCF kp={original:.3f}.")
    return False


def plot_trace(rows, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    time_s, force, displacement = np.asarray(rows).T
    for name, values, ylabel, limit in (
        ("applied_force", force, "Applied axial force (N)", None),
        ("peg_displacement", displacement, "TCP-relative displacement (mm)", 1.0),
    ):
        fig, ax = plt.subplots(figsize=(7, 3.4), layout="constrained")
        ax.axvspan(0, 2, color="#ddebf7", label="15 N load interval")
        if limit is not None:
            ax.axhline(limit, linestyle="--", color="firebrick", label="1 mm limit")
            ax.plot(time_s, values, color="#17547c")
        else:
            ax.step(time_s, values, where="pre", color="#17547c")
        ax.set(xlabel="Time since load start (s)", ylabel=ylabel, xlim=(0, 3))
        ax.legend()
        ax.grid(alpha=0.25)
        fig.savefig(output / f"{name}.png", dpi=160)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=1)
    parser.add_argument("--grasp-depth-mm", type=float, choices=(15.0, 20.0), default=20.0,
                        help="Distance below the peg top at pickup.")
    display = parser.add_mutually_exclusive_group()
    display.add_argument("--headless", action="store_true", help="Run without a viewer (the default).")
    display.add_argument("--visualize", action="store_true", help="Show the first trial in the viewer.")
    parser.add_argument("--calibrate", action="store_true", help="Try gains and save a validated candidate.")
    parser.add_argument("--plots", action="store_true", help="Plot the first trial (requires matplotlib).")
    parser.add_argument("--video", action="store_true", help="Record the first trial (requires imageio-ffmpeg).")
    parser.add_argument("--output", type=Path, help="Write per-physics-step CSV traces to this directory.")
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("--trials must be positive")
    if (args.plots or args.video) and args.output is None:
        parser.error("--plots and --video require --output")
    grasp_depth = args.grasp_depth_mm / 1000
    calibrated = not args.calibrate or calibrate_gripper_gain(grasp_depth)
    if args.output:
        args.output.mkdir(parents=True, exist_ok=True)
    passed = 0
    print("Nominal 20 mm peg | 12 N target per jaw")
    for trial in range(1, args.trials + 1):
        video = args.output / "gripper_validation.mp4" if args.video and trial == 1 else None
        result = run_trial(grasp_depth=grasp_depth, video=video, visualize=args.visualize and trial == 1)
        if args.plots and trial == 1:
            plot_trace(result["rows"], args.output)
        passed += bool(generate_report(result, trial))
        if args.output:
            with (args.output / f"gripper_trial_{trial:02}.csv").open("w", newline="") as output:
                writer = csv.writer(output)
                writer.writerow(("time_s", "applied_force_n", "relative_displacement_mm"))
                writer.writerows(result["rows"])
    print(f"{passed}/{args.trials} trials passed.")
    return 0 if calibrated and passed == args.trials else 1


if __name__ == "__main__":
    raise SystemExit(main())
