import argparse
import time

import mujoco
import mujoco.viewer

from src.demonstrator.demonstrator import TARGET_HOLES, execute_trial
from src.demonstrator.environment import Environment


def main():
    # startup
    parser = argparse.ArgumentParser(description="Run the ViperX 300S simulation.")
    parser.add_argument("--headless", action="store_true", help="Run the offscreen smoke test.")
    parser.add_argument("--hole", choices=TARGET_HOLES, default="left", help="Select the target hole.")
    args = parser.parse_args()

    env = Environment()
    if not args.headless:
        run_live_trial(env, args.hole)
        return

    execute_trial(env, target_hole=args.hole)

    # access cameras
    render_options = mujoco.MjvOption()
    render_options.geomgroup[3] = 0  # Hide the arm's collision proxies
    with mujoco.Renderer(env.model, height=480, width=640) as renderer:
        for camera in ("front", "wrist"):
            renderer.update_scene(env.data, camera=camera, scene_option=render_options)
            rgb_frame = renderer.render()
            print(f"{camera} frame shape:", rgb_frame.shape, "dtype:", rgb_frame.dtype)


def run_live_trial(env: Environment, target_hole: str = "left") -> None:
    class ViewerClosed(Exception):
        pass

    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        with viewer.lock():
            viewer.opt.geomgroup[3] = 0
        viewer.sync()
        last_frame = time.monotonic()

        def show_step() -> None:
            nonlocal last_frame
            remaining = env.control_dt - (time.monotonic() - last_frame)
            if remaining > 0:
                time.sleep(remaining)
            if not viewer.is_running():
                raise ViewerClosed
            viewer.sync()
            last_frame = time.monotonic()

        env.on_step = show_step
        try:
            execute_trial(env, target_hole=target_hole)
        except ViewerClosed:
            return
        finally:
            env.on_step = None

        while viewer.is_running():
            time.sleep(env.control_dt)
            viewer.sync()


if __name__ == "__main__":
    main()
