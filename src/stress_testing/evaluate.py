"""Shared expert scoring and assignment YAML evaluation command."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import mujoco
import numpy as np
import yaml
from PIL import Image

from src.demonstrator.demonstrator import EPISODE_TIMEOUT, TARGET_HOLES, execute_trial
from src.demonstrator.environment import Environment
from src.episode_generation.instructions import TRAINING_INSTRUCTIONS
from src.episode_generation.randomization import compile_scene, sample_variation


class EpisodeScore:
    def __init__(self, env, target):
        self.env = env
        self.target = target
        self.holes = np.stack([env.data.site(f"hole_{hole}").xpos for hole in TARGET_HOLES])
        self.centers = [env.data.site(f"hole_{hole}").xpos for hole in TARGET_HOLES]
        self.peg_tip = env.data.site("peg_tip").xpos
        self.peg_radius = env.model.geom("peg").size[0]
        self.depths = np.zeros(len(TARGET_HOLES))
        self.entry_time = np.full(len(TARGET_HOLES), np.inf)
        self.lifted = False
        self.dropped = False

    def update(self):
        self.holes[:] = self.centers
        dz = self.holes[:, 2] - self.peg_tip[2]
        xy = self.holes[:, :2] - self.peg_tip[:2]
        radii = [self.peg_radius + self.env.scene["radial_clearance_mm"][h] / 1000
                 for h in TARGET_HOLES]
        inside = (np.einsum("ij,ij->i", xy, xy) <= np.square(radii)) & (dz >= 0.002)
        self.depths[inside] = np.maximum(self.depths[inside], dz[inside])
        inserted = inside & (dz >= .020)
        self.entry_time[inserted] = np.minimum(self.entry_time[inserted], self.env.data.time)
        self.lifted |= self.peg_tip[2] >= .045
        self.dropped |= self.lifted and self.peg_tip[2] < .004 and self.depths.max() < .020

    def result(self):
        idx = int(self.depths.argmax())
        target_idx = TARGET_HOLES.index(self.target)
        actual = TARGET_HOLES[idx] if self.depths[idx] else None
        depth = float(self.depths[idx] * 1000)
        reached = self.entry_time[idx] <= EPISODE_TIMEOUT + 1e-9
        wrong = any(i != target_idx and d >= .020 for i, d in enumerate(self.depths))
        duration = self.env.data.time
        if self.env.force_limit_exceeded:
            failure = "over_force"
        elif wrong:
            failure = "wrong_hole"
        elif actual == self.target and reached:
            failure = None
        elif self.env.grasp_failed or not self.lifted:
            failure = "failed_grasp"
        elif self.dropped:
            failure = "dropped_peg"
        elif duration >= EPISODE_TIMEOUT - 1e-9:
            failure = "timeout"
        else:
            failure = "insufficient_depth"
        return {
            "target_hole": self.target, "hole_entered": actual, "success": failure is None,
            "wrong_hole_insertion": wrong,
            "insertion_depth_mm": depth,
            "insertion_time_s": round(float(self.entry_time[idx]), 8) if reached else None,
            "peak_contact_force_N": float(self.env.peak_contact_force_n),
            "duration_s": round(duration, 8), "failure_mode": failure,
            "spiral_activated": self.env.spiral_activated,
        }


def variation_list(path):
    source = yaml.safe_load(path.read_text())
    variations = source.get("variations", source) if isinstance(source, dict) else source
    if isinstance(variations, dict):
        variations = [{"name": name, **values} for name, values in variations.items()]
    if not isinstance(variations, list) or not variations:
        raise ValueError("Expected a nonempty list of named YAML variations")
    return variations


def learned_trial(env, policy, task, renderer, options, *, on_action=None, should_continue=None,
                  stop_on_force=False, on_control_interval=None):
    policy.reset()
    ticks = 0
    while env.data.time < EPISODE_TIMEOUT - 1e-9:
        if should_continue is not None and not should_continue():
            return None
        if on_control_interval is not None:
            interval_start = perf_counter()
        replan = policy.needs_observation
        obs = None
        if replan or getattr(policy, "needs_state", False):
            obs = {"observation.state": env.joint_state(), "task": task}
        if replan:
            for camera in ("front", "wrist"):
                renderer.update_scene(env.data, camera=camera, scene_option=options)
                obs[f"observation.images.{camera}"] = renderer.render().copy()
        start = perf_counter()
        action = policy.act(obs)
        elapsed = perf_counter() - start
        env.step(action)
        ticks += 1
        if on_action is not None:
            on_action(replan, elapsed)
        if on_control_interval is not None:
            on_control_interval(perf_counter() - interval_start)
        if stop_on_force and env.force_limit_exceeded:
            break
    return ticks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variations", required=True, type=Path)
    parser.add_argument("--episodes", required=True, type=int)
    parser.add_argument("--policy", required=True, choices=("demonstrator", "vla", "final"))
    parser.add_argument("--output", type=Path, default=Path("output/evaluation"))
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--execution-horizon", type=int)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--residual-checkpoint", type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.episodes <= 0:
        parser.error("--episodes must be positive")
    variations = variation_list(args.variations)
    extended_variations = any({"balanced_textures", "balanced_distractors", "pending", "scene_slot"} & item.keys()
                              for item in variations)
    if args.policy != "demonstrator" or args.resume or extended_variations:
        from src.stress_testing.stress_test import evaluate_cli

        evaluate_cli(args)
        return
    args.output.mkdir(parents=True, exist_ok=True)
    options = mujoco.MjvOption()
    options.geomgroup[3] = 0
    results = []
    for i, variation in enumerate(variations):
        name = variation["name"]
        for j in range(args.episodes):
            seed = variation.get("seed", 0) + j
            scene, target = sample_variation(variation, seed, args.variations.parent)
            task = variation.get("task_string", TRAINING_INSTRUCTIONS[target][0])
            env = Environment(model=compile_scene(scene))
            scorer = EpisodeScore(env, target)
            env.on_step = scorer.update
            ticks = len(execute_trial(env, target, scene=scene))
            results.append({"variation": name, "seed": seed, "sampled_values": scene,
                            "instruction": task, "timesteps": ticks, **scorer.result()})
            (args.output / "episodes.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
            if j == 0:
                with mujoco.Renderer(env.model, height=480, width=640) as renderer:
                    for camera in ("front", "wrist"):
                        renderer.update_scene(env.data, camera=camera, scene_option=options)
                        Image.fromarray(renderer.render()).save(args.output / f"{i:03d}-{camera}.png")


if __name__ == "__main__":
    main()
