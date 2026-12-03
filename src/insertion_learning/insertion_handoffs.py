"""Capture and restore physically grasped states from frozen SmolVLA rollouts."""

from collections import deque
from dataclasses import dataclass
import pickle
from time import perf_counter

import mujoco
import numpy as np
import torch

from src.vla_fine_tuning.checkpoint_rollout import RolloutScore
from src.demonstrator.environment import Environment
from src.episode_generation.instructions import TRAINING_INSTRUCTIONS
from src.episode_generation.randomization import sample_scene
from src.insertion_learning.residual import ResidualController
from src.vla_fine_tuning.train import append_jsonl

INTEGRATION = mujoco.mjtState.mjSTATE_INTEGRATION


def geometry(score):
    tip = score.peg_tip
    hole = score.centers[score.target_idx]
    return (float(np.linalg.norm(tip[:2] - hole[:2])), float(tip[2] - hole[2]),
            float(np.degrees(np.arccos(np.clip(score.peg.xmat[8], -1, 1)))))


def finger_contacts(env):
    return env.bilateral_peg_contact()


def sim_state(env):
    state = np.empty(mujoco.mj_stateSize(env.model, INTEGRATION))
    mujoco.mj_getState(env.model, env.data, state, INTEGRATION)
    return state


@dataclass
class Handoff:
    seed: int
    hole: str
    scene: dict
    tick: int
    integration: np.ndarray
    pending: list
    queue: list
    history: list
    previous_state: np.ndarray
    previous_action: np.ndarray
    geometry: tuple
    interval_force: float
    peak_force: float
    cache: list
    reference: list


class HandoffUnpickler(pickle.Unpickler):
    """Load local handoff caches written before the source layout changed."""

    def find_class(self, module, name):
        if module == "insertion_handoffs" and name == "Handoff":
            return Handoff
        return super().find_class(module, name)

    def restore(self, env, controller):
        env.on_step = None
        env.reset(self.scene)
        mujoco.mj_setState(env.model, env.data, self.integration, INTEGRATION)
        mujoco.mj_forward(env.model, env.data)
        env._pending_targets = deque((time, action.copy()) for time, action in self.pending)
        env.interval_peak_contact_force_n = self.interval_force
        env.peak_contact_force_n = self.peak_force
        score = RolloutScore(env, self.hole)
        score.lifted = True
        score.update()
        env.on_step = score.update
        controller.reset()
        controller.history.extend(frame.copy() for frame in self.history)
        controller.previous_state = self.previous_state.copy()
        controller.previous_action = self.previous_action.copy()
        return score


class LiveVLA:
    """Share the weights and renderer while keeping each slot's action queue independent."""

    def __init__(self, policy):
        config = policy.model.config
        if config.n_obs_steps != 1 or config.adapt_to_pi_aloha:
            raise ValueError("Independent action queues require the native single-observation policy")
        self.policy = policy
        self.device = next(policy.model.parameters()).device
        self.env = Environment()
        self.options = mujoco.MjvOption()
        self.options.geomgroup[3] = 0
        self.renderer = mujoco.Renderer(self.env.model, height=480, width=640)
        self.render_scene = None
        self.render_seconds = self.vla_seconds = 0.0

    def close(self):
        self.renderer.close()

    def queue(self, saved=()):
        return deque((torch.as_tensor(action, device=self.device) for action in saved),
                     maxlen=self.policy.model.config.n_action_steps)

    def render(self, env):
        if self.render_scene != env.scene:
            self.env.reset(env.scene)
            self.render_scene = env.scene
        result = {}
        for camera in ("front", "wrist"):
            # The render model is a scene-matched copy of the slot model.
            self.renderer.update_scene(env.data, camera=camera, scene_option=self.options)
            result[f"observation.images.{camera}"] = self.renderer.render().copy()
        return result

    def action(self, env, queue, hole, seed, tick):
        self.policy.model._queues = {"action": queue}
        observation = None
        if not queue:
            started = perf_counter()
            observation = {"observation.state": env.joint_state(),
                           "task": TRAINING_INSTRUCTIONS[hole][0], **self.render(env)}
            self.render_seconds += perf_counter() - started
            # Keep replan noise independent of the order in which slots are stepped.
            self.policy.model._queues = {"action": queue}
            with torch.random.fork_rng(devices=[self.device.index] if self.device.type == "cuda" else []):
                torch.manual_seed(seed + tick * 104729)
                started = perf_counter()
                action = self.policy.act(observation)
                self.vla_seconds += perf_counter() - started
            return action
        started = perf_counter()
        action = self.policy.act(None)
        self.vla_seconds += perf_counter() - started
        return action


def capture(live, env, seed, hole, stage, episode_ticks, count=1):
    scene = sample_scene(seed, stage["physics"])
    if stage["physics"] == "nominal":
        rng = np.random.default_rng(seed)
        scene["peg_start"] = dict(zip(("x_mm", "y_mm"), rng.uniform(-1., 1., 2).tolist()))
    env.on_step = None
    env.reset(scene)
    score = RolloutScore(env, hole)
    env.on_step = score.update
    queue = live.queue()
    controller = ResidualController(None)
    zero = np.zeros(6)
    captures = []
    next_capture = 0
    stable = 0
    for tick in range(1000 + episode_ticks):
        if env.force_limit_exceeded or score.dropped:
            break
        if tick >= 1000 and not captures:
            break
        xy, height, tilt = geometry(score)
        lower, upper = stage["height_mm"]
        valid = (score.lifted and stable >= 4 and lower <= height * 1000 <= upper
                 and stage.get("min_xy_mm", 0) <= xy * 1000 <= stage["xy_mm"]
                 and tilt <= stage["tilt_deg"])
        if len(captures) < count and tick >= next_capture and tick >= 5 and valid:
            captures.append(Handoff(
                seed, hole, scene, tick, sim_state(env), list(env._pending_targets),
                [a.cpu().numpy().copy() for a in queue], list(controller.history),
                controller.previous_state.copy(), controller.previous_action.copy(), (xy, height, tilt),
                env.interval_peak_contact_force_n, env.peak_contact_force_n, [], []))
            next_capture = tick + 5
        if len(captures) >= count and len(captures[-1].cache) >= episode_ticks:
            break
        base = live.action(env, queue, hole, seed, tick)
        controller.features(env.joint_state(), base)
        env.step(controller.command(base, zero))
        for snapshot in captures:
            if len(snapshot.cache) < episode_ticks:
                snapshot.cache.append(base.copy())
                if len(snapshot.reference) < 8:
                    snapshot.reference.append(sim_state(env))
        stable = stable + 1 if (base[-1] <= .20 and finger_contacts(env)
                                and env.interval_peak_contact_force_n <= .5) else 0
    return [item for item in captures if len(item.cache) >= 8]


def validate(live, env, snapshot):
    results = {}
    zero = np.zeros(6)
    for mode in ("cached", "live"):
        controller = ResidualController(None)
        score = snapshot.restore(env, controller)
        queue = live.queue(snapshot.queue)
        retained = 0
        max_action_error = max_state_error = max_position_error = 0.0
        expected = mujoco.MjData(env.model)
        for i, reference in enumerate(snapshot.reference):
            cached = snapshot.cache[i]
            base = (live.action(env, queue, snapshot.hole, snapshot.seed, snapshot.tick + i)
                    if mode == "live" else cached)
            max_action_error = max(max_action_error, float(np.max(np.abs(base - cached))))
            controller.features(env.joint_state(), base)
            env.step(controller.command(base, zero))
            max_state_error = max(max_state_error, float(np.max(np.abs(sim_state(env) - reference))))
            mujoco.mj_setState(env.model, expected, reference, INTEGRATION)
            max_position_error = max(max_position_error, float(np.max(np.abs(env.data.qpos - expected.qpos))))
            retained += int(finger_contacts(env) and not score.dropped)
        mismatch = (max_state_error > 1e-7 if mode == "cached" else
                    max_action_error > .002 or max_position_error > .003)
        if retained < 6 or env.force_limit_exceeded or mismatch:
            raise RuntimeError(f"{mode} restore mismatch for seed {snapshot.seed}: "
                               f"action {max_action_error:g}, qpos {max_position_error:g}, retained {retained}")
        results[mode] = {"action_max_error": max_action_error, "state_max_error": max_state_error,
                         "qpos_max_error": max_position_error,
                         "bilateral_contact_ticks": retained, "checked_ticks": len(snapshot.reference),
                         "peak_force_n": float(env.peak_contact_force_n)}
    return results


def prepare_bank(live, output, config, stage_index, evaluation, per_hole):
    """Extend a restartable bank by one independently seeded handoff at a time."""
    stage = config["stages"][stage_index]
    split = "evaluation" if evaluation else "training"
    folder = output / "handoffs" / f"stage-{stage_index + 1}" / split
    folder.mkdir(parents=True, exist_ok=True)
    env = Environment()
    records = []
    seed_origin = config[f"{'evaluation' if evaluation else 'train'}_seed"] + stage_index * 10000
    for hole_index, hole in enumerate(stage["holes"]):
        stored = sorted(folder.glob(f"{hole}-*.pkl"))
        for index in range(config["max_seed_attempts_per_bank"]):
            if len(stored) >= per_hole:
                break
            seed = seed_origin + hole_index * 1000 + index
            path = folder / f"{hole}-{seed}.pkl"
            if path.exists():
                continue
            if path.with_suffix(".rejected").exists():
                continue
            states = capture(live, env, seed, hole, stage, config["episode_ticks"])
            if not states:
                path.with_suffix(".rejected").write_text("No qualifying physical handoff\n", encoding="utf-8")
                print(f"{split} {hole} {seed}: no qualifying handoff", flush=True)
                continue
            state = states[0]
            try:
                checks = validate(live, env, state)
            except RuntimeError as error:
                path.with_suffix(".rejected").write_text(str(error), encoding="utf-8")
                print(f"{split} {hole} {seed}: {error}", flush=True)
                continue
            temporary = path.with_suffix(".tmp")
            with temporary.open("wb") as stream:
                pickle.dump(state, stream, protocol=5)
            temporary.replace(path)
            append_jsonl(output / "handoff_validation.jsonl", {
                "split": split, "stage": stage_index + 1, "seed": seed, "hole": hole,
                "source_tick": state.tick, "xy_mm": state.geometry[0] * 1000,
                "height_mm": state.geometry[1] * 1000, "tilt_deg": state.geometry[2],
                "cached_ticks": len(state.cache), "validation": checks})
            stored.append(path)
            print(f"{split} {hole} {seed}: validated {state.geometry!r}", flush=True)
        if len(stored) < per_hole:
            raise RuntimeError(f"Only {len(stored)} validated {split} handoffs for {hole} in stage {stage_index + 1}")
        for path in sorted(stored)[:per_hole]:
            # These files are produced locally by this worker during capture.
            with path.open("rb") as stream:
                records.append(HandoffUnpickler(stream).load())
    return records
