"""Proprioceptive, bounded SAC residual over frozen SmolVLA commands."""
from collections import deque
from copy import deepcopy
from hashlib import sha256
import math
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from src.demonstrator.robot import ARM_COMMAND_LIMITS


BOUND = .03
DT = .020
HISTORY = 3
FRAME_SIZE = 45
OBSERVATION_SIZE = FRAME_SIZE * HISTORY
LOW, HIGH = np.asarray(ARM_COMMAND_LIMITS, dtype=np.float32).T
GAINS = np.array([25, 76, 106, 35, 8, 7], dtype=np.float32)


def observation_size(config):
    return len(config.get("history_offsets", range(HISTORY))) * (FRAME_SIZE + 13 * bool(config.get("tcp")))


class ResidualController:
    def __init__(self, actor, gate_config=None, config=None):
        self.actor = actor
        config = config or {}
        self.offsets = tuple(config.get("history_offsets", range(HISTORY)))
        self.tcp = config.get("tcp", False)
        self.hold_steps = config.get("hold_steps", 1)
        self.gate = None
        if gate_config is not None:
            from src.insertion_learning.insertion_gate import InsertionGate

            self.gate = InsertionGate(gate_config)
        self.reset()

    def reset(self):
        self.history = deque(maxlen=max(self.offsets) + 1)
        self.previous_tcp = self.held = None
        self.hold_remaining = 0
        self.clipped_steps = 0
        self.previous_state = self.previous_action = None
        self.previous_residual = np.zeros(6, dtype=np.float32)
        self.enabled = self.gate is None
        self.steps = self.active_steps = self.saturated_steps = 0
        self.activation_time_s = None
        if self.gate is not None:
            self.gate.reset()

    def features(self, state, base):
        state, base = np.asarray(state, dtype=np.float32), np.asarray(base, dtype=np.float32)
        if state.shape != (7,) or base.shape != (7,) or not np.isfinite([state, base]).all():
            raise ValueError("Residual requires seven finite measured state and denormalized action values")
        previous = base if self.previous_action is None else self.previous_action
        velocity = ((state[:6] - self.previous_state[:6]) / DT
                    if self.previous_state is not None else np.zeros(6))
        error = previous[:6] - state[:6]
        # Actuator-effort proxy only. It includes inertial loads and gravity.
        effort = np.clip(GAINS * error / 10, -3, 3)
        frame = np.concatenate((state, np.clip(velocity / 5, -3, 3), base, previous,
                                error, self.previous_residual / BOUND, effort)).astype(np.float32)
        if self.gate is not None:
            self.enabled = self.gate.update(state, base)
        if self.tcp:
            import mujoco

            site = self.gate.data.site("tcp")
            position = site.xpos.copy()
            rotation = np.empty(4)
            mujoco.mju_mat2Quat(rotation, site.xmat.reshape(9))
            linear, angular = np.zeros(3), np.zeros(3)
            if self.previous_tcp is not None:
                old_position, old_rotation = self.previous_tcp
                linear = (position - old_position) / DT
                mujoco.mju_subQuat(angular, rotation, old_rotation)
                angular /= DT
            self.previous_tcp = position, rotation
            frame = np.concatenate((frame, position, rotation, linear, angular)).astype(np.float32)
        self.history.append(frame)
        self.previous_state = state.copy()
        return np.concatenate([self.history[-1 - min(offset, len(self.history) - 1)]
                               for offset in reversed(self.offsets)])

    def command(self, base, normalized_residual):
        action = np.array(base, dtype=np.float64, copy=True)
        if self.enabled:
            if self.activation_time_s is None:
                self.activation_time_s = self.steps * DT
            self.active_steps += 1
            correction = BOUND * np.clip(normalized_residual, -1, 1)
            requested = action[:6] + correction
            action[:6] = np.clip(requested, LOW, HIGH)
            self.clipped_steps += int(np.any(action[:6] != requested))
        self.previous_action = action.copy()
        self.previous_residual = (action[:6] - base[:6]).astype(np.float32)
        self.saturated_steps += int(self.enabled and np.max(np.abs(self.previous_residual)) >= .029)
        self.steps += 1
        return action

    def gate_metrics(self):
        return {"gate_activation_s": self.activation_time_s,
                "rl_active_steps": self.active_steps,
                "rl_enabled_fraction": self.active_steps / max(1, self.steps),
                "residual_clipping_fraction": self.clipped_steps / max(1, self.active_steps),
                "residual_saturation_fraction": self.saturated_steps / max(1, self.active_steps)}

    @torch.no_grad()
    def act(self, state, base):
        obs = self.features(state, base)
        if not self.enabled:
            self.hold_remaining = 0
            return self.command(base, None)
        if not self.hold_remaining:
            self.held = self.actor(torch.from_numpy(obs)).tanh().numpy()
            self.hold_remaining = self.hold_steps
        self.hold_remaining -= 1
        return self.command(base, self.held)


def mlp(inputs, outputs):
    return nn.Sequential(nn.Linear(inputs, 128), nn.ReLU(), nn.Linear(128, 128),
                         nn.ReLU(), nn.Linear(128, outputs))


class Actor(nn.Module):
    def __init__(self, size=OBSERVATION_SIZE, initial_log_std=-2.3):
        super().__init__()
        self.network = mlp(size, 6)
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)
        self.log_std = nn.Parameter(torch.full((6,), float(initial_log_std)))

    def forward(self, obs):
        return self.network(obs)

    def sample(self, obs):
        mean = self(obs)
        distribution = torch.distributions.Normal(mean, self.log_std.clamp(-5, 0).exp())
        raw = distribution.rsample()
        log_jacobian = 2 * (math.log(2) - raw - F.softplus(-2 * raw))
        return raw.tanh(), (distribution.log_prob(raw) - log_jacobian).sum(-1, keepdim=True)


class SAC:
    def __init__(self, config):
        size = observation_size(config)
        self.actor = Actor(size, config.get("initial_log_std", -2.3))
        self.critics = nn.ModuleList(mlp(size + 6, 1) for _ in range(2))
        self.targets = deepcopy(self.critics).requires_grad_(False)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=config["learning_rate"])
        self.critic_opt = torch.optim.Adam(self.critics.parameters(), lr=config["learning_rate"])
        self.gamma, self.tau, self.alpha = (config[k] for k in ("gamma", "tau", "entropy_weight"))

    @staticmethod
    def value(models, obs, action):
        inputs = torch.cat((obs, action), dim=-1)
        return torch.minimum(models[0](inputs), models[1](inputs))

    def update(self, obs, action, reward, next_obs, done, duration=1):
        with torch.no_grad():
            next_action, logp = self.actor.sample(next_obs)
            target = reward + self.gamma ** duration * (1 - done) * (
                self.value(self.targets, next_obs, next_action) - self.alpha * logp)
        inputs = torch.cat((obs, action), dim=-1)
        loss = sum(F.mse_loss(net(inputs), target) for net in self.critics)
        self.critic_opt.zero_grad()
        loss.backward()
        self.critic_opt.step()
        self.critics.requires_grad_(False)
        suggested, logp = self.actor.sample(obs)
        actor_loss = (self.alpha * logp - self.value(self.critics, obs, suggested)).mean()
        self.actor_opt.zero_grad()
        actor_loss.backward()
        self.actor_opt.step()
        self.critics.requires_grad_(True)
        with torch.no_grad():
            for target_param, param in zip(self.targets.parameters(), self.critics.parameters()):
                target_param.lerp_(param, self.tau)
        return float(loss.detach()), float(actor_loss.detach())

    def save_state(self):
        return {k: getattr(self, k).state_dict() for k in
                ("actor", "critics", "targets", "actor_opt", "critic_opt")}

    def restore(self, state):
        for key, value in state.items():
            getattr(self, key).load_state_dict(value)


class Replay:
    def __init__(self, capacity, size=OBSERVATION_SIZE, temporal=False):
        self.temporal = temporal
        widths = (size, 6, 1, size, 1, 1) if temporal else (size, 6, 1, size, 1)
        self.arrays = [torch.empty((capacity, width)) for width in widths]
        self.capacity = capacity
        self.size = self.cursor = 0

    def add(self, obs, action, reward, next_obs, done, duration=1):
        values = (obs, action, [reward], next_obs, [done], [duration])
        for array, value in zip(self.arrays, values):
            array[self.cursor] = torch.as_tensor(value)
        self.cursor = (self.cursor + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, size, rng):
        indexes = rng.integers(self.size, size=size)
        return tuple(array[indexes] for array in self.arrays)

    def state(self):
        return {"size": self.size, "cursor": self.cursor,
                "arrays": [array[:self.size].clone() for array in self.arrays]}

    def restore(self, state):
        self.size, self.cursor = state["size"], state["cursor"]
        for array, source in zip(self.arrays, state["arrays"]):
            array[:self.size].copy_(source)


def read_checkpoint(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def base_identity(base):
    return sha256((Path(base) / "run_metadata.json").read_bytes()).hexdigest()


def load_controller(path, base):
    saved = read_checkpoint(path)
    if saved["version"] != 1 or saved["base_identity"] != base_identity(base):
        raise ValueError("Residual checkpoint was trained with a different VLA checkpoint")
    config = saved.get("config", {})
    actor = Actor(observation_size(config), config.get("initial_log_std", -2.3))
    actor.load_state_dict(saved["agent"]["actor"])
    return ResidualController(actor.eval().requires_grad_(False), config.get("gate"), config)


def save_checkpoint(path, state):
    pending = path.with_suffix(".tmp")
    torch.save(state, pending)
    pending.replace(path)


def reward_state(env, scorer, *, instantaneous_depth=False):
    tip = scorer.peg_tip
    hole = scorer.centers[scorer.target_idx]
    xy = float(np.linalg.norm(tip[:2] - hole[:2]))
    depth = scorer.final_depth if instantaneous_depth else scorer.depths[scorer.target_idx]
    # For the new reward, also catch a peg that falls out after previously
    # inserting. A low tip that remains seated in the intended hole is valid.
    late_drop = (instantaneous_depth and scorer.lifted and scorer.depths[scorer.target_idx] >= .020
                 and tip[2] < .004 and depth == 0.)
    return scorer.lifted, scorer.aligned, scorer.dropped or late_drop, xy, float(depth)


def reward(weights, before, after, previous_residual, residual, force, terminal):
    lifted, aligned, dropped, xy, depth = after
    value = weights["lift"] * (lifted and not before[0])
    value += weights["align"] * (aligned and not before[1])
    if lifted and not dropped:
        value += weights["approach"] * (min(before[3], .20) - min(xy, .20))
        value += weights["depth"] * (depth - before[4])
    value -= weights["soft_force"] * max(0., force - weights["soft_force_threshold_N"]) * DT
    value -= weights["magnitude"] * float(np.mean(np.square(residual / BOUND)))
    value -= weights["smoothness"] * float(np.mean(np.square((residual - previous_residual) / BOUND)))
    if terminal:
        value += weights["terminal"].get(terminal, 0.)
    return float(value)


class InsertionReward:
    """Track the one-time bonus independently of gate transitions."""

    def __init__(self, weights, *, compensate_drop=False):
        self.weights = weights
        self.compensate_drop = compensate_drop
        self.bonus_awarded = False

    def step(self, before, after, correction, force, terminal, target_max_depth):
        w = self.weights
        lifted, _, dropped, xy, depth = after
        progress = lifted and not dropped
        bonus = (not self.bonus_awarded and target_max_depth >= .020 and force <= 15.0
                 and terminal not in ("over_force", "dropped", "wrong_hole") and not dropped)
        self.bonus_awarded |= bonus
        return {
            "horizontal_progress_reward": w["approach"] * (before[3] - xy) if progress else 0.,
            "insertion_depth_reward": (w["depth"] * (depth - before[4])
                                       if progress or self.compensate_drop and lifted else 0.),
            "contact_force_penalty": -w["soft_force"] * max(0., force - w["soft_force_threshold_N"]) * DT,
            "residual_magnitude_penalty": -w["magnitude"] * float(np.mean(np.square(correction / BOUND))),
            "insertion_bonus": w["insertion_bonus"] if bonus else 0.,
            "terminal_penalty": (w["terminal"].get(terminal, 0.)
                                 if terminal != "success" or depth >= .020 else 0.),
        }


def closed_segment_reward(value, terminal_penalty, elapsed_steps, gamma):
    """Attribute a later terminal penalty to the last active action of the closed segment."""
    penalty = terminal_penalty * gamma ** elapsed_steps
    return value + penalty, penalty


def train(request, remaining, memory_check):
    import mujoco

    from src.vla_fine_tuning.checkpoint_rollout import RolloutScore
    from src.demonstrator.demonstrator import TARGET_HOLES
    from src.demonstrator.environment import Environment
    from src.episode_generation.instructions import TRAINING_INSTRUCTIONS
    from src.vla_fine_tuning.policy import Policy
    from src.episode_generation.randomization import sample_scene
    from src.vla_fine_tuning.train import append_jsonl, atomic_json

    config = request["residual_config"]
    simple_reward = config.get("reward_mode") == "simple_insertion"
    hold_steps = config.get("hold_steps", 1)
    output, base = Path(request["out"]), Path(request["base"])
    if not base.is_dir():
        raise ValueError("VLA checkpoint path is missing")
    torch.manual_seed(config["seed"])
    agent = SAC(config)
    replay = Replay(config["replay_capacity"], observation_size(config), temporal=hold_steps > 1)
    rng = np.random.default_rng(config["seed"])
    policy = Policy(base, execution_horizon=request["horizon"], final=False)
    policy.model.eval().requires_grad_(False)
    assert not any(p.requires_grad for p in policy.model.parameters())
    witness = tuple(p._version for p in policy.model.parameters()) if request.get("smoke") else None
    controller = ResidualController(agent.actor, config.get("gate"), config)
    latest = output / "residual.pt"
    steps = episodes = completed_episodes = 0
    collected = 0
    completed_totals = {"grasp_success": 0, "alignment_success": 0, "insertion_success": 0}
    if latest.exists() and not request.get("smoke"):
        saved = read_checkpoint(latest)
        if (saved["base"], saved["config"], saved["horizon"]) != (str(base), config, request["horizon"]):
            raise RuntimeError("Preserved SAC checkpoint belongs to a different configuration")
        agent.restore(saved["agent"])
        replay.restore(saved["replay"])
        rng.bit_generator.state = saved["rng"]
        steps, episodes = saved["steps"], saved["episodes"]
        completed_episodes = saved.get("completed_episodes", episodes)
        completed_totals.update(saved.get("completed_totals", {}))
        collected = saved.get("collected_transitions", replay.size)
    env = Environment()
    options = mujoco.MjvOption()
    options.geomgroup[3] = 0
    smoke = request.get("smoke", False)
    initial_steps = steps
    started = monotonic()
    loss = None
    zero_actor = ResidualController(Actor(observation_size(config)).eval(), config.get("gate"), config) if smoke else None
    exploratory_actions = []
    updates = 0
    if smoke and controller.gate is not None:
        save_checkpoint(output / "untrained.pt", {
            "version": 1, "base_identity": base_identity(base),
            "config": config, "agent": agent.save_state(),
        })

    def checkpoint():
        save_checkpoint(latest, {"version": 1, "base": str(base), "base_identity": base_identity(base),
                                "horizon": request["horizon"],
                                "config": config, "steps": steps, "episodes": episodes,
                                "completed_episodes": completed_episodes, "completed_totals": completed_totals,
                                "collected_transitions": collected,
                                "agent": agent.save_state(), "replay": replay.state(),
                                "rng": rng.bit_generator.state})
        atomic_json(output / "progress.json", {"steps": steps, "episodes": episodes,
                                                "completed_episodes": completed_episodes,
                                                "worker_wall_seconds": monotonic() - started})

    def record_transition(features, action, value, next_features=None, *, duration=1):
        nonlocal collected, loss, updates
        done = next_features is None
        replay.add(features, action, value, np.zeros_like(features) if done else next_features, done, duration)
        collected += 1
        if smoke or (replay.size >= config["warmup_steps"] and collected % config["update_every"] == 0):
            loss = agent.update(*replay.sample(min(config["batch_size"], replay.size), rng))
            if not np.isfinite(loss).all():
                raise RuntimeError(f"Nonfinite SAC loss at step {steps}: {loss}")
            updates += 1

    with mujoco.Renderer(env.model, height=480, width=640) as renderer:
        while remaining() and (not smoke or collected < 25):
            seed = config["seed"] + episodes
            hole = TARGET_HOLES[episodes % len(TARGET_HOLES)]
            episodes += 1
            torch.manual_seed(seed)
            distribution = "physics" if rng.random() < config["physics_fraction"] else "nominal"
            scene = sample_scene(seed, distribution)
            env.reset(scene)
            policy.reset()
            controller.reset()
            scorer = RolloutScore(env, hole)
            env.on_step = scorer.update

            def observation():
                state = env.joint_state()
                obs = {"observation.state": state, "task": TRAINING_INSTRUCTIONS[hole][0]}
                if policy.needs_observation:
                    for camera in ("front", "wrist"):
                        renderer.update_scene(env.data, camera=camera, scene_option=options)
                        obs[f"observation.images.{camera}"] = renderer.render().copy()
                base_action = policy.act(obs)
                return controller.features(state, base_action), base_action

            features, base_action = observation()
            if zero_actor is not None:
                np.testing.assert_array_equal(zero_actor.act(env.joint_state(), base_action), base_action)
            total_reward = 0.
            insertion_reward = (InsertionReward(config["reward"], compensate_drop=config.get("compensate_drop", False))
                                if simple_reward else None)
            active_rewards = {}
            delayed_terminal_penalty = 0.
            pending = None
            interval_steps = 0
            correction_sum = correction_peak = 0.
            episode_start_step = steps
            terminated = False
            while remaining() and (not smoke or collected < 25):
                enabled = controller.enabled
                if enabled and not interval_steps:
                    start_features, interval_value = features, 0.
                    with torch.no_grad():
                        residual, _ = agent.actor.sample(torch.from_numpy(features))
                previous = controller.previous_residual.copy()
                before = reward_state(env, scorer, instantaneous_depth=simple_reward)
                command = controller.command(base_action, residual.numpy() if enabled else None)
                magnitude = float(np.abs(controller.previous_residual).max())
                correction_sum += magnitude
                correction_peak = max(correction_peak, magnitude)
                if smoke:
                    if enabled:
                        exploratory_actions.append(residual.clone())
                    else:
                        np.testing.assert_array_equal(command, base_action)
                    assert command[6] == base_action[6]
                    assert np.max(np.abs(command[:6] - base_action[:6])) <= BOUND + 1e-8
                env.step(command)
                after = reward_state(env, scorer, instantaneous_depth=simple_reward)
                wrong = any(d >= .020 for j, d in enumerate(scorer.depths) if j != scorer.target_idx)
                # Evaluate force compliance over the whole rollout, including after entry.
                terminal = ("over_force" if env.force_limit_exceeded else "wrong_hole" if wrong else
                            "dropped" if after[2] else
                            ("success" if scorer.result()["success"] else "timeout")
                            if env.data.time >= 30 - 1e-9 else None)
                terminated = terminal is not None
                force = env.interval_peak_contact_force_n
                if insertion_reward is None:
                    value = reward(config["reward"], before, after, previous, controller.previous_residual,
                                   force, terminal)
                else:
                    contributions = insertion_reward.step(before, after, controller.previous_residual,
                                                          force, terminal, scorer.depths[scorer.target_idx])
                    value = sum(contributions.values())
                    for key, contribution in contributions.items():
                        active_rewards[key] = active_rewards.get(key, 0.) + (contribution if enabled else 0.)
                total_reward += value
                steps += 1
                if enabled:
                    interval_value += config["gamma"] ** interval_steps * value
                    interval_steps += 1
                if not terminated and remaining():
                    next_features, next_base_action = observation()
                    if enabled and (interval_steps == hold_steps or not controller.enabled):
                        if simple_reward and not controller.enabled:
                            pending = (start_features, residual, interval_value, steps, interval_steps)
                        else:
                            record_transition(start_features, residual, interval_value,
                                              next_features if controller.enabled else None, duration=interval_steps)
                        interval_steps = 0
                    features, base_action = next_features, next_base_action
                elif enabled and terminated:
                    record_transition(start_features, residual, interval_value, duration=interval_steps)
                if pending is not None and (terminated or controller.enabled):
                    prior_features, prior_action, prior_value, closed_step, duration = pending
                    terminal_penalty = contributions["terminal_penalty"] if terminated else 0.
                    credited_value, credit = closed_segment_reward(
                        prior_value, terminal_penalty, steps - closed_step + duration - 1, config["gamma"])
                    record_transition(prior_features, prior_action, credited_value, duration=duration)
                    delayed_terminal_penalty += credit
                    active_rewards["terminal_penalty"] += credit
                    pending = None
                if terminated:
                    break
                if steps % 50 == 0:
                    memory_check()
            if pending is not None:
                record_transition(*pending[:3], duration=pending[4])
            result = scorer.result()
            if simple_reward and terminated and terminal == "dropped" and not scorer.dropped:
                result.update(success=False, failure_mode="dropped_peg", failure_stage="post_insertion_drop",
                              termination_reason="dropped_peg", peg_drop=True, peg_slip_or_drop=True)
            if terminated:
                completed_episodes += 1
                for metric in completed_totals:
                    completed_totals[metric] += int(result[metric])
            elapsed = monotonic() - request["started"]
            training_seconds = request["budget"]["active"]["base"] - request.get("training_clock_origin", 0)
            append_jsonl(output / "training.jsonl", {
                "episode": episodes, "steps": steps, "seed": seed, "target_hole": hole,
                "distribution": distribution, "reward": total_reward, "loss": loss, "completed": terminated,
                **({"full_episode_reward": total_reward, "total_active_reward": sum(active_rewards.values()),
                    "active_reward_components": active_rewards, "delayed_terminal_penalty": delayed_terminal_penalty}
                   if simple_reward else {}),
                "completed_episodes": completed_episodes, "active_training_seconds": training_seconds + elapsed,
                "critic_loss": loss[0] if loss else None, "actor_loss": loss[1] if loss else None,
                "mean_max_joint_correction_rad": correction_sum / max(1, steps - episode_start_step),
                "max_joint_correction_rad": correction_peak,
                **controller.gate_metrics(), "active_residual_transitions": collected,
                **{f"{metric}_rate": total / completed_episodes if completed_episodes else None
                   for metric, total in completed_totals.items()},
                **result, "episode_end": terminal if terminated else "lease_ended"})
            memory_check()
            if episodes % 3 == 0 or smoke:
                checkpoint()
    checkpoint()
    if smoke:
        assert collected == replay.size == updates == 25
        if simple_reward and hold_steps == 1:
            assert controller.active_steps == 25 and controller.steps > controller.active_steps
        assert (steps > 25) if controller.gate is not None else (steps - initial_steps == 25)
        assert torch.stack(exploratory_actions).std(dim=0).min().item() > 0
        assert witness == tuple(p._version for p in policy.model.parameters())
        load_controller(latest, base)
        saved = read_checkpoint(latest)
        agent.restore(saved["agent"])
        replay.restore(saved["replay"])
        assert saved["steps"] == steps and replay.size == 25
        atomic_json(output / "smoke_passed.json", {
            "base": str(base), "base_identity": base_identity(base), "horizon": request["horizon"],
            "config": config, "steps": 25, "rollout_steps": steps, "replay_size": replay.size, "updates": updates,
            "critic_loss": loss[0], "actor_loss": loss[1], "zero_deterministic_correction": True,
            "stochastic_exploration": True, "bounds_and_gripper_verified": True,
            "checkpoint_reloaded": True, "vla_parameters_unchanged": True,
        })
