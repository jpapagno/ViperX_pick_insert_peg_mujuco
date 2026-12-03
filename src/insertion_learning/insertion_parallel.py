"""Shared SAC replay and independent insertion-only MuJoCo episodes."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from statistics import mean, median
from time import perf_counter

import numpy as np
import torch

from src.demonstrator.environment import Environment
from src.insertion_learning.insertion_handoffs import finger_contacts, geometry
from src.insertion_learning.residual import Replay, ResidualController, SAC


def insertion_reward(before, after, outcome):
    xy, depth = after
    return (20 * (before[0] - xy) + 250 * (depth - before[1])
            + {"failure": -10, "success": 10, "timeout": -2, None: 0}[outcome])


class InsertionEpisode:
    def __init__(self, live, config):
        self.env = Environment()
        self.live = live
        self.config = config
        self.controller = ResidualController(None)

    def reset(self, handoff, mode, video=False):
        self.handoff, self.mode = handoff, mode
        self.score = handoff.restore(self.env, self.controller)
        self.queue = self.live.queue(handoff.queue) if mode == "live" else None
        self.tick = self.retained = self.lost = 0
        self.total_correction = self.peak_correction = 0.0
        self.outcome = self.failure = None
        self.max_depth = 0.0
        self.trace = [] if video else None
        self.metrics = self.measure()
        self.capture()
        return self.observe()

    def measure(self):
        xy, _, _ = geometry(self.score)
        return xy, self.score.final_depth

    def observe(self):
        state = self.env.joint_state()
        if self.mode == "live":
            self.base = self.live.action(self.env, self.queue, self.handoff.hole,
                                         self.handoff.seed, self.handoff.tick + self.tick)
        else:
            self.base = self.handoff.cache[self.tick]
        self.features = self.controller.features(state, self.base)
        return self.features

    def capture(self):
        if self.trace is not None and (self.tick % 5 == 0 or self.outcome):
            xy, _, tilt = geometry(self.score)
            self.trace.append((self.tick, self.env.data.qpos.copy(), self.metrics[1] * 1000,
                               self.env.interval_peak_contact_force_n, xy * 1000, tilt, True))

    def step(self, action):
        command = self.controller.command(self.base, action)
        magnitude = float(np.max(np.abs(self.controller.previous_residual)))
        self.total_correction += magnitude
        self.peak_correction = max(self.peak_correction, magnitude)
        previous_time = self.env.data.time
        self.env.step(command)
        self.tick += 1
        measurement = self.measure()
        self.max_depth = max(self.max_depth, measurement[1])
        contact = finger_contacts(self.env)
        self.lost = 0 if contact else self.lost + 1
        self.retained = self.retained + 1 if measurement[1] >= .020 and contact else 0
        wrong = any(depth >= .020 for i, depth in enumerate(self.score.depths)
                    if i != self.score.target_idx)
        if self.env.force_limit_exceeded:
            self.failure = "over_force"
        elif self.env.data.time <= previous_time or not np.all(np.isfinite(self.env.data.qpos)):
            self.failure = "simulation_reset"
        elif wrong:
            self.failure = "wrong_hole"
        elif self.score.dropped or self.lost >= self.config["retention_ticks"]:
            self.failure = "dropped_peg"
        if self.failure:
            self.outcome = "failure"
        elif self.retained >= self.config["retention_ticks"]:
            self.outcome = "success"
        elif self.tick >= self.config["episode_ticks"] or (
                self.mode == "cached" and self.tick >= len(self.handoff.cache)):
            self.outcome = self.failure = "timeout"
        reward = insertion_reward(self.metrics, measurement, self.outcome)
        self.metrics = measurement
        self.capture()
        return reward

    def result(self):
        return {"target_hole": self.handoff.hole, "seed": self.handoff.seed,
                "success": self.outcome == "success", "failure_mode": self.failure,
                "max_insertion_depth_mm": float(self.max_depth * 1000),
                "final_insertion_depth_mm": float(self.metrics[1] * 1000),
                "force_limit_violation": bool(self.env.force_limit_exceeded),
                "peak_contact_force_N": float(self.env.peak_contact_force_n),
                "peg_drop": self.failure == "dropped_peg", "control_steps": self.tick,
                "mean_max_joint_correction_rad": self.total_correction / self.tick,
                "max_joint_correction_rad": self.peak_correction, **self.controller.gate_metrics()}


class Collection:
    def __init__(self, live, config, count, mode, handoffs, rng):
        self.live, self.config, self.mode, self.rng = live, config, mode, rng
        self.handoffs = handoffs
        self.slots = [InsertionEpisode(live, config) for _ in range(count)]
        # Submit only physics and reward work to the pool. OpenGL and CUDA VLA
        # calls stay on the owner thread and reuse one set of model weights.
        self.pool = ThreadPoolExecutor(max_workers=min(count, 8)) if count > 1 else None
        self.physics_seconds = self.actor_seconds = self.sac_seconds = 0.0
        self.steps = self.updates = self.completed = self.successes = 0
        self.last_loss = None
        self.next_hole = 0
        for slot in self.slots:
            slot.reset(self.draw(), self.mode)

    def draw(self):
        current, previous = self.handoffs
        source = (previous if previous and self.rng.random() < self.config["previous_stage_fraction"]
                  else current)
        holes = sorted({item.hole for item in source})
        hole = holes[self.next_hole % len(holes)]
        self.next_hole += 1
        candidates = [item for item in source if item.hole == hole]
        return candidates[self.rng.integers(len(candidates))]

    def advance(self, agent, replay, collected_before=0, optimize=True):
        features = np.stack([slot.features for slot in self.slots])
        started = perf_counter()
        with torch.no_grad():
            actions, _ = agent.actor.sample(torch.from_numpy(features))
            actions = actions.numpy()
        self.actor_seconds += perf_counter() - started
        started = perf_counter()
        rewards = (list(self.pool.map(InsertionEpisode.step, self.slots, actions)) if self.pool
                   else [self.slots[0].step(actions[0])])
        self.physics_seconds += perf_counter() - started
        settings = self.config["sac"]
        for slot, obs, action, reward in zip(self.slots, features, actions, rewards):
            done = slot.outcome is not None
            if done:
                next_obs = np.zeros_like(obs)
                self.completed += 1
                self.successes += slot.outcome == "success"
            else:
                next_obs = slot.observe()
            replay.add(obs, action, reward, next_obs, done)
            self.steps += 1
            if (optimize and replay.size >= settings["warmup_steps"]
                    and (collected_before + self.steps) % settings["update_every"] == 0):
                started = perf_counter()
                self.last_loss = agent.update(*replay.sample(settings["batch_size"], self.rng))
                self.sac_seconds += perf_counter() - started
                self.updates += 1
                if not np.isfinite(self.last_loss).all():
                    raise RuntimeError(f"Nonfinite SAC loss at transition {collected_before + self.steps}")
            if done:
                slot.reset(self.draw(), self.mode)

    def close(self):
        if self.pool:
            self.pool.shutdown()


def new_agent(config):
    return SAC(config["sac"]), Replay(config["sac"]["replay_capacity"])


def summarize(rows):
    count = len(rows)
    return {"episodes": count, "entry": sum(float(r["max_insertion_depth_mm"]) >= 2 for r in rows) / count,
            "success": sum(bool(r["success"]) for r in rows) / count,
            "median_max_depth_mm": median(r["max_insertion_depth_mm"] for r in rows),
            "median_final_depth_mm": median(r["final_insertion_depth_mm"] for r in rows),
            "force_violations": sum(bool(r["force_limit_violation"]) for r in rows),
            "peak_force_n": max(r["peak_contact_force_N"] for r in rows),
            "drops": sum(bool(r["peg_drop"]) for r in rows),
            "mean_residual_rad": mean(r.get("mean_max_joint_correction_rad", 0.0) for r in rows),
            "peak_residual_rad": max(r.get("max_joint_correction_rad", 0.0) for r in rows),
            "saturation": mean(r["residual_saturation_fraction"] for r in rows),
            "outcomes": dict(Counter(r["failure_mode"] or "success" for r in rows))}
