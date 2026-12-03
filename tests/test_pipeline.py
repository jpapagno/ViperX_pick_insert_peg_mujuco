"""CPU-only component and orchestration smoke tests."""
from collections import Counter
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
import yaml
from filelock import FileLock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.paths import PART4_CONFIG_DIR, PIPELINE_CONFIG
from src.demonstrator.environment import Environment
from src.vla_fine_tuning.checkpoint_rollout import RolloutScore
from src.stress_testing.evaluate import learned_trial
from src.insertion_learning.oracle_residual import OraclePolicy
from src.insertion_learning.pipeline_metrics import compare
from src.episode_generation.randomization import compile_scene, NOMINAL
from src.insertion_learning.residual import (Actor, BOUND, HIGH, LOW, OBSERVATION_SIZE, InsertionReward, Replay,
                      ResidualController, SAC, base_identity, closed_segment_reward, load_controller,
                      observation_size, reward, reward_state, save_checkpoint)
from src.demonstrator.robot import ARM_JOINTS
from src.insertion_learning.run_pipeline import Pipeline, part3_active, residual_remaining
from src.stress_testing.stress_test import classify, evaluate_cli, plan, report


CONFIG = yaml.safe_load((PIPELINE_CONFIG).read_text(encoding="utf-8"))
SIMPLE = yaml.safe_load((PART4_CONFIG_DIR / "insertion_gated_simple_reward.yaml").read_text(encoding="utf-8"))


class PipelineSmoke(unittest.TestCase):
    def test_busy_gpu_leaves_evaluation_output_retryable(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            args = SimpleNamespace(
                output=root / "evaluation", variations=root / "variations.yaml", episodes=1,
                checkpoint=root / "checkpoint", residual_checkpoint=None, execution_horizon=None,
                policy="vla", resume=False, device="cuda",
            )
            lock_path = root / "output/part3/.gpu-supervisor.lock"
            lock_path.parent.mkdir(parents=True)
            with FileLock(lock_path), patch("src.vla_fine_tuning.train.ROOT", root), patch(
                "src.stress_testing.stress_test.plan", return_value=[]
            ):
                with self.assertRaisesRegex(SystemExit, "Another job is using the GPU"):
                    evaluate_cli(args)
            self.assertFalse((args.output / "manifest.json").exists())

    def test_oracle_uses_current_vla_reference_preserves_gripper_and_unloads(self):
        gate = yaml.safe_load((PART4_CONFIG_DIR / "insertion_gated_residual.yaml").read_text(encoding="utf-8"))["gate"]
        env = Environment()
        score = RolloutScore(env, "left")
        base = np.array([.13, .18, .27, -.01, 1.10, .59, .031], dtype=np.float32)
        vla = SimpleNamespace(act=lambda _: base, reset=lambda: None)
        oracle = OraclePolicy(vla, env, score, gate, .03)
        obs = {"observation.state": env.joint_state()}
        np.testing.assert_array_equal(oracle.act(obs), base)
        oracle.gate.update = lambda *_: True
        first = oracle.act(obs)
        self.assertLessEqual(np.max(np.abs(first[:6] - base[:6])), .03000001)
        self.assertEqual(first[6], base[6])
        base[:6] += .05
        env.interval_peak_contact_force_n = 4.
        second = oracle.act(obs)
        self.assertEqual(oracle.last["phase"], "unload")
        self.assertLessEqual(np.max(np.abs(second[:6] - base[:6])), .03000001)
        self.assertEqual(second[6], base[6])
        np.testing.assert_allclose(oracle.last["arm_residual_rad"], second[:6] - base[:6])
        oracle.gate.update = lambda *_: False
        np.testing.assert_array_equal(oracle.act(obs), base)

    def test_rollout_force_limit_flag_serializes(self):
        env = Environment()
        score = RolloutScore(env, "left")
        for force, expected in ((np.float64(12), False), (np.float64(16), True)):
            env.peak_contact_force_n = force
            score.update()
            row = json.loads(json.dumps(score.result(), allow_nan=False))
            self.assertIs(row["force_limit_violation"], expected)

    def test_matched_stress_plan(self):
        path = ROOT / "docs/part6_variations.yaml"
        rows = plan(path, 20)
        self.assertEqual(rows, plan(path, 20))
        self.assertEqual(len({row["seed"] for row in rows}), 240)
        self.assertEqual(len({row["scene_id"] for row in rows}), 240)
        self.assertFalse(any(row["pending"] or row["variation"] == "Actuators" for row in rows))
        self.assertEqual(set(Counter(r["target_hole"] for r in rows).values()), {80})
        for name in {r["variation"] for r in rows}:
            group = [r for r in rows if r["variation"] == name]
            self.assertEqual(sorted(Counter(r["target_hole"] for r in group).values()), [6, 7, 7])
            model = compile_scene(group[0]["sampled_values"])
            env = Environment(model=model)
            env.reset(group[0]["sampled_values"])
            if name == "Nominal":
                self.assertEqual(group[0]["sampled_values"], NOMINAL)
            if name in ("Textures", "Combined"):
                for surface in NOMINAL["textures"]:
                    counts = Counter(r["sampled_values"]["textures"][surface] for r in group).values()
                    self.assertLessEqual(max(counts) - min(counts), 1)
        with TemporaryDirectory() as path:
            folder = Path(path)
            row = {**rows[0], "success": False, "failure_mode": "execution_error",
                   "episode_wall_seconds": .01}
            report(folder, rows, {"baseline": [row], "final": []})
            self.assertNotIn("| Actuators |", (folder / "comparison.md").read_text(encoding="utf-8"))

    def test_residual_update_reset_and_checkpoint(self):
        torch.set_num_threads(1)
        torch.manual_seed(2)
        cfg = CONFIG["residual"]
        agent = SAC(cfg)
        controller = ResidualController(agent.actor)
        base = np.array([0, .2, -.3, .4, 0, 0, .21], dtype=np.float32)
        q = np.zeros(7, dtype=np.float32)
        np.testing.assert_array_equal(controller.act(q, base), base)
        controller.reset()
        features = controller.features(q, base)
        self.assertEqual(features.shape, (OBSERVATION_SIZE,))
        env = Environment()
        ranges = np.array([env.model.actuator(name).ctrlrange for name in ARM_JOINTS])
        np.testing.assert_allclose(ranges[:, 0], LOW)
        np.testing.assert_allclose(ranges[:, 1], HIGH)
        corrected = controller.command(base, np.array([2, -2, 1, -1, .5, -.5]))
        np.testing.assert_allclose(corrected[:6] - base[:6], [.03, -.03, .03, -.03, .015, -.015])
        self.assertEqual(corrected[6], base[6])
        bounded = controller.command(np.r_[HIGH, .25], np.ones(6))
        np.testing.assert_array_equal(bounded[:6], HIGH)
        replay = Replay(4)
        for i in range(6):
            replay.add(features, np.zeros(6), 2., features, i % 2 == 0)
        losses = agent.update(*replay.sample(3, np.random.default_rng(13)))
        self.assertTrue(np.isfinite(losses).all())
        with TemporaryDirectory() as folder:
            folder = Path(folder)
            (folder / "run_metadata.json").write_text("{}", encoding="utf-8")
            checkpoint = folder / "residual.pt"
            save_checkpoint(checkpoint, {"version": 1, "base_identity": base_identity(folder),
                                         "agent": agent.save_state(), "replay": replay.state()})
            loaded = load_controller(checkpoint, folder)
            self.assertFalse(any(param.requires_grad for param in loaded.actor.parameters()))
            self.assertTrue(torch.equal(loaded.actor(torch.from_numpy(features)),
                                        agent.actor(torch.from_numpy(features))))
        weights = cfg["reward"]
        before = (True, False, False, .010, .003)
        after = (True, True, False, .005, .006)
        expected = 1 + 8 * .005 + 80 * .003 + 8
        self.assertAlmostEqual(reward(weights, before, after, np.zeros(6), np.zeros(6), 1, "success"),
                               expected)
        self.assertLess(reward(weights, before, after, np.zeros(6), np.full(6, BOUND), 16, "over_force"), 0)

    def test_insertion_gate_preserves_vla_commands_until_stable_approach(self):
        config = yaml.safe_load((PART4_CONFIG_DIR / "insertion_gated_residual.yaml").read_text(encoding="utf-8"))["gate"]
        controller = ResidualController(Actor(), config)
        pickup = np.array([-.45, .04, .50, 0, 1.03, .02, .03], dtype=np.float32)
        carry = np.array([.05, .08, .31, -.01, 1.16, .53, .03], dtype=np.float32)
        approach = np.array([.13, .18, .27, -.01, 1.10, .59, .03], dtype=np.float32)
        proposed = np.ones(6)
        for command in [pickup, carry, *[approach] * config["enable_steps"]]:
            controller.features(command, command)
            np.testing.assert_array_equal(controller.command(command, proposed), command)
        for _ in range(6):
            controller.features(approach, approach)
            action = controller.command(approach, proposed)
        self.assertTrue(controller.enabled)
        np.testing.assert_allclose(action[:6] - approach[:6], BOUND, atol=1e-8)
        self.assertEqual(action[6], approach[6])
        recovery = approach.copy()
        recovery[-1] = 1
        for _ in range(config["release_steps"] - 1):
            controller.features(recovery, recovery)
            self.assertTrue(controller.enabled)
        controller.features(recovery, recovery)
        np.testing.assert_array_equal(controller.command(recovery, proposed), recovery)
        self.assertFalse(controller.enabled)

    def test_simple_reward_signed_progress_and_force(self):
        scorer = SimpleNamespace(
            peg_tip=np.zeros(3), centers=[np.zeros(3)], target_idx=0, lifted=True, aligned=False,
            dropped=False, final_depth=.004, depths=[.012])
        self.assertEqual(reward_state(None, scorer, instantaneous_depth=True)[4], .004)
        self.assertEqual(reward_state(None, scorer)[4], .012)
        scorer.depths = [.025]
        self.assertFalse(reward_state(None, scorer, instantaneous_depth=True)[2])
        scorer.final_depth = 0.
        self.assertTrue(reward_state(None, scorer, instantaneous_depth=True)[2])
        self.assertFalse(reward_state(None, scorer)[2])
        simple = InsertionReward(SIMPLE["reward"])
        zero = np.zeros(6)
        before = (True, False, False, .30, .006)
        toward = (True, True, False, .28, .010)
        parts = simple.step(before, toward, zero, 2.99, None, .010)
        self.assertAlmostEqual(parts["horizontal_progress_reward"], .4)
        self.assertAlmostEqual(parts["insertion_depth_reward"], 1.)
        self.assertEqual(parts["contact_force_penalty"], 0.)
        self.assertEqual(parts["insertion_bonus"], 0.)
        parts = simple.step(toward, before, np.full(6, BOUND), 8., None, .010)
        self.assertAlmostEqual(parts["horizontal_progress_reward"], -.4)
        self.assertAlmostEqual(parts["insertion_depth_reward"], -1.)
        self.assertAlmostEqual(parts["contact_force_penalty"], -.010)
        self.assertAlmostEqual(parts["residual_magnitude_penalty"], -.0005)
        self.assertEqual(sum(simple.step(before, before, zero, 3., None, .010).values()), 0.)

    def test_simple_reward_compliant_bonus_is_immediate_and_unique(self):
        simple = InsertionReward(SIMPLE["reward"])
        zero = np.zeros(6)
        before = (True, False, False, .003, .019)
        inserted = (True, False, False, .003, .020)
        self.assertEqual(simple.step(before, inserted, zero, 15., None, .020)["insertion_bonus"], 10.)
        repeated = simple.step(before, inserted, zero, 3., "success", .020)
        self.assertEqual(repeated["insertion_bonus"], 0.)
        self.assertEqual(repeated["terminal_penalty"], 0.)
        later = simple.step(inserted, inserted, zero, 15.01, "over_force", .020)
        self.assertEqual(later["terminal_penalty"], -10.)
        self.assertEqual(later["insertion_bonus"], 0.)
        fresh = InsertionReward(SIMPLE["reward"])
        self.assertEqual(fresh.step(before, inserted, zero, 15.01, "over_force", .020)["insertion_bonus"], 0.)
        self.assertEqual(fresh.step(before, inserted, zero, 3., None, .0199)["insertion_bonus"], 0.)

    def test_simple_terminal_rewards_survive_gate_deactivation(self):
        zero = np.zeros(6)
        state = (True, False, False, .003, .010)
        simple = InsertionReward(SIMPLE["reward"])
        for terminal, expected in (("dropped", -10.), ("wrong_hole", -10.), ("timeout", -2.)):
            with self.subTest(terminal=terminal):
                parts = simple.step(state, state, zero, 3., terminal, .010)
                self.assertEqual(parts["terminal_penalty"], expected)
                self.assertEqual(parts["insertion_bonus"], 0.)
        value, penalty = closed_segment_reward(.25, -10., 5, SIMPLE["gamma"])
        self.assertAlmostEqual(penalty, -10. * .999 ** 5)
        replay = Replay(4)
        observation = np.zeros(OBSERVATION_SIZE)
        replay.add(observation, zero, value, observation, True)
        self.assertEqual(replay.size, 1)
        self.assertAlmostEqual(replay.state()["arrays"][2].item(), .25 + penalty, places=6)

    def test_extended_residual_hold_tcp_and_duration_replay(self):
        class CountingActor(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.calls = 0

            def forward(self, obs):
                self.calls += 1
                return torch.ones(6) * self.calls / 10

        actor = CountingActor()
        controller = ResidualController(actor, config={"hold_steps": 5})
        state = np.zeros(7)
        commands = [controller.act(state, state) for _ in range(6)]
        self.assertEqual(actor.calls, 2)
        np.testing.assert_array_equal(commands[0], commands[4])
        self.assertGreater(commands[5][0], commands[4][0])
        controller.reset()
        controller.act(state, state)
        self.assertEqual(actor.calls, 3)
        gate = yaml.safe_load((PART4_CONFIG_DIR / "insertion_gated_residual.yaml").read_text(encoding="utf-8"))["gate"]
        config = {**CONFIG["residual"], "tcp": True, "history_offsets": [0, 4, 8, 12], "initial_log_std": -1.}
        agent = SAC(config)
        tcp = ResidualController(agent.actor, gate, config)
        features = tcp.features(state, state)
        self.assertEqual(features.shape, (232,))
        self.assertTrue(np.isfinite(features).all())
        np.testing.assert_array_equal(agent.actor.log_std.detach().numpy(), -np.ones(6))
        replay = Replay(4, observation_size(config), temporal=True)
        replay.add(features, np.zeros(6), 0., features, False, 5)
        replay.add(features, np.zeros(6), -1., features, True, 2)
        np.testing.assert_array_equal(replay.state()["arrays"][-1].flatten().numpy(), [5, 2])
        self.assertTrue(np.isfinite(agent.update(*replay.sample(2, np.random.default_rng(7)))).all())

    def test_extended_reward_debits_drop_and_requires_sustained_completion(self):
        w = {**SIMPLE["reward"], "insertion_bonus": 3., "terminal": {**SIMPLE["reward"]["terminal"], "success": 10.}}
        reward = InsertionReward(w, compensate_drop=True)
        zero = np.zeros(6)
        inserted = (True, True, False, 0., .020)
        withdrawn = (True, True, False, 0., 0.)
        dropped = (True, True, True, 0., 0.)
        self.assertEqual(reward.step(withdrawn, inserted, zero, 0., None, .020)["insertion_bonus"], 3.)
        self.assertEqual(reward.step(inserted, withdrawn, zero, 0., "success", .020)["terminal_penalty"], 0.)
        self.assertEqual(reward.step(inserted, inserted, zero, 0., "success", .020)["terminal_penalty"], 10.)
        parts = reward.step(inserted, dropped, zero, 0., "dropped", .020)
        self.assertEqual(parts["insertion_depth_reward"], -5.)
        self.assertEqual(parts["terminal_penalty"], -10.)

    def test_queued_actions_receive_state_and_stop_at_force_limit(self):
        class MockPolicy:
            needs_state = True

            def reset(self):
                self.count = 0

            @property
            def needs_observation(self):
                return self.count % 3 == 0

            def act(self, obs):
                if ("observation.images.front" in obs) != self.needs_observation:
                    raise AssertionError("Camera availability does not match VLA replans")
                np.testing.assert_array_equal(obs["observation.state"], np.zeros(7))
                self.count += 1
                return np.zeros(7)

        class MockEnv:
            force_limit_exceeded = False
            data = SimpleNamespace(time=0.)

            def joint_state(self):
                return np.zeros(7)

            def step(self, _):
                self.data.time += .020
                self.force_limit_exceeded = self.data.time >= .1

        renderer = SimpleNamespace(update_scene=lambda *a, **kw: None, render=lambda: np.zeros((2, 2, 3)))
        policy = MockPolicy()
        self.assertEqual(learned_trial(MockEnv(), policy, "left", renderer, None, stop_on_force=True), 5)
        self.assertEqual(policy.count, 5)

    def test_plateau_and_budget_exclude_incomplete_and_evaluation(self):
        thresholds = CONFIG["thresholds"]
        base = {"grasp": .8, "alignment": .8, "insertion": 0., "success": 0., "depth_mm": 1.,
                "lateral_mm": 2., "p90_force_N": 5., "force_violations": 0., "by_hole": {}}
        self.assertTrue(compare(base, {**base, "depth_mm": 2}, thresholds)["improved"])
        self.assertFalse(compare(base, {**base, "depth_mm": 2, "grasp": .6}, thresholds)["improved"])
        self.assertEqual(compare({**base, "p90_force_N": 0}, {**base, "p90_force_N": 0}, thresholds)["gains"], [])
        pipe = object.__new__(Pipeline)
        pipe.config = CONFIG
        pipe.output = ROOT / "output/pipeline"
        pipe.state = {"candidate": "candidate", "best_vla": {"path": "older", "metrics": base},
                      "evaluations": [], "vla_streak": 1, "next_vla_seconds": 3600}
        with patch.object(pipe, "transition") as transition:
            pipe.record_hour("vla", None, pipe.output)
            self.assertEqual(pipe.state["vla_streak"], 1)
            self.assertEqual(pipe.state["next_vla_seconds"], 7200)
            self.assertEqual(transition.call_args.args[0], "WAIT_FOR_VLA_TRAINING")
            pipe.record_hour("vla", base, pipe.output)
            self.assertEqual(transition.call_args.args[0], "CONFIRM_VLA_PLATEAU")
        budget = {"part3_seconds": 7356, "benchmark_seconds": 87, "evaluation_seconds": 896,
                  "pipeline_evaluation_seconds": 999, "assignment_limit_seconds": 43200,
                  "other_training_seconds": 40, "residual_seconds": 55}
        self.assertEqual(part3_active(budget), 6373)
        self.assertEqual(residual_remaining(budget), 36645)
        scorer = SimpleNamespace(env=SimpleNamespace(force_limit_exceeded=True))
        label = classify(scorer, {"success": False, "failure_mode": "wrong_hole"})
        self.assertEqual(label, "force_limit_violation")


if __name__ == "__main__":
    unittest.main()
