"""Part 5 smoke tests that do not load a policy checkpoint."""
from collections import Counter
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.demonstrator.environment import Environment
from src.stress_testing.evaluate import EpisodeScore, learned_trial
from src.episode_generation.instructions import TRAINING_INSTRUCTIONS
from src.episode_generation.randomization import compile_scene
from src.language_generalization.report_language import TIERS, comparison
from src.stress_testing.stress_test import plan


class LanguageTrialSmoke(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = plan(ROOT / "docs/part5/language_trials.yaml", 2)

    def test_suite_balance_and_scene_pairing(self):
        self.assertEqual(len(self.rows), 54)
        self.assertEqual(len({row["scene_id"] for row in self.rows}), 54)
        self.assertEqual(len({row["instruction"] for row in self.rows}), 27)
        training = {text for forms in TRAINING_INSTRUCTIONS.values() for text in forms}
        seen = set()
        tally = Counter()
        scenes = {}
        for row in self.rows:
            tier, _, hole = row["variation"].rsplit("-", 2)
            self.assertEqual(row["target_hole"], hole)
            tally[tier, hole] += 1
            if tier == "in-domain":
                self.assertIn(row["instruction"], TRAINING_INSTRUCTIONS[hole])
                seen.add(row["instruction"])
            else:
                self.assertNotIn(row["instruction"], training)
            scene = scenes.setdefault(row["seed"], row["sampled_values"])
            self.assertEqual(row["sampled_values"], scene)
        self.assertEqual(seen, training)
        self.assertEqual(tally, Counter({(tier, hole): 6 for tier in TIERS for hole in TRAINING_INSTRUCTIONS}))
        self.assertEqual(len(scenes), 2)
        self.assertEqual(len({(s["peg_start"]["x_mm"], s["peg_start"]["y_mm"]) for s in scenes.values()}), 2)
        for scene in scenes.values():
            Environment(model=compile_scene(scene)).reset(scene)

    def test_exact_task_reaches_policy_observation(self):
        camera = np.zeros((2, 2, 3), dtype=np.uint8)
        renderer = Mock()
        renderer.render.return_value = camera
        for row in self.rows:
            policy = Mock(needs_observation=True)
            env = Mock(data=SimpleNamespace(time=0), force_limit_exceeded=False)
            env.step.side_effect = lambda action: setattr(env, "force_limit_exceeded", True)
            self.assertEqual(learned_trial(env, policy, row["instruction"], renderer, None,
                                           stop_on_force=True), 1)
            obs, = policy.act.call_args.args
            self.assertEqual(obs["task"], row["instruction"])
            np.testing.assert_array_equal(obs["observation.images.front"], camera)
            np.testing.assert_array_equal(obs["observation.images.wrist"], camera)

    def test_wrong_hole_survives_force_failure_and_report_matches_trials(self):
        env = Environment()
        score = EpisodeScore(env, "left")
        score.depths[:] = [0, .019, 0]
        self.assertFalse(score.result()["wrong_hole_insertion"])
        score.depths[:] = [.022, .020, 0]
        env.peak_contact_force_n = env.force_limit_n + 1
        wrong_and_force = score.result()
        self.assertEqual(wrong_and_force["failure_mode"], "over_force")
        self.assertTrue(wrong_and_force["wrong_hole_insertion"])

        results = {}
        for row in self.rows:
            if row["seed"] == self.rows[0]["seed"]:
                results[row["scene_id"]] = (wrong_and_force if row["variation"].startswith("really-")
                                             else {"success": True, "wrong_hole_insertion": False,
                                                   "failure_mode": None})
        results[self.rows[0]["scene_id"]] = {"failure_mode": "execution_error"}
        table = comparison(self.rows, results)
        self.assertIn("Complete matched scene and target groups: 2/6.", table)
        self.assertIn("| Overall | in-domain | 6 | 100.0% (6/6) | 0.0% (0/6) |", table)
        self.assertIn("| Overall | really-out-of-domain | 6 | 0.0% (0/6) | 100.0% (6/6) | -100.0 | +100.0 |",
                      table)
        self.assertIn("| left | in-domain | 0 |", table)


if __name__ == "__main__":
    unittest.main()
