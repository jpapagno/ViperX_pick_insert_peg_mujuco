import sys
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.stress_testing.approach_diagnostics import ApproachDiagnostics
from src.stress_testing.run_submission_evaluations import build_plans, trial_key


class SubmissionEvaluationTest(unittest.TestCase):
    def test_held_approach_uses_actual_centers_and_discards_drops(self):
        env = SimpleNamespace(bilateral_peg_contact=lambda: True, data=SimpleNamespace(time=2.0))
        score = SimpleNamespace(env=env, target_idx=0, lifted=True, dropped=False,
                                centers=np.array([[.45, -.032, .05], [.45, 0, .06], [.45, .035, .03]]),
                                peg_tip=np.array([.451, -.032, .071]))
        official = {"success": False, "force_limit_violation": False, "wrong_hole_insertion": False}
        diag = ApproachDiagnostics(score)
        diag.update()
        self.assertIsNone(diag.result(official)["min_target_xy_mm"])
        score.peg_tip[:] = [.451, 0, .079]
        diag.update()
        self.assertEqual(diag.result(official)["approached_hole"], "middle")
        score.peg_tip[:] = [.453, -.032, .059]
        diag.update()
        row = diag.result(official)
        self.assertTrue(row["correct_approach_5mm"])
        self.assertFalse(row["correct_approach_2mm"])
        self.assertTrue(row["wrong_hole_approach"])
        score.dropped = True
        self.assertIsNone(diag.result(official)["approached_hole"])
        self.assertFalse(diag.result(official)["correct_hole_approach"])

    def test_plans_match_inference_seeds_and_reuse_only_identical_trials(self):
        plans = build_plans()
        self.assertEqual({name: len(rows) for name, rows in plans.items()},
                         {"part6": 280, "instruction_conditioning": 30, "part5": 90})
        counts = Counter(row["variation"] for row in plans["part6"])
        self.assertEqual(set(counts.values()), {20})
        matched = [r for r in plans["part6"] if r["inference_seed"] == plans["part6"][0]["inference_seed"]]
        self.assertEqual(len({r["target_hole"] for r in matched}), 1)
        keys = [trial_key(row) for group in plans.values() for row in group]
        self.assertEqual(len(set(keys)), 365)


if __name__ == "__main__":
    unittest.main()
