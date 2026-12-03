import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from src.insertion_learning.insertion_parallel import insertion_reward, summarize


class ParallelInsertionRewardTest(unittest.TestCase):
    def test_signed_lateral_and_current_depth_progress(self):
        approach = insertion_reward((.010, 0), (.005, 0), None)
        entry = insertion_reward((.005, 0), (.005, .012), None)
        withdrawal = insertion_reward((.005, .012), (.005, 0), None)
        self.assertAlmostEqual(approach, .1)
        self.assertAlmostEqual(entry, 3)
        self.assertAlmostEqual(withdrawal, -3)
        self.assertAlmostEqual(entry + withdrawal, 0)

    def test_terminal_outcomes_add_to_same_progress_delta(self):
        previous, current = (.005, .020), (.005, .012)
        self.assertAlmostEqual(insertion_reward(previous, current, "failure"), -12)
        self.assertAlmostEqual(insertion_reward(current, current, "success"), 10)
        self.assertAlmostEqual(insertion_reward(current, current, "timeout"), -2)
        self.assertAlmostEqual(insertion_reward(current, current, None), 0)

    def test_numpy_evaluation_scalars_summarize_and_serialize(self):
        row = {"max_insertion_depth_mm": np.float64(3), "final_insertion_depth_mm": 0.,
               "success": np.bool_(False), "force_limit_violation": np.bool_(True),
               "peak_contact_force_N": 16., "peg_drop": np.bool_(False),
               "residual_saturation_fraction": 0., "failure_mode": "over_force"}
        result = json.loads(json.dumps(summarize([row])))
        self.assertEqual((result["entry"], result["success"], result["force_violations"]), (1., 0., 1))


if __name__ == "__main__":
    unittest.main()
