import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from simpilot import conformal
from simpilot.reporting import read


class FirstFeaturePredictor:
    def predict(self, features):
        return [x[0] for x in features]


class ConformalTests(unittest.TestCase):
    def test_exact_rank_and_small_sample_rule(self):
        for size, rank in ((9, 9), (19, 18), (100, 91)):
            self.assertEqual(conformal.calibration_radius(list(range(size, 0, -1))),
                             (rank, rank))
        self.assertEqual(conformal.calibration_radius([0.] * 8), (9, None))
        for bad in ([], [math.nan], [-1], [math.inf]):
            with self.assertRaises(ValueError):
                conformal.calibration_radius(bad)

    def test_interval_endpoints_and_validation_labels_do_not_set_radius(self):
        cal = {f"c{i}": ([0.], float(i)) for i in range(1, 10)}
        val = {"a": ([0.], -9.), "b": ([1.], 10.), "c": ([2.], 12.)}
        result = conformal.evaluate_intervals(FirstFeaturePredictor(), cal, val)
        self.assertEqual(result["radius"], 9.)
        self.assertEqual(result["validation"]["covered"], 2)
        self.assertEqual(result["validation"]["mean_width"], 18.)
        self.assertEqual(result["by_slice"]["x1_high"]["coverage"], .5)
        changed = conformal.evaluate_intervals(FirstFeaturePredictor(), cal,
                                               {k: (x, 1e6) for k, (x, _) in val.items()})
        self.assertEqual(changed["validation"]["covered"], 0)
        self.assertEqual([(r["lower"], r["upper"]) for r in result["intervals"]],
                         [(r["lower"], r["upper"]) for r in changed["intervals"]])
        del cal["c9"]
        unbounded = conformal.evaluate_intervals(FirstFeaturePredictor(), cal, val)
        self.assertTrue(unbounded["unbounded"])
        self.assertIsNone(unbounded["validation"]["mean_width"])
        self.assertEqual(unbounded["validation"]["coverage"], 1.)

    def test_experiment_roles_and_label_charges(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "trial"
            with patch.object(conformal, "train", wraps=conformal.train) as train:
                summary = conformal.run(out)
            split = read(out / "split.json")
            roles = [set(ids) for ids in split.values()]
            self.assertEqual(sum(map(len, roles)), len(set.union(*roles)))
            self.assertEqual(len(split["calibration"]), 100)
            for call in train.call_args_list:
                self.assertEqual(set(call.args[0]), set(split["pool"]))
            self.assertEqual(summary["unique_validation_rows"], 300)
            for trial in read(out / "runs.json"):
                ids = [rid for event in trial["history"] for rid in event["new_ids"]]
                self.assertEqual(len(ids), 100)
                self.assertEqual(len(set(ids)), 100)
                self.assertLessEqual(set(ids), set(split["pool"]))
                self.assertEqual([r["row_id"] for r in trial["calibration"]], split["calibration"])
                self.assertEqual([r["row_id"] for r in trial["intervals"]], split["validation"])
                self.assertEqual(trial["rank"], 91)
