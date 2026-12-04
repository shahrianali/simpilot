import importlib.util
import unittest

from simpilot.engine import compare
from simpilot.protocol import match


class LearnerComparisonTests(unittest.TestCase):
    def setUp(self):
        self.rows = {str(i): ([i], 2 * i + 3.) for i in range(24)}
        self.parts = {"pool": list(self.rows)[:20], "validation": list(self.rows)[20:]}
        self.budget = {"initial": 5, "batch": 2, "total": 9}
        self.policies = [dict(id=p, strategy=p, version=1, parameters={})
                         for p in ("random", "gsx", "igs")]

    def trajectories(self, learner):
        return compare(self.rows, self.parts, self.budget, [11],
                       policies=self.policies, learner=learner)

    def test_linear_recovers_line_and_scores_only_validation(self):
        for trace in self.trajectories("linear"):
            self.assertEqual([p["label_count"] for p in trace["checkpoints"]], [5, 7, 9])
            for point in trace["checkpoints"]:
                self.assertLess(point["validation"]["linear"]["mae"], 1e-10)
                self.assertEqual([p["row_id"] for p in point["predictions"]], self.parts["validation"])

    @unittest.skipUnless(importlib.util.find_spec("catboost"), "optional benchmark dependency")
    def test_catboost_replays_seeded_trajectories(self):
        first = self.trajectories("catboost")
        match(first, self.trajectories("catboost"))
        self.assertIn("random_seed", first[0]["checkpoints"][0]["catboost"])
        self.assertIn("catboost", first[0]["checkpoints"][0]["predictions"][0])

    def test_tree_disagreement_requires_forest_before_data_access(self):
        for learner in ("catboost", "linear"):
            with self.subTest(learner=learner), self.assertRaisesRegex(ValueError, "require the random forest"):
                compare({}, {}, self.budget, [11], learner=learner)
