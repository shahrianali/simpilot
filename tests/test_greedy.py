import unittest
from unittest.mock import Mock

import numpy as np

from simpilot.policies import select_greedy


class GreedyTests(unittest.TestCase):
    def setUp(self):
        self.geometry = {"version": "unit-test", "mean": [0.0], "sd": [1.0]}
        self.forest = Mock(random_state=7)

    def test_igs_pairwise_product_and_predicted_batch_reference(self):
        candidates = {"c": [1.1], "b": [2], "a": [1]}
        self.forest.predict.return_value = np.array([9., 2., 9.])
        ids, _, scores, detail = select_greedy(
            {"strategy": "igs"}, candidates, self.forest, 3, 11, 1, self.geometry, None,
            reference_inputs=[[0], [10]], reference_targets=[0, 10])
        self.assertEqual(ids, ["a", "b", "c"])
        self.assertIsNone(scores)
        self.assertEqual([s["utility"] for s in detail["selection_steps"]], [9., 4., 0.])
        self.assertEqual([s["predicted_response"] for s in detail["selection_steps"]], [9., 2., 9.])
        self.forest.predict.assert_called_once()

    def test_gsx_updates_coverage_and_never_asks_for_predictions(self):
        ids, _, _, detail = select_greedy(
            {"strategy": "gsx"}, {"z": [10], "c": [9], "b": [5], "a": [5]}, self.forest, 3,
            11, 1, self.geometry, None, reference_inputs=[[0]])
        self.assertEqual(ids, ["z", "a", "c"])
        self.assertEqual([s["utility"] for s in detail["selection_steps"]], [10., 5., 1.])
        self.forest.predict.assert_not_called()
