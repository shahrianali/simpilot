import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from simpilot.policies import forest_disagreement_batch, initial_geometry, resolve_policies, select_diverse


class DiversityTests(unittest.TestCase):
    def setUp(self):
        self.features = {"d": [3, 10], "c": [3, -10], "a": [5, 0],
                         "b": [4, 1], "outside": [1, 1000]}
        trees = [Mock(), Mock()]
        trees[0].predict.side_effect = lambda x: np.zeros(len(x))
        trees[1].predict.side_effect = lambda x: x[:, 0]
        self.forest = SimpleNamespace(estimators_=trees, random_state=11)
        self.geometry = initial_geometry([[7, -2], [7, 2]])

    def select(self, size, multiplier, geometry=None):
        return select_diverse({"parameters": {"shortlist_multiplier": multiplier}},
                              self.features, self.forest, size, 1, 1, geometry or self.geometry)

    def test_shortlist_cutoff_ties_and_frozen_scale(self):
        self.assertEqual(self.geometry["sd"], [0, 2])
        selected, _, scores, detail = self.select(2, 2)
        self.assertEqual(detail["shortlist"], ["a", "b", "c", "d"])
        self.assertEqual(selected, ["a", "c"])
        self.assertEqual(detail["selection_steps"][1]["diversity_distance"], 5)
        np.testing.assert_allclose(scores, np.asarray([5, 3]) / np.sqrt(2))
        self.features["d"] = [3.5, 10]
        self.assertEqual(self.select(2, 2)[0], ["a", "d"])

    def test_identity_controls_and_duplicate_rows(self):
        self.features["copy"] = self.features["a"]
        flat = initial_geometry([[0.1, 9]] * 3)
        for size, mult, geometry in [(1, 2, self.geometry), (4, 1, self.geometry),
                                     (4, 5, flat), (6, 5, flat)]:
            selected, _, scores, detail = self.select(size, mult, geometry)
            expected = forest_disagreement_batch(self.features, self.forest, size)
            self.assertEqual(selected, list(expected))
            self.assertEqual(scores, list(expected.values()))
            self.assertEqual(len(detail["shortlist"]), min(size * mult, len(self.features)))
            if geometry is flat:
                self.assertEqual(detail["fallback"], "zero_variance")

    def test_invalid_multiplier(self):
        for value in (0, -1, True, 1.5):
            item = dict(id="hybrid", strategy="disagreement_diversity", version=1,
                        parameters={"shortlist_multiplier": value})
            with self.assertRaises(ValueError):
                resolve_policies({"policies": [item]})
