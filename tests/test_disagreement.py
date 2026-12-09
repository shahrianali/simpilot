import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from simpilot.engine import acquire_disagreement, fit, partition
from simpilot.oracle import LabelOracle
from simpilot.policies import forest_disagreement_batch


class DisagreementTests(unittest.TestCase):
    def test_t11_eligible_inputs_variance_order_and_tie_at_cutoff(self):
        # The two trees predict 100 and 100 + 2*x. Sample variance is 2*x**2.
        trees = [Mock(), Mock()]
        trees[0].predict.side_effect = lambda x: np.full(len(x), 100.0)
        trees[1].predict.side_effect = lambda x: 100 + 2*x[:, 0]
        forest = SimpleNamespace(estimators_=trees, random_state=47)
        features = {"z": [2], "a": [-2], "b": [3], "c": [0],
                    "seen": [80], "validation": [90], "test": [100]}
        oracle = LabelOracle({rid: 0. for rid in ("z", "a", "b", "c", "seen")})
        oracle.reveal(["seen"], round_index=0, seed=3)
        labels = acquire_disagreement(oracle, features, forest, 2, round_index=1)
        self.assertEqual(list(labels), ["b", "a"])
        for tree in trees:
            tree.predict.assert_called_once()
            self.assertCountEqual(tree.predict.call_args.args[0][:, 0], [2, -2, 3, 0])
        event = oracle.history[-1]
        self.assertEqual(event.new_ids, ("b", "a"))
        np.testing.assert_allclose(event.scores, np.sqrt([18., 8.]))
        # Reverse the insertion order explicitly, testing both sides of the tie.
        tied = {"z": [2], "a": [-2]}
        for candidates in (tied, dict(reversed(tied.items()))):
            self.assertEqual(list(forest_disagreement_batch(candidates, forest, 1)), ["a"])

    def test_t06_hidden_targets_do_not_change_next_acquisition(self):
        features = {str(i): [i % 11, i // 11] for i in range(200)}
        parts = partition({rid: rid for rid in features}, 4101, 20)
        pool = parts["pool"]
        initial = pool[:20]
        targets = {rid: float(int(rid) % 17) for rid in pool}
        altered = {rid: y if rid in initial else -10000-y for rid, y in targets.items()}
        events, returns = [], []
        for private_targets in (targets, altered):
            oracle = LabelOracle(private_targets)
            known = oracle.reveal(initial, round_index=0, seed=29)
            _, forest = fit([(features[i], y) for i, y in known.items()], seed=11)
            returns.append(acquire_disagreement(oracle, features, forest, 7, round_index=1))
            events.append(oracle.history)
        self.assertEqual(events[0], events[1])
        self.assertEqual(len(events[0][-1].requested_ids), 7)
        self.assertTrue(all(returns[0][rid] != returns[1][rid] for rid in returns[0]))

    def test_rejects_infeasible_batch_and_insufficient_forest(self):
        candidates = {"a": [1]}
        with self.assertRaisesRegex(ValueError, "batch size"):
            forest_disagreement_batch(candidates, None, 2)
        for trees in ([], [Mock()]):
            with self.assertRaisesRegex(ValueError, "two trees"):
                forest_disagreement_batch(candidates, SimpleNamespace(estimators_=trees), 1)

    def test_chunked_scores_match_full_pool_including_singleton_tail(self):
        candidates = {i: [float(i % 37), float(i % 11)] for i in range(2049)}
        _, forest = fit([(candidates[i], np.sin(i)) for i in range(60)], 11)
        matrix = np.array(list(candidates.values()))
        variance = np.stack([t.predict(matrix) for t in forest.estimators_]).var(axis=0, ddof=1)
        order = sorted(candidates, key=lambda i: (-variance[i], i))
        actual = forest_disagreement_batch(candidates, forest, len(candidates))
        self.assertEqual(list(actual), order)
        np.testing.assert_array_equal(list(actual.values()), np.sqrt(variance[order]))
