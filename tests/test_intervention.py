import unittest

import numpy as np

from simpilot.data import digest
from simpilot.intervention import mask_inputs, run_seed, summarize
from simpilot.preprocessing import encode, fit_preprocessing
from simpilot.protocol import match


class MissingDataTrialTests(unittest.TestCase):
    def test_only_fill_value_changes(self):
        rows = [[1., None, "a"], [1., None, "a"], [10., None, "b"], [None, None, "b"]]
        types = ["numeric", "numeric", "categorical"]
        old = fit_preprocessing(rows, types)
        candidate = fit_preprocessing(rows, types, numeric_fill="mean")
        observed = [[0., None, "new"]]
        np.testing.assert_array_equal(encode(observed, old), encode(observed, candidate))
        self.assertEqual(encode([[None, None, "a"]], old)[0, :4].tolist(), [1., 1., 0., 1.])
        self.assertEqual(encode([[None, None, "a"]], candidate)[0, :4].tolist(), [4., 1., 0., 1.])

    def test_mask_is_label_free_order_independent_and_preserves_input(self):
        x = {str(i): [float(i), -1.] for i in range(60)}
        a = mask_inputs(x)
        self.assertEqual(a, mask_inputs(dict(reversed(x.items()))))
        self.assertTrue(any(v[0] is None for v in a.values()))
        self.assertTrue(any(v[0] is not None for v in a.values()))
        self.assertTrue(all(v[1] == -1. for v in a.values()))
        self.assertTrue(all(v[0] is not None for v in x.values()))

    def test_revealed_only_fits_and_frozen_targets(self):
        pool = {str(i): ([None if i % 4 == 0 else float(i), float(i + 1)], float(i % 3))
                for i in range(20)}
        val = {"a": ([None, 1000.], 2.), "b": ([999., 101.], 1.)}
        frozen = digest([("a", 2.), ("b", 1.)])
        budget = dict(initial=4, total=9, batch=3)
        def run():
            return run_seed(pool, val, budget, 11, frozen)
        trace = run()
        known = set()
        for event, point in zip(trace["history"], trace["checkpoints"], strict=True):
            ids = event["new_ids"]
            self.assertFalse(known.intersection(ids))
            known.update(ids)
            self.assertEqual(len(known), point["label_count"])
            for fill, arm in point["arms"].items():
                reduce = np.mean if fill == "mean" else np.median
                for j, col in enumerate(arm["preprocessing"]["columns"]):
                    values = [pool[r][0][j] for r in known if pool[r][0][j] is not None]
                    self.assertAlmostEqual(col[fill], reduce(values) if values else 0.)
                self.assertEqual([(p["row_id"], p["actual"]) for p in arm["predictions"]],
                                 [("a", 2.), ("b", 1.)])
        self.assertEqual(len(known), 9)
        for rid in pool.keys() - known:
            pool[rid] = (pool[rid][0], 999999.)
        match(trace, run())
        for new_val in ({"a": ([None, 1000.], 9.), "b": val["b"]}, {"b": val["b"]}):
            val = new_val
            with self.assertRaisesRegex(ValueError, "validation row IDs or targets changed"):
                run()

    def test_result_uses_paired_differences(self):
        def trace(seed, baseline, alternative):
            arms = {k: {"metrics": {"mae": v, "rmse": v}} for k, v in
                    (("median", baseline), ("mean", alternative))}
            return {"seed": seed, "checkpoints": [{"label_count": 100, "arms": arms}]}
        result = summarize([trace(11, 3., 1.), trace(29, 1., 2.)])
        self.assertEqual(result["curve"][0]["paired_mae"], [-2., 1.])
        self.assertEqual(result["status"], "no_clear_benefit")
