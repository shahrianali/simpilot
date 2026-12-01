import unittest
from unittest.mock import patch

from simpilot import engine


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        self.rows = {f"id-{i}": ([float(i), float(i % 5)], float(i % 13)) for i in range(200)}
        self.parts = engine.partition({rid: rid for rid in self.rows}, 4101, 20)
        self.budget = dict(initial=20, batch=3, total=25)

    def test_t09_t10_paired_training_and_exact_budgets(self):
        with patch.object(engine, "fit", wraps=engine.fit) as fit:
            traces = engine.compare(self.rows, self.parts, self.budget, [11, 29])
        self.assertEqual(len(fit.call_args_list), 12)
        calls = iter(fit.call_args_list)
        for trace in traces:
            seen = set()
            self.assertEqual([p["label_count"] for p in trace["checkpoints"]], [20, 23, 25])
            for event, point in zip(trace["history"], trace["checkpoints"], strict=True):
                ids = event["new_ids"]
                self.assertEqual(event["requested_ids"], ids)
                self.assertLessEqual(set(ids), set(self.parts["pool"]) - seen)
                seen.update(ids)
                self.assertEqual(len(seen), point["label_count"])
                args = next(calls).args
                self.assertEqual(args[0], [self.rows[i] for i in sorted(seen)])
                self.assertEqual(args[1], point["forest"]["random_state"])
                self.assertEqual([p["row_id"] for p in point["predictions"]], self.parts["validation"])
        for random, active in zip(traces[::2], traces[1::2]):
            self.assertEqual(random["paired_seed"], active["paired_seed"])
            self.assertEqual(random["history"][0], active["history"][0])
            self.assertEqual(random["checkpoints"][0]["predictions"], active["checkpoints"][0]["predictions"])
            self.assertEqual([p["forest"] for p in random["checkpoints"]],
                             [p["forest"] for p in active["checkpoints"]])

    def test_t07_changing_test_targets_preserves_training_and_trajectory(self):
        changed = dict(self.rows)
        for i in self.parts["test"]:
            x, y = changed[i]
            changed[i] = x, y + 10000
        runs = []
        for rows in (self.rows, changed):
            with patch.object(engine, "fit", wraps=engine.fit) as fit:
                traces = engine.compare(rows, self.parts, self.budget, [11])
            for trace in traces:
                for point in trace["checkpoints"]:
                    for field in ("fit_seconds", "evaluation_seconds", "selection_seconds"):
                        del point[field]
            runs.append((fit.call_args_list, traces))
        self.assertEqual(*runs)

    def test_initial_equals_total_and_invalid_protocols(self):
        for trace in engine.compare(self.rows, self.parts, dict(initial=20, batch=3, total=20), [11]):
            self.assertEqual(len(trace["checkpoints"]), 1)
            self.assertEqual(len(trace["history"]), 1)
            self.assertEqual(trace["checkpoints"][0]["label_count"], 20)
        for updates, seeds in [({"total": 141}, [11]), ({"total": 19}, [11]),
                               ({"batch": 0}, [11]), ({"batch": True}, [11]),
                               ({"batch": 1, "total": 71}, [11]), ({}, []), ({}, [11, 11])]:
            with self.subTest(updates=updates, seeds=seeds), self.assertRaises(ValueError):
                engine.compare(self.rows, self.parts, self.budget | updates, seeds)
