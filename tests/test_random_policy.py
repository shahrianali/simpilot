import unittest

from simpilot.engine import acquire_random, partition
from simpilot.oracle import LabelOracle
from simpilot.policies import uniform_random_batch


class RandomPolicyTests(unittest.TestCase):
    def setUp(self):
        parts = partition({str(i): i for i in range(200)}, seed=4101, initial=20)
        self.pool = parts["pool"]
        self.initial = self.pool[:20]
        self.oracle = LabelOracle({rid: float(rid) for rid in self.pool})
        self.oracle.reveal(self.initial, round_index=0, seed=17)

    def test_seed_reproduces_ordered_batch(self):
        candidates = sorted(self.oracle.remaining_ids)
        batch = uniform_random_batch(candidates, 10, 123)
        uniform_random_batch(candidates, 10, 999)
        self.assertEqual(batch, uniform_random_batch(reversed(candidates), 10, 123))

    def test_rounds_sample_only_unrevealed_pool_without_replacement(self):
        seen = set(self.initial)
        for index, size in enumerate((10, len(self.pool) - len(seen) - 10), start=1):
            before = self.oracle.remaining_ids
            labels = acquire_random(self.oracle, size, base_seed=11, round_index=index)
            event = self.oracle.history[-1]
            self.assertEqual(list(labels), uniform_random_batch(before, size, event.seed))
            self.assertEqual(len(set(event.requested_ids)), size)
            self.assertEqual(event.new_ids, event.requested_ids)
            self.assertLessEqual(set(labels), set(self.pool) - seen)
            seen.update(labels)
            self.assertEqual(self.oracle.label_count, len(seen))
        self.assertEqual(seen, set(self.pool))
        self.assertFalse(self.oracle.remaining_ids)
        with self.assertRaises(ValueError):
            acquire_random(self.oracle, 1, base_seed=11, round_index=3)
        self.assertEqual(len(self.oracle.history), 3)

    def test_rejects_duplicate_candidates_and_invalid_size(self):
        with self.assertRaises(ValueError):
            uniform_random_batch(["a", "a"], 2, 1)
        for size in (0, 2, True, 0.5):
            with self.subTest(size=size), self.assertRaises(ValueError):
                uniform_random_batch(["a"], size, 1)
