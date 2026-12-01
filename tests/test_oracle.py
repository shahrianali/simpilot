import unittest

from simpilot.engine import partition
from simpilot.oracle import LabelOracle


class OracleTests(unittest.TestCase):
    def setUp(self):
        groups = {f"row-{i}": i for i in range(200)}
        self.parts = partition(groups, 4101, 20)
        self.targets = {rid: float(groups[rid]) for rid in self.parts["pool"]}
        self.oracle = LabelOracle(self.targets)
        self.a, self.b = self.parts["pool"][:2]

    def reveal(self, ids):
        return self.oracle.reveal(ids, round_index=0, seed=11)

    def test_t08_rejects_whole_batch_before_charging(self):
        self.reveal([self.a])
        before = self.oracle.history
        for invalid in [self.parts["validation"][0], self.parts["test"][0], "unknown", self.b]:
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                self.reveal([self.b, invalid])
            self.assertEqual(self.oracle.history, before)
            self.assertEqual(self.oracle.label_count, 1)
        self.reveal([self.b])
        self.assertEqual(self.oracle.history[-1].new_ids, (self.b,))

    def test_t08_retries_charge_only_new_ids(self):
        first = self.reveal([self.b])
        self.assertEqual(self.reveal([self.b]), first)
        both = self.reveal([self.b, self.a])
        self.assertEqual(list(both.items()), [(i, self.targets[i]) for i in (self.b, self.a)])
        self.assertEqual([e.new_ids for e in self.oracle.history], [(self.b,), (), (self.a,)])
        self.assertEqual([e.cumulative_count for e in self.oracle.history], [1, 1, 2])

    def test_t21_independent_histories(self):
        other = LabelOracle(self.targets)
        self.reveal([self.a, self.b])
        self.assertEqual(other.history, ())
        self.assertEqual(other.label_count, 0)
        other.reveal([self.b], round_index=0, seed=29)
        self.assertEqual(other.history[0].new_ids, (self.b,))
        self.assertEqual(other.label_count, 1)
        self.assertEqual(self.oracle.label_count, 2)
        self.assertEqual(self.oracle.history[0].requested_ids, (self.a, self.b))
        self.assertEqual(len(self.oracle.history), 1)
