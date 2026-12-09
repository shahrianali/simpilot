import copy
from pathlib import Path
import unittest

from simpilot.recommendation import CONTRACT, POLICIES, recommend
from simpilot.reporting import read


class RecommendationTests(unittest.TestCase):
    def setUp(self):
        self.rule = read(Path("docs/v2/m22-rule.json"))

    def test_decision_is_capability_filtered_and_order_independent(self):
        result = recommend(self.rule, CONTRACT, reversed(POLICIES))
        self.assertEqual(result["policy"], "gsx")
        self.assertEqual(result["ranks"], {"concrete":1, "friedman":1})
        self.assertEqual(recommend(self.rule, CONTRACT, ["random"])["policy"], "random")
        self.assertIsNone(recommend(self.rule, CONTRACT, ["unknown"])["policy"])

    def test_rejects_unsupported_or_privileged_inputs(self):
        for contract in (dict(CONTRACT, total=80), dict(CONTRACT, validation_mae=0.1),
                         dict(CONTRACT, unit_cost=False), dict(CONTRACT, task="classification")):
            self.assertIsNone(recommend(self.rule, contract, POLICIES)["policy"])

    def test_rank_tie_prefers_random(self):
        rule = copy.deepcopy(self.rule)
        rule["mean_rank"]["random"] = rule["mean_rank"]["gsx"]
        self.assertEqual(recommend(rule, CONTRACT, POLICIES)["policy"], "random")
