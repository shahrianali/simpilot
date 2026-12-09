import unittest

import numpy as np

from simpilot.multifidelity import next_fine_site, run


class HeatExperimentTests(unittest.TestCase):
    def test_cost_grouping_and_scores(self):
        report = run()
        test = set(report["evaluation_ids"])
        targets = np.array(report["high_targets"])
        for name, result in report["results"].items():
            records = result["observations"]
            sites = {f: {r["design_id"] for r in records if r["fidelity"] == f}
                     for f in ("high", "low")}
            self.assertTrue(test.isdisjoint(sites["high"] | sites["low"]))
            if name in ("mixed", "adaptive"):
                self.assertEqual((len(sites["low"]), len(sites["high"])), (32, 4))
                self.assertTrue(sites["high"] <= sites["low"])
            self.assertEqual(sum(r["updates"] for r in records), 65536)
            self.assertAlmostEqual(np.mean(abs(targets-result["predictions"])), result["mae"])

    def test_fourth_site_reacts_to_purchased_corrections(self):
        sites = np.arange(9)
        self.assertEqual(next_fine_site(sites, {0: 1., 4: 0., 8: 0.}), 2)
        self.assertEqual(next_fine_site(sites, {0: 0., 4: 0., 8: 1.}), 6)
