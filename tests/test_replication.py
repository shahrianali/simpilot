import unittest

import numpy as np

from simpilot.replication import BUDGET, basis, gp_update, imspe_choice, response, trajectory


class ReplicationPilotTests(unittest.TestCase):
    def test_receipts_costs_and_predictions(self):
        tape = {}
        for policy in ("random", "fixed_50", "adaptive"):
            run = trajectory("wave", "noisy", 11, policy)
            seen = {}
            total = 0
            x, y = [], []
            for e in run["events"]:
                row, rep = e["row"], e["replicate"]
                self.assertEqual(rep, seen.get(row, 0) + 1)
                self.assertEqual(e["cost"], 1 + row % 2 if rep == 1 else 1)
                seen[row] = rep
                total += e["cost"]
                self.assertEqual(total, e["spent"])
                self.assertEqual(tape.setdefault((row, rep), e["value"]), e["value"])
                x.append(row/100)
                y.append(e["value"])
            self.assertEqual(total, BUDGET)
            design = basis(np.array(x))
            weights = 1 / np.where(np.array(x) < .65, .25, 1.5)
            coef = np.linalg.lstsq(np.vstack([design * weights[:, None], np.eye(5)]),
                                   np.r_[weights*y, np.zeros(5)], rcond=None)[0]
            grid = (np.arange(200)+.5)/200
            self.assertAlmostEqual(run["mae"], np.abs(basis(grid)@coef-response(grid,"wave")).mean())
        self.assertTrue(any(rep > 1 and value != tape[row, 1] for (row, rep), value in tape.items()))

    def test_gp_imspe_matches_direct_posterior_refits(self):
        x = np.array([0., .1, .6, .95])
        kernel = np.exp(-.5 * ((x[:, None] - x) / .2)**2)
        sd = np.array([.3, .2, 1., 1.5])
        bought = [0, 0, 3]
        def posterior(ids):
            system = kernel[np.ix_(ids, ids)] + np.diag(sd[ids]**2)
            return kernel - kernel[:, ids] @ np.linalg.solve(system, kernel[ids])
        cov = kernel
        for row in bought:
            cov = gp_update(cov, row, sd[row]**2)
        np.testing.assert_allclose(cov, posterior(bought), atol=1e-14)
        eligible = np.array([True, True, False, True])
        row, score = imspe_choice(cov, sd, eligible)
        expected = [np.trace(cov - posterior(bought + [j])) / len(x) for j in range(len(x))]
        self.assertEqual(row, np.argmax(np.where(eligible, expected, -np.inf)))
        self.assertAlmostEqual(score, expected[row])

    def test_forest_uses_observed_labels_and_selects_new_sites(self):
        from simpilot.engine import fit
        run = trajectory("wave", "noisy", 11, "forest_disagreement")
        events = run["events"]
        initial = events[:6]
        _, forest = fit([([e["row"] / 100], e["value"]) for e in initial], 11)
        available = sorted(set(range(101)) - {e["row"] for e in initial})
        x = [[j / 100] for j in available]
        variance = np.var([tree.predict(x) for tree in forest.estimators_], axis=0, ddof=1)
        self.assertEqual(events[6]["row"], available[np.argmax(variance)])
        self.assertAlmostEqual(events[6]["score"], np.sqrt(variance.max()))
        self.assertEqual(run["repeats"], 0)

    def test_exact_cost_and_assumption_breaking_tape(self):
        from simpilot.replication import measurement
        for regime in ("uniform", "wrong_noise", "correlated"):
            for policy in ("new_gain", "adaptive", "local_gain", "no_cost", "flat_noise"):
                t = trajectory("bump", regime, 37, policy, diagnostics=True)
                self.assertEqual(t["events"][-1]["spent"], 60)
                self.assertTrue(np.isfinite(t["fresh_mae"]))
                if policy == "new_gain":
                    self.assertEqual(t["repeats"], 0)
        pairs = [[measurement(s, "kink", "correlated", 0, r, 0., 1.) for r in (1, 2)]
                 for s in range(250)]
        self.assertTrue(.68 < np.corrcoef(np.array(pairs).T)[0, 1] < .90)
