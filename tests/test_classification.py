import copy
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np

from simpilot.benchmark import run
from simpilot.classification import compare_classes, probabilities, score_probabilities, select_uncertain
from simpilot.data import ingest
from simpilot.protocol import match
from simpilot.reporting import read


class ClassificationTests(unittest.TestCase):
    def setUp(self):
        self.cfg = read(Path("examples/m12-classification.json"))

    def test_reference_rankings_and_ties(self):
        model = Mock(classes_=np.arange(3))
        # Deliberately unordered IDs. a and c have zero margin; b has higher entropy.
        model.predict_proba.side_effect = lambda x: np.array(x)
        rows = {"c": [.5, .5, 0], "b": [.55, .25, .20], "a": [.5, .5, 0]}
        for policy, expected in (("margin", ["a", "c"]), ("entropy", ["b", "a"])):
            ids, _, scores, vectors = select_uncertain({"strategy": policy}, rows, model, 2,
                                                       11, 1, n_classes=3)
            self.assertEqual(ids, expected)
            self.assertEqual(vectors, [rows[i] for i in expected])
            if policy == "margin":
                self.assertEqual(scores, [0., 0.])
            else:
                self.assertAlmostEqual(scores[0], -sum(v * math.log(v) for v in rows["b"]))
                self.assertAlmostEqual(scores[1], math.log(2))

    def test_missing_classes_keep_declared_positions_and_macro_denominator(self):
        model = Mock(classes_=np.array([2, 0]))
        model.predict_proba.return_value = [[.8, .2], [.4, .6]]
        p = probabilities(model, [[1], [2]], 3)
        np.testing.assert_array_equal(p, [[.2, 0, .8], [.6, 0, .4]])
        val = {"a": ([1], "red"), "b": ([2], "green")}
        metrics, saved = score_probabilities(val, ["blue", "green", "red"], p)
        self.assertAlmostEqual(metrics["macro_f1"], 1/3)
        self.assertAlmostEqual(metrics["log_loss"], -(math.log(.8)+math.log(1e-15))/2)
        self.assertIsNone(metrics["per_class_recall"]["blue"])
        self.assertIsNone(metrics["macro_ovr_auc"])
        self.assertIn("undefined_reason", metrics)
        self.assertEqual(saved[0]["predicted"], "red")
        with self.assertRaisesRegex(ValueError, "requires_probabilities"):
            probabilities(object(), [[1]], 2)
        model.predict_proba.return_value = [[.4, .4]]
        with self.assertRaisesRegex(ValueError, "invalid"):
            probabilities(model, [[1]], 3)

    def test_binary_cold_start_fallback_discovery_and_information_boundary(self):
        pool = [f"r{i}" for i in range(20)]
        parts = {"pool": pool, "validation": ["v0", "v1"], "test": ["sealed"]}
        rows = {rid: ([j], "no") for j, rid in enumerate(pool)}
        rows.update(v0=([0], "no"), v1=([9], "yes"))
        def run_fixture():
            return compare_classes(rows, parts, {"initial": 2, "batch": 2, "total": 6}, [11],
                                   policies=self.cfg["policies"], learner="forest",
                                   class_order=["yes", "no"])
        cold = run_fixture()
        for trace in cold:
            self.assertTrue(all(p["one_class"] for p in trace["checkpoints"]))
            self.assertEqual([p["label_count"] for p in trace["checkpoints"]], [2, 4, 6])
            self.assertEqual(trace["checkpoints"][0]["class_prior"], [0., 1.])
        discovered = cold[0]["history"][1]["new_ids"][0]
        rows[discovered] = (rows[discovered][0], "yes")
        warm = run_fixture()
        for trace in warm:
            history = trace["history"]
            self.assertEqual(history[1]["new_ids"], cold[0]["history"][1]["new_ids"])
            self.assertEqual(history[1]["applied"], "random")
            self.assertEqual(history[1]["fallback"], trace["policy"] != "random")
            self.assertEqual(trace["checkpoints"][1]["new_classes"], ["yes"])
            self.assertEqual(history[2]["applied"], trace["policy"])
            self.assertFalse(history[2]["fallback"])
            ids = [rid for event in history for rid in event["new_ids"]]
            self.assertEqual(len(set(ids)), 6)
            self.assertLessEqual(set(ids), set(pool))
        untouched = set(pool).difference(rid for t in warm for e in t["history"] for rid in e["new_ids"])
        self.assertTrue(untouched)
        for rid in untouched:
            rows[rid] = (rows[rid][0], "yes")
        match(warm, run_fixture())
        rows["v0"] = ([0], "yes")
        for a, b in zip(warm, run_fixture(), strict=True):
            match(a["history"], b["history"])

    def test_reject_incompatible_or_ambiguous_matrix_before_reading_data(self):
        for changes in ({"class_order": ["a", "a", "b"]}, {"cold_start": "stratified"},
                        {"learners": ["linear"]}, {"task_type": "binary_classification"},
                        {"task_type": "regression"}, {"policies": [{"id": "igs", "strategy": "igs",
                                                                   "version": 1, "parameters": {}}]}):
            with self.subTest(changes=changes), patch("simpilot.benchmark.ingest") as spy:
                with self.assertRaises(ValueError):
                    run({**self.cfg, **changes}, Path("unused"))
                spy.assert_not_called()

    def test_csv_binary_cli_and_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "binary.csv"
            data.write_text("x,target\n" + "".join(f"{i},{'yes' if i % 3 else 'no'}\n" for i in range(240)))
            cfg = copy.deepcopy(self.cfg)
            cfg.update(task_type="binary_classification", class_order=["yes", "no"],
                       learners=["logistic"], dataset={"source": "csv", "path": str(data)},
                       budget={"initial": 5, "batch": 2, "total": 9}, paired_seeds=[11])
            cfg["columns"]["features"] = ["x"]
            run(cfg, root / "first")
            run(cfg, root / "repeat", root / "first")
            match(read(root / "first/summary.json"), read(root / "repeat/summary.json"))
            split = read(root / "first/split.json")
            for trace in read(root / "first/logistic.json"):
                self.assertEqual([p["row_id"] for p in trace["checkpoints"][0]["predictions"]],
                                 split["validation"])
            with self.assertRaisesRegex(ValueError, "outside declared vocabulary"):
                ingest(cfg["dataset"], cfg["columns"], class_order=["yes", "maybe"])
