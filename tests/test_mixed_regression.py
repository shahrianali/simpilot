import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from simpilot.data import ingest
from simpilot.engine import partition
from simpilot.preprocessing import encode, fit_preprocessing
from simpilot.reporting import read


class MixedRegressionTests(unittest.TestCase):
    def test_missing_unknown_and_all_missing_training_column(self):
        state = fit_preprocessing([[None, "z"], [None, "a"], [None, None]], ["numeric", "categorical"])
        encoded = encode([[None, "new"], [4, None], [0, "a"]], state)
        self.assertEqual(state["columns"], [{"type": "numeric", "median": 0.0},
                                            {"type": "categorical", "categories": ["a", "z"]}])
        np.testing.assert_array_equal(encoded, [[0, 1, 0, 0, 0, 1], [4, 0, 0, 0, 1, 0], [0, 0, 1, 0, 0, 0]])

    def test_high_cardinality_vocabulary_is_stable_and_bounded(self):
        rows = [[f"value-{i:02}"] for i in range(40)] + [["value-39"]] * 3
        state = fit_preprocessing(rows, ["categorical"])
        self.assertEqual(state, fit_preprocessing(rows[::-1], ["categorical"]))
        levels = state["columns"][0]["categories"]
        self.assertEqual(len(levels), 32)
        self.assertEqual(levels[0], "value-39")
        np.testing.assert_array_equal(encode([["value-38"]], state), encode([["unknown"]], state))

    def test_encoding_fits_exactly_revealed_rows_and_replays(self):
        repo = Path.cwd()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = read(repo / "examples/runner-smoke.json")
            cfg["columns"] = dict(features=["value", "kind", "serial"], target="target", id="id", group="group")
            schema = {"value": "numeric", "kind": "categorical", "serial": "numeric"}
            contract = dict(schema_version=2, missing_values="impute", target_availability="on_reveal",
                            deployment_population="new_groups", features={
                                k: dict(type=v, available_at_prediction=True) for k, v in schema.items()})
            cfg["dataset_contract"] = contract
            cfg["policies"] = read(repo / "examples/m10-friedman.json")["policies"]
            csv_path = root / "mixed.csv"
            cfg["dataset"] = dict(source="csv", path=str(csv_path))
            groups = {str(i): f"g{i//2}" for i in range(240)}
            parts = partition(groups, cfg["split_seed"], cfg["budget"]["initial"])
            with csv_path.open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["id", "group", "value", "kind", "serial", "target"])
                for rid, group in groups.items():
                    i = int(rid)
                    if rid in parts["pool"]:
                        value, kind = (i if i % 4 else ""), ("pool-" + rid if i % 3 else "")
                    else:
                        value, kind = (1000000 if i % 2 else ""), ("holdout-only" if i % 2 else "")
                    writer.writerow([rid, group, value, kind, i, i % 11])

            source_rows, _, _ = ingest(cfg["dataset"], cfg["columns"], contract)
            (root / "cfg.json").write_text(json.dumps(cfg))
            shutil.copyfile(repo / "requirements.lock", root / "requirements.lock")
            def cli(*args):
                subprocess.run([sys.executable, "-m", "simpilot", *args], cwd=root,
                               env=dict(os.environ, PYTHONPATH=str(repo)), check=True, stdout=subprocess.DEVNULL)
            cli("run", "--config", "cfg.json", "--out", "dev")
            self.assertEqual(read(root / "dev/split.json"), parts)
            self.assertEqual(read(root / "dev/manifest.json")["test_status"], "sealed")
            for trace in read(root / "dev/trajectories.json"):
                known = []
                for event, point in zip(trace["history"], trace["checkpoints"], strict=True):
                    known.extend(event["new_ids"])
                    state = point["preprocessing"]
                    observed = [source_rows[r][0][0] for r in known if source_rows[r][0][0] is not None]
                    self.assertEqual(state["columns"][0]["median"], float(np.median(observed)) if observed else 0)
                    categories = {source_rows[r][0][1] for r in known} - {None}
                    self.assertEqual(set(state["columns"][1]["categories"]), categories)
                    self.assertEqual([p["row_id"] for p in point["predictions"]], parts["validation"])
                    self.assertTrue(all(np.isfinite(p["forest"]) for p in point["predictions"]))
                if "geometry" in trace:
                    self.assertEqual(trace["geometry"]["preprocessing"], trace["checkpoints"][0]["preprocessing"])
            cli("run", "--config", "cfg.json", "--mode", "final", "--reference", "dev", "--out", "final")
            cli("reproduce", "--bundle", "final", "--out", "repeat")
            for f in ["experiment_spec.json", "frozen_histories.json", "predictions.csv", "metrics.csv"]:
                self.assertEqual((root / "final" / f).read_bytes(), (root / "repeat" / f).read_bytes())

            with self.assertRaisesRegex(ValueError, "column value|missing category"):
                ingest(cfg["dataset"], cfg["columns"], contract | {"missing_values": "reject"})
            text = csv_path.read_text().splitlines()
            text[1] = text[1].rsplit(",", 1)[0] + ","
            csv_path.write_text("\n".join(text))
            with self.assertRaisesRegex(ValueError, "column target"):
                ingest(cfg["dataset"], cfg["columns"], contract)
