import copy
import csv
import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from simpilot import engine
from simpilot.__main__ import execute
from simpilot.data import ingest


class Foundation(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.path = self.root / "source.csv"
        self.cfg = json.loads(Path("examples/demo.json").read_text())
        self.cfg["dataset"] = {"source": "csv", "path": str(self.path)}
        self.roles = dict(features=["x"], target="y", id="id", group="batch",
                          declared_outputs=["later"], ignored=["note"])
        self.cfg["columns"] = self.roles
        self.header = ["id", "batch", "x", "y", "later", "note"]
        self.records = [[f"id{i}", str(i//4), i//2, i, 100+i, "text"] for i in range(400)]
        self.write()

    def write(self):
        with self.path.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(self.header)
            writer.writerows(self.records)

    def load(self):
        return ingest(self.cfg["dataset"], self.roles)

    def test_numeric_contract_preserves_split_and_results(self):
        contract = dict(schema_version=1, features={"x": {"type": "numeric", "available_at_prediction": True}},
                        target_availability="on_reveal", missing_values="reject", deployment_population="new_groups")
        legacy = execute("run", self.cfg, self.root / "legacy")
        explicit = execute("run", self.cfg | {"dataset_contract": contract}, self.root / "explicit")
        for field in ("result.json", "validation_predictions.json", "split.json"):
            self.assertEqual(explicit[field], legacy[field])
        for key in ("dataset_version", "split_sha256"):
            self.assertEqual(explicit["manifest.json"][key], legacy["manifest.json"][key])
        self.assertNotIn("dataset_contract", legacy["manifest.json"]["config"])
        self.assertEqual(explicit["manifest.json"]["config"]["dataset_contract"], contract)
        self.records[0][2] = ""
        self.write()
        with self.assertRaisesRegex(ValueError, "column x"):
            execute("validate", self.cfg | {"dataset_contract": contract}, self.root / "invalid")

    def test_incompatible_contract_fails_before_ingest(self):
        base = dict(schema_version=1, features={"x": {"type": "numeric", "available_at_prediction": True}},
                    target_availability="on_reveal", missing_values="reject", deployment_population="new_groups")
        cases = [None, base | {"schema_version": True}, base | {"schema_version": 3},
                 base | {"time_column": "when"}, base | {"features": {}}, base | {"missing_values": "impute"},
                 base | {"target_availability": "visible"}, base | {"deployment_population": "future"},
                 base | {"deployment_population": "new_observations"},
                 base | {"features": {"y": base["features"]["x"]}},
                 base | {"features": {"x": {"type": "categorical", "available_at_prediction": True}}},
                 base | {"features": {"x": {"type": "numeric", "available_at_prediction": 1}}}]
        with patch("simpilot.__main__.ingest") as ingest_mock:
            for candidate in cases:
                with self.subTest(candidate=candidate), self.assertRaises(ValueError):
                    execute("validate", self.cfg | {"dataset_contract": candidate}, self.root / "invalid")
            ingest_mock.assert_not_called()
        self.assertFalse((self.root / "invalid").exists())

    def test_t01_invalid_csv(self):
        for index, value, diagnostic in [(0, "id1", "duplicate ID"), (2, "", "column x"),
                                         (3, "inf", "column y"), (2, "text", "column x")]:
            with self.subTest(value=value):
                original = self.records[0][index]
                self.records[0][index] = value
                self.write()
                with self.assertRaisesRegex(ValueError, diagnostic):
                    self.load()
                self.records[0][index] = original
        self.header[0] = "batch"
        self.write()
        with self.assertRaisesRegex(ValueError, "headers"):
            self.load()
        self.header[0] = "id"
        self.records[0].pop()
        self.write()
        with self.assertRaisesRegex(ValueError, "record 1"):
            self.load()
        self.cfg["task_type"] = "classification"
        with self.assertRaisesRegex(ValueError, "regression"):
            execute("validate", self.cfg, self.root / "invalid")

    def test_t02_identity(self):
        self.roles["id"] = None
        self.roles["ignored"].append("id")
        first = self.load()
        self.assertEqual(first, self.load())
        self.assertEqual(first[2]["source_sha256"], hashlib.sha256(self.path.read_bytes()).hexdigest())
        self.assertEqual(first[2]["repeated_inputs"], 200)
        self.assertEqual(first[2]["repeated_rows"], 0)
        self.records[0][3] += 1
        self.write()
        self.assertTrue(first[0].keys().isdisjoint(self.load()[0]))

    def test_t03_partitions(self):
        rows, groups, _ = self.load()
        parts = engine.partition(groups, 4101, 20)
        members = {i: name for name, ids in parts.items() for i in ids}
        self.assertEqual(set(members), set(rows))
        self.assertEqual(sum(map(len, parts.values())), len(rows))
        for mapping in (groups, {i: tuple(x) for i, (x, _) in rows.items()}):
            seen = {}
            for i, key in mapping.items():
                self.assertEqual(seen.setdefault(key, members[i]), members[i])
        self.records[0][1] = "different"
        self.write()
        with self.assertRaisesRegex(ValueError, "conflicting group"):
            self.load()

    def test_t04_feature_allowlist(self):
        for column in ("y", "later", "id", "batch", "note"):
            roles = copy.deepcopy(self.roles)
            roles["features"].append(column)
            with self.assertRaisesRegex(ValueError, "exactly once"):
                ingest(self.cfg["dataset"], roles)
        rows, _, _ = self.load()
        self.assertEqual(rows["id17"][0], [8.0])

    def test_t05_fit_boundary(self):
        rows, groups, _ = self.load()
        parts = engine.partition(groups, 4101, 20)
        with patch.object(engine, "fit", wraps=engine.fit) as spy:
            result, pred = engine.baseline(rows, parts, 20, 11)
        ids = result["initial_ids"]
        self.assertEqual(len(set(ids)), 20)
        self.assertLessEqual(set(ids), set(parts["pool"]))
        self.assertEqual(spy.call_args.args[0], [rows[i] for i in ids])
        self.assertEqual([p["row_id"] for p in pred], parts["validation"])
        self.assertEqual(pred[0]["mean"], sum(rows[i][1] for i in ids)/20)

    def test_small_cli_reproduction(self):
        cfg = self.root / "cfg.json"
        cfg.write_text(json.dumps(self.cfg))
        for name in ("first", "repeat"):
            subprocess.run([sys.executable, "-m", "simpilot", "run", "--config", str(cfg),
                            "--out", str(self.root / name)], check=True, capture_output=True)
        for file in (self.root / "first").iterdir():
            self.assertEqual(file.read_bytes(), (self.root / "repeat" / file.name).read_bytes())
