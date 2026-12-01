"""Check the legacy CLI against independent, archived M2 and paired worker outputs."""
import gzip
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


FIXTURES = Path(__file__).parent / "fixtures" / "m8"


class MigrationBaseline(unittest.TestCase):
    def assert_reference(self, expected, actual, path):
        """Check historical fields. New descriptive metadata may be added."""
        if isinstance(expected, dict):
            for key, value in expected.items():
                self.assertIn(key, actual, path)
                self.assert_reference(value, actual[key], f"{path}.{key}")
        elif isinstance(expected, list):
            self.assertEqual(len(expected), len(actual), path)
            for i, (left, right) in enumerate(zip(expected, actual)):
                self.assert_reference(left, right, f"{path}[{i}]")
        elif isinstance(expected, float):
            self.assertTrue(math.isclose(expected, actual, rel_tol=1e-8, abs_tol=1e-10),
                            f"{path}: expected {expected}, observed {actual}")
        else:
            self.assertEqual(expected, actual, path)

    def verify_case(self, name):
        with gzip.open(FIXTURES / f"{name}.json.gz", "rt") as stream:
            reference = json.load(stream)
        with tempfile.TemporaryDirectory() as tmp:
            config = Path(tmp) / "legacy.json"
            out = Path(tmp) / "development"
            config.write_text(json.dumps(reference["config"]))
            subprocess.run([sys.executable, "-m", "simpilot", "run", "--mode", "development",
                            "--config", str(config), "--out", str(out)], check=True, capture_output=True)
            manifest = json.loads((out / "manifest.json").read_text())
            self.assertEqual(manifest["test_status"], "sealed")
            for key in ("dataset_version", "split_sha256"):
                self.assertEqual(reference[key], manifest[key], key)
            if name == "paired":
                self.assertEqual(reference["spec_sha256"], manifest["spec_sha256"])
                self.assert_reference(reference["trajectories"], json.loads((out/"trajectories.json").read_text()), name)
            else:
                self.assert_reference(reference["result"], json.loads((out/"result.json").read_text()), name)
                self.assert_reference(reference["predictions"],
                                      json.loads((out/"validation_predictions.json").read_text()), "M2 predictions")

    def test_initial_only_m2_preserves_historical_fit_order(self):
        self.verify_case("m2")

    def test_paired_cli_preserves_historical_worker_trajectories(self):
        self.verify_case("paired")
