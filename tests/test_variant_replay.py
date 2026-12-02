"""Exercise the public v2 CLI and reconstruction on a disposable synthetic holdout."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

from simpilot.data import digest
from simpilot.protocol import match
from simpilot.reporting import read


class VariantReplayTests(unittest.TestCase):
    def test_variant_identity_survives_freezing_final_and_reproduction(self):
        repo = Path.cwd()
        cfg = read(repo / "examples/multi-policy.json")
        cfg["reference_policy"] = "random_alt"
        variants = cfg["policies"]
        variants.append(dict(id="hybrid", strategy="disagreement_diversity", version=1,
                             parameters={"shortlist_multiplier": 5}, label="Hybrid"))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "config.json").write_text(json.dumps(cfg))
            shutil.copyfile(repo / "requirements.lock", root / "requirements.lock")

            def cli(*args):
                subprocess.run([sys.executable, "-m", "simpilot", *args], cwd=root,
                               env=dict(os.environ, PYTHONPATH=str(repo)), check=True,
                               stdout=subprocess.DEVNULL)

            cli("run", "--config", "config.json", "--out", "development")
            dev = root / "development"
            self.assertEqual(read(dev / "manifest.json")["test_status"], "sealed")
            cli("run", "--config", "config.json", "--reference", "development",
                "--mode", "final", "--out", "final")
            final = root / "final"
            spec = read(final / "experiment_spec.json")
            self.assertEqual(digest(spec["spec"]), spec["sha256"])
            self.assertEqual(spec["spec"]["protocol_version"], 2)
            self.assertEqual(spec["spec"]["reference_policy"], "random_alt")
            self.assertEqual(spec["spec"]["policies"], variants)
            histories = read(final / "frozen_histories.json")
            self.assertEqual(histories, read(dev / "frozen_histories.json"))
            self.assertEqual(read(final / "inspection.json")["histories"], digest(histories))
            self.assertEqual([h["policy_variant"] for h in histories], variants)
            hybrid = histories[-1]
            self.assertEqual(len(hybrid["rounds"][-1]["event"]["selection"]["shortlist"]), 5)
            self.assertEqual(hybrid["geometry"]["ddof"], 0)
            test_ids = read(final / "split.json")["test"]
            traces = read(final / "trajectories.json")
            for h, t in zip(histories, traces, strict=True):
                self.assertEqual(h["policy"], t["policy"])
                for step, pt in zip(h["rounds"], t["checkpoints"], strict=True):
                    self.assertEqual(step["forest"], pt["forest"])
                    self.assertEqual([r["row_id"] for r in pt["test_predictions"]], test_ids)

            cli("reproduce", "--bundle", "final", "--out", "repeat")
            match(traces, read(root / "repeat/trajectories.json"))
            self.assertTrue(read(root / "repeat/reproduction.json")["passed"])
