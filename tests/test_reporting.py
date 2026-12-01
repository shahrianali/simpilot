import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

from simpilot.data import digest
from simpilot.protocol import match, prior_inspections
from simpilot.reporting import export_report, read, save


class ReportingTests(unittest.TestCase):
    def test_t12_t13_t14_t22_frozen_final_and_reproduction(self):
        repo = Path.cwd()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = read(repo/"examples/paired.json")
            cfg["dataset"].update(n_samples=240, generation_seed=2025)
            cfg["budget"].update(initial=10, batch=4, total=15)
            (root/"config.json").write_text(json.dumps(cfg))
            shutil.copyfile(repo/"requirements.lock",root/"requirements.lock")
            env = dict(os.environ, PYTHONPATH=str(repo))

            def cli(*options):
                subprocess.run([sys.executable,"-m","simpilot",*options],cwd=root,
                               env=env,check=True,capture_output=True,text=True)

            cli("run","--config","config.json","--out","dev")
            self.assertFalse((root/"dev/test_summary.csv").exists())
            cli("run","--config","config.json","--mode","final","--reference","dev","--out","final")
            final = root/"final"
            self.assertEqual(read(final/"inspection.json")["histories"],digest(read(final/"frozen_histories.json")))
            self.assertEqual(read(final/"inspection.json")["prior_inspections"],[])
            trace = read(final/"trajectories.json")
            test_ids = read(final/"split.json")["test"]
            for t,recipe in zip(trace,read(final/"frozen_histories.json"),strict=True):
                for event,pt,step in zip(t["history"],t["checkpoints"],recipe["rounds"],strict=True):
                    self.assertEqual(event,step["event"])
                    self.assertEqual(pt["forest"],step["forest"])
                    self.assertEqual([r["row_id"] for r in pt["test_predictions"]],test_ids)
            cli("reproduce","--bundle","final","--out","rerun")
            match(trace,read(root/"rerun/trajectories.json"))
            self.assertTrue(read(root/"rerun/reproduction.json")["passed"])
            cli("report","--bundle","final","--out","rendered")
            self.assertEqual((final/"metrics.csv").read_bytes(),(root/"rendered/metrics.csv").read_bytes())
            self.assertEqual(len(prior_inspections(root/"artifacts/evaluation-audit",
                                                  read(final/"manifest.json")["dataset_version"])),2)
            cfg["budget"]["total"] = 10
            (root/"config.json").write_text(json.dumps(cfg))
            cli("run","--config","config.json","--out","changed")
            changed = read(root/"changed/manifest.json")
            self.assertTrue(changed["exploratory"])
            self.assertEqual(len(changed["prior_test_inspections"]),2)

    def test_three_variant_summary_and_seed_matched_differences(self):
        # The reference is last in the declaration, and its traces arrive in reversed seed order.
        errors = {"control_a": {11: 4, 29: 5}, "forest": {11: 1, 29: 6}, "anchor": {11: 2, 29: 8}}
        variants = [dict(id=key, strategy="random", version=1, parameters={}) for key in errors]
        variants[0]["label"] = "<control>|A"
        cfg = dict(dataset={"source": "synthetic fixture"}, budget=dict(initial=10, total=13, batch=3),
                   paired_seeds=[11, 29], policies=variants, reference_policy="anchor")
        traces = []
        for policy, values in errors.items():
            for seed in ([29, 11] if policy == "anchor" else [11, 29]):
                err = values[seed]
                predictions = [dict(row_id="v1", actual=0, mean=0, forest=err)]
                validation = dict(mean=dict(mae=0, rmse=0), forest=dict(mae=err, rmse=err))
                checkpoints = [dict(label_count=count, predictions=predictions, validation=validation,
                                    fit_seconds=0, evaluation_seconds=0, selection_seconds=0)
                               for count in (10, 13)]
                traces.append(dict(paired_seed=seed, policy=policy, checkpoints=checkpoints, history=[]))

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            save(out/"manifest.json", {"config": cfg, "test_status": "sealed"})
            save(out/"trajectories.json", traces)
            save(out/"split.json", {"validation": ["v1"]})
            export_report(out, out)
            with (out/"validation_summary.csv").open(newline="") as stream:
                last = list(csv.DictReader(stream))[-1]
            self.assertEqual(list(last), ["labels"] + [
                f"{p}_{metric}_{stat}" for metric in ("mae", "rmse") for p in errors for stat in ("mean", "sd")
            ])
            self.assertEqual(float(last["anchor_rmse_mean"]), 5)
            self.assertEqual(float(last["control_a_mae_mean"]), 4.5)
            with (out/"paired_differences.csv").open(newline="") as stream:
                contrasts = list(csv.DictReader(stream))
            self.assertEqual(len(contrasts), 2 * 2 * 2)
            result = next(r for r in contrasts if r["policy"] == "control_a" and r["metric"] == "mae")
            self.assertEqual(result["reference_policy"], "anchor")
            self.assertEqual(float(result["mean_difference"]), 0.5)
            self.assertAlmostEqual(float(result["sd_difference"]), (12.5)**0.5)
            self.assertTrue((out/"validation_learning_curves.png").stat().st_size > 0)
            report = (out/"report.md").read_text()
            self.assertIn("&#60;control&#62;&#124;A", report)
            self.assertNotIn("<control>", report)

    def test_t14_preserve_random_win(self):
        # The saved development run has a negative paired difference at its final budget.
        # The reproduction gate rejects replacement with a more favorable result.
        match({"difference":-0.1},{"difference":-0.1})
        with self.assertRaises(ValueError):
            match({"difference":-0.1},{"difference":0.1})
