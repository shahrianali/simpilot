import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

from django.db import DatabaseError, connection, connections, transaction
from django.test import TransactionTestCase

from simpilot.__main__ import execute
from simpilot.protocol import match
from simpilot.reporting import checksum, read
from .models import RunAttempt
from .service import claim, enqueue, run_claimed


class QueueTests(TransactionTestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.store = Path(tmp.name)
        self.enterContext(self.settings(STORE=self.store))
        self.config = read(Path("examples/paired.json"))
        self.config["dataset"].update(n_samples=240,generation_seed=5026)
        self.config.update(budget=dict(initial=10,total=14,batch=3),paired_seeds=[11])

    def test_postgres_claim_and_publication(self):
        self.assertEqual(connection.vendor,"postgresql")
        attempt = enqueue(self.config,"development","same")
        self.assertEqual(enqueue(self.config,"development","same").pk,attempt.pk)
        with self.assertRaises(ValueError):
            enqueue(self.config,"final","same")
        barrier = Barrier(2)

        def compete():
            try:
                barrier.wait(timeout=10)
                result = claim()
                return result.pk if result else None
            finally:
                connections.close_all()

        with ThreadPoolExecutor(max_workers=2) as workers:
            futures = [workers.submit(compete) for _ in range(2)]
            self.assertCountEqual([f.result(timeout=15) for f in futures],[None,attempt.pk])
        attempt.refresh_from_db()
        run_claimed(attempt)
        attempt.refresh_from_db()
        self.assertEqual(attempt.state,"succeeded")
        bundle = self.store/"attempts"/str(attempt.pk)
        index = read(bundle/"artifact_manifest.json")
        self.assertEqual(attempt.manifest,index)
        refs = {Path(a.path).name:dict(bytes=a.size,sha256=a.sha256) for a in attempt.artifact_set.all()}
        self.assertEqual(refs,index["files"])
        for name,ref in refs.items():
            self.assertEqual(checksum(bundle/name),ref["sha256"])
        direct = execute("run",self.config,self.store/"cli")
        match(direct["trajectories.json"],read(bundle/"trajectories.json"))
        self.assertEqual(attempt.metricpoint_set.count(),24)
        with self.assertRaises(DatabaseError),transaction.atomic():
            type(attempt.run.spec).objects.filter(pk=attempt.run.spec_id).update(config={})

    def test_two_worker_processes_match_serial_development(self):
        import os
        import subprocess
        import sys

        reference = enqueue(self.config, "development", "serial")
        run_claimed(claim())
        attempts = [enqueue(self.config, "development", key) for key in ("first", "second")]
        env = dict(os.environ, PGDATABASE=connection.settings_dict["NAME"],
                   SIMPILOT_STORE=str(self.store), SIMPILOT_WORKER_SLOTS="2")
        def run_one():
            return subprocess.run([sys.executable, "manage.py", "run_next"], env=env,
                                  capture_output=True, text=True, timeout=90, check=True)
        with ThreadPoolExecutor(max_workers=2) as pool:
            jobs = [pool.submit(run_one) for _ in attempts]
            for job in jobs:
                job.result()
        for attempt in attempts:
            attempt.refresh_from_db()
            self.assertEqual(attempt.state, "succeeded")
            for name in ("acquisitions.jsonl", "predictions.csv", "metrics.csv"):
                root = self.store / "attempts"
                self.assertEqual((root / str(reference.pk) / name).read_bytes(),
                                 (root / str(attempt.pk) / name).read_bytes())
        self.assertLess(max(a.started for a in attempts), min(a.finished for a in attempts))

    def test_two_slots_and_exclusive_final(self):
        with self.settings(WORKER_SLOTS=2):
            for key in ("a", "b", "c"):
                enqueue(self.config, "development", key)
            enqueue(self.config, "final", "exclusive")
            enqueue(self.config, "development", "after")
            a, b = claim(), claim()
            self.assertIsNone(claim())
            RunAttempt.objects.filter(pk=a.pk).update(state="succeeded")
            c = claim()
            self.assertIsNone(claim())
            RunAttempt.objects.filter(pk__in=[b.pk, c.pk]).update(state="succeeded")
            self.assertEqual(claim().run.mode, "final")
            self.assertIsNone(claim())

    def test_cli_and_worker_share_final_history(self):
        import json
        import os
        import subprocess
        import sys
        import shutil

        cfg = self.config
        cfg["dataset"]["generation_seed"] = 15015
        config = self.store / "config.json"
        config.write_text(json.dumps(cfg))
        shutil.copy("requirements.lock", self.store)
        env = dict(os.environ, PGDATABASE=connection.settings_dict["NAME"], PYTHONPATH=str(Path.cwd()))
        def cli(mode, output):
            subprocess.run([sys.executable, "-m", "simpilot", "run", "--config", str(config),
                            "--mode", mode, "--out", output], env=env, cwd=self.store, check=True)
        cli("final", "first")
        attempt = enqueue(cfg, "final", "shared-ledger")
        self.assertEqual(len(attempt.run.spec.prior_inspections), 1)
        run_claimed(claim())
        event = read(self.store / "attempts" / str(attempt.pk) / "inspection.json")
        self.assertEqual(event["prior_inspections"][0][2], read(self.store/"first/inspection.json")["inspected_at"])
        cli("development", "after")
        prior = read(self.store/"after/manifest.json")["prior_test_inspections"]
        self.assertEqual(len(prior), 2)
        self.assertEqual(prior[-1][2], event["inspected_at"])

    def test_stale_token_cannot_publish(self):
        enqueue(self.config,"development","fencing")
        old = claim()
        RunAttempt.objects.filter(pk=old.pk).update(worker_token=None,state="failed")
        with self.assertRaisesRegex(ValueError,"ownership"):
            run_claimed(old)
        self.assertFalse(old.artifact_set.exists())
        self.assertFalse((self.store/"attempts"/str(old.pk)).exists())
