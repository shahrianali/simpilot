import io
import json
import tempfile
import zipfile
from datetime import timedelta
from pathlib import Path
from unittest.mock import patch

from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import Client, TransactionTestCase
from django.utils import timezone

from .models import EvaluationAudit, ExperimentSpec, RunAttempt
from .service import claim, run_claimed


class WebWorkflow(TransactionTestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.store = Path(tmp.name)
        self.enterContext(self.settings(STORE=self.store))
        text = "x,target,note\n"+"".join(f"{i},{i%13},<script>alert(1)</script>\n" for i in range(240))
        answer = self.client.post("/api/datasets/",{"file":SimpleUploadedFile("fixture.csv",text.encode())})
        self.assertEqual(answer.status_code,201)
        self.dataset = answer.json()["id"]
        cfg = dict(dataset=self.dataset,columns=dict(features=["x"],target="target",ignored=["note"]),
                   budget=dict(initial=10,batch=3,total=14),paired_seeds=[11])
        answer = self.post("/api/experiments/",cfg)
        self.assertEqual(answer.status_code,201)
        self.submit = "/api/experiments/"+answer.json()["id"]+"/runs/"

    def post(self,url,data):
        return self.client.post(url,data=json.dumps(data),content_type="application/json")

    def queue(self,key,mode="development"):
        result = self.post(self.submit,dict(key=key,mode=mode))
        self.assertEqual(result.status_code,202)
        return result.json()["status_url"]

    def test_t18_t19_api_and_partial_evidence(self):
        page = self.client.get(f"/datasets/{self.dataset}/")
        self.assertContains(page,"&lt;script&gt;")
        self.assertNotContains(page,"<script>alert(1)")
        self.assertEqual(self.client.post("/api/datasets/",{"file":SimpleUploadedFile("big.csv",b"x"*(10*1024**2+1))}).status_code,413)
        self.assertEqual(Client(enforce_csrf_checks=True).post(self.submit,{}).status_code,403)
        url = self.queue("once")
        self.assertEqual(self.queue("once"),url)
        self.assertEqual(self.post(self.submit,dict(key="once",mode="final")).status_code,409)
        self.assertEqual(self.post(url+"cancel/",{}).json()["state"],"cancelled")
        self.assertEqual(self.post(url+"retry/",{}).json()["number"],2)
        attempt = claim()
        self.post(url+"cancel/",{})
        run_claimed(attempt)
        status = self.client.get(url).json()
        self.assertEqual(status["attempt"]["state"],"cancelled")
        self.assertEqual(len(status["attempt"]["checkpoints"]),1)
        self.assertFalse(self.client.get(url+"results/").json()["complete"])
        self.assertEqual(self.client.get(url+"export/").status_code,409)

    def test_orphan_after_rename_preserves_inspection(self):
        from django.core.management import call_command
        from django.db import connection
        from simpilot.audit import prior_inspections

        url = self.queue("rename-failure", "final")
        attempt = claim()
        dataset = attempt.run.spec.dataset.identity
        before = prior_inspections(dataset, connection.settings_dict)
        with patch("workbench.service.Artifact.objects.bulk_create", side_effect=ValueError("after rename")):
            with self.assertRaisesRegex(ValueError, "after rename"):
                run_claimed(attempt)
        attempt.refresh_from_db()
        self.assertEqual(attempt.state, "failed")
        self.assertIsNone(attempt.manifest)
        self.assertFalse(attempt.artifact_set.exists())
        self.assertTrue((self.store / "attempts" / str(attempt.pk)).is_dir())
        listing = io.StringIO()
        call_command("find_orphans", stdout=listing)
        self.assertEqual(listing.getvalue().strip(), str(attempt.pk))
        self.assertFalse(self.client.get(url+"results/").json()["complete"])
        self.assertEqual(len(prior_inspections(dataset, connection.settings_dict)), len(before)+1)

    def test_t16_t17_reporting_failure_fencing_and_retry(self):
        url = self.queue("final-fixture","final")
        first = claim()
        self.assertEqual(self.post(url+"recover/",{}).status_code,409)
        RunAttempt.objects.filter(pk=first.pk).update(heartbeat=timezone.now()-timedelta(minutes=3))
        self.assertEqual(self.post(url+"recover/",{}).json()["state"],"interrupted")
        self.assertEqual(self.post(url+"retry/",{}).json()["number"],2)
        with self.assertRaisesRegex(ValueError,"ownership"):
            run_claimed(first)
        second = claim()
        with patch("workbench.service.verified_records",side_effect=ValueError("injected publication failure")):
            with self.assertRaisesRegex(ValueError,"injected"):
                run_claimed(second)
        second.refresh_from_db()
        self.assertEqual((second.state,second.stage,second.manifest),("failed","reporting",None))
        self.assertEqual(second.artifact_set.count(),0)
        self.assertFalse((self.store/"attempts"/str(second.pk)).exists())
        self.assertEqual(EvaluationAudit.objects.filter(attempt=second).count(),1)
        self.assertEqual(self.post(url+"retry/",{}).json()["number"],3)
        third = claim()
        run_claimed(third)
        result = self.client.get(url+"results/").json()
        self.assertTrue(result["complete"])
        self.assertEqual({p["split"] for p in result["panels"]},{"validation","test"})
        self.assertEqual(len(result["metrics"]),48)
        self.assertEqual(self.client.get(url+"report/").status_code,200)
        self.assertEqual(EvaluationAudit.objects.filter(attempt=third).count(),1)
        archive = self.client.get(url+"export/")
        with zipfile.ZipFile(io.BytesIO(b"".join(archive.streaming_content))) as zipped:
            self.assertIn("inspection.json",zipped.namelist())
            self.assertEqual(json.loads(zipped.read("artifact_manifest.json"))["status"],"complete")
        old = self.client.get(url+"results/?attempt="+str(second.pk)).json()
        self.assertFalse(old["complete"])
        self.assertEqual(old["state"],"failed")
        self.assertTrue(old["checkpoints"])
        first.refresh_from_db()
        self.assertEqual(first.state,"interrupted")

    def test_policy_variants_from_form_to_worker_and_results(self):
        variants = [
            dict(id="disagree", strategy="forest_disagreement", version=1, parameters={}),
            dict(id="control", strategy="random", version=1, parameters={}),
            dict(id="alt", strategy="random", version=1, parameters={"seed_offset": 7},
                 label="Random <alternate>"),
        ]
        ids = [p["id"] for p in variants]
        form = dict(dataset=self.dataset, role_0="features", role_1="target", role_2="ignored",
                    initial=10, batch=3, total=14, paired_seeds="11", custom_policies="on",
                    policy_id=ids, strategy=[p["strategy"] + "@1" for p in variants],
                    policy_label=[p.get("label", "") for p in variants],
                    parameters=[json.dumps(p["parameters"]) for p in variants],
                    reference_policy="control")
        page = self.client.get(f"/datasets/{self.dataset}/")
        self.assertContains(page, 'name="custom_policies"')
        self.assertContains(page, 'value="forest_disagreement@1"')
        response = self.client.post("/experiments/", form)
        self.assertEqual(response.status_code, 302)
        self.assertContains(self.client.get(response.url), "Random &lt;alternate&gt;")
        cfg = dict(dataset=self.dataset, columns=dict(features=["x"], target="target",
                   declared_outputs=[], ignored=["note"]), budget=dict(initial=10, batch=3, total=14),
                   paired_seeds=[11], policies=variants, reference_policy="control")
        api_spec = self.post("/api/experiments/", cfg)
        self.assertEqual(api_spec.status_code, 201)
        spec_id = api_spec.json()["id"]
        self.assertEqual(response.url, f"/experiments/{spec_id}/")
        count = ExperimentSpec.objects.count()
        for overrides in ({"reference_policy": "missing"}, {"policies": [variants[1]] * 2}):
            self.assertEqual(self.post("/api/experiments/", cfg | overrides).status_code, 400)
        self.assertEqual(ExperimentSpec.objects.count(), count)

        run = self.post(f"/api/experiments/{spec_id}/runs/",
                        dict(key="three-variants", mode="development")).json()
        run_claimed(claim())
        url = run["status_url"]
        status = self.client.get(url).json()
        self.assertEqual(status["attempt"]["state"], "succeeded")
        self.assertEqual([c["policy"] for c in status["attempt"]["checkpoints"]], [
            policy for policy in ids for _ in range(3)])
        result = self.client.get(url + "results/").json()
        self.assertEqual(result["reference_policy"], "control")
        self.assertEqual([p["id"] for p in result["policies"]], ids)
        self.assertEqual(len(result["metrics"]), 36)
        summary = result["panels"][0]["summary"][-1]
        html = self.client.get(url.removeprefix("/api") + "results/")
        for p in variants:
            metric, = [r["value"] for r in result["metrics"]
                       if r["policy"] == p["id"] and r["labels"] == 14
                       and r["predictor"] == "forest" and r["metric"] == "mae"]
            self.assertEqual(float(summary[p["id"] + "_mae_mean"]), metric)
            self.assertContains(html, f"{metric:.4f}")
        self.assertContains(html, "Random &lt;alternate&gt; MAE")
        self.assertEqual(EvaluationAudit.objects.count(), 0)

    def test_mixed_features_from_form_to_worker(self):
        data = "value,material,target\n" + "".join(
            f"{i if i % 4 else ''},{'grade-' + str(i % 11) if i % 5 else ''},{i % 19}\n"
            for i in range(240))
        upload = self.client.post("/api/datasets/", {"file": SimpleUploadedFile("mixed.csv", data.encode())})
        form = dict(dataset=upload.json()["id"], role_0="features", role_1="categorical", role_2="target",
                    missing_values="impute", initial=10, batch=3, total=14, paired_seeds="11")
        response = self.client.post("/experiments/", form)
        self.assertEqual(response.status_code, 302)
        self.assertContains(self.client.get(response.url), "material · categorical")
        spec = ExperimentSpec.objects.get(pk=response.url.strip("/").split("/")[-1])
        run = self.post(f"/api/experiments/{spec.pk}/runs/", dict(key="mixed", mode="development"))
        self.assertEqual(run.status_code, 202)
        run_claimed(claim())
        results = self.client.get(run.json()["status_url"] + "results/").json()
        self.assertTrue(results["complete"])
        self.assertEqual(EvaluationAudit.objects.count(), 0)

    def test_api_freezes_supported_dataset_contract_only(self):
        contract = dict(schema_version=1, features={"x": {"type": "numeric", "available_at_prediction": True}},
                        target_availability="on_reveal", missing_values="reject", deployment_population="new_observations")
        cfg = dict(dataset=self.dataset, columns=dict(features=["x"], target="target", ignored=["note"]),
                   budget=dict(initial=10, batch=3, total=14), paired_seeds=[11])
        before = ExperimentSpec.objects.count()
        for overrides in [{"task_type": "binary_classification"},
                          {"dataset_contract": contract | {"deployment_population": "new_groups"}}]:
            self.assertEqual(self.post("/api/experiments/", cfg | overrides).status_code, 400)
        self.assertEqual(ExperimentSpec.objects.count(), before)
        self.assertFalse(RunAttempt.objects.exists())
        legacy = self.post("/api/experiments/", cfg).json()
        response = self.post("/api/experiments/", cfg | {"dataset_contract": contract})
        self.assertEqual(response.status_code, 201)
        spec = ExperimentSpec.objects.get(pk=response.json()["id"])
        self.assertNotEqual(spec.sha256, legacy["sha256"])
        self.assertEqual(spec.scientific_spec["config"]["dataset_contract"], contract)
        run = self.post(f"/api/experiments/{spec.pk}/runs/", dict(key="contract", mode="development"))
        self.assertEqual(run.status_code, 202)
        attempt = claim()
        run_claimed(attempt)
        manifest = json.loads((self.store / "attempts" / str(attempt.pk) / "manifest.json").read_text())
        self.assertEqual(manifest["config"]["dataset_contract"], contract)
        self.assertEqual(manifest["spec_sha256"], spec.sha256)
        self.assertEqual(manifest["test_status"], "sealed")

    def test_worker_publishes_five_regression_policies(self):
        policies = [dict(id=name, strategy=name, version=1, parameters={})
                    for name in ("random", "forest_disagreement", "gsx", "igs", "disagreement_diversity")]
        cfg = dict(dataset=self.dataset, columns=dict(features=["x"], target="target", ignored=["note"]),
                   budget=dict(initial=10, batch=3, total=14), paired_seeds=[11], policies=policies)
        response = self.post("/api/experiments/", cfg)
        self.assertEqual(response.status_code, 201)
        run = self.post("/api/experiments/" + response.json()["id"] + "/runs/",
                        dict(key="m10", mode="development")).json()
        attempt = claim()
        run_claimed(attempt)
        results = self.client.get(run["status_url"] + "results/").json()
        self.assertTrue(results["complete"])
        self.assertEqual({r["policy"] for r in results["metrics"]}, {p["id"] for p in policies})
        bundle = self.store / "attempts" / str(attempt.pk)
        hybrid = json.loads((bundle / "frozen_histories.json").read_text())[-1]
        self.assertEqual(hybrid["geometry"]["version"], "initial-standardization-v1")
        self.assertEqual(len(hybrid["rounds"][1]["event"]["selection"]["shortlist"]), 15)
        self.assertEqual(EvaluationAudit.objects.count(), 0)
