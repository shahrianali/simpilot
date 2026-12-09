import io
import json
import tempfile
import zipfile
from http.cookiejar import CookieJar
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import build_opener, HTTPCookieProcessor

from django.contrib.auth import get_user_model
from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import Client, LiveServerTestCase, override_settings
from django.urls import reverse

from .models import ExperimentSpec, Upload, Workspace
from .service import claim, run_claimed


@override_settings(WORKSPACE_REQUIRED=True, STATIC_URL="/static/")
class CollaborationTests(LiveServerTestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.enterContext(self.settings(STORE=Path(tmp.name)))
        self.users = [get_user_model().objects.create_user(name, password="local-test-password")
                      for name in ("alpha", "beta", "reader")]
        self.spaces = [Workspace.objects.create(owner=user, name=user.username) for user in self.users[:2]]
        self.spaces[0].viewers.add(self.users[2])
        self.clients = []
        for user, space in zip(self.users, [*self.spaces, self.spaces[0]]):
            client = Client()
            client.force_login(user)
            client.post(reverse("workspace_enter", args=[space.pk]))
            self.clients.append(client)

    def upload(self, client):
        raw = ("x,y\n" + "".join(f"{i},{i%17}\n" for i in range(240))).encode()
        response = client.post("/api/datasets/", {"file": SimpleUploadedFile("heat.csv", raw)})
        self.assertEqual(response.status_code, 201)
        return response.json()["id"]

    def test_isolated_artifacts_quota_and_authority(self):
        owner, other, viewer = self.clients
        records = []
        for client in (owner, other):
            dataset = self.upload(client)
            cfg = dict(dataset=dataset, columns=dict(features=["x"], target="y"),
                       budget=dict(initial=10, total=14, batch=3), paired_seeds=[11])
            spec = client.post("/api/experiments/", cfg, content_type="application/json").json()["id"]
            submit = f"/api/experiments/{spec}/runs/"
            body = {"mode":"development","key":"same-key"}
            run = client.post(submit, body, content_type="application/json").json()["status_url"]
            self.assertEqual(client.post(submit, body, content_type="application/json").json()["status_url"],run)
            records.append((dataset, spec, run))
        self.assertFalse(any(a == b for a,b in zip(*records)))
        paths = [Path(s.config["dataset"]["path"]) for s in ExperimentSpec.objects.all()]
        self.assertEqual(len(set(paths)), 2)
        self.assertEqual(paths[0].read_bytes(), paths[1].read_bytes())
        dataset, spec, run = records[0]
        self.assertEqual(other.get(f"/datasets/{dataset}/").status_code, 404)
        self.assertEqual(viewer.get(f"/datasets/{dataset}/").status_code, 404)
        self.assertEqual(viewer.get(f"/experiments/{spec}/").status_code, 404)
        for suffix in ("", "results/", "chart/validation/", "export/", "report/"):
            self.assertEqual(other.get(run+suffix).status_code,404)
        self.assertEqual(viewer.post(run+"cancel/").status_code,403)
        self.assertEqual(Client().get(run).status_code,302)
        with patch.dict("os.environ", SIMPILOT_PROVIDER_TOKEN="fixture-private-token"):
            run_claimed(claim())
        self.assertTrue(viewer.get(run+"results/").json()["complete"])
        download = viewer.get(run+"export/")
        with zipfile.ZipFile(io.BytesIO(b"".join(download.streaming_content))) as z:
            self.assertIn("predictions.csv", z.namelist())
            self.assertNotIn("manifest.json", z.namelist())
            for filename in z.namelist():
                self.assertNotIn(b"fixture-private-token", z.read(filename))
            self.assertEqual(set(z.namelist())-{"artifact_manifest.json"},
                             set(json.loads(z.read("artifact_manifest.json"))["files"]))
        final = owner.post(f"/api/experiments/{spec}/runs/", {"mode":"final","key":"final"},
                           content_type="application/json").json()["status_url"]
        self.assertEqual(viewer.get(final).status_code,404)
        with patch("workbench.web.ATTEMPT_LIMIT", 2):
            submission = f"/api/experiments/{spec}/runs/"
            duplicate = owner.post(submission, {"mode":"development","key":"same-key"}, content_type="application/json")
            self.assertEqual(duplicate.json()["status_url"], run)
            self.assertEqual(owner.post(submission, {"mode":"development","key":"extra"},
                                        content_type="application/json").status_code,409)
            self.assertEqual(other.post(f"/api/experiments/{records[1][1]}/runs/",
                                        {"mode":"development","key":"extra"},content_type="application/json").status_code,202)
        self.assertIn("no-store", viewer.get(run).headers["Cache-Control"])
        obs = reverse("workspace_observation",args=[self.spaces[0].pk])
        action = {"key":"shared","sample":"7"}
        self.assertEqual(viewer.post(obs,action).status_code,404)
        self.assertEqual(other.post(obs,action).status_code,404)
        first = owner.post(obs,action).json()
        self.assertEqual(owner.post(obs,action).json()["budget"]["reserved"],1)
        second = other.post(reverse("workspace_observation",args=[self.spaces[1].pk]),action).json()
        self.assertNotEqual(first["trajectory"], second["trajectory"])
        self.assertNotEqual(first["request_key"], second["request_key"])
        self.spaces[0].viewers.clear()
        self.assertEqual(viewer.get(run+"export/").status_code,404)
        template = Upload.objects.get(pk=dataset)
        for _ in range(19):
            template.pk = None
            template.save(force_insert=True)
        self.assertEqual(owner.post("/api/datasets/", {"file": SimpleUploadedFile("a.csv",
                         b"x,y\n"+b"1,2\n"*240)}).status_code,409)

    def test_live_http_workspace_session(self):
        jar = CookieJar()
        client = build_opener(HTTPCookieProcessor(jar))
        def get(path):
            with client.open(self.live_server_url+path, timeout=10) as response:
                return response.read()
        def post(path, fields):
            csrf = next(cookie.value for cookie in jar if cookie.name=="csrftoken")
            body = urlencode(dict(fields, csrfmiddlewaretoken=csrf)).encode()
            with client.open(self.live_server_url+path, body, timeout=10) as response:
                return response.read()
        get("/workspaces/login/")
        post("/workspaces/login/", dict(username="alpha", password="local-test-password"))
        page = post(reverse("workspace_enter",args=[self.spaces[0].pk]), {})
        self.assertIn(b"<h1>alpha</h1>", page)
        self.assertIn(b"Import a dataset", page)
        dataset = self.upload(self.clients[0])
        cfg = {"dataset": dataset, "columns": {"features":["x"], "target":"y"},
               "budget":{"initial":10, "total":14, "batch":3}, "paired_seeds":[11]}
        spec = self.clients[0].post("/api/experiments/", cfg, content_type="application/json").json()["id"]
        run = self.clients[0].post(f"/api/experiments/{spec}/runs/", {"mode":"development","key":"http"},
                                   content_type="application/json").json()["status_url"]
        run_claimed(claim())
        self.assertTrue(json.loads(get(run+"results/"))["complete"])
        post("/workspaces/logout/", {})
        post("/workspaces/login/", dict(username="reader", password="local-test-password"))
        post(reverse("workspace_enter",args=[self.spaces[0].pk]), {})
        with zipfile.ZipFile(io.BytesIO(get(run+"export/"))) as evidence:
            self.assertIn("metrics.csv", evidence.namelist())
        self.spaces[0].viewers.clear()
        with self.assertRaises(HTTPError) as denied:
            get(run+"export/")
        self.assertEqual(denied.exception.code, 404)
        page = post("/workspaces/logout/", {})
        self.assertIn(b"Sign in to workspaces",page)
