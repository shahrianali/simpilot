"""Local queue adapter. The scientific engine never imports Django."""
import copy
import csv
import hashlib
import os
import uuid
from pathlib import Path
from tempfile import NamedTemporaryFile

from django.conf import settings
from django.db import connection, connections, transaction
from threading import Event, Thread
from datetime import timedelta
from django.utils import timezone

from simpilot.__main__ import execute, scientific_spec
from simpilot.contracts import validate_dataset_contract
from simpilot.data import digest, ingest, source
from simpilot.engine import partition, validate_protocol
from simpilot.audit import prior_inspections
from simpilot.reporting import checksum, read
from .storage import ArtifactStore
from .models import Artifact, DatasetVersion, EvaluationAudit, ExperimentSpec, MetricPoint, Run, RunAttempt


def dataset_directory(workspace=None):
    if workspace is None:
        return settings.STORE / "datasets"
    return settings.STORE / "workspaces" / str(workspace.pk) / "datasets"


def snapshot_csv(dataset, workspace=None):
    raw = source(dataset)
    if len(raw) > 10 * 1024**2:
        raise ValueError("CSV exceeds 10 MiB")
    directory = dataset_directory(workspace)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / (hashlib.sha256(raw).hexdigest()+".csv")
    with NamedTemporaryFile(dir=directory) as tmp:
        tmp.write(raw)
        tmp.flush()
        try:
            os.link(tmp.name, path)
        except FileExistsError:
            pass
    dataset["path"] = str(path)


class Conflict(ValueError):
    pass


class Cancelled(Exception):
    pass


def freeze_spec(config, workspace=None):
    cfg = copy.deepcopy(config)
    validate_dataset_contract(cfg)
    dataset = cfg["dataset"]
    if dataset["source"] == "csv":
        snapshot_csv(dataset, workspace)
    _, groups, metadata = ingest(dataset, cfg["columns"], cfg.get("dataset_contract"))
    dataset["expected_sha256"] = metadata["source_sha256"]
    budget = cfg["budget"]
    seeds = cfg["paired_seeds"]
    parts = partition(groups,cfg["split_seed"],budget["initial"])
    validate_protocol(budget,seeds,len(parts["pool"]))
    if budget["total"]>2000 or len(seeds)>10:
        raise ValueError("runner limit: 2000 labels and 10 paired seeds")
    identity = metadata["dataset_version"]
    split_hash = digest([identity,cfg["columns"],parts])
    scientific = scientific_spec(cfg, dict(dataset_version=identity,split_sha256=split_hash))
    prior = prior_inspections(identity, connection.settings_dict)
    with transaction.atomic():
        version,_ = DatasetVersion.objects.get_or_create(workspace=workspace, identity=identity,defaults={"metadata":metadata})
        spec,_ = ExperimentSpec.objects.get_or_create(workspace=workspace, sha256=digest(scientific), defaults=dict(
            dataset=version, config=cfg, scientific_spec=scientific, split=parts, prior_inspections=prior))
    return spec


def enqueue(config, mode, key):
    return submit(freeze_spec(config), mode, key)


def submit(spec, mode, key):
    if mode not in ("development", "final") or not isinstance(key,str) or not 1<=len(key)<=128:
        raise ValueError("valid evaluation mode and submission key required")
    with transaction.atomic():
        run,created = Run.objects.get_or_create(workspace_id=spec.workspace_id, submission_key=key,defaults=dict(spec=spec,mode=mode))
        if run.spec_id!=spec.pk or run.mode!=mode:
            raise Conflict("submission key already used for a different spec or mode")
        if created:
            return RunAttempt.objects.create(run=run)
        return RunAttempt.objects.get(run=run,number=1)


@transaction.atomic
def claim():
    # Serialize the short claim operation across processes so two claimers cannot take the last slot.
    with connection.cursor() as cursor:
        cursor.execute("SELECT pg_advisory_xact_lock(81436520)")
    active = RunAttempt.objects.filter(state="running")
    if active.count() >= settings.WORKER_SLOTS or active.filter(run__mode="final").exists():
        return None
    attempt = RunAttempt.objects.select_for_update(skip_locked=True).filter(state="queued").order_by("created","id").first()
    if attempt and attempt.run.mode == "final" and active.exists():
        return None
    if attempt:
        attempt.state = "running"
        attempt.started = timezone.now()
        attempt.heartbeat = attempt.started
        attempt.worker_token = uuid.uuid4()
        attempt.save(update_fields=["state","started","worker_token","heartbeat"])
    return attempt


def verified_records(attempt, stage):
    index = read(stage/"artifact_manifest.json")
    if index["mode"]!=attempt.run.mode or index["status"]!="complete":
        raise ValueError("incomplete or incorrect bundle mode")
    required = {"metrics.csv","predictions.csv","acquisitions.jsonl","experiment_spec.json",
                "manifest.json","split.json","trajectories.json","frozen_histories.json",
                "report.md","validation_learning_curves.png","validation_summary.csv","status.json"}
    if attempt.run.mode=="final":
        required.update(["inspection.json","test_learning_curves.png","test_summary.csv"])
    names = set(index["files"])
    if not required<=names or names!={p.name for p in stage.iterdir()}-{"artifact_manifest.json"}:
        raise ValueError("bundle inventory mismatch")
    if read(stage/"experiment_spec.json")["sha256"]!=attempt.run.spec.sha256:
        raise ValueError("bundle spec mismatch")
    artifacts = []
    for name, info in index["files"].items():
        path = stage/name
        if Path(name).name!=name or path.is_symlink() or path.stat().st_size!=info["bytes"] or checksum(path)!=info["sha256"]:
            raise ValueError(f"invalid artifact: {name}")
        artifacts.append(Artifact(attempt=attempt,path=ArtifactStore().key(attempt.pk, name),
                                  size=info["bytes"],sha256=info["sha256"]))
    with (stage/"metrics.csv").open(newline="") as stream:
        metrics = [MetricPoint(attempt=attempt,policy=r["policy"],seed=r["seed"],labels=int(r["labels"]),
                               predictor=r["model"],split=r["split"],metric=r["metric"],value=float(r["value"]))
                   for r in csv.DictReader(stream)]
    return index, artifacts, metrics


def run_claimed(attempt):
    token = attempt.worker_token
    owned = RunAttempt.objects.filter(pk=attempt.pk,state="running",worker_token=token)
    store = ArtifactStore()
    stage = store.staging(attempt.pk, token)

    stopped = Event()
    def pulse():
        try:
            while not stopped.wait(10):
                if not owned.update(heartbeat=timezone.now()):
                    return
        finally:
            connections.close_all()

    def check_owner():
        state = owned.values("cancel_requested").first()
        if state is None:
            raise Conflict("attempt ownership expired")
        if state["cancel_requested"]:
            raise Cancelled()

    completed = []
    def checkpoint(seed,policy,round_index,labels,split,metrics):
        completed.append(dict(seed=seed,policy=policy,round=round_index,labels=labels,split=split,metrics=metrics))
        if not owned.update(checkpoints=completed,heartbeat=timezone.now()):
            raise Conflict("attempt ownership expired")
        check_owner()

    def reporting_stage():
        check_owner()
        if owned.update(stage="reporting")!=1:
            raise ValueError("attempt ownership expired")

    def inspection(event):
        check_owner()
        EvaluationAudit.objects.create(attempt=attempt,dataset_id=attempt.run.spec.dataset_id,event=event)

    thread = Thread(target=pulse,daemon=True)
    thread.start()
    try:
        if not owned.exists():
            raise ValueError("attempt ownership expired")
        execute("run",attempt.run.spec.config,stage,attempt.run.mode,
                audit_settings=connection.settings_dict, expected_spec=attempt.run.spec.sha256,on_frozen=reporting_stage,on_inspection=inspection,on_checkpoint=checkpoint)
        index, artifacts, metrics = verified_records(attempt,stage)
        with transaction.atomic():
            if owned.select_for_update().get().cancel_requested:
                raise Cancelled()
            store.publish(stage, attempt.pk)
            Artifact.objects.bulk_create(artifacts)
            MetricPoint.objects.bulk_create(metrics)
            owned.update(state="succeeded",manifest=index,finished=timezone.now(),worker_token=None)
    except Cancelled:
        owned.update(state="cancelled",finished=timezone.now(),worker_token=None)
    except Exception as exc:
        owned.update(state="failed",finished=timezone.now(),worker_token=None,error=str(exc)[:2000])
        raise
    finally:
        stopped.set()
        thread.join()


@transaction.atomic
def transition(run_id, action, attempt_id=None):
    run = Run.objects.select_for_update().get(pk=run_id)
    current = run.runattempt_set.select_for_update().latest("number")
    if attempt_id is not None and str(current.pk)!=str(attempt_id):
        raise Conflict("This attempt is no longer current. Refresh the run.")
    if action=="retry" and current.state in ("failed","interrupted","cancelled"):
        return RunAttempt.objects.create(run=run,number=current.number+1)
    if action=="cancel" and current.state in ("queued","running"):
        current.cancel_requested = True
        if current.state=="queued":
            current.state = "cancelled"
            current.finished = timezone.now()
    elif action=="recover" and current.state=="running":
        if (current.heartbeat or current.started)>timezone.now()-timedelta(minutes=2):
            raise Conflict("The worker heartbeat is still current.")
        current.state = "interrupted"
        current.finished = timezone.now()
        current.worker_token = None
    else:
        raise Conflict("Action unavailable for this attempt state.")
    current.save(update_fields=["state","finished","worker_token","cancel_requested"])
    return current
