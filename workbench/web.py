import csv
import hashlib
import io
import json
import uuid
from pathlib import Path
from tempfile import NamedTemporaryFile

from django.conf import settings
from django.core.exceptions import RequestDataTooBig, ValidationError
from django.http import Http404, JsonResponse
from django.db import transaction
from django.db.models import Prefetch
from .models import RunAttempt, Workspace
from django.shortcuts import get_object_or_404, redirect, render
from django.urls import reverse
from django.views.decorators.http import require_GET, require_POST

from simpilot.policies import ALGORITHMS, resolve_policies, resolve_reference

from .models import ExperimentSpec, Run, Upload
from .service import Conflict, dataset_directory, freeze_spec, snapshot_csv, submit, transition

LIMIT = 10*1024**2
ATTEMPT_LIMIT = 50


def api(request):
    return request.path.startswith("/api/")


def problem(request,message,status):
    if api(request):
        return JsonResponse({"error":{"code":status,"message":str(message)}},status=status)
    return render(request,"workbench/error.html",{"message":str(message)},status=status)


class InputErrors:
    def __init__(self,get_response):
        self.get_response = get_response

    def __call__(self,request):
        if int(request.META.get("CONTENT_LENGTH") or 0)>LIMIT+65536:
            return problem(request,"Maximum upload size is 10 MiB.",413)
        return self.get_response(request)

    def process_exception(self,request,error):
        if isinstance(error,RequestDataTooBig):
            return problem(request,"Request exceeds size limit.",413)
        if isinstance(error,Conflict):
            return problem(request,error,409)
        if isinstance(error,(ValueError,KeyError,TypeError,csv.Error,ValidationError)):
            return problem(request,error,400)
        if isinstance(error,Http404) and api(request):
            return problem(request,"Record not found.",404)


def payload(request):
    if request.content_type=="application/json":
        data = json.loads(request.body)
        if not isinstance(data,dict):
            raise ValueError("Expected a JSON object.")
        return data
    return request.POST


def visible_runs(request):
    runs = Run.objects.filter(workspace=request.workspace)
    return runs.filter(mode="development") if request.viewer else runs


def lock_workspace(request):
    if request.workspace:
        Workspace.objects.select_for_update().get(pk=request.workspace.pk)


@require_GET
def home(request):
    return render(request,"workbench/home.html",{"runs":visible_runs(request).select_related("spec").prefetch_related(Prefetch("runattempt_set",queryset=RunAttempt.objects.order_by("-number"))).order_by("-created")[:30],
                                                 "uploads":Upload.objects.filter(workspace=request.workspace).order_by("-created")[:10] if not request.viewer else [], "viewer":request.viewer, "workspace":request.workspace})


def example_csv():
    """Fabricated specimens for the guided materials experiment."""
    output = io.StringIO(newline="")
    writer = csv.writer(output)
    writer.writerow(["sample_id", "thickness_mm", "material", "strength_mpa"])
    for i in range(240):
        thickness = 1 + i // 3
        material = ("A", "B", "C")[i % 3]
        strength = round(5 + thickness * 0.4 + (i % 3)*2 + ((i*11) % 7)*0.1, 2)
        writer.writerow([f"S{i+1:03}", thickness, material, strength])
    return output.getvalue().encode()


@require_POST
@transaction.atomic
def example(request):
    return import_csv(request, example_csv(), "synthetic-materials.csv", "Generated teaching example")


@require_POST
@transaction.atomic
def upload(request):
    file = request.FILES.get("file")
    if not file:
        raise ValueError("Select a CSV file.")
    if file.size>LIMIT:
        return problem(request,"Maximum upload size is 10 MiB.",413)
    return import_csv(request, file.read(), file.name, request.POST.get("provenance", ""))


def import_csv(request, raw, filename, provenance):
    rows = csv.reader(io.StringIO(raw.decode("utf-8"),newline=""),strict=True)
    names = [name.strip() for name in next(rows,[])]
    if not names or "" in names or len(set(names))!=len(names):
        raise ValueError("Provide unique, nonempty column names.")
    preview = []
    count = 0
    for count,row in enumerate(rows,1):
        if count>10000 or len(row)!=len(names):
            raise ValueError(f"Invalid record {count}: check width and 10,000 row limit.")
        if count<=5:
            preview.append([s[:120] for s in row[:50]])
    if count<200:
        raise ValueError("Provide at least 200 records.")
    sha = hashlib.sha256(raw).hexdigest()
    lock_workspace(request)
    if request.workspace and Upload.objects.filter(workspace=request.workspace).count() >= 20:
        raise Conflict("Workspace upload limit reached (20).")
    directory = dataset_directory(request.workspace)
    directory.mkdir(parents=True,exist_ok=True)
    with NamedTemporaryFile(dir=directory) as tmp:
        tmp.write(raw)
        tmp.flush()
        snapshot_csv({"source":"csv","path":tmp.name}, request.workspace)
    item = Upload.objects.create(workspace=request.workspace, filename=filename[:255],sha256=sha,headers=names,rows=count,
                                 preview=preview,provenance=provenance[:500])
    if api(request):
        return JsonResponse(dict(id=item.pk,rows=count,headers=names),status=201)
    return redirect("inspect",pk=item.pk)


@require_GET
def inspect(request,pk):
    if request.viewer:
        raise Http404
    item = get_object_or_404(Upload,workspace=request.workspace,pk=pk)
    if api(request):
        return JsonResponse({k:getattr(item,k) for k in ("id","filename","sha256","headers","rows","preview","provenance")})
    demo = item.sha256 == hashlib.sha256(example_csv()).hexdigest()
    roles = [("ignored", "Ignore"), ("features", "Numeric input"), ("categorical", "Categorical input"),
             ("target", "Target"), ("declared_outputs", "Other output"), ("id", "Row ID"), ("group", "Group")]
    columns = [dict(name=name, sample=item.preview[0][i] if item.preview and i < len(item.preview[0]) else "",
                    role=("id", "features", "categorical", "target")[i] if demo else "ignored")
               for i, name in enumerate(item.headers)]
    return render(request,"workbench/inspect.html",{"upload":item, "mapping":columns, "roles":roles, "demo":demo, "defaults":resolve_policies({}),
                                                     "algorithms":list(ALGORITHMS)})


@require_POST
def experiment(request):
    data = payload(request)
    item = get_object_or_404(Upload,workspace=request.workspace,pk=data["dataset"])
    feature_types = {}
    if request.content_type=="application/json":
        columns,budget,seeds = data["columns"],data["budget"],data["paired_seeds"]
    else:
        columns = dict(features=[],declared_outputs=[],ignored=[])
        for i,col in enumerate(item.headers):
            role = data[f"role_{i}"]
            if role in ("features", "categorical"):
                columns["features"].append(col)
                kind = "categorical" if role == "categorical" else "numeric"
                feature_types[col] = dict(type=kind, available_at_prediction=True)
            elif role in ("declared_outputs","ignored"):
                columns[role].append(col)
            elif role in ("target","id","group") and role not in columns:
                columns[role]=col
            else:
                raise ValueError("Choose exactly one target and at most one ID and group.")
        if "target" not in columns or not columns["features"]:
            raise ValueError("Select one target and at least one feature before freezing.")
        budget = {k:int(data[k]) for k in ("initial","batch","total")}
        seeds = [int(s.strip()) for s in data["paired_seeds"].split(",")]
    cfg = dict(task_type="regression",dataset=dict(source="csv",path=str(dataset_directory(request.workspace)/(item.sha256+".csv")),
               expected_sha256=item.sha256,provenance=item.provenance),columns=columns,budget=budget,
               paired_seeds=seeds,split_seed=int(data.get("split_seed",4101)),units=data.get("units") or "unknown")
    if request.content_type == "application/json":
        for key in ("policies", "reference_policy", "task_type", "dataset_contract"):
            if key in data:
                cfg[key] = data[key]
    elif data.get("custom_policies"):
        variants = []
        fields = ("policy_id", "strategy", "policy_label", "parameters")
        for variant_id, strategy, label, params in zip(*(data.getlist(f) for f in fields), strict=True):
            name, version = strategy.rsplit("@", 1)
            variant = dict(id=variant_id.strip(), strategy=name, version=int(version),
                           parameters=json.loads(params.strip() or "{}"))
            if label.strip():
                variant["label"] = label.strip()
            variants.append(variant)
        cfg["policies"] = variants
        if data.get("reference_policy", "").strip():
            cfg["reference_policy"] = data["reference_policy"].strip()
    if feature_types:
        missing = data.get("missing_values", "reject")
        if missing != "reject" or any(f["type"] == "categorical" for f in feature_types.values()):
            cfg["dataset_contract"] = dict(schema_version=2, features=feature_types, missing_values=missing,
                                           target_availability="on_reveal",
                                           deployment_population="new_groups" if columns.get("group") else "new_observations")
    spec = freeze_spec(cfg, request.workspace)
    if api(request):
        return JsonResponse(dict(id=spec.pk,sha256=spec.sha256),status=201)
    return redirect("spec",pk=spec.pk)


@require_GET
def spec_page(request,pk):
    if request.viewer:
        raise Http404
    spec = get_object_or_404(ExperimentSpec,workspace=request.workspace,pk=pk)
    from simpilot.data import ingest
    _,_,metadata = ingest(spec.config["dataset"], spec.config["columns"], spec.config.get("dataset_contract"))
    variants = resolve_policies(spec.config)
    return render(request, "workbench/spec.html", dict(
        spec=spec, metadata=metadata, key=uuid.uuid4(), policies=variants,
        reference_policy=resolve_reference(spec.config, variants)))


@require_POST
@transaction.atomic
def submission(request,pk):
    spec = get_object_or_404(ExperimentSpec,workspace=request.workspace,pk=pk)
    data = payload(request)
    lock_workspace(request)
    if (request.workspace and not Run.objects.filter(workspace=request.workspace, submission_key=data["key"]).exists()
            and RunAttempt.objects.filter(run__workspace=request.workspace).count() >= ATTEMPT_LIMIT):
        raise Conflict(f"Workspace attempt limit reached ({ATTEMPT_LIMIT}).")
    attempt = submit(spec,data["mode"],data["key"])
    if api(request):
        return JsonResponse(dict(run=attempt.run_id,attempt=attempt.pk,status_url=reverse("api_run",args=[attempt.run_id])),status=202)
    return redirect("run",pk=attempt.run_id)


def get_attempt(request,pk):
    run = get_object_or_404(visible_runs(request).select_related("spec"),pk=pk)
    attempts = run.runattempt_set.order_by("-number")
    current = get_object_or_404(attempts,pk=request.GET["attempt"]) if request.GET.get("attempt") else attempts[0]
    return run,attempts,current


def details(a):
    return {k:getattr(a,k) for k in ("id","number","state","stage","started","finished","heartbeat",
                                      "cancel_requested","error","checkpoints")}


@require_GET
def run_page(request,pk):
    run,attempts,a = get_attempt(request,pk)
    if api(request):
        variants = resolve_policies(run.spec.config)
        return JsonResponse(dict(run=pk,mode=run.mode,spec=run.spec_id,attempt=details(a),
                                 policies=variants,reference_policy=resolve_reference(run.spec.config, variants),
                                 history=list(attempts.values("id","number","state"))))
    return render(request,"workbench/run.html",dict(run=run,attempt=a,attempts=attempts,viewer=request.viewer,current=a.pk==attempts[0].pk,
                                                    key=uuid.uuid4(),last=a.checkpoints[-1:] or []))


@require_POST
@transaction.atomic
def action(request,pk,action):
    get_object_or_404(visible_runs(request),pk=pk)
    lock_workspace(request)
    if action == "retry" and request.workspace and RunAttempt.objects.filter(run__workspace=request.workspace).count() >= ATTEMPT_LIMIT:
        raise Conflict(f"Workspace attempt limit reached ({ATTEMPT_LIMIT}).")
    attempt = transition(pk,action,payload(request).get("attempt"))
    if api(request):
        return JsonResponse(details(attempt),status=202)
    return redirect("run",pk=pk)
