import csv
import json
import zipfile
from tempfile import SpooledTemporaryFile

from .storage import ArtifactStore
from django.http import FileResponse, Http404, JsonResponse
from django.shortcuts import get_object_or_404, render
from django.views.decorators.http import require_GET

from simpilot.policies import resolve_policies, resolve_reference
from simpilot.reporting import checksum
from .service import Conflict
from .web import api, get_attempt


def file_for(attempt,name):
    if attempt.state!="succeeded":
        raise Conflict("Complete artifacts are available after successful publication.")
    record = get_object_or_404(attempt.artifact_set,path=ArtifactStore().key(attempt.pk, name))
    path = ArtifactStore().path(record.path)
    if not path.is_file() or path.is_symlink() or checksum(path)!=record.sha256:
        raise Conflict("Artifact integrity check failed.")
    return path


@require_GET
def results(request,pk):
    run,_,a = get_attempt(request,pk)
    variants = resolve_policies(run.spec.config)
    reference = resolve_reference(run.spec.config, variants)
    if a.state!="succeeded":
        if api(request):
            return JsonResponse(dict(complete=False,state=a.state,checkpoints=a.checkpoints,
                                     policies=variants,reference_policy=reference))
        return render(request,"workbench/results.html",dict(run=run,attempt=a,partial=True))
    splits = ["validation","test"] if run.mode=="final" else ["validation"]
    metrics = ("mae", "rmse")
    columns = [(p["id"], metric) for metric in metrics for p in variants]
    panels = []
    for split in splits:
        with file_for(a,split+"_summary.csv").open(newline="") as stream:
            summary = list(csv.DictReader(stream))
        panels.append(dict(split=split,summary=summary))
    with file_for(a,"predictions.csv").open(newline="") as stream:
        samples = []
        for row in csv.DictReader(stream):
            if row["model"]=="forest" and row["labels"]==str(run.spec.config["budget"]["total"]) and row["split"]=="validation":
                samples.append(row)
                if len(samples)==8:
                    break
    if api(request):
        return JsonResponse(dict(complete=True,panels=panels,sample=samples,policies=variants,reference_policy=reference,
                                 metrics=list(a.metricpoint_set.values("seed","policy","labels","split","predictor","metric","value"))))
    for panel in panels:
        last = max(panel["summary"], key=lambda row: int(row["labels"]))
        errors = {p["id"]: float(last[p["id"] + "_mae_mean"]) for p in variants}
        best = min(errors.values())
        panel.update(labels=last["labels"], error=best, methods=", ".join(
            (p.get("label") or p["id"]).replace("_", " ") for p in variants if errors[p["id"]] == best))
        panel["rows"] = [
            (row["labels"], [row[f"{variant_id}_{metric}_mean"] for variant_id, metric in columns])
            for row in panel["summary"]
        ]
    headings = [(p.get("label") or p["id"], p["id"], metric.upper()) for metric in metrics for p in variants]
    return render(request, "workbench/results.html", dict(
        run=run, attempt=a, panels=panels, samples=samples, headings=headings))


@require_GET
def report(request,pk):
    run,_,a = get_attempt(request,pk)
    if a.state!="succeeded":
        return results(request,pk)
    content = file_for(a,"report.md").read_text()
    if api(request):
        return JsonResponse(dict(complete=True,report=content))
    return render(request,"workbench/report.html",dict(run=run,attempt=a,content=content))


@require_GET
def chart(request,pk,split):
    _,_,a = get_attempt(request,pk)
    if split not in ("validation","test"):
        raise Http404
    return FileResponse(file_for(a,split+"_learning_curves.png").open("rb"),content_type="image/png")


@require_GET
def export(request,pk):
    _,_,a = get_attempt(request,pk)
    if a.state!="succeeded":
        raise Conflict("Only complete bundles can be exported.")
    out = SpooledTemporaryFile(max_size=4*1024**2)
    try:
        with zipfile.ZipFile(out,"w",compression=zipfile.ZIP_DEFLATED) as archive:
            files = a.manifest["files"]
            if request.workspace:
                # Shared evidence contains scientific outputs and their checksums only.
                allowed = {"predictions.csv", "metrics.csv", "acquisitions.jsonl",
                           "experiment_spec.json", "split.json", "frozen_histories.json",
                           "validation_summary.csv", "validation_learning_curves.png",
                           "test_summary.csv", "test_learning_curves.png"}
                files = {name: ref for name, ref in files.items() if name in allowed}
            for name in files:
                archive.write(file_for(a,name),name)
            archive.writestr("artifact_manifest.json",json.dumps(dict(status="complete", mode=a.run.mode, files=files),indent=2))
        out.seek(0)
        return FileResponse(out,as_attachment=True,filename=f"simpilot-{a.pk}.zip")
    except Exception:
        out.close()
        raise
