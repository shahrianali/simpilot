import argparse
import csv
import json
import platform
import shutil
import subprocess
from importlib.metadata import version
from pathlib import Path

from .contracts import validate_dataset_contract
from .data import digest, ingest
from .engine import baseline, compare, partition, validate_protocol
from .policies import resolve_policies, resolve_reference
from .preprocessing import ENCODER_VERSION, MAX_CATEGORIES
from .protocol import development_view, final_evaluation, freeze, match
from .audit import local_path, prior_inspections, record_inspection
from .reporting import checksum, export_report, inventory, read, save


def scientific_spec(cfg, manifest):
    variants = resolve_policies(cfg)
    reference = resolve_reference(cfg, variants)
    explicit = "policies" in cfg
    # Keep historical config/spec bytes intact. V2 stores each variant only once.
    settings = {k: v for k, v in cfg.items() if k not in {"dataset", "policies", "reference_policy"}}
    spec = dict(config=settings, dataset=manifest["dataset_version"], split=manifest["split_sha256"],
                policies=variants if explicit else [v["id"] for v in variants],
                learner=dict(n_estimators=64, max_depth=10, min_samples_leaf=2, n_jobs=1,
                             bootstrap=True, max_features=1.0, warm_start=False),
                protocol_version=2 if explicit else 1, primary_metric="mae")
    if cfg.get("dataset_contract", {}).get("schema_version") == 2:
        spec["preprocessing"] = dict(version=ENCODER_VERSION, max_categories=MAX_CATEGORIES)
    if explicit:
        spec["reference_policy"] = reference
    return spec


def execute(command, cfg, out, mode="development", reference=None, *, expected_spec=None,
            on_frozen=None, on_inspection=None, on_checkpoint=None, audit_settings=None):
    validate_dataset_contract(cfg)
    rows, groups, manifest = ingest(cfg["dataset"], cfg["columns"], cfg.get("dataset_contract"))
    types = None
    if manifest["parser"]["version"] == 2:
        types = [manifest["parser"]["feature_types"][name] for name in cfg["columns"]["features"]]
    paired = "budget" in cfg or "paired_seeds" in cfg
    if not paired and ("policies" in cfg or "reference_policy" in cfg):
        raise ValueError("policy variants require a paired experiment")
    initial = cfg["budget"]["initial"] if paired else cfg["initial"]
    parts = partition(groups, cfg["split_seed"], initial)
    if paired:
        validate_protocol(cfg["budget"], cfg["paired_seeds"], len(parts["pool"]))
    manifest.update(split_sha256=digest([manifest["dataset_version"], cfg["columns"], parts]),
                    partition_counts={k: len(v) for k, v in parts.items()},
                    group_counts={k: len({groups[i] for i in v}) for k, v in parts.items()},
                    config=cfg, test_status="sealed", python=platform.python_version(),
                    packages={p: version(p) for p in ("scikit-learn", "numpy", "scipy", "joblib", "threadpoolctl")})
    if paired:
        spec = scientific_spec(cfg, manifest)
    files = {"manifest.json": manifest, "split.json": parts}
    if mode == "final" and (not paired or command != "run"):
        raise ValueError("final mode requires a paired run")
    if command == "run" and paired:
        out.mkdir(parents=True, exist_ok=False)
        save(out/"status.json", {"status": "incomplete", "mode": mode})
        spec_hash = digest(spec)
        if expected_spec is not None and spec_hash != expected_spec:
            raise ValueError("scientific specification differs from queued hash")
        save(out/"experiment_spec.json", dict(sha256=spec_hash,spec=spec))
        manifest.update(spec_sha256=spec_hash,evaluation_mode=mode,
                        data_requirement="requires original dataset" if cfg["dataset"]["source"]=="csv"
                        else "pinned synthetic generator")
        prior_events = prior_inspections(manifest["dataset_version"], audit_settings)
        manifest.update(audit_scope="local" if local_path(audit_settings) else "shared",
                        prior_test_inspections=prior_events,
                        exploratory=any(split!=manifest["split_sha256"] or spec!=spec_hash
                                        for split,spec,_ in prior_events))
        if reference:
            prior = read(reference/"manifest.json")
            for key in ("dataset_version","source_sha256","split_sha256"):
                match(prior[key],manifest[key])
            if "spec_sha256" in prior:
                match(prior["spec_sha256"],spec_hash)
            if (reference/"experiment_spec.json").is_file():
                match(read(reference/"experiment_spec.json"), {"sha256": spec_hash, "spec": spec})
            match(read(reference/"split.json"),parts)
        traces = compare(rows, parts, cfg["budget"], cfg["paired_seeds"], on_checkpoint,
                         policies=spec["policies"] if spec["protocol_version"] == 2 else None, types=types)
        history_hash = freeze(traces,cfg,parts,out)
        if reference:
            if (reference/"frozen_histories.json").is_file():
                match(read(reference/"frozen_histories.json"), read(out/"frozen_histories.json"))
            match(development_view(read(reference/"trajectories.json")),traces)
        if on_frozen is not None:
            on_frozen()
        if mode == "final":
            event = record_inspection(manifest,spec_hash,history_hash,out,audit_settings)
            manifest.update(prior_test_inspections=event["prior_inspections"], exploratory=event["exploratory"])
            save(out/"inspection.json", event)
            if on_inspection is not None:
                on_inspection(event)
            final_evaluation(rows,parts,traces,out,history_hash,on_checkpoint,types)
            manifest["test_status"] = "inspected"
        files["trajectories.json"] = traces
    elif command == "run":
        result, predictions = baseline(rows, parts, cfg["initial"], cfg["base_seed"], types)
        files.update({"result.json": result, "validation_predictions.json": predictions})
    if not (command == "run" and paired):
        out.mkdir(parents=True, exist_ok=False)
    for name, value in files.items():
        (out / name).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    if command == "run" and paired:
        if mode=="final" and reference and prior.get("evaluation_mode")=="final":
            match(read(reference/"trajectories.json"),traces)
        save(out/"environment.json", dict(python=platform.python_version(),os=platform.platform(),
             libraries=manifest["packages"],source_revision="unknown",dirty="unknown",
             source_files={p.name:checksum(p) for p in sorted(Path(__file__).parent.glob("*.py"))}))
        shutil.copyfile("requirements.lock",out/"requirements.lock")
        export_report(out,out)
        save(out/"status.json",dict(status="complete",mode=mode))
        inventory(out,mode)
    return files


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("validate","run","report","reproduce"):
        sub = commands.add_parser(name)
        sub.add_argument("--out",type=Path,required=name!="report")
        if name in ("validate","run"):
            sub.add_argument("--config",type=Path,required=True)
        else:
            sub.add_argument("--bundle",type=Path,required=True)
        if name=="run":
            sub.add_argument("--mode",choices=["development","final"],default="development")
            sub.add_argument("--reference",type=Path)
        if name=="reproduce":
            sub.add_argument("--data",type=Path)
    args = parser.parse_args()
    try:
        if args.command in ("report","reproduce"):
            bundle = args.bundle
            if (bundle/"artifact_manifest.json").exists():
                index = read(bundle/"artifact_manifest.json")
                for name, info in index["files"].items():
                    if Path(name).name != name or checksum(bundle/name)!=info["sha256"]:
                        raise ValueError(f"bundle checksum mismatch: {name}")
            manifest = read(bundle/"manifest.json")
            mode = manifest.get("evaluation_mode","development")
            if args.command=="report":
                dest = args.out or bundle.with_name(bundle.name+"-report")
                dest.mkdir(parents=True,exist_ok=False)
                export_report(bundle,dest)
                inventory(dest,mode)
                print(dest/"report.md")
                return
            cfg = manifest["config"]
            if args.data:
                if cfg["dataset"]["source"]!="csv":
                    raise ValueError("--data applies only to CSV sources")
                cfg["dataset"]["path"]=str(args.data)
            cfg["dataset"]["expected_sha256"]=manifest["source_sha256"]
            files = execute("run",cfg,args.out,mode,bundle)
            match(read(bundle/"trajectories.json"),files["trajectories.json"])
            save(args.out/"reproduction.json",dict(reference=str(bundle),passed=True,rtol=1e-8,atol=1e-10))
            inventory(args.out,mode)
        else:
            files = execute(args.command,read(args.config),args.out,getattr(args,"mode","development"),
                            getattr(args,"reference",None))
    except (ValueError, KeyError, TypeError, csv.Error, OSError, subprocess.SubprocessError) as exc:
        parser.exit(2, f"simpilot: {exc}\n")
    if "trajectories.json" in files:
        for trace in files["trajectories.json"]:
            final = trace["checkpoints"][-1]
            print(args.out, trace["paired_seed"], trace["policy"], final["label_count"],
                  final["validation"]["forest"])
    else:
        print(args.out, files.get("result.json", {}).get("validation", "validated"))


if __name__ == "__main__":
    main()
