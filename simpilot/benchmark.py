"""Run the M12 regression or classification comparison on development data."""
import argparse
from importlib.metadata import version
from pathlib import Path
import platform
from statistics import mean, stdev

from .classification import CLASSIFIERS, CLASS_POLICIES, compare_classes
from .contracts import validate_dataset_contract
from .data import digest, ingest
from .engine import compare, partition
from .policies import resolve_policies, resolve_reference
from .protocol import match
from .reporting import read, save


LEARNERS = ("forest", "linear", "catboost")
COMMON_POLICIES = ("random", "gsx", "igs")


def summarize(traces, learner, metrics):
    results = []
    for policy in dict.fromkeys(t["policy"] for t in traces):
        group = [t for t in traces if t["policy"] == policy]
        for points in zip(*(t["checkpoints"] for t in group), strict=True):
            result = dict(policy=policy, learner=learner, label_count=points[0]["label_count"])
            for metric in metrics:
                values = [p["validation"][learner][metric] for p in points]
                result[metric] = mean(values)
                result[metric + "_seed_sd"] = stdev(values) if len(values) > 1 else None
            results.append(result)
    return results


def run(cfg, out, reference=None):
    classification = cfg["task_type"] in ("binary_classification", "multiclass_classification")
    validate_dataset_contract(cfg, classification=classification)
    if cfg.get("dataset_contract", {}).get("schema_version") == 2:
        raise ValueError("this benchmark requires numeric inputs")
    if classification:
        if not cfg.get("policies"):
            raise ValueError("declare classification policies explicitly")
        variants = resolve_policies(cfg, algorithms=CLASS_POLICIES)
        if {v["strategy"] for v in variants} != {"random", "margin", "entropy"}:
            raise ValueError("configure random, margin and entropy for the classification comparison")
        resolve_reference(cfg, variants)
        learners = CLASSIFIERS
        metrics = ("macro_f1", "log_loss", "brier")
    else:
        if any(isinstance(v, dict) and v.get("strategy") in ("margin", "entropy")
               for v in cfg.get("policies", [])):
            raise ValueError("requires_probabilities: margin and entropy require classifiers")
        variants = [v for v in resolve_policies(cfg) if v["strategy"] in COMMON_POLICIES]
        if {v["strategy"] for v in variants} != set(COMMON_POLICIES):
            raise ValueError("configure random, GSx and iGS for the common-policy comparison")
        learners = LEARNERS
        metrics = ("mae", "rmse")
    if "learners" in cfg:
        requested = cfg["learners"]
        if (not isinstance(requested, list) or not requested or any(m not in learners for m in requested)
                or len(set(requested)) != len(requested)):
            raise ValueError(f"incompatible learner matrix for {cfg['task_type']}: allowed {learners}")
        learners = requested
    order = cfg["class_order"] if classification else None
    rows, groups, manifest = ingest(cfg["dataset"], cfg["columns"], cfg.get("dataset_contract"),
                                    class_order=order)
    parts = partition(groups, cfg["split_seed"], cfg["budget"]["initial"])
    split_hash = digest([manifest["dataset_version"], cfg["columns"], parts])
    development = {k: parts[k] for k in ("pool", "validation")}
    rows = {rid: rows[rid] for ids in development.values() for rid in ids}
    versions = {p: version(p) for p in ("scikit-learn", "numpy", "scipy")}
    if "catboost" in learners:
        versions["catboost"] = version("catboost")
    if reference:
        prior = read(reference / "manifest.json")
        match(split_hash, prior["split_sha256"])
        match(cfg, prior["config"])
        match(parts, read(reference / "split.json"))
        if prior.get("test_status") != "sealed":
            raise ValueError("reference must be a sealed development run")
    out.mkdir(parents=True, exist_ok=False)
    save(out / "manifest.json", dict(config=cfg, policies=variants, learners=learners,
         dataset_version=manifest["dataset_version"], source_sha256=manifest["source_sha256"],
         split_sha256=split_hash, partition_counts={k: len(v) for k, v in parts.items()},
         python=platform.python_version(), packages=versions, evaluation="validation", test_status="sealed",
         acquisition_predictor="checkpoint learner", tuning_trials=0))
    save(out / "split.json", parts)
    summary = []
    histories = {}
    strategies = {v["id"]: v["strategy"] for v in variants}
    for learner in learners:
        if classification:
            traces = compare_classes(rows, development, cfg["budget"], cfg["paired_seeds"],
                                     policies=variants, learner=learner, class_order=order)
            if reference:
                match(read(reference / f"{learner}.json"), traces)
        else:
            traces = compare(rows, development, cfg["budget"], cfg["paired_seeds"],
                             policies=variants, learner=learner)
        if reference and not classification and learner == "forest":
            archived = read(reference / "trajectories.json")
            match([t for t in archived if t["policy"] in strategies], traces)
        for trace in traces:
            # Only model-independent policies share every subsequent acquisition.
            seed, policy = trace["paired_seed"], trace["policy"]
            batches = [event["new_ids"] for event in trace["history"]]
            match(histories.setdefault((seed,), batches[0]), batches[0])
            if strategies[policy] in ("random", "gsx"):
                match(histories.setdefault((seed, policy), batches), batches)
        save(out / f"{learner}.json", traces)
        summary.extend(summarize(traces, learner, metrics))
        print(f"{learner}: saved {len(traces)} validation trajectories", flush=True)
    save(out / "summary.json", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reference", type=Path, help="verify a regression forest bundle or repeat a classification benchmark")
    args = parser.parse_args()
    run(read(args.config), args.out, args.reference)


if __name__ == "__main__":
    main()
