"""M13 paired, validation-only missing-data trial on the M12 Friedman protocol."""
import argparse
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from statistics import mean, stdev
from time import perf_counter

from .data import digest, ingest
from .engine import acquire_random, evaluate, fit_checkpoint, partition, validate_protocol
from .oracle import LabelOracle
from .policies import uniform_random_batch
from .protocol import match
from .reporting import read, save


SOURCE_SHA = "63ce4c3b300b3bc8808a8f5776fdb9ff07cd5b42a45e71a9dd743884e262a846"
SPLIT_SHA = "1491e9708009477e962b32124dddd0647173db9ae0b190ad2ccb9e28e47cd4b2"
FILLS = ("median", "mean")
MASK_SEED = 1301


def mask_inputs(features):
    """The mask has access only to development IDs and input values."""
    result = {}
    for rid, x in features.items():
        masked = int(digest([MASK_SEED, rid, "x1"])[:8], 16) * 10 < 3 * 2**32
        result[rid] = [None if masked else x[0], *x[1:]]
    return result


def target_hash(predictions):
    return digest([(p["row_id"], p["actual"]) for p in predictions])


def run_seed(pool, validation, budget, seed, evaluation_hash):
    oracle = LabelOracle({rid: y for rid, (_, y) in pool.items()})
    initial_seed = int(digest([seed, "initial", 0])[:8], 16)
    initial = uniform_random_batch(pool, budget["initial"], initial_seed)
    known = oracle.reveal(initial, round_index=0, seed=initial_seed)
    checkpoints = []
    types = ["numeric"] * len(next(iter(pool.values()))[0])
    while True:
        rnd = len(checkpoints)
        fit_seed = int(digest([seed, "learner", rnd])[:8], 16)
        training = [(pool[rid][0], known[rid]) for rid in sorted(known)]
        arms = {}
        for fill in FILLS:
            start = perf_counter()
            avg, forest, state = fit_checkpoint(training, fit_seed, types, numeric_fill=fill)
            fitted = perf_counter()
            scores, preds = evaluate(avg, forest, validation, state)
            elapsed = perf_counter() - fitted
            if target_hash(preds) != evaluation_hash:
                raise ValueError("validation row IDs or targets changed")
            errors = {True: [], False: []}
            for p in preds:
                missing = validation[p["row_id"]][0][0] is None
                errors[missing].append(abs(p["forest"] - p["actual"]))
            arms[fill] = dict(metrics=scores["forest"], predictions=preds, preprocessing=state,
                              slice_mae={k: mean(errors[m]) if errors[m] else None
                                         for k, m in (("missing", True), ("observed", False))},
                              fit_seconds=fitted-start, evaluation_seconds=elapsed)
        checkpoints.append(dict(label_count=oracle.label_count, learner_seed=fit_seed, arms=arms))
        remaining = budget["total"] - oracle.label_count
        if not remaining:
            break
        known.update(acquire_random(oracle, min(budget["batch"], remaining),
                                    base_seed=seed, round_index=rnd + 1))
    return dict(seed=seed, history=[asdict(event) for event in oracle.history], checkpoints=checkpoints)


def summarize(traces):
    curve = []
    for points in zip(*(t["checkpoints"] for t in traces), strict=True):
        paired = [p["arms"]["mean"]["metrics"]["mae"] - p["arms"]["median"]["metrics"]["mae"]
                  for p in points]
        arms = {fill: {k: mean(p["arms"][fill]["metrics"][k] for p in points)
                       for k in ("mae", "rmse")} for fill in FILLS}
        curve.append(dict(label_count=points[0]["label_count"], arms=arms, paired_mae=paired,
                          mean_difference=mean(paired), seed_sd=stdev(paired) if len(paired) > 1 else None))
    effects = curve[-1]["paired_mae"]
    status = "no_clear_benefit"
    if all(d < 0 for d in effects):
        status = "supported_in_scope"
    elif all(d > 0 for d in effects):
        status = "harm_observed"
    return dict(seeds=[t["seed"] for t in traces], curve=curve, status=status)


def run(out, reference=None):
    # This first trial derives its only intervention input from a pinned generator.
    # No imported mask, supervised finding, or fitted external artifact enters training.
    cfg = read(Path("examples/m12-friedman.json"))
    if cfg["dataset"]["source"] != "synthetic_friedman1" or cfg["columns"]["features"][0] != "x1":
        raise ValueError("the M13 trial requires the pinned Friedman generator and x1")
    rows, groups, manifest = ingest({**cfg["dataset"], "expected_sha256": SOURCE_SHA}, cfg["columns"])
    budget, seeds = cfg["budget"], cfg["paired_seeds"]
    parts = partition(groups, cfg["split_seed"], budget["initial"])
    split_hash = digest([manifest["dataset_version"], cfg["columns"], parts])
    if split_hash != SPLIT_SHA:
        raise ValueError("historical partition or column roles changed")
    validate_protocol(budget, seeds, len(parts["pool"]))
    features = mask_inputs({rid: rows[rid][0] for k in ("pool", "validation") for rid in parts[k]})
    pool, validation = ({rid: (features[rid], rows[rid][1]) for rid in parts[k]}
                        for k in ("pool", "validation"))
    evaluation_hash = digest([(rid, y) for rid, (_, y) in validation.items()])
    finding = {k: dict(rows=len(parts[k]), missing_x1=sum(features[i][0] is None for i in parts[k]))
               for k in ("pool", "validation")}
    spec = dict(trial_version=1, protocol=cfg, source_sha256=SOURCE_SHA, split_sha256=split_hash,
                parent_dataset=manifest["dataset_version"], development_inputs_sha256=digest(features),
                validation_ids_targets_sha256=evaluation_hash, mask_seed=MASK_SEED,
                mask_rule="first 32 bits of SHA-256([seed, stable ID, x1]) / 2^32 < 0.30",
                finding=finding, visibility="development features only; labels available on reveal",
                task="regression", target=cfg["columns"]["target"], arms=FILLS,
                learner=dict(name="forest", trees=64, max_depth=10, min_samples_leaf=2, n_jobs=1),
                acquisition="shared uniform random history", tuning_trials=0, test_status="sealed",
                primary="mean fill minus median fill in validation MAE at the final budget",
                decision_rule="all negative: supported in scope; all positive: harm; otherwise no clear benefit",
                packages={p: version(p) for p in ("scikit-learn", "numpy", "scipy")})
    if reference:
        match(read(reference / "spec.json"), spec)
        match(read(reference / "split.json"), parts)
    out.mkdir(parents=True, exist_ok=False)
    save(out / "spec.json", spec)
    save(out / "split.json", parts)
    traces = [run_seed(pool, validation, budget, seed, evaluation_hash) for seed in seeds]
    summary = summarize(traces)
    if reference:
        match(read(reference / "trajectories.json"), traces)
        match(read(reference / "result.json"), summary)
    save(out / "trajectories.json", traces)
    save(out / "result.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reference", type=Path, help="verify a previous completed trial")
    args = parser.parse_args()
    result = run(args.out, args.reference)
    print(result["status"], result["curve"][-1])


if __name__ == "__main__":
    main()
