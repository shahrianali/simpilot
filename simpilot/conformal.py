"""M14 split-conformal intervals for the Friedman validation experiment."""
import argparse
from dataclasses import asdict
from importlib.metadata import version
import math
from pathlib import Path
from statistics import mean

from .data import digest, ingest
from .engine import acquire_random, fit, partition, validate_protocol
from .oracle import LabelOracle
from .policies import uniform_random_batch
from .protocol import match
from .reporting import read, save


CALIBRATION_SIZE = 100
CALIBRATION_SEED = 1401


def calibration_radius(scores):
    """Return the one-based 90% conformal rank and radius; None means unbounded."""
    if not scores or any(not math.isfinite(s) or s < 0 for s in scores):
        raise ValueError("calibration requires nonempty, finite absolute residuals")
    rank = (9 * (len(scores) + 1) + 9) // 10
    radius = sorted(scores)[rank - 1] if rank <= len(scores) else None
    return rank, radius


def train(pool, budget, seed):
    validate_protocol(budget, [seed], len(pool))
    oracle = LabelOracle({rid: y for rid, (_, y) in pool.items()})
    initial_seed = int(digest([seed, "initial", 0])[:8], 16)
    initial = uniform_random_batch(pool, budget["initial"], initial_seed)
    labels = oracle.reveal(initial, round_index=0, seed=initial_seed)
    rnd = 0
    while oracle.label_count < budget["total"]:
        rnd += 1
        size = min(budget["batch"], budget["total"] - oracle.label_count)
        labels.update(acquire_random(oracle, size, base_seed=seed, round_index=rnd))
    fit_seed = int(digest([seed, "learner", rnd])[:8], 16)
    _, model = fit([(pool[rid][0], labels[rid]) for rid in sorted(labels)], fit_seed)
    return model, [asdict(event) for event in oracle.history]


def summarize_intervals(intervals):
    count = len(intervals)
    hits = sum(row["covered"] for row in intervals)
    widths = [r["upper"] - r["lower"] for r in intervals if r["lower"] is not None]
    return dict(count=count, covered=hits, coverage=hits / count if count else None,
                mean_width=mean(widths) if count and len(widths) == count else None)


def predict_intervals(model, validation, radius):
    predictions = model.predict([x for x, _ in validation.values()])
    intervals = []
    for (rid, (x, y)), p in zip(validation.items(), predictions, strict=True):
        center = float(p)
        lo = None if radius is None else center - radius
        hi = None if radius is None else center + radius
        intervals.append(dict(row_id=rid, actual=y, prediction=center, lower=lo, upper=hi,
                              covered=radius is None or lo <= y <= hi,
                              slice="x1_low" if x[0] < 0.5 else "x1_high"))
    return intervals


def evaluate_intervals(model, calibration, validation):
    predicted = model.predict([x for x, _ in calibration.values()])
    residuals = [dict(row_id=rid, actual=y, prediction=float(p), score=abs(y - float(p)))
                 for (rid, (_, y)), p in zip(calibration.items(), predicted, strict=True)]
    rank, radius = calibration_radius([r["score"] for r in residuals])

    intervals = predict_intervals(model, validation, radius)
    by_slice = {key: summarize_intervals([r for r in intervals if r["slice"] == key])
                for key in ("x1_low", "x1_high")}
    return dict(rank=rank, radius=radius, unbounded=radius is None,
                calibration=residuals, intervals=intervals,
                validation=summarize_intervals(intervals), by_slice=by_slice)


def run(out, reference=None):
    cfg = read(Path("examples/m12-friedman.json"))
    if cfg["dataset"]["source"] != "synthetic_friedman1" or cfg["columns"]["features"][0] != "x1":
        raise ValueError("this protocol requires synthetic Friedman with x1 as the first feature")
    rows, groups, manifest = ingest(cfg["dataset"], cfg["columns"])
    budget, seeds = cfg["budget"], cfg["paired_seeds"]
    parts = partition(groups, cfg["split_seed"], budget["initial"])
    historical_split = digest([manifest["dataset_version"], cfg["columns"], parts])
    if len(set(groups.values())) != len(rows):
        raise ValueError("row-level calibration requires distinct Friedman input groups")
    cal_ids = uniform_random_batch(parts["pool"], CALIBRATION_SIZE, CALIBRATION_SEED)
    excluded = set(cal_ids)
    parts["pool"] = [rid for rid in parts["pool"] if rid not in excluded]
    parts["calibration"] = cal_ids
    validate_protocol(budget, seeds, len(parts["pool"]))
    pool, calibration, validation = ({rid: rows[rid] for rid in parts[key]}
                                    for key in ("pool", "calibration", "validation"))
    spec = dict(protocol_version=1, method="split conformal, absolute residual, inclusive endpoints",
                nominal_coverage=0.9, calibration_seed=CALIBRATION_SEED, source=cfg["dataset"],
                source_sha256=manifest["source_sha256"], columns=cfg["columns"],
                historical_split_sha256=historical_split, split_seed=cfg["split_seed"],
                training_budget=budget, training_policy="uniform random", calibration_labels=len(calibration),
                supervision_per_run=budget["total"] + len(calibration), evaluation_labels=len(validation),
                evaluation="validation", fit="final-budget random forest", paired_seeds=seeds,
                slice_rule="x1 below 0.5 versus x1 at least 0.5", test_status="sealed",
                packages={p: version(p) for p in ("scikit-learn", "numpy", "scipy")})
    if reference:
        match(read(reference / "spec.json"), spec)
        match(read(reference / "split.json"), parts)
    out.mkdir(parents=True, exist_ok=False)
    save(out / "spec.json", spec)
    save(out / "split.json", parts)
    runs = []
    for seed in seeds:
        model, history = train(pool, budget, seed)
        result = evaluate_intervals(model, calibration, validation)
        runs.append(dict(seed=seed, learner=model.get_params(), history=history, **result))
    summary = summarize_intervals([r for trial in runs for r in trial["intervals"]])
    summary["unique_validation_rows"] = len(validation)
    summary["per_seed"] = [dict(seed=t["seed"], **t["validation"]) for t in runs]
    if reference:
        match(read(reference / "runs.json"), runs)
        match(read(reference / "summary.json"), summary)
    save(out / "runs.json", runs)
    save(out / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reference", type=Path, help="verify a previous run")
    args = parser.parse_args()
    print(run(args.out, args.reference))


if __name__ == "__main__":
    main()
