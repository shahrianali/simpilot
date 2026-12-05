"""Confirm frozen M14 intervals on fresh ordinary and high-x1 Friedman populations."""
import argparse
from itertools import islice
from pathlib import Path

from .conformal import evaluate_intervals, predict_intervals, summarize_intervals, train
from .data import ingest
from .protocol import match
from .reporting import checksum, read, save


def run(reference, out):
    spec = read(reference / "spec.json")
    if spec["source"]["source"] != "synthetic_friedman1" or spec["nominal_coverage"] != .9:
        raise ValueError("requires the M14 90% Friedman reference")
    split = read(reference / "split.json")
    original, _, manifest = ingest(spec["source"], spec["columns"])
    match(manifest["source_sha256"], spec["source_sha256"])
    pool, cal, val = ({i: original[i] for i in split[k]} for k in ("pool", "calibration", "validation"))

    datasets = {}
    sources = {}
    for name, seed, size in (("fresh", 14021, 500), ("shifted", 14022, 5000)):
        source = dict(spec["source"], generation_seed=seed, n_samples=size)
        rows, _, info = ingest(source, spec["columns"])
        if name == "shifted":
            rows = dict(islice(((i, row) for i, row in rows.items() if row[0][0] >= .8), 500))
        if len(rows) != 500:
            raise ValueError("insufficient evaluation examples")
        datasets[name] = rows
        sources[name] = dict(source=source, sha256=info["source_sha256"])

    archived = read(reference / "runs.json")
    match(spec["paired_seeds"], [t["seed"] for t in archived])
    trials = []
    for old in archived:
        model, history = train(pool, spec["training_budget"], old["seed"])
        match(old["history"], history)
        match(old["learner"], model.get_params())
        reproduced = evaluate_intervals(model, cal, val)
        for key in reproduced:
            match(old[key], reproduced[key])
        intervals = {name: predict_intervals(model, rows, old["radius"]) for name, rows in datasets.items()}
        trials.append(dict(seed=old["seed"], radius=old["radius"], intervals=intervals,
                           results={k: summarize_intervals(v) for k, v in intervals.items()}))
    summary = {k: summarize_intervals([r for t in trials for r in t["intervals"][k]]) for k in datasets}
    out.mkdir(parents=True, exist_ok=False)
    save(out / "protocol.json", dict(sources=sources, reference_runs_sha256=checksum(reference / "runs.json"),
         unique_rows_per_population=500, shift="first 500 rows with x1 >= 0.8", reference_spec=spec))
    save(out / "runs.json", trials)
    save(out / "summary.json", summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(run(args.reference, args.out))
