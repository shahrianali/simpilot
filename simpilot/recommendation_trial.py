"""Confirm a frozen M22 recommendation on two unseen engineering families."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean

from .data import ingest
from .engine import compare, partition
from .recommendation import CONTRACT, POLICIES, SEEDS, recommend
from .reporting import checksum, read, save


SOURCES = {
    "airfoil": ("airfoil+self+noise/airfoil_self_noise.dat", 5, 0,
                "74c75fd71783f1e6b71f8a622b993dc592897a97cd689c5090a07147a1b097b3"),
    "yacht": ("yacht+hydrodynamics/yacht_hydrodynamics.data", 6, 5,
              "00dfecc0fc01ddd4c90b558a3ac11b246df8ebcfea130724223475a9a67f0ea1"),
}


def prepare(source, path, width, swept):
    features = [f"x{i+1}" for i in range(width)]
    with path.open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow([*features, "target", "setup"])
        for line in source.read_text().splitlines():
            if not line.strip():
                continue
            fields = line.split()
            if len(fields) != width + 1:
                raise ValueError("unexpected source width")
            setup = [float(v) for i,v in enumerate(fields[:-1]) if i != swept]
            writer.writerow([*fields, json.dumps(setup)])
    return ingest(dict(source="csv", path=str(path)),
                  dict(features=features, target="target", group="setup"))


def run(rule_path, datasets, out):
    rule = read(rule_path)
    decision = recommend(rule, CONTRACT, POLICIES)
    if decision["policy"] is None:
        raise ValueError(decision["reason"])
    out.mkdir(parents=True, exist_ok=False)
    save(out/"decision.json", dict(rule_sha256=checksum(rule_path), **decision))
    policies = [dict(id=p, strategy=p, version=1, parameters={"shortlist_multiplier": 5}
                     if p == "disagreement_diversity" else {}) for p in POLICIES]
    summary = {}
    for family, (filename, width, swept, expected_hash) in SOURCES.items():
        source = datasets / filename
        if checksum(source) != expected_hash:
            raise ValueError(f"{family} source hash mismatch")
        rows, groups, _ = prepare(source, out/f"{family}.csv", width, swept)
        parts = partition(groups, 4101, CONTRACT["initial"])
        budget = {k: CONTRACT[k] for k in ("initial", "batch", "total")}
        traces = compare(rows, parts, budget, list(SEEDS), policies=policies)
        scores = {p: [] for p in POLICIES}
        records = []
        for t in traces:
            last = t["checkpoints"][-1]
            ids = [rid for event in t["history"] for rid in event["new_ids"]]
            if len(ids) != 100 or len(set(ids)) != 100 or not set(ids).issubset(parts["pool"]):
                raise ValueError("invalid training budget or role")
            scores[t["policy"]].append(last["validation"]["forest"]["mae"])
            records.append(dict(seed=t["paired_seed"], policy=t["policy"], training_ids=ids,
                                predictions=last["predictions"]))
        save(out/f"{family}-validation.json", dict(split=parts, records=records))
        means = {p: mean(v) for p,v in scores.items()}
        selected = decision["policy"]
        summary[family] = dict(source_sha256=expected_hash, split_sizes={k:len(v) for k,v in parts.items()},
                               mae=scores, mean_mae=means, selected=selected, best=min(means, key=means.get),
                               excess_over_best=means[selected]-min(means.values()),
                               paired_vs_random=[a-b for a,b in zip(scores[selected],scores["random"])])
    save(out/"summary.json", summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rule", type=Path, default=Path("docs/v2/m22-rule.json"))
    parser.add_argument("--datasets", type=Path, default=Path("datasets"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    for name, result in run(args.rule, args.datasets, args.out).items():
        print(name, result["selected"], result["mean_mae"])
