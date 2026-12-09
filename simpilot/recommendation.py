"""Family-balanced policy recommendation for the M12 numeric forest protocol."""
import argparse
import csv
import json
from hashlib import sha256
from pathlib import Path
from statistics import mean

from .reporting import read


SEEDS = (11, 29, 47)
POLICIES = ("random", "forest_disagreement", "disagreement_diversity", "gsx", "igs")
CONTRACT = dict(task="numeric-regression", learner="m12-forest", objective="validation-mae",
                initial=20, batch=10, total=100, unit_cost=True)
FAMILIES = ("friedman", "concrete")


def family_scores(directory):
    index = read(directory / "artifact_manifest.json")
    path = directory / "metrics.csv"
    checksum = sha256(path.read_bytes()).hexdigest()
    if (index["status"], index["mode"], index["files"][path.name]["sha256"]) != (
            "complete", "development", checksum):
        raise ValueError("unverified development metrics")
    cells = {}
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            seed = int(row["seed"])
            if (seed in SEEDS and row["policy"] in POLICIES and
                    (row["labels"], row["split"], row["model"], row["metric"]) ==
                    ("100", "validation", "forest", "mae")):
                key = row["policy"], seed
                if key in cells:
                    raise ValueError("duplicate development cell")
                cells[key] = float(row["value"])
    if len(cells) != len(SEEDS)*len(POLICIES):
        raise ValueError("incomplete paired comparison")
    return dict(metrics_sha256=checksum, mae={p: [cells[p,s] for s in SEEDS] for p in POLICIES})


def freeze(root):
    families = {f: family_scores(root / f"m12-{f}") for f in FAMILIES}
    ranks = {}
    for family, evidence in families.items():
        scores = {p: mean(values) for p, values in evidence["mae"].items()}
        ranks[family] = {p: 1 + sum(v < scores[p] for v in scores.values())
                         + (sum(v == scores[p] for v in scores.values()) - 1)/2 for p in POLICIES}
    overall = {p: mean(r[p] for r in ranks.values()) for p in POLICIES}
    return dict(version="m22-rank-v1", contract=CONTRACT, seeds=SEEDS, families=families,
                family_ranks=ranks, mean_rank=overall)


def recommend(rule, contract, available):
    if rule["version"] != "m22-rank-v1" or contract != CONTRACT or contract != rule["contract"]:
        return dict(policy=None, reason="Outside the verified M12 numeric forest protocol.")
    available = set(available)
    candidates = [p for p in POLICIES if p in available]
    if not candidates:
        return dict(policy=None, reason="No supported policy available.")
    winner = min(candidates, key=lambda p: (rule["mean_rank"][p], p != "random", p))
    return dict(policy=winner, mean_rank=rule["mean_rank"][winner],
                ranks={f: r[winner] for f,r in rule["family_ranks"].items()},
                reason="Lowest mean within-family rank across two development families.",
                uncertainty="Two development families; performance on a new family is uncertain.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rule", type=Path, required=True)
    parser.add_argument("--contract", type=Path, required=True)
    parser.add_argument("--available", nargs="+", choices=POLICIES, default=POLICIES)
    args = parser.parse_args()
    print(json.dumps(recommend(read(args.rule), read(args.contract), args.available), indent=2))
