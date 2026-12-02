"""Export measured M10 development curves and batch diagnostics, one row per seed and budget."""
import argparse
import csv
from pathlib import Path

import numpy as np

from simpilot.data import ingest
from simpilot.policies import standardize
from simpilot.reporting import read


def summarize(bundle):
    manifest = read(bundle / "manifest.json")
    if manifest["test_status"] != "sealed" or manifest["evaluation_mode"] != "development":
        raise ValueError("expected a sealed development bundle")
    cfg = manifest["config"]
    rows, groups, metadata = ingest(cfg["dataset"], cfg["columns"])
    if metadata["dataset_version"] != manifest["dataset_version"]:
        raise ValueError("source version mismatch")
    traces = read(bundle / "trajectories.json")
    hybrids = {t["paired_seed"]: t for t in traces if t["policy"] == "disagreement_diversity"}
    for trace in traces:
        seed = trace["paired_seed"]
        hybrid = hybrids[seed]
        geometry = hybrid["geometry"]
        known = []
        if trace["history"][0]["new_ids"] != hybrid["history"][0]["new_ids"]:
            raise ValueError("initial labeled sets differ")
        for event, point, comparator in zip(trace["history"], trace["checkpoints"],
                                            hybrid["checkpoints"], strict=True):
            ids = event["new_ids"]
            if point["label_count"] != comparator["label_count"]:
                raise ValueError("unmatched label counts")
            loss = point["validation"]["forest"]
            record = dict(seed=seed, policy=trace["policy"], labels=point["label_count"],
                          mae=loss["mae"], rmse=loss["rmse"],
                          mae_minus_hybrid=loss["mae"] - comparator["validation"]["forest"]["mae"],
                          selection_seconds=point["selection_seconds"], fit_seconds=point["fit_seconds"],
                          within_batch_nn=None, nearest_previous=None, distinct_groups=None)
            if known:
                x = standardize([rows[i][0] for i in ids], geometry)
                previous = standardize([rows[i][0] for i in known], geometry)
                if len(ids) > 1:
                    distances = np.linalg.norm(x[:, None] - x[None, :], axis=2)
                    np.fill_diagonal(distances, np.inf)
                    record["within_batch_nn"] = distances.min(axis=1).mean()
                record["nearest_previous"] = np.linalg.norm(x[:, None] - previous, axis=2).min(axis=1).mean()
                record["distinct_groups"] = len({groups[i] for i in ids})
            yield record
            known.extend(ids)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("csv", type=Path)
    args = parser.parse_args()
    records = list(summarize(args.bundle))
    with args.csv.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
