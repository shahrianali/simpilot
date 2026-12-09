"""Summarize saved one-day bike forecasts by the target day's source season."""
import argparse
import csv
from datetime import date, timedelta
from hashlib import sha256
import io
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import mean


def summarize(saved, raw):
    if saved["protocol"] != "daily-bike-v1" or sha256(raw).hexdigest() != saved["source_sha256"]:
        raise ValueError("forecast protocol or dataset hash mismatch")
    days = {}
    for row in csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))):
        day = date.fromisoformat(row["dteday"])
        if day in days or row["season"] not in ("1", "2", "3", "4"):
            raise ValueError("duplicate date or unknown source season")
        days[day] = (row["season"], int(row["cnt"]))

    end = date.fromisoformat(saved["train_end"])
    expected = sorted(day for day in days if day > end)
    predictions = saved["predictions"]
    if not expected or [p["day"] for p in predictions] != [d.isoformat() for d in expected]:
        raise ValueError("forecast dates must cover the validation period exactly once")
    groups = {}
    for day, point in zip(expected, predictions):
        season, actual = days[day]
        if (point["origin"] != (day-timedelta(days=1)).isoformat() or actual != point["actual"]
                or days[day-timedelta(days=7)][1] != point["weekly"] or not isfinite(point["linear"])):
            raise ValueError("invalid forecast alignment or value")
        groups.setdefault(season, []).append((abs(point["weekly"]-actual), abs(point["linear"]-actual)))

    stats = {}
    for season, errors in sorted(groups.items()):
        weekly, linear = zip(*errors)
        stats[season] = dict(days=len(errors), weekly_mae=mean(weekly), linear_mae=mean(linear),
                             weekly_wins=sum(w < l for w, l in errors),
                             linear_wins=sum(l < w for w, l in errors),
                             ties=sum(l == w for w, l in errors))
    for model in ("weekly", "linear"):
        pooled = sum(g["days"] * g[model+"_mae"] for g in stats.values()) / len(expected)
        if not isclose(pooled, saved["mae"][model], abs_tol=1e-10):
            raise ValueError("seasonal errors disagree with saved annual MAE")
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--forecast", type=Path, required=True)
    parser.add_argument("--csv", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(summarize(json.loads(args.forecast.read_text()), args.csv.read_bytes()), indent=2))
