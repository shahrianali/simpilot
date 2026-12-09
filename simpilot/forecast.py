"""One-day-ahead, rolling-origin forecasts of daily bike rental counts."""
import argparse
import csv
from datetime import date, timedelta
from hashlib import sha256
import io
import json
from pathlib import Path

import numpy as np


LAGS = (1, 7, 14)
TRAIN_DAYS = 365


def evaluate(raw):
    dates, counts = [], []
    for row in csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))):
        day = date.fromisoformat(row["dteday"])
        if dates and day != dates[-1] + timedelta(days=1):
            raise ValueError("expected consecutive daily records in order")
        value = int(row["cnt"])
        if value < 0:
            raise ValueError("expected nonnegative rental counts")
        dates.append(day)
        counts.append(value)
    if len(counts) <= TRAIN_DAYS:
        raise ValueError("need a full training year and subsequent validation days")

    def features(i):
        return [1, *(counts[i-lag] for lag in LAGS)]
    train = range(max(LAGS), TRAIN_DAYS)
    coef = np.linalg.lstsq([features(i) for i in train], counts[max(LAGS):TRAIN_DAYS], rcond=None)[0]
    predictions = []
    for i in range(TRAIN_DAYS, len(counts)):
        predictions.append(dict(origin=str(dates[i-1]), day=str(dates[i]), actual=counts[i],
                                weekly=counts[i-7], linear=max(0., float(coef @ features(i)))))
    mae = {model: float(np.mean([abs(r[model]-r["actual"]) for r in predictions]))
           for model in ("weekly", "linear")}
    return dict(protocol="daily-bike-v1", source_sha256=sha256(raw).hexdigest(),
                train_end=str(dates[TRAIN_DAYS-1]), training_examples=len(train),
                horizon_days=1, lags=LAGS, coefficients=coef.tolist(), predictions=predictions, mae=mae)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = evaluate(args.csv.read_bytes())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as stream:
        json.dump(result, stream, indent=2)
    print(result["train_end"], len(result["predictions"]), result["mae"])
