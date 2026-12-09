"""Periodic heat equation benchmark. Costs count executed point updates."""
import argparse
import json
from pathlib import Path

import numpy as np


SETTINGS = {"low": (16, 64), "high": (32, 256)}
END_TIME = 0.4


def solve(diffusivity, fidelity):
    nodes, steps = SETTINGS[fidelity]
    ratio = diffusivity * END_TIME * nodes**2 / steps
    if not 0 < ratio <= 0.5:
        raise ValueError("outside the stable forward Euler range")
    x = np.arange(nodes) / nodes
    u = np.cos(2*np.pi*x) + 0.5*np.cos(6*np.pi*x)
    updates = 0
    for _ in range(steps):
        u += ratio * (np.roll(u, 1) - 2*u + np.roll(u, -1))
        updates += u.size
    return float(u[0]), updates


def exact(k):
    return np.exp(-4*np.pi**2*k*END_TIME) + 0.5*np.exp(-36*np.pi**2*k*END_TIME)


def next_fine_site(sites, corrections):
    """Choose one coarse site using only corrections observed so far."""
    for endpoint in (sites[0], sites[-1]):
        if endpoint not in corrections:
            return endpoint
    best_score = -1
    chosen = None
    measured = sorted(corrections)
    for left, right in zip(measured, measured[1:]):
        interior = sites[(left < sites) & (sites < right)]
        if not len(interior):
            continue
        score = (right - left) * abs(corrections[right] - corrections[left])
        if score > best_score:
            best_score = score
            chosen = interior[np.argmin(abs(2 * interior - left - right))]
    if chosen is None:
        raise ValueError("no interior coarse site available")
    return chosen


def run(coarse_signal="original"):
    if coarse_signal not in ("original", "biased", "flat"):
        raise ValueError("unknown coarse readout")

    # Use integer design IDs on a common lattice. Odd IDs are evaluation only.
    scale = 2*63*7*3
    def location(ids):
        return 0.02 + 0.18*np.asarray(ids)/scale

    test = np.arange(1, scale, 2)[::17]
    target = np.array([solve(k, "high")[0] for k in location(test)])
    validation = {}
    for fidelity in SETTINGS:
        values = [solve(k, fidelity)[0] for k in location(test)]
        validation[fidelity] = float(np.max(np.abs(values-exact(location(test)))))
    if not (validation["low"] < 0.02 and validation["high"] < 0.01 and validation["high"] < validation["low"]/2):
        raise ValueError("solver validation failed")

    results = {}
    for name, low_count, high_count in [("low", 64, 0), ("high", 0, 8), ("mixed", 32, 4), ("adaptive", 32, 4)]:
        records = []
        designs = {}
        for fidelity, count in [("low", low_count), ("high", high_count)]:
            if not count:
                continue
            ids = 2*np.rint(np.linspace(0, scale/2, count)).astype(int)
            if name == "mixed" and fidelity == "high":
                ids = designs["low"][0][[0, 10, 21, 31]]
            values = []
            corrections = {}
            for i in range(count):
                if name == "adaptive" and fidelity == "high":
                    sites, coarse = designs["low"]
                    ids[i] = next_fine_site(sites, corrections)
                row = ids[i]
                value, cost = solve(location(row), fidelity)
                if fidelity == "low" and coarse_signal == "biased":
                    value += 0.1
                elif fidelity == "low" and coarse_signal == "flat":
                    value = 0.0
                if name == "adaptive" and fidelity == "high":
                    corrections[row] = value - coarse[np.searchsorted(sites, row)]
                records.append(dict(design_id=int(row), fidelity=fidelity, value=value, updates=cost))
                values.append(value)
            designs[fidelity] = ids, np.array(values)
        if name in ("mixed", "adaptive"):
            low, high = designs["low"], designs["high"]
            order = np.argsort(high[0])
            high = high[0][order], high[1][order]
            residual = high[1] - np.interp(high[0], *low)
            prediction = np.interp(test, *low) + np.interp(test, high[0], residual)
        else:
            prediction = np.interp(test, *designs[name])
        cost = sum(r["updates"] for r in records)
        if cost != 65536:
            raise ValueError("unmatched training cost")
        results[name] = dict(updates=cost, mae=float(np.abs(prediction-target).mean()),
                             predictions=prediction.tolist(), observations=records)
    return dict(coarse_signal=coarse_signal, solver="heat-periodic-euler-v1",
                grids=SETTINGS, end_time=END_TIME, temperature_units="dimensionless",
                estimated_updates={k: n*s for k, (n, s) in SETTINGS.items()},
                validation_max_error=validation, evaluation_ids=test.tolist(),
                high_targets=target.tolist(), results=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--coarse-signal", choices=("original", "biased", "flat"), default="original")
    args = parser.parse_args()
    path = args.out
    result = run(args.coarse_signal)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        json.dump(result, stream, indent=2)
    print(result["validation_max_error"])
    print({name: row["mae"] for name, row in result["results"].items()})
