"""Frozen M17 synthetic confirmation matrix. Run from the repository root."""
import argparse
from pathlib import Path
from statistics import mean

from .replication import BUDGET, REGIMES, SCHEDULES, SEEDS, trajectory
from .reporting import save


def run(out):
    out.mkdir(parents=True, exist_ok=False)
    development = [trajectory("quadratic", r, s, p) for r in ("noisy", "quiet")
                   for s in SEEDS for p in SCHEDULES]
    fixed = {r: min(SCHEDULES, key=lambda p: mean(t["mae"] for t in development
             if t["policy"] == p and t["regime"] == r)) for r in ("noisy", "quiet")}
    policies = ["random", "coverage", "uncertainty", "uncertainty_cost", "forest_disagreement",
                "gp_imspe", "adaptive", "no_cost", "new_gain", "flat_noise", "local_gain"]
    seeds = [13, 37, 59]
    families = ["kink", "bump"]
    save(out / "protocol.json", dict(fixed=fixed, seeds=seeds, policies=policies,
         families=families, regimes=REGIMES, budget=BUDGET, target_mae=.25,
         integration_costs=[12, 60], development=development))
    summary = []
    for family in families:
        for regime in REGIMES:
            trials = []
            for policy in [*policies, fixed["quiet" if regime == "quiet" else "noisy"]]:
                runs = [trajectory(family, regime, s, policy, diagnostics=True) for s in seeds]
                if any(t["events"][-1]["spent"] != BUDGET for t in runs):
                    raise ValueError("unmatched final cost")
                trials.extend(runs)
                stats = {k: mean(t[k] for t in runs) for k in
                         ("mae", "fresh_mae", "curve_mean", "repeats", "unique", "query_seconds")}
                summary.append(dict(family=family, regime=regime, policy=policy,
                                    target_costs=[t["first_target_cost"] for t in runs], **stats))
            save(out / f"{family}-{regime}.json", trials)
    save(out / "summary.json", summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    stats = run(parser.parse_args().out)
    print(f"Completed {len(stats)} policy comparisons.")
