"""M17 synthetic new-versus-repeat pilot; budget and response units are simulated."""
import argparse
from time import perf_counter
from pathlib import Path
from statistics import mean

import numpy as np

from .engine import fit
from .policies import forest_disagreement_batch
from .reporting import save


SEEDS = (11, 29, 47)
BUDGET = 60
SCHEDULES = {"fixed_25": 4, "fixed_50": 2}


FAMILIES = ("quadratic", "wave", "kink", "bump")
REGIMES = ("noisy", "quiet", "uniform", "wrong_noise", "correlated")


def response(x, family):
    if family == "kink":
        return 3 * np.abs(x - .37) + .4 * x
    if family == "bump":
        return x + 2.5 * np.exp(-((x - .83) / .055)**2)
    if family == "quadratic":
        return 2 * x + 3 * x ** 2
    if family == "wave":
        return 2 * np.sin(2 * np.pi * x) + x
    raise ValueError("unknown function family")


def basis(x):
    return np.column_stack((np.ones_like(x), x, x*x, np.sin(2*np.pi*x), np.cos(2*np.pi*x)))


def measurement(seed, family, regime, row, replicate, x, sd):
    # Independent generator for each addressed observation; shared across policies.
    key = [seed, FAMILIES.index(family), REGIMES.index(regime), row, replicate]
    shock = np.random.default_rng(key).normal()
    if regime == "correlated":
        site = np.random.default_rng([*key[:-1], 0]).normal()
        shock = np.sqrt(.8) * site + np.sqrt(.2) * shock
    return float(response(x, family) + sd * shock)


def choose(policy, rng, x, counts, sd, costs, phi, covariance, remaining, step):
    seen = counts > 0
    eligible = costs <= remaining
    new = eligible & ~seen
    # Keep one unit-cost new site for the last unit if spending it now would
    # leave an odd balance payable only in two-unit new actions.
    cheap = new & (costs == 1)
    if cheap.sum() == 1 and remaining % 2 == 0 and policy not in SCHEDULES:
        new = new & ~cheap
    variance = np.einsum("ij,ij->i", phi @ covariance, phi)
    projected = phi @ covariance @ (phi.T @ phi / len(phi))
    reduction = np.einsum("ij,ij->i", projected, phi @ covariance) / (sd**2 + variance)
    score = reduction / costs
    if policy == "no_cost":
        score = reduction
    if policy == "local_gain":
        score = variance**2 / (sd**2 + variance) / costs
    if policy in ("adaptive", "no_cost", "local_gain", "flat_noise"):
        mask = eligible
    elif policy in SCHEDULES and (step % SCHEDULES[policy] == 0 or not new.any()):
        mask = eligible & seen
    else:
        mask = new
        if policy == "random":
            score = rng.random(len(x))
        elif policy == "coverage":
            score = np.min(np.abs(x[:, None] - x[seen]), axis=1)
        elif policy == "uncertainty":
            score = variance
        elif policy == "uncertainty_cost":
            score = variance / costs
    if not mask.any():
        return None
    row = int(np.argmax(np.where(mask, score, -np.inf)))
    return row, float(score[row])


def gp_update(covariance, row, noise_variance):
    """Condition the latent GP on one independent noisy observation."""
    column = covariance[:, row]
    return covariance - np.outer(column, column) / (column[row] + noise_variance)


def imspe_choice(covariance, sd, eligible):
    # One-step IMSPE reduction averaged over the uniform finite design space.
    scores = np.mean(covariance**2, axis=0) / (covariance.diagonal() + sd**2)
    row = int(np.argmax(np.where(eligible, scores, -np.inf)))
    return row, float(scores[row])


def trajectory(family, regime, seed, policy, *, diagnostics=False):
    x = np.linspace(0, 1, 101)
    phi = basis(x)
    sd = np.where(x < .65, .25, 1.5)
    if regime in ("quiet", "uniform"):
        sd = np.full(len(x), .001 if regime == "quiet" else .75)
    actual_sd = np.where(x < .65, 1.5, .25) if regime == "wrong_noise" else sd
    selection_sd = np.full(len(x), np.sqrt(np.mean(sd**2))) if policy == "flat_noise" else sd
    selection_precision = np.eye(phi.shape[1])
    # Alternating site setup costs allow new-only policies to spend the final unit.
    new_cost = 1 + (np.arange(len(x)) % 2) if regime != "quiet" else np.ones(len(x), dtype=int)
    rng = np.random.default_rng(seed)
    initial = rng.choice(len(x), 6, replace=False).tolist()
    counts = np.zeros(len(x), dtype=int)
    precision = np.eye(phi.shape[1])
    rhs = np.zeros(phi.shape[1])
    grid = (np.arange(200) + .5) / 200
    eval_basis = basis(grid)
    truth = response(grid, family)
    gp = np.exp(-0.5 * ((x[:, None] - x) / .2)**2) if policy == "gp_imspe" else None
    training = []
    evaluation_sd = actual_sd[np.clip(np.searchsorted(x, grid, side="right")-1, 0, len(x)-1)]
    noise_rng = np.random.default_rng([seed, FAMILIES.index(family), REGIMES.index(regime), 17017])
    fresh = truth + evaluation_sd * noise_rng.normal(size=len(grid))
    seconds = 0.
    spent = 0
    events = []
    while spent < BUDGET:
        start = perf_counter()
        costs = np.where(counts, 1, new_cost)
        if len(events) < len(initial):
            row, score = initial[len(events)], None
        elif policy == "gp_imspe":
            row, score = imspe_choice(gp, sd, costs <= BUDGET - spent)
        elif policy == "forest_disagreement":
            eligible = np.flatnonzero((counts == 0) & (costs <= BUDGET - spent))
            cheap = eligible[costs[eligible] == 1]
            if len(cheap) == 1 and (BUDGET - spent) % 2 == 0:
                eligible = eligible[eligible != cheap[0]]
            if not len(eligible):
                break
            _, forest = fit(training, seed)
            scores = forest_disagreement_batch({int(i): [x[i]] for i in eligible}, forest, 1)
            row, score = next(iter(scores.items()))
        else:
            choice = choose(policy, rng, x, counts, selection_sd, costs, phi, np.linalg.inv(selection_precision),
                            BUDGET - spent, len(events) - len(initial) + 1)
            if choice is None:
                break
            row, score = choice
        seconds += perf_counter() - start
        replicate = int(counts[row]) + 1
        value = measurement(seed, family, regime, row, replicate, x[row], actual_sd[row])
        if gp is not None:
            gp = gp_update(gp, row, sd[row]**2)
        if policy == "forest_disagreement":
            training.append(([x[row]], value))
        counts[row] = replicate
        cost = int(costs[row])
        spent += cost
        precision += np.outer(phi[row], phi[row]) / sd[row]**2
        selection_precision += np.outer(phi[row], phi[row]) / selection_sd[row]**2
        rhs += phi[row] * value / sd[row]**2
        prediction = eval_basis @ np.linalg.solve(precision, rhs)
        events.append(dict(row=row, replicate=replicate, value=value, cost=cost, spent=spent,
                           score=score, mae=float(np.abs(prediction-truth).mean())))
        if diagnostics:
            events[-1]["fresh_mae"] = float(np.abs(prediction-fresh).mean())
    result = dict(seed=seed, policy=policy, family=family, regime=regime, events=events,
                repeats=len(events)-int(np.count_nonzero(counts)), mae=events[-1]["mae"])
    if diagnostics:
        curve = [next(e["mae"] for e in reversed(events) if e["spent"] <= c) for c in range(12, BUDGET+1)]
        result.update(curve_mean=mean(curve), unique=int(np.count_nonzero(counts)),
                      first_target_cost=next((e["spent"] for e in events if e["mae"] <= .25), None),
                      query_seconds=seconds, fresh_mae=events[-1]["fresh_mae"])
    return result


def run(out):
    out.mkdir(parents=True, exist_ok=False)
    trials = []
    summary = {}
    for regime in ("noisy", "quiet"):
        development = [trajectory("quadratic", regime, s, p) for p in SCHEDULES for s in SEEDS]
        trials.extend(development)
        fixed = min(SCHEDULES, key=lambda p: mean(t["mae"] for t in development if t["policy"] == p))
        summary[regime] = {}
        for policy in ("random", "coverage", "uncertainty", "uncertainty_cost", fixed, "adaptive",
                       "forest_disagreement", "gp_imspe"):
            runs = [trajectory("wave", regime, s, policy) for s in SEEDS]
            trials.extend(runs)
            summary[regime][policy] = dict(mae=mean(t["mae"] for t in runs),
                                           repeats=mean(t["repeats"] for t in runs))
    if any(t["events"][-1]["spent"] != BUDGET for t in trials):
        raise ValueError("incomplete matched-cost comparison")
    save(out / "trials.json", trials)
    save(out / "summary.json", summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    print(run(parser.parse_args().out))
