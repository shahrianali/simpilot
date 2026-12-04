from dataclasses import asdict
import math
import random
from time import perf_counter

import numpy as np
from sklearn.ensemble import RandomForestRegressor

from .data import digest
from .oracle import LabelOracle
from .preprocessing import encode, fit_preprocessing
from .policies import ALGORITHMS, resolve_policies, select_disagreement, select_random


def partition(groups, seed, initial):
    keys = sorted(set(groups.values()))
    random.Random(seed).shuffle(keys)
    n_test = math.ceil(len(keys) * .15)
    n_val = math.ceil((len(keys) - n_test) * (.15 / .85))
    test, validation = set(keys[:n_test]), set(keys[n_test:n_test+n_val])
    parts = {"test": [], "validation": [], "pool": []}
    for rid, key in groups.items():
        name = "test" if key in test else "validation" if key in validation else "pool"
        parts[name].append(rid)
    if min(len(parts[k]) for k in ("test", "validation")) < 20:
        raise ValueError("group-preserving split needs at least 20 validation and 20 test rows")
    if type(initial) is not int or not 2 <= initial <= len(parts["pool"]):
        raise ValueError("initial label count must be an integer from 2 through pool size")
    return parts


def acquire_random(oracle, batch_size, *, base_seed, round_index):
    """Run one random acquisition and record its sampling seed in the ledger."""
    variant = {"id": "random", "version": 1, "parameters": {}}
    ids, seed, scores, _ = select_random(variant, oracle.remaining_ids, None, batch_size,
                                      base_seed, round_index)
    return oracle.reveal(ids, round_index=round_index, seed=seed, scores=scores)


def acquire_disagreement(oracle, pool_features, forest, batch_size, *, round_index):
    """Score only this trajectory's remaining inputs, then reveal one ranked batch."""
    candidates = {rid: pool_features[rid] for rid in oracle.remaining_ids}
    ids, seed, scores, _ = select_disagreement(None, candidates, forest, batch_size, None, round_index)
    return oracle.reveal(ids, round_index=round_index, seed=seed, scores=scores)


def fit(revealed, seed, learner="forest"):
    x, y = zip(*revealed)
    if learner == "forest":
        model = RandomForestRegressor(n_estimators=64, max_depth=10, min_samples_leaf=2,
                                      n_jobs=1, random_state=seed)
    elif learner == "linear":
        from sklearn.linear_model import LinearRegression
        model = LinearRegression(n_jobs=1)
    elif learner == "catboost":
        from catboost import CatBoostRegressor
        model = CatBoostRegressor(iterations=64, depth=6, learning_rate=0.1, loss_function="RMSE",
                                  random_seed=seed, thread_count=1, task_type="CPU",
                                  verbose=False, allow_writing_files=False)
    else:
        raise ValueError(f"unknown regression learner: {learner}")
    return float(np.mean(y)), model.fit(list(x), list(y))


def fit_checkpoint(revealed, seed, types, learner="forest", *, numeric_fill="median"):
    state = None
    if types is not None:
        x, y = zip(*revealed)
        state = fit_preprocessing(x, types, numeric_fill=numeric_fill)
        revealed = list(zip(encode(x, state), y))
    mean, model = fit(revealed, seed, learner)
    return mean, model, state


def baseline(rows, parts, initial, base_seed, types=None):
    seeds = {purpose: int(digest([base_seed, purpose, 0])[:8], 16)
             for purpose in ("initial", "learner")}
    ids = random.Random(seeds["initial"]).sample(parts["pool"], initial)
    oracle = LabelOracle({i: rows[i][1] for i in parts["pool"]})
    labels = oracle.reveal(ids, round_index=0, seed=seeds["initial"])
    mean, forest, state = fit_checkpoint([(rows[i][0], labels[i]) for i in ids], seeds["learner"], types)
    metrics, predictions = evaluate(mean, forest, {i: rows[i] for i in parts["validation"]}, state)
    result = dict(initial_ids=ids, reveal_history=[asdict(event) for event in oracle.history],
                seeds=seeds, forest=forest.get_params(), validation=metrics)
    if state is not None:
        result["preprocessing"] = state
    return result, predictions


def evaluate(mean, model, validation, state=None, learner="forest"):
    val = list(validation)
    x, actual = zip(*validation.values())
    predictions = {"mean": np.full(len(val), mean), learner: model.predict(encode(list(x), state))}
    metrics = {}
    for name, pred in predictions.items():
        err = pred - actual
        metrics[name] = dict(mae=float(np.abs(err).mean()), rmse=float(np.sqrt((err**2).mean())))
    return metrics, [
        {"row_id": i, "actual": y, "mean": m, learner: prediction}
        for i, y, m, prediction in zip(val, actual, predictions["mean"], predictions[learner])]


def validate_protocol(budget, seeds, pool_size):
    initial, batch, total = (budget[k] for k in ("initial", "batch", "total"))
    if any(type(n) is not int for n in (initial, batch, total)):
        raise ValueError("budget counts must be integers")
    if not 2 <= initial <= total <= pool_size or batch < 1:
        raise ValueError("require 2 <= initial <= total <= pool size and batch >= 1")
    if (total - initial + batch - 1) // batch > 50:
        raise ValueError("at most 50 acquisition rounds")
    if (not isinstance(seeds, list) or not seeds or any(type(s) is not int for s in seeds)
            or len(set(seeds)) != len(seeds)):
        raise ValueError("paired_seeds must be a nonempty list of unique integers")


def compare(rows, parts, budget, seeds, on_checkpoint=None, *, policies=None, types=None, learner="forest"):
    """Run paired development trajectories on one fixed split."""
    variants = resolve_policies({} if policies is None else {"policies": policies})
    if learner not in ("forest", "linear", "catboost"):
        raise ValueError(f"unknown regression learner: {learner}")
    if learner != "forest" and any(ALGORITHMS[v["strategy"], v["version"]].requires_tree_predictions
                                   for v in variants):
        raise ValueError("tree disagreement policies require the random forest learner")
    if learner == "catboost" and types is not None:
        raise ValueError("the CatBoost benchmark currently supports the numeric contract only")
    pool = sorted(parts["pool"])
    validate_protocol(budget, seeds, len(pool))
    features = {i: rows[i][0] for i in pool}
    targets = {i: rows[i][1] for i in pool}
    validation = {i: rows[i] for i in parts["validation"]}
    traces = []
    for seed in seeds:
        initial_seed = int(digest([seed, "initial", 0])[:8], 16)
        initial = random.Random(initial_seed).sample(pool, budget["initial"])
        for variant in variants:
            policy = variant["id"]
            algorithm = ALGORITHMS[variant["strategy"], variant["version"]]
            geometry = None
            if algorithm.prepare:
                inputs = [features[i] for i in initial]
                initial_state = fit_preprocessing(inputs, types) if types is not None else None
                geometry = algorithm.prepare(encode(inputs, initial_state))
                if initial_state is not None:
                    geometry["preprocessing"] = initial_state
            selection_details = []
            oracle = LabelOracle(targets)
            known = oracle.reveal(initial, round_index=0, seed=initial_seed)
            checkpoints = []
            round_index = 0
            selection_seconds = 0.0
            while True:
                learner_seed = int(digest([seed, "learner", round_index])[:8], 16)
                start = perf_counter()
                training = [(features[i], known[i]) for i in sorted(known)]
                mean, model, state = fit_checkpoint(training, learner_seed, types, learner)
                fitted = perf_counter()
                metrics, predictions = evaluate(mean, model, validation, state, learner)
                checkpoints.append(dict(round_index=round_index, label_count=oracle.label_count,
                                        **{learner: model.get_params()}, validation=metrics,
                                        predictions=predictions, fit_seconds=fitted-start,
                                        evaluation_seconds=perf_counter()-fitted,
                                        selection_seconds=selection_seconds))
                if state is not None:
                    checkpoints[-1]["preprocessing"] = state
                if on_checkpoint:
                    on_checkpoint(seed,policy,round_index,oracle.label_count,"validation",metrics)
                left = budget["total"] - oracle.label_count
                if left == 0:
                    break
                round_index += 1
                size = min(budget["batch"], left)
                start = perf_counter()
                candidates = {rid: features[rid] for rid in oracle.remaining_ids}
                reference = {}
                if algorithm.references:
                    reference_ids = sorted(known)
                    reference["reference_inputs"] = [features[i] for i in reference_ids]
                    if algorithm.references == "observations":
                        reference["reference_targets"] = [known[i] for i in reference_ids]
                selected, query_seed, scores, detail = algorithm.select(
                    variant, candidates, model, size, seed, round_index, geometry, state, **reference)
                selection_details.append(detail)
                labels = oracle.reveal(selected, round_index=round_index, seed=query_seed, scores=scores)
                selection_seconds = perf_counter() - start
                if len(labels) != size or known.keys() & labels.keys():
                    raise RuntimeError("acquisition failed to supply the requested number of new labels")
                known.update(labels)
            history = [asdict(event) for event in oracle.history]
            trace = dict(policy=policy, paired_seed=seed, checkpoints=checkpoints, history=history)
            if geometry is not None:
                trace["geometry"] = geometry
                for event, detail in zip(history[1:], selection_details, strict=True):
                    event["selection"] = detail
            traces.append(trace)
    return traces
