"""Validation-only acquisition with an explicitly declared class vocabulary."""
from dataclasses import asdict
import random
from time import perf_counter

import numpy as np
from scipy.special import entr
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import digest
from .engine import validate_protocol
from .oracle import LabelOracle
from .policies import ALGORITHMS, Algorithm, select_random


def fit_classifier(learner, inputs, targets, seed):
    if len(set(targets)) == 1:
        model = DummyClassifier(strategy="prior")
    elif learner == "forest":
        model = RandomForestClassifier(n_estimators=64, max_depth=10, min_samples_leaf=2,
                                       n_jobs=1, random_state=seed)
    elif learner == "logistic":
        model = make_pipeline(StandardScaler(), LogisticRegression(C=1, solver="newton-cg",
                              max_iter=500, random_state=seed))
    elif learner == "catboost":
        from catboost import CatBoostClassifier
        model = CatBoostClassifier(iterations=64, depth=6, learning_rate=0.1, thread_count=1,
                                   task_type="CPU", random_seed=seed, verbose=False,
                                   allow_writing_files=False)
    else:
        raise ValueError(f"unknown classification learner: {learner}")
    return model.fit(inputs, targets)


def probabilities(model, inputs, n_classes):
    if not callable(getattr(model, "predict_proba", None)):
        raise ValueError("requires_probabilities")
    native = np.asarray(model.predict_proba(inputs), dtype=float)
    columns = np.asarray(model.classes_)
    if (columns.ndim != 1 or columns.dtype.kind not in "iu" or len(set(columns)) != len(columns)
            or np.any(columns < 0) or np.any(columns >= n_classes)
            or native.shape != (len(inputs), len(columns)) or not np.isfinite(native).all()
            or np.any(native < 0) or np.any(native > 1) or not np.allclose(native.sum(axis=1), 1)):
        raise ValueError("invalid classifier probability output")
    aligned = np.zeros((len(inputs), n_classes))
    aligned[:, columns] = native
    return aligned


def select_uncertain(variant, candidates, model, size, base_seed, round_index, *, n_classes):
    ids = sorted(candidates)
    probs = probabilities(model, [candidates[i] for i in ids], n_classes)
    if variant["strategy"] == "margin":
        ordered = np.sort(probs, axis=1)
        scores = ordered[:, -1] - ordered[:, -2]
        order = np.argsort(scores, kind="stable")
    else:
        scores = entr(probs).sum(axis=1)
        order = np.argsort(-scores, kind="stable")
    chosen = order[:size]
    seed = int(digest([base_seed, "learner", round_index - 1])[:8], 16)
    return [ids[i] for i in chosen], seed, scores[chosen].tolist(), probs[chosen].tolist()


CLASSIFIERS = ("forest", "logistic", "catboost")
CLASS_POLICIES = {
    ("random", 1): ALGORITHMS["random", 1],
    ("margin", 1): Algorithm(select_uncertain, (), False),
    ("entropy", 1): Algorithm(select_uncertain, (), False),
}


def score_probabilities(validation, class_order, p):
    n = len(class_order)
    actual = np.array([class_order.index(label) for _, label in validation.values()])
    pred = p.argmax(axis=1)
    cm = confusion_matrix(actual, pred, labels=range(n))
    support = cm.sum(axis=1)
    denom = support + cm.sum(axis=0)
    f1 = np.divide(2 * cm.diagonal(), denom, out=np.zeros(n), where=denom != 0)
    recall = {name: float(cm[i, i] / support[i]) if support[i] else None
              for i, name in enumerate(class_order)}
    full = bool(np.all(support))
    metrics = dict(macro_f1=float(f1.mean()), per_class_recall=recall,
                   balanced_accuracy=float(np.mean(list(recall.values()))) if full else None,
                   log_loss=float(-np.log(np.maximum(p[np.arange(len(p)), actual], 1e-15)).mean()),
                   brier=float(np.square(p - np.eye(n)[actual]).sum(axis=1).mean()),
                   macro_ovr_auc=float(np.mean([roc_auc_score(actual == i, p[:, i])
                                                for i in range(n)])) if full else None)
    if not full:
        metrics["undefined_reason"] = "a declared class is absent from validation"
    predictions = [dict(row_id=rid, actual=class_order[y], predicted=class_order[z], probabilities=v)
                   for rid, y, z, v in zip(validation, actual, pred, p.tolist(), strict=True)]
    return metrics, predictions


def compare_classes(rows, parts, budget, seeds, *, policies, learner, class_order):
    if learner not in CLASSIFIERS:
        raise ValueError("requires_probabilities: select a supported classifier")
    validate_protocol(budget, seeds, len(parts["pool"]))
    pool = sorted(parts["pool"])
    targets = {i: rows[i][1] for i in pool}
    validation = {i: rows[i] for i in parts["validation"]}
    traces = []
    for seed in seeds:
        initial_seed = int(digest([seed, "initial", 0])[:8], 16)
        initial = random.Random(initial_seed).sample(pool, budget["initial"])
        for variant in policies:
            strategy = variant["strategy"]
            oracle = LabelOracle(targets)
            known = oracle.reveal(initial, round_index=0, seed=initial_seed)
            steps, points = [], []
            previous = set()
            while True:
                rnd = len(points)
                fit_seed = int(digest([seed, "learner", rnd])[:8], 16)
                ids = sorted(known)
                observed = set(known.values())
                start = perf_counter()
                model = fit_classifier(learner, [rows[i][0] for i in ids],
                                       [class_order.index(known[i]) for i in ids], fit_seed)
                fitted = perf_counter()
                p = probabilities(model, [x for x, _ in validation.values()], len(class_order))
                metrics, predictions = score_probabilities(validation, class_order, p)
                prior = np.array([sum(label == s for label in known.values()) / len(known)
                                  for s in class_order])
                prior_metrics, _ = score_probabilities(validation, class_order,
                                                       np.broadcast_to(prior, p.shape))
                points.append(dict(label_count=len(known), learner_seed=fit_seed,
                                   observed_classes=[s for s in class_order if s in observed],
                                   new_classes=[s for s in class_order if s in observed - previous],
                                   one_class=len(observed) == 1, class_prior=prior.tolist(),
                                   validation={learner: metrics, "class_prior": prior_metrics},
                                   predictions=predictions, fit_seconds=fitted-start,
                                   evaluation_seconds=perf_counter()-fitted))
                previous = observed
                size = min(budget["batch"], budget["total"] - len(known))
                if size == 0:
                    break
                candidates = {rid: rows[rid][0] for rid in oracle.remaining_ids}
                fallback = strategy != "random" and len(observed) == 1
                start = perf_counter()
                if fallback or strategy == "random":
                    random_variant = {"id": "random", "parameters": {}} if fallback else variant
                    selected, query_seed, scores, vectors = select_random(
                        random_variant, candidates, model, size, seed, rnd + 1)
                else:
                    selected, query_seed, scores, vectors = select_uncertain(
                        variant, candidates, model, size, seed, rnd + 1, n_classes=len(class_order))
                steps.append(dict(applied="random" if fallback else strategy, fallback=fallback,
                                  probabilities=vectors, selection_seconds=perf_counter()-start))
                known.update(oracle.reveal(selected, round_index=rnd + 1, seed=query_seed,
                                          scores=scores))
            history = [asdict(event) for event in oracle.history]
            for event, step in zip(history[1:], steps, strict=True):
                event.update(step)
            traces.append(dict(policy=variant["id"], paired_seed=seed, history=history,
                               checkpoints=points))
    return traces
