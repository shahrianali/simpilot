"""Acquisition policies receive eligible IDs without access to labels."""
from dataclasses import dataclass
import random
import re
from typing import Callable

import numpy as np

from .data import digest
from .preprocessing import encode


def uniform_random_batch(remaining_ids, batch_size, seed):
    """Sample an ordered batch uniformly from an immutable candidate snapshot."""
    candidates = sorted(remaining_ids)
    if len(candidates) != len(set(candidates)):
        raise ValueError("candidate IDs must be unique")
    if type(batch_size) is not int or not 1 <= batch_size <= len(candidates):
        raise ValueError("batch size must be a positive integer within the remaining pool")
    return random.Random(seed).sample(candidates, batch_size)


def forest_disagreement_batch(candidates, forest, batch_size, state=None):
    """Rank by sample variance; return selected IDs and sample standard deviations."""
    ids = sorted(candidates)
    if type(batch_size) is not int or not 1 <= batch_size <= len(ids):
        raise ValueError("batch size must be a positive integer within the remaining pool")
    trees = getattr(forest, "estimators_", ())
    if len(trees) < 2:
        raise ValueError("disagreement requires a fitted forest with at least two trees")
    inputs = np.asarray(encode([candidates[rid] for rid in ids], state))
    predictions = np.stack([tree.predict(inputs) for tree in trees])
    variance = predictions.var(axis=0, ddof=1)
    if not np.isfinite(variance).all():
        raise ValueError("nonfinite disagreement variance")
    order = sorted(range(len(ids)), key=lambda i: (-variance[i], ids[i]))
    return {ids[i]: float(np.sqrt(variance[i])) for i in order[:batch_size]}


@dataclass(frozen=True)
class Algorithm:
    select: Callable
    parameters: tuple[str, ...]
    requires_tree_predictions: bool
    prepare: Callable | None = None


def select_random(variant, candidates, forest, batch_size, base_seed, round_index, geometry=None, state=None):
    # The historical random trajectory's RNG key is part of protocol v1.
    key = [base_seed, "random_acquisition", round_index]
    offset = variant["parameters"].get("seed_offset", 0)
    if variant["id"] != "random" or offset:
        key += [variant["id"], variant["version"], offset]
    seed = int(digest(key)[:8], 16)
    return uniform_random_batch(candidates, batch_size, seed), seed, None, None


def select_disagreement(variant, candidates, forest, batch_size, base_seed, round_index, geometry=None, state=None):
    scores = forest_disagreement_batch(candidates, forest, batch_size, state)
    return list(scores), forest.random_state, list(scores.values()), None


def initial_geometry(inputs):
    values = np.asarray(inputs, dtype=float)
    scale = values.std(axis=0, ddof=0)
    # Exact constant columns can acquire tiny numerical SDs after centering.
    scale[np.all(values == values[0], axis=0)] = 0.0
    return dict(version="initial-standardization-v1", mean=values.mean(axis=0).tolist(),
                sd=scale.tolist(), ddof=0)


def standardize(inputs, geometry):
    inputs = encode(inputs, geometry.get("preprocessing"))
    scale = np.asarray(geometry["sd"])
    active = scale > 0
    return (np.asarray(inputs)[:, active] - np.asarray(geometry["mean"])[active]) / scale[active]


def select_diverse(variant, candidates, forest, batch_size, base_seed, round_index, geometry, state=None):
    multiplier = variant["parameters"]["shortlist_multiplier"]
    limit = min(multiplier * batch_size, len(candidates))
    # Dict iteration preserves the original sample-variance / stable-ID comparator.
    scores = forest_disagreement_batch(candidates, forest, limit, state)
    shortlist = list(scores)
    scaled = standardize([candidates[r] for r in shortlist], geometry)
    fallback = "zero_variance" if scaled.shape[1] == 0 else None
    nearest = np.full(limit, np.inf)
    available = np.ones(limit, dtype=bool)
    ids, steps = [], []
    for step in range(batch_size):
        if step == 0 or multiplier == 1 or fallback:
            index = step
        else:
            # First maximum in shortlist order wins equal-distance ties.
            index = int(np.argmax(np.where(available, nearest, -np.inf)))
        rid = shortlist[index]
        ids.append(rid)
        steps.append(dict(step=step + 1, row_id=rid, uncertainty_sd=scores[rid],
                          diversity_distance=float(nearest[index]) if step else None))
        available[index] = False
        nearest = np.minimum(nearest, np.linalg.norm(scaled - scaled[index], axis=1))
    detail = dict(shortlist=shortlist, geometry_version=geometry["version"], fallback=fallback,
                  selection_steps=steps)
    return ids, forest.random_state, [scores[r] for r in ids], detail


# Adapters get eligible features and the fitted learner. Only the engine owns
# the oracle and can charge the returned batch.
ALGORITHMS = {
    ("disagreement_diversity", 1): Algorithm(select_diverse, ("shortlist_multiplier",), True, initial_geometry),
    ("random", 1): Algorithm(select_random, ("seed_offset",), False),
    ("forest_disagreement", 1): Algorithm(select_disagreement, (), True),
}


def resolve_policies(cfg):
    """Decode a v1 implicit pair or validate an explicit ordered variant list."""
    if "policies" not in cfg:
        return [dict(id=name, strategy=name, version=1, parameters={}, label=name)
                for name in ("random", "forest_disagreement")]
    policies = cfg["policies"]
    if not isinstance(policies, list) or not policies:
        raise ValueError("policies must be a nonempty list")
    result = []
    ids = set()
    for item in policies:
        required = {"id", "strategy", "version", "parameters"}
        if not isinstance(item, dict) or not required <= item.keys() <= required | {"label"}:
            raise ValueError("each policy needs id, strategy, version and parameters; label is optional")
        variant_id, strategy, version = item["id"], item["strategy"], item["version"]
        if not isinstance(variant_id, str) or not re.fullmatch(r"[a-z][a-z0-9_-]{0,31}", variant_id):
            raise ValueError("policy id must match [a-z][a-z0-9_-]{0,31}")
        if variant_id in ids:
            raise ValueError(f"duplicate policy id: {variant_id}")
        ids.add(variant_id)
        if not isinstance(strategy, str) or type(version) is not int or (strategy, version) not in ALGORITHMS:
            raise ValueError(f"unsupported policy strategy/version: {strategy!r}/{version!r}")
        algorithm = ALGORITHMS[strategy, version]
        parameters = item["parameters"]
        if not isinstance(parameters, dict) or parameters.keys() - set(algorithm.parameters):
            raise ValueError(f"unsupported parameters for {strategy} v{version}")
        if "seed_offset" in parameters and (type(parameters["seed_offset"]) is not int
                                             or parameters["seed_offset"] < 0):
            raise ValueError("seed_offset must be a nonnegative integer")
        if strategy == "disagreement_diversity":
            multiplier = parameters.get("shortlist_multiplier", 5)
            if type(multiplier) is not int or multiplier < 1:
                raise ValueError("shortlist_multiplier must be a positive integer")
            parameters = {"shortlist_multiplier": multiplier}
        label = item.get("label", variant_id)
        if not isinstance(label, str) or not label.strip() or len(label) > 80 or not label.isprintable():
            raise ValueError("policy label must be 1 to 80 printable characters")
        result.append(dict(id=variant_id, strategy=strategy, version=version,
                           parameters=dict(parameters), label=label))
    return result


def resolve_reference(cfg, variants):
    """Select the declared baseline for paired differences in a report."""
    if "policies" not in cfg and "reference_policy" in cfg:
        raise ValueError("reference_policy requires explicit policies")
    reference = cfg.get("reference_policy", "random")
    if reference not in [variant["id"] for variant in variants]:
        raise ValueError("reference_policy must name a configured policy id")
    return reference
