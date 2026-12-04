"""Train-fitted tabular representation for version 2 numeric regression contracts."""
from collections import Counter

import numpy as np


ENCODER_VERSION = "median-onehot-v1"
MAX_CATEGORIES = 32


def fit_preprocessing(inputs, types, *, numeric_fill="median"):
    """Fit on the caller's labeled inputs, in the declared feature order."""
    if numeric_fill not in ("median", "mean"):
        raise ValueError("numeric_fill must be median or mean")
    reduce = np.median if numeric_fill == "median" else np.mean
    columns = []
    for index, kind in enumerate(types):
        observed = [row[index] for row in inputs if row[index] is not None]
        if kind == "numeric":
            columns.append({"type": kind, numeric_fill: float(reduce(observed)) if observed else 0.0})
        else:
            counts = Counter(observed)
            ordered = sorted(counts, key=lambda value: (-counts[value], value))
            columns.append(dict(type=kind, categories=ordered[:MAX_CATEGORIES]))
    return dict(version=ENCODER_VERSION if numeric_fill == "median" else "mean-onehot-v1", columns=columns)


def encode(inputs, state):
    if state is None:
        return inputs
    blocks = []
    for index, column in enumerate(state["columns"]):
        values = [row[index] for row in inputs]
        if column["type"] == "numeric":
            fill = column["median"] if "median" in column else column["mean"]
            block = [(fill if v is None else v, v is None) for v in values]
        else:
            # Missing and other/unseen have separate reserved columns.
            levels = {v: j for j, v in enumerate(column["categories"])}
            block = np.zeros((len(values), len(levels) + 2))
            indices = [len(levels) if v is None else levels.get(v, len(levels) + 1) for v in values]
            block[np.arange(len(values)), indices] = 1.0
        blocks.append(block)
    return np.column_stack(blocks)
