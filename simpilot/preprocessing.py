"""Train-fitted tabular representation for version 2 numeric regression contracts."""
from collections import Counter

import numpy as np


ENCODER_VERSION = "median-onehot-v1"
MAX_CATEGORIES = 32


def fit_preprocessing(inputs, types):
    """Fit on the caller's labeled inputs, in the declared feature order."""
    columns = []
    for index, kind in enumerate(types):
        observed = [row[index] for row in inputs if row[index] is not None]
        if kind == "numeric":
            columns.append(dict(type=kind, median=float(np.median(observed)) if observed else 0.0))
        else:
            counts = Counter(observed)
            ordered = sorted(counts, key=lambda value: (-counts[value], value))
            columns.append(dict(type=kind, categories=ordered[:MAX_CATEGORIES]))
    return dict(version=ENCODER_VERSION, columns=columns)


def encode(inputs, state):
    if state is None:
        return inputs
    blocks = []
    for index, column in enumerate(state["columns"]):
        values = [row[index] for row in inputs]
        if column["type"] == "numeric":
            block = [(column["median"] if v is None else v, v is None) for v in values]
        else:
            # Missing and other/unseen have separate reserved columns.
            levels = {v: j for j, v in enumerate(column["categories"])}
            block = np.zeros((len(values), len(levels) + 2))
            indices = [len(levels) if v is None else levels.get(v, len(levels) + 1) for v in values]
            block[np.arange(len(values)), indices] = 1.0
        blocks.append(block)
    return np.column_stack(blocks)
