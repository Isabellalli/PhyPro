"""Constant anomaly predictions."""

import numpy as np


def constant_scores(model_id, shape):
    values = {"all-normal": 0.0, "all-anomaly": 1.0}
    if model_id not in values:
        raise ValueError(f"Unknown constant baseline: {model_id}")
    return np.full(shape, values[model_id], dtype=np.float32)
