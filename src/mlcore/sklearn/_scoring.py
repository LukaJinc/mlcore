"""Shared helpers for the sklearn tasks: log-odds scores and the class-weighted BCE."""

from __future__ import annotations

from typing import Any

import numpy as np

#: probabilities are clipped here so log-odds (and the loss) stay finite for pure leaves
PROB_EPS = 1e-6


def logits(estimator: Any, x: np.ndarray) -> np.ndarray:
    """Raw log-odds of the positive class: `decision_function`, else clipped `predict_proba`."""
    if hasattr(estimator, "decision_function"):
        return np.asarray(estimator.decision_function(x), dtype=float)
    p = np.clip(estimator.predict_proba(x)[:, 1], PROB_EPS, 1.0 - PROB_EPS)
    return np.asarray(np.log(p / (1.0 - p)), dtype=float)


def sample_weights(y: np.ndarray, pos_weight: float | None) -> np.ndarray | None:
    """`pos_weight` on positives, 1 on negatives (None when unweighted)."""
    if pos_weight is None:
        return None
    return np.where(np.asarray(y) == 1, float(pos_weight), 1.0)


def weighted_bce(scores: np.ndarray, y: np.ndarray, pos_weight: float | None) -> float:
    """Batch-mean BCE-with-logits where positives count `pos_weight` times.

    Same formula as `torch.nn.BCEWithLogitsLoss(pos_weight=...)`, so losses are comparable
    between the torch and the tree models.
    """
    y = np.asarray(y, dtype=float)
    w = 1.0 if pos_weight is None else float(pos_weight)
    log_p = -np.logaddexp(0.0, -scores)  # log sigmoid(s)
    log_not_p = -np.logaddexp(0.0, scores)  # log (1 - sigmoid(s))
    return float(np.mean(-(w * y * log_p + (1.0 - y) * log_not_p)))
