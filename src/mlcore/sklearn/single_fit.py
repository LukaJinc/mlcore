"""`SingleFitTask`: a one-shot scikit-learn estimator (logistic regression, a tree) as a Task."""

from __future__ import annotations

import pickle
from typing import Any

import numpy as np

from mlcore.core import StepResult, Task
from mlcore.sklearn._scoring import logits, sample_weights, weighted_bce


class SingleFitTask(Task):
    """Batch is the FULL training matrix `(X, y)`; the first `step` fits, later steps only re-score.

    For estimators that have no useful notion of rounds. Run it with `max_steps=1`; extra
    steps are harmless no-ops that report the same loss. `pos_weight` becomes a sample weight
    on positives. `eval_step` returns log-odds `scores` (`decision_function`, else clipped
    `predict_proba` log-odds), `labels` and the class-weighted BCE `loss`.
    State is the pickled estimator: load trusted checkpoints only.
    """

    def __init__(self, estimator: Any, pos_weight: float | None = None) -> None:
        self.estimator, self.pos_weight = estimator, pos_weight
        self.fitted = False

    def step(self, batch: Any) -> StepResult:
        x, y = np.asarray(batch[0], dtype=np.float32), np.asarray(batch[1])
        if not self.fitted:
            self.estimator.fit(x, y, sample_weight=sample_weights(y, self.pos_weight))
            self.fitted = True
        return StepResult({"loss": weighted_bce(logits(self.estimator, x), y, self.pos_weight)})

    def eval_step(self, batch: Any) -> dict[str, Any]:
        x, y = np.asarray(batch[0], dtype=np.float32), np.asarray(batch[1])
        scores = logits(self.estimator, x)
        return {
            "scores": scores.tolist(),
            "labels": y.tolist(),
            "loss": weighted_bce(scores, y, self.pos_weight),
        }

    def state_dict(self) -> dict[str, Any]:
        return {"estimator": pickle.dumps(self.estimator), "fitted": self.fitted}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.estimator = pickle.loads(state["estimator"])  # trusted checkpoints only
        self.fitted = bool(state["fitted"])
