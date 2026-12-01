"""`WarmStartBoostingTask`: a scikit-learn boosting model grown one round per step."""

from __future__ import annotations

import pickle
from typing import Any

import numpy as np

from mlcore.core import MlcoreError, StepResult, Task
from mlcore.sklearn._scoring import logits, sample_weights, weighted_bce


class BoostingError(MlcoreError):
    """The estimator cannot be grown round by round, or the batch changed."""


class WarmStartBoostingTask(Task):
    """Batch is the FULL training matrix `(X, y)`; one `step` adds one boosting round.

    Works with `HistGradientBoostingClassifier` (any estimator with `warm_start` and
    `max_iter`). Pass the same batch every step (a one-element list as `train_data`); a
    changed batch raises. Early stopping must be off: every round counts, so the model after
    N steps equals an N-round fit. `pos_weight` upweights positives (see
    `mlcore.core.resolve_pos_weight`) in both the fit and the reported losses.

    `eval_step` returns log-odds `scores`, `labels` and the class-weighted BCE `loss`.
    State is the pickled estimator: load trusted checkpoints only.
    """

    def __init__(self, estimator: Any, pos_weight: float | None = None) -> None:
        for name in ("warm_start", "max_iter", "early_stopping"):
            if name not in estimator.get_params():
                raise BoostingError(f"{type(estimator).__name__} has no `{name}` parameter")
        estimator.set_params(warm_start=True, early_stopping=False, max_iter=1)
        self.estimator, self.pos_weight = estimator, pos_weight
        self.round = 0
        self._fingerprint: tuple[Any, ...] | None = None

    def step(self, batch: Any) -> StepResult:
        x, y = np.asarray(batch[0], dtype=np.float32), np.asarray(batch[1])
        fingerprint = (x.shape, float(x.sum()), float(y.sum()))
        if self._fingerprint is None:
            self._fingerprint = fingerprint
        elif fingerprint != self._fingerprint:
            raise BoostingError("this task trains on one full matrix; the batch changed")
        self.round += 1
        self.estimator.set_params(max_iter=self.round)
        self.estimator.fit(x, y, sample_weight=sample_weights(y, self.pos_weight))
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
        return {"estimator": pickle.dumps(self.estimator), "round": self.round}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        # Trusted checkpoints only (pickle). The next step re-checks the batch and keeps the model.
        self.estimator = pickle.loads(state["estimator"])
        self.round = int(state["round"])
        self._fingerprint = None
