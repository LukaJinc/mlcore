"""`PartialFitTask`: any estimator with `partial_fit` + `decision_function` as a mlcore Task."""

from __future__ import annotations

import pickle
from typing import Any

import numpy as np

from mlcore.core import StepResult, Task


class PartialFitTask(Task):
    """Batch is `(X, y)` numpy arrays; one step = one `partial_fit` call.

    There is no gradient loss for most sklearn estimators, so the step reports the
    batch error rate (before the update) as `error`, absent on the first, unfitted step.
    """

    def __init__(self, estimator: Any, classes: list[int]) -> None:
        self.estimator, self.classes = estimator, np.asarray(classes)

    def step(self, batch: tuple[np.ndarray, np.ndarray]) -> StepResult:
        x, y = batch
        losses: dict[str, float] = {}
        if hasattr(self.estimator, "coef_"):  # nothing to measure before the first fit
            losses["error"] = float(np.mean((self.estimator.decision_function(x) > 0) != (y == 1)))
        self.estimator.partial_fit(x, y, classes=self.classes)
        return StepResult(losses)

    def eval_step(self, batch: tuple[np.ndarray, np.ndarray]) -> dict[str, Any]:
        x, y = batch
        return {
            "scores": self.estimator.decision_function(x).tolist(),
            "labels": y.tolist(),
        }

    def state_dict(self) -> dict[str, Any]:
        return {"estimator": pickle.dumps(self.estimator)}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        # Trusted checkpoints only (pickle). Prefer a model-specific format for sharing.
        self.estimator = pickle.loads(state["estimator"])
