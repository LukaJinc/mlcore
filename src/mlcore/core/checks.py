"""Cheap sanity checks to run before a long job."""

from __future__ import annotations

import copy
from typing import Any

from mlcore.core.errors import CheckError
from mlcore.core.task import Task


def overfit_check(
    task: Task, batch: Any, *, steps: int, target: float, loss_key: str = "loss"
) -> list[float]:
    """Train on ONE small batch; the loss must reach `target` or `CheckError` is raised.

    A model/loss/optimiser wiring that cannot memorise 100-ish examples will not learn
    the real task either. The task's state is restored afterwards, so the check leaves
    no trace. Returns the loss per step.
    """
    snapshot = copy.deepcopy(task.state_dict())
    losses: list[float] = []
    try:
        for _ in range(steps):
            result = task.step(batch).flat()
            if loss_key not in result:
                raise CheckError(f"step result has no '{loss_key}'; has: {sorted(result)}")
            losses.append(result[loss_key])
    finally:
        task.load_state_dict(snapshot)
    if not losses or losses[-1] > target:
        last = losses[-1] if losses else float("nan")
        raise CheckError(
            f"overfit check failed: {loss_key}={last:.4g} after {steps} steps, target {target}"
        )
    return losses
