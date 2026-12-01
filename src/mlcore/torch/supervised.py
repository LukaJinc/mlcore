"""`SupervisedTask`: the standard `(x, y)` classifier/regressor step as a mlcore Task."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch
from mlcore.core import StepResult, Task
from torch import nn


def _to_device(x: Any, device: torch.device) -> Any:
    """Move a tensor, or each element of a tuple, to `device` (anything with `.to`)."""
    if isinstance(x, tuple):
        return tuple(item.to(device) for item in x)
    return x.to(device)


class SupervisedTask(Task):
    """Batch is `(x, y)`; `loss_fn(output, y)` returns a scalar tensor.

    `x` is a tensor, or a tuple of objects with `.to(device)` (tensors, graph batches):
    the model is then called as `model(*x)`, which is how a model with several inputs is fed.

    `loss_fn=None` means `BCEWithLogitsLoss`, class-weighted by `pos_weight` when given
    (`pos_weight` and an explicit `loss_fn` together raise: the weight would be ignored).

    `eval_step` returns per-example `scores` (raw model output, flattened) and `labels`,
    plus the batch-mean `loss`.
    """

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None,
        device: torch.device,
        *,
        pos_weight: float | None = None,
    ) -> None:
        if loss_fn is not None and pos_weight is not None:
            raise ValueError("pass either loss_fn or pos_weight, not both")
        if loss_fn is None:
            weight = None if pos_weight is None else torch.tensor([pos_weight], device=device)
            loss_fn = nn.BCEWithLogitsLoss(pos_weight=weight)
        self.model = model.to(device)
        self.optimizer, self.loss_fn, self.device = optimizer, loss_fn, device

    def _forward(self, x: Any) -> torch.Tensor:
        out: torch.Tensor = self.model(*x) if isinstance(x, tuple) else self.model(x)
        return out

    def step(self, batch: tuple[Any, torch.Tensor]) -> StepResult:
        x, y = _to_device(batch[0], self.device), batch[1].to(self.device)
        self.model.train()
        self.optimizer.zero_grad()
        loss = self.loss_fn(self._forward(x), y)
        loss.backward()
        self.optimizer.step()
        return StepResult({"loss": float(loss.item())})

    @torch.no_grad()
    def eval_step(self, batch: tuple[Any, torch.Tensor]) -> dict[str, Any]:
        x, y = _to_device(batch[0], self.device), batch[1].to(self.device)
        was_training = self.model.training
        self.model.eval()
        out = self._forward(x)
        loss = float(self.loss_fn(out, y).item())
        self.model.train(was_training)
        return {
            "scores": out.flatten().tolist(),
            "labels": y.flatten().tolist(),
            "loss": loss,
        }

    def state_dict(self) -> dict[str, Any]:
        return {"model": self.model.state_dict(), "optimizer": self.optimizer.state_dict()}

    def weights(self) -> dict[str, Any]:
        return {"model": self.model.state_dict()}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.model.load_state_dict(state["model"])
        if "optimizer" in state:
            self.optimizer.load_state_dict(state["optimizer"])
