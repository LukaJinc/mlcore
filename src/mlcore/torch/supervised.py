"""`SupervisedTask`: the standard `(x, y)` classifier/regressor step as a mlcore Task."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch
from mlcore.core import StepResult, Task
from torch import nn


class SupervisedTask(Task):
    """Batch is `(x, y)`; `loss_fn(output, y)` returns a scalar tensor.

    `eval_step` returns per-example `scores` (raw model output, flattened) and `labels`,
    plus the batch-mean `loss`.
    """

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
        device: torch.device,
    ) -> None:
        self.model = model.to(device)
        self.optimizer, self.loss_fn, self.device = optimizer, loss_fn, device

    def step(self, batch: tuple[torch.Tensor, torch.Tensor]) -> StepResult:
        x, y = (t.to(self.device) for t in batch)
        self.model.train()
        self.optimizer.zero_grad()
        loss = self.loss_fn(self.model(x), y)
        loss.backward()
        self.optimizer.step()
        return StepResult({"loss": float(loss.item())})

    @torch.no_grad()
    def eval_step(self, batch: tuple[torch.Tensor, torch.Tensor]) -> dict[str, Any]:
        x, y = (t.to(self.device) for t in batch)
        was_training = self.model.training
        self.model.eval()
        out = self.model(x)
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
