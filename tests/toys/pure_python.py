"""A logistic-regression Task in pure Python: proves Trainer needs no ML framework."""

import math
import random
from typing import Any

from mlcore.core import StepResult, Task

Batch = tuple[list[float], list[int]]


def make_data(n: int, seed: int, batch_size: int = 16) -> list[Batch]:
    rng = random.Random(seed)
    xs = [rng.uniform(-3, 3) for _ in range(n)]
    ys = [1 if x > 0.5 else 0 for x in xs]
    return [(xs[i : i + batch_size], ys[i : i + batch_size]) for i in range(0, n, batch_size)]


def _sigmoid(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(min(z, 30.0), -30.0)))


class LogisticTask(Task):
    def __init__(self, lr: float = 0.5) -> None:
        self.w, self.b, self.lr = 0.0, 0.0, lr

    def step(self, batch: Batch) -> StepResult:
        xs, ys = batch
        gw = gb = loss = 0.0
        for x, y in zip(xs, ys, strict=True):
            p = _sigmoid(self.w * x + self.b)
            gw += (p - y) * x
            gb += p - y
            loss += -math.log(max(p if y else 1 - p, 1e-12))
        n = len(xs)
        self.w -= self.lr * gw / n
        self.b -= self.lr * gb / n
        return StepResult({"loss": loss / n})

    def eval_step(self, batch: Batch) -> dict[str, Any]:
        xs, ys = batch
        return {"scores": [self.w * x + self.b for x in xs], "labels": list(ys)}

    def state_dict(self) -> dict[str, Any]:
        return {"w": self.w, "b": self.b}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.w, self.b = state["w"], state["b"]
