"""`Trainer`: a framework-free, step-based loop over a `Task`.

Owns only the loop (schedule, eval cadence, best tracking, checkpoint cadence). Model,
optimizer and loss live inside the `Task`; metrics in the `Evaluator`; file I/O in the
`Checkpointer`; reporting in `MetricLogger`s. Every schedule value is config.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from mlcore.core.checkpoint import Checkpointer
from mlcore.core.errors import TrainerError
from mlcore.core.evaluator import Evaluator
from mlcore.core.log import MetricLogger
from mlcore.core.task import Task


class TrainerConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    max_steps: int = Field(gt=0)
    log_every: int = Field(gt=0)
    eval_every: int = Field(gt=0)
    #: Save full training state every N steps (None = never). Only the latest is kept.
    checkpoint_every: int | None = Field(default=None, gt=0)
    #: Eval metric key (as returned by the Evaluator, no prefix) selecting the best step.
    best_metric: str | None = None
    lower_is_better: bool = False


@dataclass
class TrainResult:
    steps: int
    history: list[dict[str, float]] = field(default_factory=list)
    best_step: int | None = None
    best_value: float | None = None


def _cycle(data: Iterable[Any]) -> Iterator[Any]:
    """Endless iteration over a re-iterable `data`; an empty pass is an error."""
    while True:
        produced = False
        for batch in data:
            produced = True
            yield batch
        if not produced:
            raise TrainerError("training data yielded no batches")


class Trainer:
    def __init__(
        self,
        task: Task,
        config: TrainerConfig,
        train_data: Iterable[Any],
        *,
        val_data: Iterable[Any] | None = None,
        evaluator: Evaluator | None = None,
        checkpointer: Checkpointer | None = None,
        loggers: Sequence[MetricLogger] = (),
        on_eval: Callable[[int, Task], None] | None = None,
    ) -> None:
        if (val_data is None) != (evaluator is None):
            raise TrainerError("val_data and evaluator must be given together (or neither)")
        if config.best_metric is not None and val_data is None:
            raise TrainerError("best_metric requires val_data and an evaluator")
        if iter(train_data) is train_data:
            raise TrainerError("train_data must be re-iterable (a list/loader, not an iterator)")
        self.task, self.config = task, config
        self.train_data, self.val_data = train_data, val_data
        self.evaluator, self.checkpointer = evaluator, checkpointer
        self.loggers = list(loggers)
        #: called as `on_eval(step, task)` at every eval step (with or without val data), e.g. to
        #: score the fit and validation groups per epoch for learning curves
        self.on_eval = on_eval

    def _emit(self, metrics: dict[str, float], step: int) -> None:
        for logger in self.loggers:
            logger.log(metrics, step)

    def _is_better(self, value: float, best: float | None) -> bool:
        if best is None:
            return True
        return value < best if self.config.lower_is_better else value > best

    def fit(self) -> TrainResult:
        cfg = self.config
        result = TrainResult(steps=0)
        batches = _cycle(self.train_data)
        for step in range(1, cfg.max_steps + 1):
            outcome = self.task.step(next(batches)).flat()
            result.steps = step
            if step % cfg.log_every == 0:
                self._emit({f"train_{k}": v for k, v in outcome.items()}, step)
            if step % cfg.eval_every == 0 or step == cfg.max_steps:
                self._evaluate(step, result)
                if self.on_eval is not None:
                    self.on_eval(step, self.task)
            if cfg.checkpoint_every and step % cfg.checkpoint_every == 0 and self.checkpointer:
                self.checkpointer.save_full(self.task, step)
        if self.checkpointer:
            self.checkpointer.save_weights(self.task, result.steps)
        return result

    def _evaluate(self, step: int, result: TrainResult) -> None:
        if self.evaluator is None or self.val_data is None:
            return
        report = self.evaluator.predictions(self.task, self.val_data)
        metrics = report.prefixed("val_")
        result.history.append({"step": float(step), **metrics})
        self._emit(metrics, step)
        name = self.config.best_metric
        if name is None:
            return
        if name not in report.values:
            raise TrainerError(
                f"best_metric '{name}' not in eval metrics: {', '.join(sorted(report.values))}"
            )
        value = report.values[name]
        if self._is_better(value, result.best_value):
            result.best_step, result.best_value = step, value
            if self.checkpointer:
                self.checkpointer.save_best(self.task, step, name, value)
