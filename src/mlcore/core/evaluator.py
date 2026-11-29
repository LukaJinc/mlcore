"""`Evaluator`: one report format for predictions OR generated samples."""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from mlcore.core.errors import EvalError
from mlcore.core.metrics import Metric, SampleMetric
from mlcore.core.task import Sampler, Task


@dataclass
class EvalReport:
    values: dict[str, float]
    meta: dict[str, Any] = field(default_factory=dict)

    def prefixed(self, prefix: str) -> dict[str, float]:
        return {f"{prefix}{k}": v for k, v in self.values.items()}

    def save(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps({"values": self.values, "meta": self.meta}, indent=2, sort_keys=True)
        )
        return path


def _merge(into: dict[str, float], new: dict[str, float], source: str) -> None:
    clash = sorted(set(into) & set(new))
    if clash:
        raise EvalError(f"{source} produced duplicate metric keys: {', '.join(clash)}")
    into.update(new)


class Evaluator:
    def __init__(
        self,
        metrics: Sequence[Metric] = (),
        sample_metrics: Sequence[SampleMetric] = (),
    ) -> None:
        self.metrics = list(metrics)
        self.sample_metrics = list(sample_metrics)

    def predictions(self, task: Task, data: Iterable[Any]) -> EvalReport:
        """Run `task.eval_step` over `data` and score with the configured `Metric`s."""
        if not self.metrics:
            raise EvalError("Evaluator has no metrics")
        for metric in self.metrics:
            metric.reset()
        n_batches = 0
        for batch in data:
            out = task.eval_step(batch)
            for metric in self.metrics:
                metric.update(out)
            n_batches += 1
        if n_batches == 0:
            raise EvalError("evaluation data was empty")
        values: dict[str, float] = {}
        for metric in self.metrics:
            _merge(values, metric.compute(), type(metric).__name__)
        return EvalReport(values, {"kind": "predictions", "n_batches": n_batches})

    def samples(
        self,
        sampler: Sampler,
        n: int,
        *,
        condition: Any | None = None,
        seed: int | None = None,
    ) -> EvalReport:
        """Draw `n` samples and score them with the configured `SampleMetric`s."""
        if not self.sample_metrics:
            raise EvalError("Evaluator has no sample metrics")
        drawn = sampler.sample(n, condition=condition, seed=seed)
        values: dict[str, float] = {}
        for metric in self.sample_metrics:
            _merge(values, metric.compute(drawn), type(metric).__name__)
        return EvalReport(values, {"kind": "samples", "n": len(drawn), "seed": seed})
