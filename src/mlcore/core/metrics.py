"""Metrics over eval outputs (`Metric`) and over sample sets (`SampleMetric`).

`Metric.update` consumes the dict a `Task.eval_step` returns; per-example values are
sequences of equal length. Heavier metrics (AUROC, MCC, ...) live in framework adapters.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from mlcore.core.errors import EvalError


class Metric(ABC):
    @abstractmethod
    def update(self, out: Mapping[str, Any]) -> None: ...

    @abstractmethod
    def compute(self) -> dict[str, float]: ...

    @abstractmethod
    def reset(self) -> None: ...


class SampleMetric(ABC):
    """Scores a set of generated samples (validity, novelty, diversity, oracle score...)."""

    @abstractmethod
    def compute(self, samples: Sequence[Any]) -> dict[str, float]: ...


def _need(out: Mapping[str, Any], key: str) -> Any:
    if key not in out:
        raise EvalError(f"eval output has no '{key}'; has: {', '.join(sorted(out))}")
    return out[key]


class BinaryAccuracy(Metric):
    """Accuracy of `scores > 0` against 0/1 labels (works for logits and margins)."""

    def __init__(self, scores_key: str = "scores", labels_key: str = "labels") -> None:
        self.scores_key, self.labels_key = scores_key, labels_key
        self.reset()

    def update(self, out: Mapping[str, Any]) -> None:
        scores, labels = _need(out, self.scores_key), _need(out, self.labels_key)
        if len(scores) != len(labels):
            raise EvalError(f"{len(scores)} scores but {len(labels)} labels")
        self._correct += sum((s > 0) == (y == 1) for s, y in zip(scores, labels, strict=True))
        self._total += len(scores)

    def compute(self) -> dict[str, float]:
        if self._total == 0:
            raise EvalError("BinaryAccuracy.compute() with no data")
        return {"accuracy": self._correct / self._total}

    def reset(self) -> None:
        self._correct = 0
        self._total = 0


class MeanValue(Metric):
    """Mean of a per-batch scalar (e.g. the eval loss) across batches."""

    def __init__(self, key: str = "loss", name: str | None = None) -> None:
        self.key, self.name = key, name or key
        self.reset()

    def update(self, out: Mapping[str, Any]) -> None:
        self._sum += float(_need(out, self.key))
        self._n += 1

    def compute(self) -> dict[str, float]:
        if self._n == 0:
            raise EvalError(f"MeanValue('{self.key}').compute() with no data")
        return {self.name: self._sum / self._n}

    def reset(self) -> None:
        self._sum = 0.0
        self._n = 0


def _per_example(value: Any, n: int) -> bool:
    return isinstance(value, Sequence) and not isinstance(value, str) and len(value) == n


class Grouped(Metric):
    """Runs a fresh inner metric per group (e.g. per organism); keys become `name/group`."""

    def __init__(self, factory: Callable[[], Metric], group_key: str) -> None:
        self.factory, self.group_key = factory, group_key
        self.reset()

    def update(self, out: Mapping[str, Any]) -> None:
        groups = _need(out, self.group_key)
        n = len(groups)
        index: dict[str, list[int]] = {}
        for i, g in enumerate(groups):
            index.setdefault(str(g), []).append(i)
        for group, ids in index.items():
            sub = {
                k: [v[i] for i in ids]
                for k, v in out.items()
                if k != self.group_key and _per_example(v, n)
            }
            self._metrics.setdefault(group, self.factory()).update(sub)

    def compute(self) -> dict[str, float]:
        result: dict[str, float] = {}
        for group in sorted(self._metrics):
            for key, value in self._metrics[group].compute().items():
                result[f"{key}/{group}"] = value
        return result

    def reset(self) -> None:
        self._metrics: dict[str, Metric] = {}


class UniqueFraction(SampleMetric):
    """Fraction of distinct samples (a minimal diversity measure; samples must be hashable)."""

    def compute(self, samples: Sequence[Any]) -> dict[str, float]:
        if not samples:
            raise EvalError("UniqueFraction.compute() with no samples")
        return {"unique_fraction": len(set(samples)) / len(samples)}
