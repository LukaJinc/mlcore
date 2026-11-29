"""Cross-validation over in-memory rows: the same function in a notebook and a stage.

Each fold builds a fresh `DatasetBuilder` on the fit rows only, a fresh `Task`, trains
with the `Trainer`, then scores the held-out fold. Folds are given by a row column
(`fold_key`), so a precomputed split is used as-is.
"""

from __future__ import annotations

import statistics
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from mlcore.core.data import Bundle, DatasetBuilder, Row, batched
from mlcore.core.errors import DataError
from mlcore.core.evaluator import Evaluator
from mlcore.core.log import MetricLogger
from mlcore.core.splits import assert_disjoint
from mlcore.core.task import Task
from mlcore.core.trainer import Trainer, TrainerConfig


@dataclass
class FoldResult:
    fold: Any
    seed: int
    n_fit: int
    n_val: int
    metrics: dict[str, float]
    history: list[dict[str, float]] = field(default_factory=list)


@dataclass
class CVResult:
    folds: list[FoldResult]

    def records(self) -> list[dict[str, Any]]:
        """One flat dict per fold (feeds `pandas.DataFrame` directly)."""
        return [
            {"fold": f.fold, "seed": f.seed, "n_fit": f.n_fit, "n_val": f.n_val, **f.metrics}
            for f in self.folds
        ]

    def summary(self) -> dict[str, dict[str, float]]:
        """Mean and sample standard deviation (0.0 for one fold) per metric."""
        names = sorted({k for f in self.folds for k in f.metrics})
        out: dict[str, dict[str, float]] = {}
        for name in names:
            values = [f.metrics[name] for f in self.folds]
            std = statistics.stdev(values) if len(values) > 1 else 0.0
            out[name] = {"mean": statistics.fmean(values), "std": std}
        return out


def cross_validate(
    rows: Sequence[Row],
    fold_key: str,
    *,
    builder_factory: Callable[[], DatasetBuilder],
    task_factory: Callable[[Bundle, int], Task],
    trainer_config: TrainerConfig,
    evaluator_factory: Callable[[], Evaluator],
    batch_size: int,
    seed: int,
    id_key: str | None = None,
    collate: Callable[[list[Any]], Any] | None = None,
    loggers: Sequence[MetricLogger] = (),
    on_fold_end: Callable[[FoldResult], None] | None = None,
) -> CVResult:
    """Train and score once per distinct value of `row[fold_key]`.

    Fold `i` (in sorted fold order) uses seed `seed + i`, passed to `task_factory` and to
    batch shuffling. `id_key` (e.g. a peptide id) additionally asserts that no entity
    appears in both the fit and validation rows of any fold. Reported metrics are those of
    the final model state (best-checkpoint selection is not applied).
    """
    if any(fold_key not in row for row in rows):
        raise DataError(f"some rows have no '{fold_key}'")
    fold_values = sorted({row[fold_key] for row in rows}, key=str)
    if len(fold_values) < 2:
        raise DataError(f"need at least 2 folds, found {fold_values}")
    folds: list[FoldResult] = []
    for i, fold in enumerate(fold_values):
        fold_seed = seed + i
        partitions = {
            "fit": [r for r in rows if r[fold_key] != fold],
            "val": [r for r in rows if r[fold_key] == fold],
        }
        if id_key is not None:
            assert_disjoint(partitions, id_key)
        bundle = builder_factory().build(partitions)
        task = task_factory(bundle, fold_seed)
        train = batched(
            bundle.datasets["fit"], batch_size, shuffle=True, seed=fold_seed, collate=collate
        )
        val = batched(bundle.datasets["val"], batch_size, collate=collate)
        evaluator = evaluator_factory()
        result = Trainer(
            task,
            trainer_config,
            train,
            val_data=val,
            evaluator=evaluator,
            loggers=loggers,
        ).fit()
        metrics = evaluator.predictions(task, val).values
        fold_result = FoldResult(
            fold, fold_seed, len(partitions["fit"]), len(partitions["val"]), metrics, result.history
        )
        folds.append(fold_result)
        if on_fold_end is not None:
            on_fold_end(fold_result)
    return CVResult(folds)
