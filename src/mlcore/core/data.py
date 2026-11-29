"""Dataset building that works the same in a notebook and in a pipeline stage.

`DatasetBuilder.build(partitions)` fits on the fit group ONLY, then transforms every
group. Because the builder is only ever *given* the fit rows during `fit`, scaler
statistics, vocabularies and other learned state cannot see validation or test data.
Rows are plain dicts (the interchange format notebooks already use).
"""

from __future__ import annotations

import math
import random
from abc import abstractmethod
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from typing import Any

from mlcore.core.component import Component
from mlcore.core.errors import DataError

Row = dict[str, Any]
Partitions = dict[str, list[Row]]


@dataclass
class Bundle:
    """What a builder produces: one dataset per group plus a JSON-able description."""

    datasets: dict[str, Sequence[Any]]
    featurization: dict[str, Any]


class DatasetBuilder(Component):
    _built: bool = False

    @abstractmethod
    def fit(self, rows: list[Row]) -> None:
        """Learn state (scalers, vocabularies, ...) from the fit rows. Must replace, not extend."""

    @abstractmethod
    def transform(self, rows: list[Row]) -> Sequence[Any]:
        """Turn rows into model-ready examples using the fitted state."""

    def featurization(self) -> dict[str, Any]:
        """JSON-able description of what was fitted (dims, vocab size, method names...)."""
        return {}

    def build(self, partitions: Partitions, fit_group: str = "fit") -> Bundle:
        if self._built:
            raise DataError(
                f"{type(self).__name__} was already used; create a fresh builder per build "
                "so fitted state cannot carry over between folds or experiments"
            )
        if fit_group not in partitions:
            raise DataError(f"fit group '{fit_group}' not in partitions: {sorted(partitions)}")
        if not partitions[fit_group]:
            raise DataError(f"fit group '{fit_group}' is empty")
        self._built = True
        self.fit(list(partitions[fit_group]))
        datasets = {group: self.transform(list(rows)) for group, rows in partitions.items()}
        return Bundle(datasets, self.featurization())


class Batches:
    """A re-iterable batch stream (the `Trainer` needs to loop over it repeatedly).

    Shuffling is deterministic: epoch `e` uses a generator seeded from `(seed, e)`, so a
    run reproduces exactly. `shuffle=True` without a seed raises instead of being random.
    """

    def __init__(
        self,
        dataset: Sequence[Any],
        batch_size: int,
        *,
        shuffle: bool = False,
        seed: int | None = None,
        collate: Callable[[list[Any]], Any] | None = None,
        drop_last: bool = False,
    ) -> None:
        if batch_size <= 0:
            raise DataError("batch_size must be positive")
        if shuffle and seed is None:
            raise DataError("shuffle=True requires an explicit seed")
        self.dataset, self.batch_size = dataset, batch_size
        self.shuffle, self.seed, self.collate, self.drop_last = shuffle, seed, collate, drop_last
        self._epoch = 0

    def __len__(self) -> int:
        n = len(self.dataset)
        return n // self.batch_size if self.drop_last else math.ceil(n / self.batch_size)

    def __iter__(self) -> Iterator[Any]:
        order = list(range(len(self.dataset)))
        if self.shuffle:
            random.Random(f"{self.seed}:{self._epoch}").shuffle(order)
        self._epoch += 1
        for start in range(0, len(order), self.batch_size):
            ids = order[start : start + self.batch_size]
            if self.drop_last and len(ids) < self.batch_size:
                return
            items = [self.dataset[i] for i in ids]
            yield self.collate(items) if self.collate else items


def batched(
    dataset: Sequence[Any],
    batch_size: int,
    *,
    shuffle: bool = False,
    seed: int | None = None,
    collate: Callable[[list[Any]], Any] | None = None,
    drop_last: bool = False,
) -> Batches:
    return Batches(
        dataset, batch_size, shuffle=shuffle, seed=seed, collate=collate, drop_last=drop_last
    )
