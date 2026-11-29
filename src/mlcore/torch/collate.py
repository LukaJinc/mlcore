"""Collate `(x, y)` examples into tensors, for use with `mlcore.core.batched`."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import torch


def make_collate(
    x_dtype: torch.dtype = torch.float32, y_dtype: torch.dtype = torch.float32
) -> Callable[[Sequence[Any]], tuple[torch.Tensor, torch.Tensor]]:
    def collate(items: Sequence[Any]) -> tuple[torch.Tensor, torch.Tensor]:
        xs = torch.stack([torch.as_tensor(x, dtype=x_dtype) for x, _ in items])
        ys = torch.as_tensor([y for _, y in items], dtype=y_dtype)
        return xs, ys

    return collate


#: float32 features and float32 labels (what `BCEWithLogitsLoss` expects)
torch_collate = make_collate()
