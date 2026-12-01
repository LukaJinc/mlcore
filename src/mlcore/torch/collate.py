"""Collate `(x, y)` examples into tensors, for use with `mlcore.core.batched`."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import torch

Collate = Callable[[Sequence[Any]], tuple[Any, torch.Tensor]]


def make_collate(
    x_dtype: torch.dtype | Sequence[torch.dtype] = torch.float32,
    y_dtype: torch.dtype = torch.float32,
) -> Collate:
    """Collate examples `(x, y)` into `(X, Y)` tensors.

    `x` is one array-like (`X` is a tensor; a list is one array-like), or a TUPLE of
    array-likes for a model with several inputs (`X` is a tuple of tensors, one per
    position). For a tuple, give `x_dtype` as one dtype per position, e.g.
    `(torch.float32, torch.long)` for a vector and an integer index. A single dtype
    applies to every position.
    """

    def stack(values: Sequence[Any], dtype: torch.dtype) -> torch.Tensor:
        return torch.stack([torch.as_tensor(v, dtype=dtype) for v in values])

    def collate(items: Sequence[Any]) -> tuple[Any, torch.Tensor]:
        ys = torch.as_tensor([y for _, y in items], dtype=y_dtype)
        first = items[0][0]
        if isinstance(first, tuple):
            n = len(first)
            dtypes = list(x_dtype) if isinstance(x_dtype, Sequence) else [x_dtype] * n
            if len(dtypes) != n:
                raise ValueError(f"x_dtype has {len(dtypes)} entries, examples have {n} inputs")
            return tuple(stack([x[i] for x, _ in items], dtypes[i]) for i in range(n)), ys
        if isinstance(x_dtype, Sequence):
            raise ValueError("x_dtype is a sequence but the examples have a single input")
        return stack([x for x, _ in items], x_dtype), ys

    return collate


#: float32 features and float32 labels (what `BCEWithLogitsLoss` expects)
torch_collate = make_collate()
