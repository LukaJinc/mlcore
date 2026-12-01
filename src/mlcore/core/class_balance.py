"""Class weights for `BCEWithLogitsLoss(pos_weight=...)` and tree sample weights (stdlib)."""

from __future__ import annotations

from collections.abc import Sequence

from mlcore.core.errors import MlcoreError


class ClassBalanceError(MlcoreError):
    """A class is absent (the weight is undefined), or the mode is unknown."""


def compute_pos_weight(labels: Sequence[int | float]) -> float:
    """`n_negative / n_positive`: the standard `pos_weight` (both classes count equally)."""
    n_pos = sum(1 for y in labels if y == 1)
    n_neg = sum(1 for y in labels if y == 0)
    if n_pos == 0 or n_neg == 0:
        raise ClassBalanceError(f"pos_weight undefined: n_positive={n_pos}, n_negative={n_neg}")
    return n_neg / n_pos


def resolve_pos_weight(
    mode: str, fixed: float | None, labels: Sequence[int | float]
) -> float | None:
    """`auto`: computed from `labels` (pass the FIT labels only); `fixed`: `fixed`; `none`: None."""
    if mode == "auto":
        return compute_pos_weight(labels)
    if mode == "fixed":
        if fixed is None or fixed <= 0:
            raise ClassBalanceError("mode 'fixed' needs a positive fixed weight")
        return float(fixed)
    if mode == "none":
        return None
    raise ClassBalanceError(f"unknown class-balance mode {mode!r}; use auto, fixed or none")
