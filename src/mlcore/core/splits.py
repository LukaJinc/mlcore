"""Split helpers: apply a split to rows, then check it for leakage and balance.

Split *algorithms* (clustering, stratification, ...) are domain-specific and live in
projects; what repeats in every split notebook is applying the result and auditing it.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, Protocol

from mlcore.core.data import Partitions, Row
from mlcore.core.errors import SplitError

#: group name -> row indices into the original rows
Split = dict[str, list[int]]


class Splitter(Protocol):
    def split(self, rows: Sequence[Row]) -> Split: ...


def apply_split(rows: Sequence[Row], split: Split, *, complete: bool = True) -> Partitions:
    """Materialise a `Split` into row groups.

    Raises if an index is out of range, appears twice (in one or several groups), or, when
    `complete=True`, if some row was assigned to no group.
    """
    n = len(rows)
    seen: dict[int, str] = {}
    for group, indices in split.items():
        for i in indices:
            if not 0 <= i < n:
                raise SplitError(f"group '{group}': index {i} out of range for {n} rows")
            if i in seen:
                raise SplitError(f"row {i} assigned to both '{seen[i]}' and '{group}'")
            seen[i] = group
    if complete and len(seen) != n:
        raise SplitError(f"{n - len(seen)} of {n} rows were assigned to no group")
    return {group: [rows[i] for i in indices] for group, indices in split.items()}


def assert_disjoint(partitions: Partitions, key: str) -> None:
    """Raise `SplitError` if any value of `row[key]` occurs in more than one group.

    Use the *entity* id (e.g. a peptide id), not the row: the same entity under two
    conditions in different groups is leakage even though the rows differ.
    """
    owner: dict[Any, str] = {}
    leaks: dict[tuple[str, str], list[Any]] = {}
    for group, rows in partitions.items():
        for row in rows:
            if key not in row:
                raise SplitError(f"row in group '{group}' has no '{key}'")
            value = row[key]
            first = owner.setdefault(value, group)
            if first != group:
                leaks.setdefault((first, group), []).append(value)
    if leaks:
        detail = "; ".join(
            f"{a} / {b}: {len(set(ids))} shared (e.g. {sorted(set(ids), key=str)[:3]})"
            for (a, b), ids in sorted(leaks.items())
        )
        raise SplitError(f"'{key}' leaks across groups: {detail}")


def group_report(partitions: Partitions, **columns: Callable[[Row], float]) -> list[dict[str, Any]]:
    """Per-group size and the mean of each column function (a boolean gives a fraction).

    `group_report(p, active=lambda r: r["label"] == "active")` ->
    `[{"group": "fit", "n": 800, "active": 0.62}, ...]`; feeds `pandas.DataFrame` directly.
    """
    out: list[dict[str, Any]] = []
    for group, rows in partitions.items():
        record: dict[str, Any] = {"group": group, "n": len(rows)}
        for name, fn in columns.items():
            record[name] = sum(float(fn(r)) for r in rows) / len(rows) if rows else float("nan")
        out.append(record)
    return out
