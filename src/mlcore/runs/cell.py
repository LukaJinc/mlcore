"""A cell: one training-entrypoint run (one W&B run), as the launch machinery sees it."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Cell:
    exp_id: str  # the W&B run name, the cell-config file stem and the train script's `exp_id`
    cost_class: str  # key into the cost model (e.g. a peptide representation)
    epochs: int | None  # None: the cost model's default
    config: dict[str, Any]  # YAML body of the cell config (without `_base_`)
    meta: dict[str, str] = field(default_factory=dict)  # free labels for summaries (e.g. model)
