"""Cost/size caps for unattended launches: pure logic, no network.

The launcher gathers the two live inputs (instances running, spend in the last 24 h) from vast.ai
and the W&B ledger and passes them in; everything else is deterministic. Limits live in a
committed YAML. Callers may *lower* a limit (`Limits.lowered`) but never raise it: raising means
editing the committed file, i.e. a reviewed change.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field

from mlcore.runs.cell import Cell
from mlcore.runs.profile import ProjectProfile


class Limits(BaseModel):
    model_config = ConfigDict(extra="forbid")

    max_cost_per_request_usd: float = Field(gt=0)
    max_concurrent_instances: int = Field(ge=1)
    max_cost_per_24h_usd: float = Field(gt=0)
    max_cells: int = Field(ge=1)
    max_hours_per_instance: float = Field(gt=0)
    # Estimates are optimistic (host speed varies, no resume on failure).
    safety_margin: float = Field(ge=1.0)

    def lowered(self, **overrides: float) -> Limits:
        """A copy with some limits tightened. Raising a limit raises."""
        data = self.model_dump()
        for k, v in overrides.items():
            if k not in data:
                raise KeyError(f"unknown limit {k!r}")
            ok = v >= data[k] if k == "safety_margin" else v <= data[k]  # bigger margin is tighter
            if not ok:
                raise ValueError(f"limit {k}={v} would loosen the committed value {data[k]}")
            data[k] = v
        return Limits(**data)


class CostModel(BaseModel):
    """Seed timings. Replace with medians of past W&B runs once there is history."""

    model_config = ConfigDict(extra="forbid")

    minutes_per_100_epochs: dict[str, float]  # wall-clock minutes of one cell, by cost class
    default_epochs: int = 30
    instance_overhead_minutes: float = 15.0  # boot, install, data download
    assumed_price_per_hour_usd: float = 0.8


def load_limits(profile: ProjectProfile, root: Path) -> Limits:
    return Limits(**yaml.safe_load((root / profile.limits_path).read_text()))


def load_cost_model(profile: ProjectProfile, root: Path) -> CostModel:
    return CostModel(**yaml.safe_load((root / profile.cost_model_path).read_text()))


@dataclass(frozen=True)
class Estimate:
    n_cells: int
    n_instances: int
    cell_hours: float  # pure training time summed over cells
    hours_per_instance: float  # including overhead, the busiest instance
    cost_usd: float  # including the safety margin


def cell_hours(cell: Cell, model: CostModel) -> float:
    if cell.cost_class not in model.minutes_per_100_epochs:
        raise KeyError(f"no timing for cost class {cell.cost_class!r} in the cost model")
    epochs = cell.epochs or model.default_epochs
    return model.minutes_per_100_epochs[cell.cost_class] * epochs / 100 / 60


def estimate(
    cells: list[Cell],
    model: CostModel,
    limits: Limits,
    *,
    price_per_hour_usd: float | None = None,
    instances_available: int | None = None,
    min_instances: int = 1,
) -> Estimate:
    """Shard cells over the fewest instances that keep each under `max_hours_per_instance`, never
    more than `instances_available`. `min_instances` asks for more parallelism (never more
    instances than cells); if it exceeds what is available the estimate keeps it, so `violations`
    refuses the launch instead of silently running slower."""
    price = (
        price_per_hour_usd if price_per_hour_usd is not None else model.assumed_price_per_hour_usd
    )
    avail = limits.max_concurrent_instances if instances_available is None else instances_available
    total = sum(cell_hours(c, model) for c in cells)
    overhead = model.instance_overhead_minutes / 60
    n = max(1, min(min_instances, len(cells)))
    while n < max(avail, 1) and total / n + overhead > limits.max_hours_per_instance:
        n += 1
    hours_each = total / n + overhead
    cost = (total + overhead * n) * price * limits.safety_margin
    return Estimate(len(cells), n, total, hours_each, cost)


def violations(
    est: Estimate,
    limits: Limits,
    *,
    instances_running: int,
    spend_last_24h_usd: float,
) -> list[str]:
    """Every reason this launch must be refused (empty list = allowed)."""
    out: list[str] = []
    if est.n_cells == 0:
        out.append("request expands to 0 cells")
    if est.n_cells > limits.max_cells:
        out.append(f"{est.n_cells} cells > max_cells {limits.max_cells}")
    if est.hours_per_instance > limits.max_hours_per_instance:
        out.append(
            f"needs {est.hours_per_instance:.2f} h per instance > max_hours_per_instance "
            f"{limits.max_hours_per_instance} even when sharded over {est.n_instances} instance(s)"
        )
    if instances_running + est.n_instances > limits.max_concurrent_instances:
        out.append(
            f"{instances_running} running + {est.n_instances} requested > "
            f"max_concurrent_instances {limits.max_concurrent_instances}"
        )
    if est.cost_usd > limits.max_cost_per_request_usd:
        out.append(
            f"estimated ${est.cost_usd:.2f} > max_cost_per_request_usd "
            f"${limits.max_cost_per_request_usd:.2f}"
        )
    if spend_last_24h_usd + est.cost_usd > limits.max_cost_per_24h_usd:
        out.append(
            f"${spend_last_24h_usd:.2f} spent in last 24h + ${est.cost_usd:.2f} > "
            f"max_cost_per_24h_usd ${limits.max_cost_per_24h_usd:.2f}"
        )
    return out
