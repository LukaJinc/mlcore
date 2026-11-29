"""Weights & Biases adapter (extra: `wandb`). The `wandb` import is deferred to first use."""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

from mlcore.core import RunContext


class WandbLogger:
    """A `MetricLogger` that forwards to a wandb run."""

    def __init__(self, run: Any) -> None:
        self._run = run

    def log(self, metrics: Mapping[str, float], step: int) -> None:
        self._run.log(dict(metrics), step=step)


def init_run(
    project: str,
    ctx: RunContext,
    *,
    run_name: str | None = None,
    mode: str | None = None,
    group: str | None = None,
    tags: list[str] | None = None,
    **init_kwargs: Any,
) -> Any:
    """Start a run whose config IS `ctx.metadata()`: seed, git SHA, versions, resolved config.

    The tracked config therefore comes from the real run objects and is never retyped.
    `mode="offline"` records locally without network. Returns the wandb run.
    """
    import wandb

    kwargs: dict[str, Any] = {
        "project": project,
        "name": run_name or ctx.exp_id,
        "config": ctx.metadata(),
        **init_kwargs,
    }
    for key, value in (("mode", mode), ("group", group), ("tags", tags)):
        if value is not None:
            kwargs[key] = value
    return wandb.init(**kwargs)


def log_json_artifact(
    run: Any, name: str, payload: Mapping[str, Any], *, kind: str = "config"
) -> Any:
    """Log a JSON-able dict (thresholds, split provenance, ...) as a versioned artifact."""
    import wandb

    artifact = wandb.Artifact(name, type=kind)
    with artifact.new_file(f"{name}.json", mode="w") as handle:
        handle.write(json.dumps(payload, indent=2, sort_keys=True, default=str))
    return run.log_artifact(artifact)


__all__ = ["WandbLogger", "init_run", "log_json_artifact"]
