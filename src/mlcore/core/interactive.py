"""Notebook convenience: `fit` is a thin wrapper over `Trainer`, not a second loop."""

from __future__ import annotations

import importlib
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

from mlcore.core.context import seed_python
from mlcore.core.errors import NotebookError
from mlcore.core.evaluator import Evaluator
from mlcore.core.log import MetricLogger, StdlibMetricLogger, configure_logging
from mlcore.core.metrics import Metric
from mlcore.core.task import Task
from mlcore.core.trainer import Trainer, TrainerConfig, TrainResult


def fit(
    task: Task,
    train: Iterable[Any],
    val: Iterable[Any] | None = None,
    *,
    metrics: Sequence[Metric] = (),
    steps: int,
    eval_every: int | None = None,
    log_every: int | None = None,
    seed: int | None = None,
    loggers: Sequence[MetricLogger] | None = None,
) -> TrainResult:
    """Train `task` for `steps` steps, evaluating on `val` if given. No checkpoints.

    `eval_every` and `log_every` default to `max(1, steps // 10)`. `seed` seeds the stdlib
    RNG only; seed your framework yourself (e.g. `mlcore.torch.seed_everything`).
    `result.history` is a list of dicts: `pandas.DataFrame(result.history)`.
    """
    if val is not None and not metrics:
        raise ValueError("val data needs at least one metric")
    if seed is not None:
        seed_python(seed)
    default = max(1, steps // 10)
    config = TrainerConfig(
        max_steps=steps, log_every=log_every or default, eval_every=eval_every or default
    )
    sinks = (
        loggers
        if loggers is not None
        else [StdlibMetricLogger(configure_logging("mlcore.interactive"))]
    )
    return Trainer(
        task,
        config,
        train,
        val_data=val,
        evaluator=Evaluator(metrics) if val is not None else None,
        loggers=sinks,
    ).fit()


def _history() -> list[str]:
    """Source of every executed cell (IPython's `In`). Imported lazily: IPython is optional."""
    try:
        ipython = importlib.import_module("IPython").get_ipython()
    except ImportError:
        ipython = None
    if ipython is None:
        raise NotebookError("promote_cell only works inside an IPython/Jupyter session")
    return list(ipython.user_ns["In"])


def promote_cell(marker: str, path: Path, *, header: str = "") -> Path:
    """Write the most recent executed cell containing `marker` to `path` as a module.

    Tag the component cell with a comment (`# component: zscore`), then
    `promote_cell("# component: zscore", Path("src/pkg/builders.py"), header=imports)`.
    IPython magic lines (`%...`) are dropped; `header` supplies the imports the cell relied
    on. Cells that themselves call `promote_cell` are skipped, so the call never exports
    itself. Review the file, import it back, delete the cell.
    """
    for source in reversed(_history()):
        if marker in source and "promote_cell" not in source:
            body = "\n".join(ln for ln in source.splitlines() if not ln.lstrip().startswith("%"))
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(header + body.rstrip() + "\n")
            return path
    raise NotebookError(f"no executed cell contains {marker!r}")
