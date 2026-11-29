"""Logging: stdlib `logging` for process output, `MetricLogger` for experiment metrics.

Business logic calls `MetricLogger.log(...)`; whether that goes to the console, a file
or a tracker (wandb adapter) is decided by which adapter the stage wires in.
"""

from __future__ import annotations

import logging
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Protocol

_HANDLER_NAME = "mlcore"


def configure_logging(
    name: str, level: int = logging.INFO, log_file: Path | None = None
) -> logging.Logger:
    """Idempotently attach a stderr handler (and optional file handler) to `name`."""
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.propagate = False
    for handler in list(logger.handlers):
        if handler.get_name() == _HANDLER_NAME:
            logger.removeHandler(handler)
            handler.close()
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stderr)]
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file))
    for handler in handlers:
        handler.set_name(_HANDLER_NAME)
        handler.setFormatter(fmt)
        logger.addHandler(handler)
    return logger


class MetricLogger(Protocol):
    def log(self, metrics: Mapping[str, float], step: int) -> None: ...


class StdlibMetricLogger:
    """Writes metrics as one log line per call."""

    def __init__(self, logger: logging.Logger) -> None:
        self._logger = logger

    def log(self, metrics: Mapping[str, float], step: int) -> None:
        body = " ".join(f"{k}={v:.5g}" for k, v in metrics.items())
        self._logger.info("step %d %s", step, body)
