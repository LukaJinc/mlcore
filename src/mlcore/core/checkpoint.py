"""`Checkpointer`: `<exp>_<iter>.pth`, `<exp>_best.pth`, `<exp>_checkpoint_<iter>.pth`.

- iter / best: inference weights only (`task.weights()`)
- checkpoint: full training state (`task.state_dict()`), only the latest is kept

Every file embeds the run's provenance (`RunContext.metadata()`) so a single file is
enough to reproduce inference. Serialisation is pluggable: the stdlib default is pickle
(load trusted files only); `mlcore.torch.TorchSerializer` uses `weights_only=True`.
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any, Protocol

from mlcore.core.context import RunContext
from mlcore.core.task import Task

SUFFIX = ".pth"


class Serializer(Protocol):
    def save(self, obj: dict[str, Any], path: Path) -> None: ...
    def load(self, path: Path) -> dict[str, Any]: ...


class PickleSerializer:
    def save(self, obj: dict[str, Any], path: Path) -> None:
        with path.open("wb") as fh:
            pickle.dump(obj, fh)

    def load(self, path: Path) -> dict[str, Any]:
        with path.open("rb") as fh:
            loaded = pickle.load(fh)
        assert isinstance(loaded, dict)
        return loaded


class Checkpointer:
    def __init__(
        self,
        directory: Path,
        ctx: RunContext,
        serializer: Serializer | None = None,
    ) -> None:
        self.directory = directory
        self.ctx = ctx
        self.serializer = serializer or PickleSerializer()
        directory.mkdir(parents=True, exist_ok=True)

    def _path(self, tail: str) -> Path:
        return self.directory / f"{self.ctx.exp_id}_{tail}{SUFFIX}"

    def _write(self, path: Path, kind: str, state: dict[str, Any], extra: dict[str, Any]) -> Path:
        payload = {"kind": kind, "state": state, "meta": {**self.ctx.metadata(), **extra}}
        self.serializer.save(payload, path)
        return path

    def save_weights(self, task: Task, iteration: int) -> Path:
        return self._write(
            self._path(str(iteration)), "weights", task.weights(), {"iteration": iteration}
        )

    def save_best(self, task: Task, iteration: int, metric: str, value: float) -> Path:
        extra = {"iteration": iteration, "best_metric": metric, "best_value": value}
        return self._write(self._path("best"), "best", task.weights(), extra)

    def save_full(self, task: Task, iteration: int) -> Path:
        for old in self.directory.glob(f"{self.ctx.exp_id}_checkpoint_*{SUFFIX}"):
            old.unlink()
        return self._write(
            self._path(f"checkpoint_{iteration}"),
            "full",
            task.state_dict(),
            {"iteration": iteration},
        )

    def load(self, path: Path) -> dict[str, Any]:
        return self.serializer.load(path)

    def restore(self, task: Task, path: Path) -> dict[str, Any]:
        """Load `path` into `task`; returns the embedded metadata."""
        payload = self.load(path)
        task.load_state_dict(payload["state"])
        meta = payload["meta"]
        assert isinstance(meta, dict)
        return meta
