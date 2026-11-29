"""Checkpoint serializer using `torch.save`; loading uses `weights_only=True` (no pickle)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch


class TorchSerializer:
    def save(self, obj: dict[str, Any], path: Path) -> None:
        torch.save(obj, path)

    def load(self, path: Path) -> dict[str, Any]:
        loaded = torch.load(path, weights_only=True, map_location="cpu")
        assert isinstance(loaded, dict)
        return loaded
