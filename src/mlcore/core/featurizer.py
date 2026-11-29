"""`Featurizer`: encode raw items to model inputs; optionally decode back (generative use).

Subclass `Component` so featurizers register by name and round-trip through
`to_artifact_dict()` / `Registry.from_artifact()`. Fitted state (vocab, scaler stats) goes in
the artifact's `"state"` key by overriding those two methods.
"""

from __future__ import annotations

from abc import abstractmethod
from typing import Any, ClassVar, Literal

from mlcore.core.component import Component


class Featurizer(Component):
    #: What the encoded output looks like to a model: an integer id, a dense vector, a graph...
    output_kind: ClassVar[Literal["index", "vector", "graph", "tokens"]] = "vector"

    def fit(self, items: list[Any]) -> None:
        """Learn state from training items only (never validation/test). Default: stateless."""

    @abstractmethod
    def encode(self, item: Any) -> Any: ...

    def decode(self, encoded: Any) -> Any:
        """Inverse of `encode`; required only for generative models."""
        raise NotImplementedError(f"{type(self).__name__} does not support decode()")
