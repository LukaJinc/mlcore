"""`Component`: a named, config-driven, self-describing building block.

Every pluggable thing (featurizer, model, metric, tracker, ...) subclasses
`Component`, declares a pydantic `Config`, and is registered by name in a
family `Registry`. The artifact dict (`{"method": name, "config": {...}}`) makes a
fitted component reconstructable from JSON without per-method branching.
"""

from __future__ import annotations

from abc import ABC
from typing import Any, ClassVar, Self

from pydantic import BaseModel, ConfigDict

from mlcore.core.errors import ArtifactError


class ComponentConfig(BaseModel):
    """Base for component configs: unknown keys raise instead of being ignored."""

    model_config = ConfigDict(extra="forbid")


class Component(ABC):  # noqa: B024  (abstract by convention; no abstract methods needed)
    """Base class for registrable components."""

    #: Set by `Registry.register`; the selector string used in configs/artifacts.
    name: ClassVar[str] = ""
    #: Subclasses override with their own config model.
    Config: ClassVar[type[ComponentConfig]] = ComponentConfig

    def __init__(self, config: ComponentConfig) -> None:
        if not isinstance(config, self.Config):
            raise TypeError(
                f"{type(self).__name__} expects {self.Config.__name__}, got {type(config).__name__}"
            )
        self.config = config

    @classmethod
    def from_config(cls, config: ComponentConfig | dict[str, Any] | None = None) -> Self:
        """Build from a config object or a plain dict (validated, extras rejected)."""
        if isinstance(config, ComponentConfig):
            return cls(config)
        return cls(cls.Config.model_validate(config or {}))

    # -- self-describing artifacts ------------------------------------------------
    def to_artifact_dict(self) -> dict[str, Any]:
        """JSON-able description sufficient to rebuild this component.

        Subclasses holding fitted state extend this with a `"state"` key.
        """
        if not self.name:
            raise ArtifactError(f"{type(self).__name__} is not registered; it has no name")
        return {"method": self.name, "config": self.config.model_dump(mode="json")}

    @classmethod
    def from_artifact_dict(cls, data: dict[str, Any]) -> Self:
        """Inverse of `to_artifact_dict`. Subclasses with state override this."""
        if "config" not in data:
            raise ArtifactError(f"artifact for {cls.__name__} is missing 'config'")
        return cls(cls.Config.model_validate(data["config"]))
