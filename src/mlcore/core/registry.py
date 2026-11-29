"""`Registry[T]`: one name -> class table per component family.

Replaces hand-written `if method == ...: elif ...` dispatchers. Adding an option
is `@registry.register("name")` on the class; no other file needs editing.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from mlcore.core.component import Component, ComponentConfig
from mlcore.core.errors import ArtifactError, ConfigError, RegistryError


class Registry[T: Component]:
    def __init__(self, kind: str) -> None:
        self.kind = kind
        self._classes: dict[str, type[T]] = {}

    def register(self, name: str) -> Callable[[type[T]], type[T]]:
        def decorator(cls: type[T]) -> type[T]:
            if not name:
                raise RegistryError(f"{self.kind}: empty name for {cls.__name__}")
            existing = self._classes.get(name)
            # Re-running a notebook cell re-creates the *same* class (same module and
            # qualified name): replace it. A genuinely different class is still an error.
            if existing is not None and (existing.__module__, existing.__qualname__) != (
                cls.__module__,
                cls.__qualname__,
            ):
                raise RegistryError(
                    f"{self.kind}: '{name}' already registered "
                    f"to {existing.__module__}.{existing.__qualname__}, "
                    f"cannot register {cls.__module__}.{cls.__qualname__}"
                )
            cls.name = name
            self._classes[name] = cls
            return cls

        return decorator

    def get(self, name: str) -> type[T]:
        try:
            return self._classes[name]
        except KeyError:
            raise RegistryError(
                f"unknown {self.kind} '{name}'; known: {', '.join(self.names()) or '(none)'}"
            ) from None

    def build(self, name: str, config: ComponentConfig | dict[str, Any] | None = None) -> T:
        return self.get(name).from_config(config)

    def from_spec(self, spec: dict[str, Any]) -> T:
        """Build from the config-file shape `{"method": name, "config": {...}}`.

        `config` may be omitted (the component's own defaults apply). Any other key raises.
        """
        extra = set(spec) - {"method", "config"}
        if extra or "method" not in spec:
            raise ConfigError(
                f"{self.kind} spec must be {{'method': ..., 'config': ...}}; "
                f"got keys {sorted(spec)}"
            )
        return self.build(spec["method"], spec.get("config"))

    def from_artifact(self, data: dict[str, Any]) -> T:
        """Rebuild a component from `Component.to_artifact_dict()` output."""
        if "method" not in data:
            raise ArtifactError(f"{self.kind} artifact has no 'method' key")
        return self.get(data["method"]).from_artifact_dict(data)

    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._classes))

    def __contains__(self, name: object) -> bool:
        return name in self._classes
