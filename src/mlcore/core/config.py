"""YAML config loading with `_base_` inheritance, plus the selector-config helper.

Differences from the soamp original this was lifted from:
- no `parents[3]` repo-root guessing: relative paths resolve against `root` (default: cwd)
- `_base_` cycles are detected and reported
- a missing base file raises `ConfigError` naming the referencing file
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, ClassVar

import yaml
from pydantic import BaseModel, ConfigDict, model_validator

from mlcore.core.errors import ConfigError

BASE_KEY = "_base_"


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursive dict merge; lists and scalars in `override` replace `base`."""
    out = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def _load_with_base(path: Path, seen: tuple[Path, ...]) -> dict[str, Any]:
    path = path.resolve()
    if path in seen:
        chain = " -> ".join(p.name for p in (*seen, path))
        raise ConfigError(f"circular {BASE_KEY} chain: {chain}")
    if not path.is_file():
        referenced_by = f" (referenced from {seen[-1]})" if seen else ""
        raise ConfigError(f"config file not found: {path}{referenced_by}")
    raw = yaml.safe_load(path.read_text()) or {}
    if not isinstance(raw, dict):
        raise ConfigError(f"{path}: top level must be a mapping, got {type(raw).__name__}")
    base_name = raw.pop(BASE_KEY, None)
    if base_name is None:
        return raw
    if not isinstance(base_name, str):
        raise ConfigError(f"{path}: {BASE_KEY} must be a file name string")
    base = _load_with_base(path.parent / base_name, (*seen, path))
    return deep_merge(base, raw)


def load_raw_config(path: str | Path, root: Path | None = None) -> dict[str, Any]:
    """Resolve the `_base_` chain and return the merged, unvalidated dict."""
    p = Path(path)
    if not p.is_absolute():
        p = (root or Path.cwd()) / p
    return _load_with_base(p, ())


def load_config[M: BaseModel](path: str | Path, schema: type[M], root: Path | None = None) -> M:
    """Load YAML (with `_base_` inheritance) and validate against `schema`."""
    return schema.model_validate(load_raw_config(path, root))


class SelectorConfig(BaseModel):
    """Config with a selector string plus one sub-config per option.

    Replaces the hand-written triple of (known-names tuple, validator,
    `active_kwargs`) repeated across soamp's featurizer/model configs::

        class OrganismCfg(SelectorConfig):
            options: ClassVar[tuple[str, ...]] = ("vocab", "kmer")
            method: str = "vocab"
            vocab: VocabCfg = VocabCfg()
            kmer: KmerCfg = KmerCfg()
    """

    model_config = ConfigDict(extra="forbid")

    #: Name of the selector field and the legal option names (each must be a field).
    selector: ClassVar[str] = "method"
    options: ClassVar[tuple[str, ...]] = ()

    @model_validator(mode="after")
    def _selector_is_known(self) -> SelectorConfig:
        for option in self.options:
            if option not in type(self).model_fields:
                raise ConfigError(
                    f"{type(self).__name__}: option '{option}' has no matching sub-config field"
                )
        chosen = getattr(self, self.selector)
        if chosen not in self.options:
            raise ValueError(f"{self.selector}='{chosen}' is not one of {', '.join(self.options)}")
        return self

    @property
    def chosen(self) -> str:
        return str(getattr(self, self.selector))

    def active_config(self) -> BaseModel:
        sub = getattr(self, self.chosen)
        assert isinstance(sub, BaseModel)
        return sub

    def active_kwargs(self) -> dict[str, Any]:
        return self.active_config().model_dump()
