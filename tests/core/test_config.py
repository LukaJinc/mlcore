from pathlib import Path
from typing import ClassVar

import pytest
from pydantic import BaseModel, ConfigDict, ValidationError

from mlcore.core import ConfigError, SelectorConfig, deep_merge, load_config


class Optim(BaseModel):
    model_config = ConfigDict(extra="forbid")
    lr: float = 1e-3
    epochs: int = 10


class Cfg(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = "x"
    optim: Optim = Optim()


def write(path: Path, text: str) -> Path:
    path.write_text(text)
    return path


def test_deep_merge_replaces_lists_and_merges_dicts() -> None:
    merged = deep_merge({"a": {"b": 1, "c": [1]}}, {"a": {"c": [2]}, "d": 3})
    assert merged == {"a": {"b": 1, "c": [2]}, "d": 3}


def test_base_inheritance_overrides_only_deltas(tmp_path: Path) -> None:
    write(tmp_path / "base.yaml", "name: base\noptim:\n  lr: 0.1\n  epochs: 5\n")
    exp = write(tmp_path / "exp.yaml", "_base_: base.yaml\noptim:\n  epochs: 50\n")
    cfg = load_config(exp, Cfg)
    assert (cfg.name, cfg.optim.lr, cfg.optim.epochs) == ("base", 0.1, 50)


def test_chained_bases(tmp_path: Path) -> None:
    write(tmp_path / "a.yaml", "name: a\n")
    write(tmp_path / "b.yaml", "_base_: a.yaml\noptim:\n  lr: 0.5\n")
    c = write(tmp_path / "c.yaml", "_base_: b.yaml\noptim:\n  epochs: 7\n")
    cfg = load_config(c, Cfg)
    assert (cfg.name, cfg.optim.lr, cfg.optim.epochs) == ("a", 0.5, 7)


def test_cycle_detected(tmp_path: Path) -> None:
    write(tmp_path / "a.yaml", "_base_: b.yaml\n")
    write(tmp_path / "b.yaml", "_base_: a.yaml\n")
    with pytest.raises(ConfigError, match="circular"):
        load_config(tmp_path / "a.yaml", Cfg)


def test_missing_base_names_referrer(tmp_path: Path) -> None:
    exp = write(tmp_path / "exp.yaml", "_base_: nope.yaml\n")
    with pytest.raises(ConfigError, match="referenced from"):
        load_config(exp, Cfg)


def test_typo_key_raises(tmp_path: Path) -> None:
    p = write(tmp_path / "c.yaml", "optim:\n  learning_rate: 1\n")
    with pytest.raises(ValidationError):
        load_config(p, Cfg)


def test_relative_path_uses_root_not_cwd(tmp_path: Path) -> None:
    write(tmp_path / "c.yaml", "name: rooted\n")
    assert load_config("c.yaml", Cfg, root=tmp_path).name == "rooted"


class Vocab(BaseModel):
    model_config = ConfigDict(extra="forbid")
    oov: bool = True


class Kmer(BaseModel):
    model_config = ConfigDict(extra="forbid")
    k: int = 3


class OrgCfg(SelectorConfig):
    options: ClassVar[tuple[str, ...]] = ("vocab", "kmer")
    method: str = "vocab"
    vocab: Vocab = Vocab()
    kmer: Kmer = Kmer()


def test_selector_active_kwargs() -> None:
    cfg = OrgCfg(method="kmer", kmer=Kmer(k=4))
    assert cfg.chosen == "kmer"
    assert cfg.active_kwargs() == {"k": 4}


def test_selector_rejects_unknown_method() -> None:
    with pytest.raises(ValidationError, match="not one of"):
        OrgCfg(method="dnabert")


def test_selector_option_without_field_is_a_declaration_error() -> None:
    class Broken(SelectorConfig):
        options: ClassVar[tuple[str, ...]] = ("ghost",)
        method: str = "ghost"

    with pytest.raises(ConfigError, match="no matching sub-config"):
        Broken()
