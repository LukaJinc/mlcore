"""`Stage`: a thin pipeline step. A convention, not a DAG framework.

A stage declares its config class, its inputs and outputs, and implements `run`. The base
absorbs the boilerplate every stage script repeated: `--config` parsing, `_base_` config
loading, run provenance, logging, output-dir creation and input/output checks. Nothing
runs at import time, so stages are importable and testable.
"""

from __future__ import annotations

import argparse
import json
from abc import ABC, abstractmethod
from collections.abc import Sequence
from pathlib import Path
from typing import ClassVar, cast

from pydantic import BaseModel, ConfigDict

from mlcore.core.config import load_config
from mlcore.core.context import RunContext, seed_python
from mlcore.core.errors import StageError
from mlcore.core.log import configure_logging


class StageConfig(BaseModel):
    """Fields every stage needs. Subclass and add stage-specific fields."""

    model_config = ConfigDict(extra="forbid")

    exp_id: str
    seed: int
    out_dir: Path


class Stage[C: StageConfig](ABC):
    name: ClassVar[str]
    config_cls: ClassVar[type[StageConfig]] = StageConfig
    #: Path used when `--config` is omitted (None = `--config` is required).
    default_config: ClassVar[str | None] = None
    #: Set False for stages that legitimately run outside a git checkout.
    require_git: ClassVar[bool] = True
    #: Library names whose versions are recorded in the run context.
    packages: ClassVar[tuple[str, ...]] = ("mlcore",)

    def inputs(self, cfg: C) -> Sequence[Path]:
        return ()

    def outputs(self, cfg: C) -> Sequence[Path]:
        return ()

    @abstractmethod
    def run(self, cfg: C, ctx: RunContext) -> None: ...

    def execute(self, cfg: C) -> RunContext:
        """Run with provenance, logging and input/output checks."""
        missing = [str(p) for p in self.inputs(cfg) if not p.exists()]
        if missing:
            raise StageError(f"{self.name}: missing inputs: {', '.join(missing)}")
        cfg.out_dir.mkdir(parents=True, exist_ok=True)
        ctx = RunContext.create(
            exp_id=cfg.exp_id,
            seed=cfg.seed,
            out_dir=cfg.out_dir,
            config=json.loads(cfg.model_dump_json()),
            packages=self.packages,
            require_git=self.require_git,
        )
        logger = configure_logging(
            f"mlcore.stage.{self.name}", log_file=cfg.out_dir / f"{self.name}.log"
        )
        ctx.write(cfg.out_dir / f"{self.name}_run_context.json")
        seed_python(cfg.seed)
        logger.info(
            "start %s exp_id=%s seed=%d git=%s", self.name, cfg.exp_id, cfg.seed, ctx.git_sha
        )
        self.run(cfg, ctx)
        absent = [str(p) for p in self.outputs(cfg) if not p.exists()]
        if absent:
            raise StageError(f"{self.name}: declared outputs not produced: {', '.join(absent)}")
        logger.info("done %s", self.name)
        return ctx

    @classmethod
    def main(cls, argv: Sequence[str] | None = None, *, root: Path | None = None) -> int:
        parser = argparse.ArgumentParser(prog=cls.name)
        parser.add_argument(
            "--config", default=cls.default_config, required=cls.default_config is None
        )
        args = parser.parse_args(argv)
        cfg = cast(C, load_config(args.config, cls.config_cls, root=root))
        cls().execute(cfg)
        return 0
