# Stage

A thin pipeline step. It absorbs the boilerplate that every stage script repeated:
`--config` parsing, `_base_` loading, provenance, logging, output directory, input and
output checks. Nothing runs at import time.

## Contract

```python
class StageConfig(BaseModel):     # extra="forbid"
    exp_id: str
    seed: int
    out_dir: Path

class Stage[C: StageConfig](ABC):
    name: ClassVar[str]
    config_cls: ClassVar[type[StageConfig]]     # your subclass of StageConfig
    default_config: ClassVar[str | None] = None # None => --config is required
    require_git: ClassVar[bool] = True
    packages: ClassVar[tuple[str, ...]] = ("mlcore",)  # versions recorded in the context

    def inputs(self, cfg) -> Sequence[Path]: ...   # must exist before run
    def outputs(self, cfg) -> Sequence[Path]: ...  # must exist after run
    @abstractmethod
    def run(self, cfg, ctx: RunContext) -> None: ...

    def execute(self, cfg) -> RunContext
    @classmethod
    def main(cls, argv=None, *, root=None) -> int
```

`execute` order: check inputs (`StageError` if any missing) → create `out_dir` → build
the `RunContext` → configure logging to stderr and `<out_dir>/<name>.log` → write
`<out_dir>/<name>_run_context.json` → seed the stdlib RNG → `run` → check outputs
(`StageError` if any absent).

## Writing a stage

```python
class TrainCfg(StageConfig):
    trainer: TrainerConfig
    data_dir: Path


class Train(Stage[TrainCfg]):
    name = "train"
    config_cls = TrainCfg
    default_config = "config/train/base.yaml"

    def inputs(self, cfg):
        return [cfg.data_dir / "train.csv"]

    def outputs(self, cfg):
        return [cfg.out_dir / "ckpt" / f"{cfg.exp_id}_best.pth"]

    def run(self, cfg, ctx): ...  # build task + data, Trainer(...).fit()


if __name__ == "__main__":
    raise SystemExit(Train.main())
```

Framework seeding (torch, numpy) is the stage's job inside `run`, via the adapter
(`mlcore.torch.seed_everything(cfg.seed)`); `execute` only seeds the stdlib RNG.

## What a Stage is not

It does not infer a dependency graph and does not cache. `inputs`/`outputs` are
declarations that are checked, nothing more. Chain stages by running them in order.

Tests: `tests/core/test_context_stage.py`.
