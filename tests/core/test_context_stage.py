import json
import subprocess
from pathlib import Path
from typing import ClassVar

import pytest

from mlcore.core import (
    ReproducibilityError,
    RunContext,
    Stage,
    StageConfig,
    StageError,
    git_state,
)
from mlcore.core.context import GIT_SHA_ENV


def test_env_override_wins(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv(GIT_SHA_ENV, "abc123")
    assert git_state(tmp_path).sha == "abc123"


def test_no_git_raises_unless_opted_out(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv(GIT_SHA_ENV, raising=False)
    with pytest.raises(ReproducibilityError):
        RunContext.create(exp_id="e", seed=1, out_dir=tmp_path, config={}, repo=tmp_path)
    ctx = RunContext.create(
        exp_id="e", seed=1, out_dir=tmp_path, config={}, repo=tmp_path, require_git=False
    )
    assert ctx.git_sha is None and ctx.git_dirty is None


def test_dirty_flag_detects_untracked_file(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv(GIT_SHA_ENV, raising=False)
    run = lambda *a: subprocess.run(a, cwd=tmp_path, check=True, capture_output=True)  # noqa: E731
    run("git", "init", "-q")
    run("git", "-c", "user.email=t@t", "-c", "user.name=t", "commit", "--allow-empty", "-qm", "x")
    assert git_state(tmp_path).dirty is False
    (tmp_path / "new.txt").write_text("hi")
    assert git_state(tmp_path).dirty is True


def test_metadata_is_json_able_and_records_versions(tmp_path: Path) -> None:
    ctx = RunContext.create(
        exp_id="e",
        seed=7,
        out_dir=tmp_path,
        config={"a": 1},
        packages=("mlcore", "definitely-not-a-package"),
        require_git=False,
    )
    meta = json.loads(json.dumps(ctx.metadata()))
    assert meta["seed"] == 7
    assert meta["versions"]["definitely-not-a-package"] == "not-installed"
    assert meta["versions"]["mlcore"] != "not-installed"


class DemoConfig(StageConfig):
    greeting: str


class DemoStage(Stage[DemoConfig]):
    name: ClassVar[str] = "demo"
    config_cls: ClassVar[type[StageConfig]] = DemoConfig
    require_git: ClassVar[bool] = False
    produce: ClassVar[bool] = True

    def inputs(self, cfg: DemoConfig) -> list[Path]:
        return [cfg.out_dir / "needed.txt"]

    def outputs(self, cfg: DemoConfig) -> list[Path]:
        return [cfg.out_dir / "result.txt"]

    def run(self, cfg: DemoConfig, ctx: RunContext) -> None:
        if self.produce:
            (cfg.out_dir / "result.txt").write_text(cfg.greeting)


def _write_cfg(tmp_path: Path) -> Path:
    cfg = tmp_path / "demo.yaml"
    cfg.write_text(f"exp_id: demo1\nseed: 3\nout_dir: {tmp_path / 'out'}\ngreeting: hello\n")
    return cfg


def test_stage_main_runs_end_to_end(tmp_path: Path) -> None:
    out = tmp_path / "out"
    out.mkdir()
    (out / "needed.txt").write_text("x")
    assert DemoStage.main(["--config", str(_write_cfg(tmp_path))]) == 0
    assert (out / "result.txt").read_text() == "hello"
    meta = json.loads((out / "demo_run_context.json").read_text())
    assert meta["seed"] == 3 and meta["config"]["greeting"] == "hello"
    assert (out / "demo.log").exists()


def test_stage_missing_input_fails_before_running(tmp_path: Path) -> None:
    with pytest.raises(StageError, match="missing inputs"):
        DemoStage.main(["--config", str(_write_cfg(tmp_path))])


def test_stage_unproduced_output_fails(tmp_path: Path) -> None:
    out = tmp_path / "out"
    out.mkdir()
    (out / "needed.txt").write_text("x")

    class Lazy(DemoStage):
        produce: ClassVar[bool] = False

    with pytest.raises(StageError, match="not produced"):
        Lazy.main(["--config", str(_write_cfg(tmp_path))])


def test_stage_requires_config_flag() -> None:
    with pytest.raises(SystemExit):
        DemoStage.main([])
