import json
from pathlib import Path

import pytest

pytest.importorskip("wandb")

from mlcore.core import BinaryAccuracy, RunContext, interactive
from mlcore.wandb import WandbLogger, init_run, log_json_artifact
from tests.toys.pure_python import LogisticTask, make_data

pytestmark = pytest.mark.wandb


def test_offline_run_gets_config_from_ctx_and_logs_metrics_and_artifact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("WANDB_SILENT", "true")
    ctx = RunContext.interactive(seed=7, config={"lr": 0.5}, exp_id="wb-test")
    run = init_run("mlcore-tests", ctx, mode="offline", dir=str(tmp_path))
    try:
        assert run.name == "wb-test"
        assert run.config["seed"] == 7 and run.config["config"] == {
            "lr": 0.5
        }  # from ctx, not retyped
        result = interactive.fit(
            LogisticTask(), make_data(128, 0), make_data(64, 1),
            metrics=[BinaryAccuracy()], steps=20, loggers=[WandbLogger(run)],
        )  # fmt: skip
        assert result.history
        log_json_artifact(run, "thresholds", {"ecoli": 32, "saureus": 128})
    finally:
        run.finish()
    logged = list(tmp_path.rglob("*.wandb"))
    assert logged, "offline run wrote no .wandb file"
    assert json.loads(json.dumps(ctx.metadata()))["seed"] == 7
