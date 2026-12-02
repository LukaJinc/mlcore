import json
from pathlib import Path

import pytest

from mlcore.core import (
    BinaryAccuracy,
    Checkpointer,
    EvalError,
    Evaluator,
    Grouped,
    MeanValue,
    RunContext,
    StdlibMetricLogger,
    Trainer,
    TrainerConfig,
    TrainerError,
    UniqueFraction,
    configure_logging,
)
from tests.toys.pure_python import LogisticTask, make_data


def ctx(tmp_path: Path, exp_id: str = "toy") -> RunContext:
    return RunContext.create(
        exp_id=exp_id, seed=0, out_dir=tmp_path, config={"lr": 0.5}, require_git=False
    )


def test_binary_accuracy_and_mean_value() -> None:
    acc, mean = BinaryAccuracy(), MeanValue("loss")
    out = {"scores": [1.0, -1.0, 2.0, -2.0], "labels": [1, 0, 0, 0], "loss": 0.5}
    acc.update(out)
    mean.update(out)
    mean.update({"loss": 1.5})
    assert acc.compute() == {"accuracy": 0.75}
    assert mean.compute() == {"loss": 1.0}


def test_metric_errors_are_explicit() -> None:
    with pytest.raises(EvalError, match="no data"):
        BinaryAccuracy().compute()
    with pytest.raises(EvalError, match="has no 'scores'"):
        BinaryAccuracy().update({"labels": [1]})


def test_grouped_metric_splits_per_example_values() -> None:
    grouped = Grouped(BinaryAccuracy, "organism")
    grouped.update(
        {
            "organism": ["ecoli", "saureus", "ecoli", "saureus"],
            "scores": [1.0, 1.0, -1.0, -1.0],
            "labels": [1, 0, 0, 0],
            "loss": 0.3,  # per-batch scalar is ignored by group splitting
        }
    )
    assert grouped.compute() == {"accuracy/ecoli": 1.0, "accuracy/saureus": 0.5}


def test_unique_fraction() -> None:
    assert UniqueFraction().compute(["a", "a", "b", "c"]) == {"unique_fraction": 0.75}


def test_evaluator_rejects_duplicate_keys_and_empty_data() -> None:
    task = LogisticTask()
    with pytest.raises(EvalError, match="duplicate"):
        Evaluator([BinaryAccuracy(), BinaryAccuracy()]).predictions(task, make_data(16, 0))
    with pytest.raises(EvalError, match="empty"):
        Evaluator([BinaryAccuracy()]).predictions(task, [])


def make_trainer(tmp_path: Path, **overrides: object) -> tuple[Trainer, Checkpointer, LogisticTask]:
    task = LogisticTask()
    checkpointer = Checkpointer(tmp_path / "ckpt", ctx(tmp_path))
    cfg = TrainerConfig(
        max_steps=60, log_every=20, eval_every=20, checkpoint_every=20, best_metric="accuracy"
    ).model_copy(update=overrides)
    trainer = Trainer(
        task,
        cfg,
        make_data(256, 0),
        val_data=make_data(128, 1),
        evaluator=Evaluator([BinaryAccuracy()]),
        checkpointer=checkpointer,
        loggers=[StdlibMetricLogger(configure_logging("test.trainer"))],
    )
    return trainer, checkpointer, task


def test_trainer_learns_and_writes_named_checkpoints(tmp_path: Path) -> None:
    trainer, checkpointer, task = make_trainer(tmp_path)
    result = trainer.fit()
    assert result.steps == 60
    assert result.history[-1]["val_accuracy"] > 0.9
    names = sorted(p.name for p in (tmp_path / "ckpt").iterdir())
    # latest full state only, best, and final weights
    assert names == ["toy_60.pth", "toy_best.pth", "toy_checkpoint_60.pth"]

    best = checkpointer.load(tmp_path / "ckpt" / "toy_best.pth")
    assert best["meta"]["seed"] == 0 and best["meta"]["config"] == {"lr": 0.5}
    assert best["meta"]["best_metric"] == "accuracy"

    fresh = LogisticTask()
    meta = checkpointer.restore(fresh, tmp_path / "ckpt" / "toy_checkpoint_60.pth")
    assert meta["iteration"] == 60 and (fresh.w, fresh.b) == (task.w, task.b)


def test_on_eval_hook_runs_at_every_eval_step_with_or_without_val_data() -> None:
    seen: list[int] = []
    cfg = TrainerConfig(max_steps=6, log_every=3, eval_every=2)
    Trainer(LogisticTask(), cfg, make_data(16, 0), on_eval=lambda step, _t: seen.append(step)).fit()
    assert seen == [2, 4, 6]


def test_trainer_lower_is_better_selects_minimum(tmp_path: Path) -> None:
    trainer, _, _ = make_trainer(tmp_path, best_metric="accuracy", lower_is_better=True)
    result = trainer.fit()
    accuracies = [h["val_accuracy"] for h in result.history]
    assert result.best_value == min(accuracies)


def test_trainer_misconfiguration_raises(tmp_path: Path) -> None:
    task, cfg = LogisticTask(), TrainerConfig(max_steps=1, log_every=1, eval_every=1)
    with pytest.raises(TrainerError, match="together"):
        Trainer(task, cfg, make_data(16, 0), val_data=make_data(16, 1))
    with pytest.raises(TrainerError, match="re-iterable"):
        Trainer(task, cfg, iter(make_data(16, 0)))
    bad = cfg.model_copy(update={"best_metric": "auroc"})
    trainer = Trainer(
        task,
        bad,
        make_data(16, 0),
        val_data=make_data(16, 1),
        evaluator=Evaluator([BinaryAccuracy()]),
    )
    with pytest.raises(TrainerError, match="best_metric 'auroc'"):
        trainer.fit()


def test_trainer_empty_training_data_raises() -> None:
    cfg = TrainerConfig(max_steps=1, log_every=1, eval_every=1)
    with pytest.raises(TrainerError, match="no batches"):
        Trainer(LogisticTask(), cfg, []).fit()


def test_run_context_file_is_json(tmp_path: Path) -> None:
    path = ctx(tmp_path).write()
    assert json.loads(path.read_text())["exp_id"] == "toy"
