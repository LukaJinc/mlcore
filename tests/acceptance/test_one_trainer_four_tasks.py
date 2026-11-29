"""The design's acceptance test: ONE Trainer/Checkpointer/Evaluator runs a pure-python
classifier, a torch classifier, an sklearn classifier and a torch VAE (generative),
unchanged. If `Task` is the wrong abstraction, this is where it breaks.
"""

from pathlib import Path
from typing import Any

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")
sk_linear = pytest.importorskip("sklearn.linear_model")

from mlcore.core import (  # noqa: E402
    BinaryAccuracy,
    Checkpointer,
    Evaluator,
    MeanValue,
    Metric,
    RunContext,
    Sampler,
    Task,
    Trainer,
    TrainerConfig,
)
from mlcore.sklearn import PartialFitTask  # noqa: E402
from mlcore.torch import TorchSerializer, resolve_device  # noqa: E402
from tests.toys.pure_python import LogisticTask  # noqa: E402
from tests.toys.pure_python import make_data as py_data  # noqa: E402
from tests.toys.torch_toys import (  # noqa: E402
    MeanDistanceToTarget,
    VAETask,
    blob_batches,
    gaussian_batches,
    make_classifier,
)

pytestmark = [pytest.mark.torch, pytest.mark.sklearn]


def sk_batches(n: int, seed: int) -> list[tuple[Any, Any]]:
    return [(x.numpy(), y.numpy().astype(int)) for x, y in blob_batches(n, seed)]


def run(
    task: Task,
    train: list[Any],
    val: list[Any],
    metrics: list[Metric],
    tmp_path: Path,
    *,
    best: str,
    lower: bool,
    serializer: Any = None,
    steps: int = 80,
):
    ctx = RunContext.create(
        exp_id="acc", seed=11, out_dir=tmp_path, config={"steps": steps}, require_git=False
    )
    ckpt = Checkpointer(tmp_path / "ckpt", ctx, serializer)
    cfg = TrainerConfig(
        max_steps=steps,
        log_every=20,
        eval_every=20,
        checkpoint_every=40,
        best_metric=best,
        lower_is_better=lower,
    )
    evaluator = Evaluator(metrics)
    result = Trainer(task, cfg, train, val_data=val, evaluator=evaluator, checkpointer=ckpt).fit()
    return result, ckpt


def assert_files_and_provenance(ckpt: Checkpointer, tmp_path: Path) -> None:
    assert sorted(p.name for p in (tmp_path / "ckpt").iterdir()) == [
        "acc_80.pth",
        "acc_best.pth",
        "acc_checkpoint_80.pth",
    ]
    meta = ckpt.load(tmp_path / "ckpt" / "acc_best.pth")["meta"]
    assert meta["seed"] == 11 and meta["config"] == {"steps": 80}
    assert "mlcore" in meta["versions"]


def test_pure_python_classifier(tmp_path: Path) -> None:
    task = LogisticTask()
    result, ckpt = run(
        task,
        py_data(256, 0),
        py_data(128, 1),
        [BinaryAccuracy()],
        tmp_path,
        best="accuracy",
        lower=False,
    )
    assert result.best_value is not None and result.best_value > 0.9
    assert_files_and_provenance(ckpt, tmp_path)


def test_torch_classifier(tmp_path: Path) -> None:
    task = make_classifier(resolve_device("cpu"))
    val = blob_batches(128, 1)
    result, ckpt = run(
        task,
        blob_batches(256, 0),
        val,
        [BinaryAccuracy(), MeanValue("loss", "val_bce")],
        tmp_path,
        best="accuracy",
        lower=False,
        serializer=TorchSerializer(),
    )
    assert result.best_value is not None and result.best_value > 0.9
    assert_files_and_provenance(ckpt, tmp_path)

    fresh = make_classifier(resolve_device("cpu"))
    before = Evaluator([BinaryAccuracy()]).predictions(fresh, val).values["accuracy"]
    ckpt.restore(fresh, tmp_path / "ckpt" / "acc_checkpoint_80.pth")
    after = Evaluator([BinaryAccuracy()]).predictions(fresh, val).values["accuracy"]
    assert after == pytest.approx(result.history[-1]["val_accuracy"]) and after > before


def test_sklearn_classifier(tmp_path: Path) -> None:
    task = PartialFitTask(sk_linear.SGDClassifier(loss="log_loss", random_state=0), classes=[0, 1])
    val = sk_batches(128, 1)
    result, ckpt = run(
        task, sk_batches(256, 0), val, [BinaryAccuracy()], tmp_path, best="accuracy", lower=False
    )
    assert result.best_value is not None and result.best_value > 0.9
    assert_files_and_provenance(ckpt, tmp_path)

    fresh = PartialFitTask(sk_linear.SGDClassifier(loss="log_loss"), classes=[0, 1])
    ckpt.restore(fresh, tmp_path / "ckpt" / "acc_checkpoint_80.pth")
    assert Evaluator([BinaryAccuracy()]).predictions(fresh, val).values[
        "accuracy"
    ] == pytest.approx(result.history[-1]["val_accuracy"])


def test_torch_vae_generative_through_same_trainer(tmp_path: Path) -> None:
    task = VAETask()
    assert isinstance(task, Sampler)  # capability, not inheritance
    sample_ev = Evaluator(sample_metrics=[MeanDistanceToTarget()])
    before = sample_ev.samples(task, 512, seed=0).values["mean_distance"]

    result, _ = run(
        task,
        gaussian_batches(1024, 0),
        gaussian_batches(256, 1),
        [MeanValue("loss", "loss")],
        tmp_path,
        best="loss",
        lower=True,
        serializer=TorchSerializer(),
        steps=300,
    )
    after = sample_ev.samples(task, 512, seed=0).values["mean_distance"]
    assert after < before / 2, (before, after)
    assert result.best_step is not None
    report = sample_ev.samples(task, 512, seed=0)
    assert report.meta["kind"] == "samples" and report.meta["seed"] == 0
