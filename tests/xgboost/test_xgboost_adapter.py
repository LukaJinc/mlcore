"""XGBoost runs in a worker process. The strongest test: torch and scikit-learn are loaded
in THIS process, yet the task works, and `xgboost` is never imported here."""

import importlib.util
import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")
pytest.importorskip("sklearn.linear_model")
if importlib.util.find_spec("xgboost") is None:  # find_spec: do NOT import it into this process
    pytest.skip("xgboost not installed", allow_module_level=True)

from mlcore.core import (  # noqa: E402
    BinaryAccuracy,
    Checkpointer,
    Evaluator,
    RunContext,
    Trainer,
    TrainerConfig,
    overfit_check,
)
from mlcore.xgboost import XGBoostError, XGBoostTask  # noqa: E402
from tests.toys.torch_toys import blob_batches  # noqa: E402

pytestmark = pytest.mark.xgboost


def matrix(n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    batches = blob_batches(n, seed, batch_size=n)
    x, y = batches[0]
    return x.numpy(), y.numpy()


@pytest.fixture
def task():  # type: ignore[no-untyped-def]
    t = XGBoostTask({"max_depth": 3, "eta": 0.3}, seed=0, n_rounds=40)
    yield t
    t.close()


def test_trains_next_to_torch_without_importing_xgboost(task: XGBoostTask, tmp_path: Path) -> None:
    train, val = [matrix(400, 0)], [matrix(200, 1)]
    ctx = RunContext.interactive(seed=0, exp_id="xgb")
    ckpt = Checkpointer(tmp_path, ctx)
    cfg = TrainerConfig(max_steps=30, log_every=10, eval_every=10, best_metric="accuracy")
    result = Trainer(
        task, cfg, train, val_data=val, evaluator=Evaluator([BinaryAccuracy()]), checkpointer=ckpt
    ).fit()
    assert result.best_value is not None and result.best_value > 0.9
    assert task.round == 30
    assert "xgboost" not in sys.modules  # isolation holds in the parent
    assert "torch" in sys.modules

    fresh = XGBoostTask({"max_depth": 3, "eta": 0.3}, seed=0)
    try:
        ckpt.restore(fresh, tmp_path / "xgb_best.pth")
        scores_a = task.eval_step(val[0])["scores"]
        # the best checkpoint may be an earlier round, but must score the same rows validly
        assert len(fresh.eval_step(val[0])["scores"]) == len(scores_a)
        ckpt.restore(fresh, tmp_path / "xgb_30.pth")
        assert fresh.eval_step(val[0])["scores"] == pytest.approx(scores_a)
    finally:
        fresh.close()


def test_overfit_check_works_and_restores_state(task: XGBoostTask) -> None:
    batch = matrix(64, 3)
    losses = overfit_check(task, batch, steps=30, target=0.3)
    assert losses[-1] < losses[0]
    assert task.round == 0 and task.state_dict() == {"booster": None, "round": 0}


def test_misuse_raises_clear_errors(task: XGBoostTask) -> None:
    x, y = matrix(64, 0)
    task.step((x, y))
    with pytest.raises(XGBoostError, match="batch changed"):
        task.step((x[:-1], y[:-1]))
    short = XGBoostTask({}, seed=0, n_rounds=1)
    try:
        short.step((x, y))
        with pytest.raises(XGBoostError, match="n_rounds=1"):
            short.step((x, y))
    finally:
        short.close()
    with pytest.raises(XGBoostError, match="predict before"):
        XGBoostTask({}, seed=0).eval_step((x, y))


def test_pos_weight_changes_the_fit_and_reports_a_weighted_loss() -> None:
    x, y = matrix(200, 0)
    plain = XGBoostTask({"max_depth": 3}, seed=0)
    weighted = XGBoostTask({"max_depth": 3}, seed=0, pos_weight=5.0)
    try:
        for t in (plain, weighted):
            for _ in range(3):
                t.step((x, y))
        a, b = plain.eval_step((x, y)), weighted.eval_step((x, y))
        assert a["loss"] != b["loss"] and np.isfinite(b["loss"])
        assert np.mean(b["scores"]) > np.mean(a["scores"])
    finally:
        plain.close()
        weighted.close()
