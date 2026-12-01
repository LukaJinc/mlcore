"""Boosting-by-round and single-fit tasks, with class weights."""

import math

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("sklearn")

from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.tree import DecisionTreeClassifier  # noqa: E402

from mlcore.core import BinaryAccuracy, Evaluator  # noqa: E402
from mlcore.sklearn import BoostingError, SingleFitTask, WarmStartBoostingTask  # noqa: E402

pytestmark = pytest.mark.sklearn


def data(n: int = 300, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    y = (rng.random(n) > 0.7).astype(int)  # imbalanced
    x = rng.normal(size=(n, 4)) + (2 * y[:, None] - 1) * 1.2
    return x, y


def test_boosting_one_round_per_step_and_loss_falls() -> None:
    batch = data()
    task = WarmStartBoostingTask(HistGradientBoostingClassifier(random_state=0, learning_rate=0.3))
    losses = [task.step(batch).losses["loss"] for _ in range(15)]
    assert task.round == 15 and task.estimator.n_iter_ == 15
    assert losses[-1] < losses[0] and all(math.isfinite(v) for v in losses)


def test_boosting_n_steps_equals_n_round_fit() -> None:
    x, y = data()
    task = WarmStartBoostingTask(HistGradientBoostingClassifier(random_state=0))
    for _ in range(6):
        task.step((x, y))
    direct = HistGradientBoostingClassifier(random_state=0, max_iter=6, early_stopping=False)
    x32 = x.astype(np.float32)  # the task casts to float32
    direct.fit(x32, y)
    assert np.allclose(task.estimator.decision_function(x32), direct.decision_function(x32))


def test_boosting_changed_batch_raises_and_state_round_trips() -> None:
    task = WarmStartBoostingTask(HistGradientBoostingClassifier(random_state=0))
    task.step(data())
    with pytest.raises(BoostingError, match="changed"):
        task.step(data(seed=1))
    other = WarmStartBoostingTask(HistGradientBoostingClassifier(random_state=0))
    other.load_state_dict(task.state_dict())
    x, y = data()
    assert other.round == 1
    assert other.eval_step((x, y))["scores"] == task.eval_step((x, y))["scores"]


def test_boosting_rejects_estimator_without_warm_start() -> None:
    with pytest.raises(BoostingError, match="warm_start"):
        WarmStartBoostingTask(DecisionTreeClassifier())


def test_pos_weight_changes_fit_and_loss() -> None:
    batch = data()
    plain = WarmStartBoostingTask(HistGradientBoostingClassifier(random_state=0))
    weighted = WarmStartBoostingTask(HistGradientBoostingClassifier(random_state=0), pos_weight=4.0)
    for t in (plain, weighted):
        for _ in range(3):
            t.step(batch)
    assert plain.eval_step(batch)["loss"] != weighted.eval_step(batch)["loss"]
    # weighted fit pushes more rows to positive
    assert np.mean(weighted.eval_step(batch)["scores"]) > np.mean(plain.eval_step(batch)["scores"])


@pytest.mark.parametrize(
    "estimator",
    [LogisticRegression(max_iter=200), DecisionTreeClassifier(max_depth=3, random_state=0)],
    ids=["logreg", "tree"],
)
def test_single_fit_scores_finite_and_extra_steps_are_noops(estimator) -> None:  # type: ignore[no-untyped-def]
    batch = data()
    task = SingleFitTask(estimator, pos_weight=2.0)
    first = task.step(batch).losses["loss"]
    assert task.step(batch).losses["loss"] == first
    out = task.eval_step(batch)
    assert len(out["scores"]) == 300 and all(math.isfinite(s) for s in out["scores"])
    assert math.isfinite(out["loss"])
    report = Evaluator([BinaryAccuracy()]).predictions(task, [batch])
    assert report.values["accuracy"] > 0.8


def test_single_fit_deep_tree_has_finite_loss_despite_pure_leaves() -> None:
    task = SingleFitTask(DecisionTreeClassifier(random_state=0))  # fully grown
    batch = data()
    task.step(batch)
    assert math.isfinite(task.eval_step(data(seed=3))["loss"])


def test_single_fit_state_round_trip() -> None:
    task = SingleFitTask(LogisticRegression())
    task.step(data())
    other = SingleFitTask(LogisticRegression())
    other.load_state_dict(task.state_dict())
    assert other.fitted and other.eval_step(data())["scores"] == task.eval_step(data())["scores"]
