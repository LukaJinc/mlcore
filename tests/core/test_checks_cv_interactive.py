from typing import Any

import pytest

from mlcore.core import (
    BinaryAccuracy,
    Bundle,
    CheckError,
    DataError,
    Evaluator,
    RunContext,
    SplitError,
    Task,
    TrainerConfig,
    cross_validate,
    interactive,
    overfit_check,
)
from mlcore.core.errors import ReproducibilityError
from mlcore.core.task import StepResult
from tests.core.test_data_splits import MeanCenter
from tests.toys.pure_python import LogisticTask


def labeled_rows(n: int = 120) -> list[dict[str, Any]]:
    return [
        {"id": i, "fold": i % 4, "x": (i % 17) - 8.0, "y": 1 if (i % 17) - 8.0 > 0.5 else 0}
        for i in range(n)
    ]


def collate(items: list[tuple[float, int]]) -> tuple[list[float], list[int]]:
    return [x for x, _ in items], [y for _, y in items]


def test_overfit_check_passes_and_restores_state() -> None:
    task = LogisticTask()
    xs, ys = [-2.0, -1.0, 1.0, 2.0], [0, 0, 1, 1]
    losses = overfit_check(task, (xs, ys), steps=200, target=0.2)
    assert losses[-1] < losses[0]
    assert (task.w, task.b) == (0.0, 0.0)  # untouched after the check


class Stuck(Task):
    def step(self, batch: Any) -> StepResult:
        return StepResult({"loss": 1.0})

    def eval_step(self, batch: Any) -> dict[str, Any]:
        return {}

    def state_dict(self) -> dict[str, Any]:
        return {}

    def load_state_dict(self, state: dict[str, Any]) -> None: ...


def test_overfit_check_fails_for_a_task_that_cannot_learn() -> None:
    with pytest.raises(CheckError, match="failed"):
        overfit_check(Stuck(), None, steps=5, target=0.1)
    with pytest.raises(CheckError, match="no 'nope'"):
        overfit_check(Stuck(), None, steps=5, target=0.1, loss_key="nope")


def run_cv(data: list[dict[str, Any]], **kw: Any) -> Any:
    return cross_validate(
        data,
        "fold",
        builder_factory=MeanCenter,
        task_factory=lambda bundle, seed: LogisticTask(),
        trainer_config=TrainerConfig(max_steps=60, log_every=60, eval_every=60),
        evaluator_factory=lambda: Evaluator([BinaryAccuracy()]),
        batch_size=16,
        seed=10,
        collate=collate,
        **kw,
    )


def test_cross_validate_folds_are_disjoint_cover_all_and_learn() -> None:
    data = labeled_rows()
    seen: list[Bundle] = []
    result = run_cv(data, on_fold_end=lambda f: seen.append(f))  # type: ignore[arg-type]
    assert [f.fold for f in result.folds] == [0, 1, 2, 3]
    assert [f.seed for f in result.folds] == [10, 11, 12, 13]
    assert sum(f.n_val for f in result.folds) == len(data)
    assert all(f.n_fit + f.n_val == len(data) for f in result.folds)
    assert len(seen) == 4
    summary = result.summary()
    assert summary["accuracy"]["mean"] > 0.85 and summary["accuracy"]["std"] >= 0
    assert set(result.records()[0]) >= {"fold", "seed", "n_fit", "n_val", "accuracy"}


def test_cross_validate_id_key_catches_entity_in_two_folds() -> None:
    data = labeled_rows()
    data.append({"id": 0, "fold": 3, "x": 1.0, "y": 1})  # entity 0 also lives in fold 3
    with pytest.raises(SplitError, match=r"id.*leaks"):
        run_cv(data, id_key="id")


def test_cross_validate_input_validation() -> None:
    with pytest.raises(DataError, match="at least 2 folds"):
        run_cv([{**r, "fold": 0} for r in labeled_rows()])
    with pytest.raises(DataError, match="no 'fold'"):
        run_cv([{"id": 1, "x": 1.0, "y": 1}])


def test_interactive_fit_returns_history_records() -> None:
    from tests.toys.pure_python import make_data

    result = interactive.fit(
        LogisticTask(), make_data(128, 0), make_data(64, 1),
        metrics=[BinaryAccuracy()], steps=40, seed=0,
    )  # fmt: skip
    assert result.history[-1]["val_accuracy"] > 0.9
    assert all(isinstance(h, dict) for h in result.history)
    with pytest.raises(ValueError, match="metric"):
        interactive.fit(LogisticTask(), make_data(16, 0), make_data(16, 1), steps=1)


def test_interactive_run_context_never_raises_and_has_no_out_dir(tmp_path: Any) -> None:
    ctx = RunContext.interactive(seed=3, config={"lr": 1})
    assert ctx.out_dir is None and ctx.seed == 3 and ctx.exp_id == "scratch"
    with pytest.raises(ReproducibilityError, match="no out_dir"):
        ctx.write()
    assert ctx.write(tmp_path / "ctx.json").exists()


def test_promote_cell_exports_latest_matching_cell_and_skips_the_caller(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mlcore.core import NotebookError

    history = [
        "",
        "# component: demo\nclass A: ...\n",
        "%autoreload 2\n# component: demo\nclass A:\n    v = 2\n",
        'promote_cell("# component: demo", path)',  # the calling cell: must be skipped
    ]
    monkeypatch.setattr(interactive, "_history", lambda: history)
    out = interactive.promote_cell(
        "# component: demo", tmp_path / "m" / "mod.py", header="import x\n\n"
    )
    assert (
        out.read_text() == "import x\n\n# component: demo\nclass A:\n    v = 2\n"
    )  # latest, no magic
    with pytest.raises(NotebookError, match="no executed cell"):
        interactive.promote_cell("# component: missing", tmp_path / "n.py")


def test_promote_cell_outside_ipython_raises(tmp_path: Any) -> None:
    from mlcore.core import NotebookError

    with pytest.raises(NotebookError, match="IPython"):
        interactive.promote_cell("x", tmp_path / "n.py")
