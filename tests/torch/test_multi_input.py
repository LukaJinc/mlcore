"""Tuple inputs, class-weighted loss and tuple collate for `SupervisedTask`."""

import math

import pytest

torch = pytest.importorskip("torch")

from mlcore.core import batched, interactive, overfit_check  # noqa: E402
from mlcore.torch import SupervisedTask, make_collate, resolve_device  # noqa: E402
from torch import nn  # noqa: E402

pytestmark = pytest.mark.torch


class TwoInput(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.emb = nn.Embedding(3, 4)
        self.head = nn.Linear(4 + 2, 1)

    def forward(self, vec: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        return self.head(torch.cat([vec, self.emb(idx)], dim=-1)).squeeze(-1)


def examples(n: int = 64) -> list:  # type: ignore[type-arg]
    g = torch.Generator().manual_seed(0)
    out = []
    for i in range(n):
        y = float(i % 2)
        out.append((([float(torch.randn(1, generator=g)) + 2 * y - 1, 0.5], i % 3), y))
    return out


def make_task(**kw) -> SupervisedTask:  # type: ignore[no-untyped-def]
    torch.manual_seed(0)
    model = TwoInput()
    return SupervisedTask(
        model, torch.optim.Adam(model.parameters(), lr=0.05), None, resolve_device("cpu"), **kw
    )


def test_tuple_collate_gives_per_position_dtypes() -> None:
    collate = make_collate((torch.float32, torch.long))
    (vec, idx), y = collate(examples(4))
    assert vec.dtype == torch.float32 and vec.shape == (4, 2)
    assert idx.dtype == torch.long and idx.shape == (4,) and y.shape == (4,)


def test_collate_dtype_arity_mismatch_raises() -> None:
    with pytest.raises(ValueError, match="entries"):
        make_collate((torch.float32,) * 3)(examples(2))
    with pytest.raises(ValueError, match="single input"):
        make_collate((torch.float32, torch.long))([([1.0], 0.0)])


def test_tuple_input_step_eval_and_overfit() -> None:
    batches = batched(examples(), 16, collate=make_collate((torch.float32, torch.long)))
    task = make_task()
    out = task.eval_step(next(iter(batches)))
    assert len(out["scores"]) == 16 and math.isfinite(out["loss"])
    overfit_check(make_task(), next(iter(batches)), steps=200, target=0.3)


def test_pos_weight_matches_manual_weighted_bce() -> None:
    batch = next(iter(batched(examples(8), 8, collate=make_collate((torch.float32, torch.long)))))
    plain, weighted = make_task().eval_step(batch), make_task(pos_weight=3.0).eval_step(batch)
    s = torch.tensor(plain["scores"])
    y = torch.tensor(plain["labels"])
    manual = -(3.0 * y * torch.log(torch.sigmoid(s)) + (1 - y) * torch.log(1 - torch.sigmoid(s)))
    assert weighted["loss"] == pytest.approx(float(manual.mean()), rel=1e-5)
    assert weighted["loss"] != pytest.approx(plain["loss"])


def test_pos_weight_with_explicit_loss_raises() -> None:
    model = TwoInput()
    with pytest.raises(ValueError, match="not both"):
        SupervisedTask(
            model,
            torch.optim.Adam(model.parameters()),
            nn.MSELoss(),
            torch.device("cpu"),
            pos_weight=2.0,
        )


def test_state_round_trip_keeps_predictions() -> None:
    batch = next(iter(batched(examples(8), 8, collate=make_collate((torch.float32, torch.long)))))
    a = make_task()
    for _ in range(3):
        a.step(batch)
    b = make_task()
    b.load_state_dict(a.state_dict())
    assert a.eval_step(batch)["scores"] == b.eval_step(batch)["scores"]
    assert interactive is not None
