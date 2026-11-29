import os

import pytest

torch = pytest.importorskip("torch")

from mlcore.torch import TorchSerializer, resolve_device, seed_everything  # noqa: E402
from mlcore.torch.device import DeviceError  # noqa: E402

pytestmark = pytest.mark.torch


def test_resolve_device_auto_and_explicit() -> None:
    assert resolve_device("auto").type in {"cpu", "cuda", "mps"}
    assert resolve_device("cpu").type == "cpu"
    if not torch.cuda.is_available():
        with pytest.raises(DeviceError, match="CUDA"):
            resolve_device("cuda")


def test_seed_everything_is_reproducible_and_exports_hashseed() -> None:
    seed_everything(5)
    a = torch.rand(3)
    seed_everything(5)
    assert torch.equal(a, torch.rand(3))
    assert os.environ["PYTHONHASHSEED"] == "5"


def test_torch_serializer_round_trip_weights_only(tmp_path) -> None:  # type: ignore[no-untyped-def]
    ser, path = TorchSerializer(), tmp_path / "x.pth"
    ser.save({"state": {"w": torch.ones(2)}, "meta": {"seed": 1, "tags": ["a"]}}, path)
    loaded = ser.load(path)
    assert torch.equal(loaded["state"]["w"], torch.ones(2)) and loaded["meta"]["seed"] == 1


def test_torch_collate_with_batched_trains_a_supervised_task() -> None:
    from mlcore.core import BinaryAccuracy, batched, interactive
    from mlcore.torch import torch_collate
    from tests.toys.torch_toys import blob_batches, make_classifier

    def flatten(batches: list) -> list:  # type: ignore[type-arg]
        return [(x[i].tolist(), float(y[i])) for x, y in batches for i in range(len(y))]

    train = batched(flatten(blob_batches(256, 0)), 32, shuffle=True, seed=0, collate=torch_collate)
    val = batched(flatten(blob_batches(128, 1)), 64, collate=torch_collate)
    x, y = next(iter(train))
    assert x.dtype == torch.float32 and x.shape == (32, 4) and y.shape == (32,)
    result = interactive.fit(
        make_classifier(resolve_device("cpu")), train, val, metrics=[BinaryAccuracy()], steps=80
    )
    assert result.history[-1]["val_accuracy"] > 0.9
