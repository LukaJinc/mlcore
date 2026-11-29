"""PyTorch adapter. Requires the `torch` extra."""

from mlcore.torch.collate import make_collate, torch_collate
from mlcore.torch.device import resolve_device
from mlcore.torch.seeding import seed_everything
from mlcore.torch.serializer import TorchSerializer
from mlcore.torch.supervised import SupervisedTask

__all__ = [
    "SupervisedTask",
    "TorchSerializer",
    "make_collate",
    "resolve_device",
    "seed_everything",
    "torch_collate",
]
