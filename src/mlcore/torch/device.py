"""Single place that decides which torch device to use."""

from __future__ import annotations

import torch


class DeviceError(RuntimeError):
    pass


def resolve_device(spec: str = "auto") -> torch.device:
    """`auto` -> cuda, else mps, else cpu. An explicit unavailable device raises."""
    if spec == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    device = torch.device(spec)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise DeviceError(f"device '{spec}' requested but CUDA is not available")
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise DeviceError(f"device '{spec}' requested but MPS is not available")
    return device
