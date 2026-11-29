"""Torch toys: a classifier (via SupervisedTask) and a tiny VAE with a Sampler."""

from typing import Any

import torch
from mlcore.core import SampleMetric, StepResult, Task
from mlcore.torch import SupervisedTask
from torch import nn


def blob_batches(
    n: int, seed: int, batch_size: int = 32
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    g = torch.Generator().manual_seed(seed)
    y = (torch.rand(n, generator=g) > 0.5).float()
    x = torch.randn(n, 4, generator=g) + (2 * y - 1).unsqueeze(1) * 1.5
    return [(x[i : i + batch_size], y[i : i + batch_size]) for i in range(0, n, batch_size)]


def make_classifier(device: torch.device) -> SupervisedTask:
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 1), nn.Flatten(start_dim=0))
    return SupervisedTask(
        model, torch.optim.Adam(model.parameters(), lr=1e-2), nn.BCEWithLogitsLoss(), device
    )


TARGET_MEAN = 3.0


def gaussian_batches(n: int, seed: int, batch_size: int = 64) -> list[torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, 2, generator=g) * 0.5 + TARGET_MEAN
    return [x[i : i + batch_size] for i in range(0, n, batch_size)]


class VAETask(Task):
    """2-D VAE. Satisfies the `Sampler` capability. eval uses z=mu (deterministic)."""

    def __init__(self, latent: int = 2, kl_weight: float = 0.5) -> None:
        torch.manual_seed(0)
        self.latent, self.kl_weight = latent, kl_weight
        self.enc = nn.Sequential(nn.Linear(2, 16), nn.ReLU(), nn.Linear(16, 2 * latent))
        self.dec = nn.Sequential(nn.Linear(latent, 16), nn.ReLU(), nn.Linear(16, 2))
        params = [*self.enc.parameters(), *self.dec.parameters()]
        self.optimizer = torch.optim.Adam(params, lr=1e-2)

    def _loss(
        self, x: torch.Tensor, *, sample_z: bool
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.enc(x).chunk(2, dim=-1)
        z = mu + torch.randn_like(mu) * (0.5 * logvar).exp() if sample_z else mu
        recon = ((self.dec(z) - x) ** 2).sum(-1).mean()
        kl = (-0.5 * (1 + logvar - mu**2 - logvar.exp()).sum(-1)).mean()
        return recon + self.kl_weight * kl, recon, kl

    def step(self, batch: torch.Tensor) -> StepResult:
        self.optimizer.zero_grad()
        loss, recon, kl = self._loss(batch, sample_z=True)
        loss.backward()
        self.optimizer.step()
        return StepResult(
            {"loss": float(loss.detach())},
            {"recon": float(recon.detach()), "kl": float(kl.detach())},
        )

    @torch.no_grad()
    def eval_step(self, batch: torch.Tensor) -> dict[str, Any]:
        loss, _, _ = self._loss(batch, sample_z=False)
        return {"loss": float(loss)}

    def state_dict(self) -> dict[str, Any]:
        return {
            "enc": self.enc.state_dict(),
            "dec": self.dec.state_dict(),
            "optimizer": self.optimizer.state_dict(),
        }

    def weights(self) -> dict[str, Any]:
        return {"enc": self.enc.state_dict(), "dec": self.dec.state_dict()}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.enc.load_state_dict(state["enc"])
        self.dec.load_state_dict(state["dec"])
        if "optimizer" in state:
            self.optimizer.load_state_dict(state["optimizer"])

    @torch.no_grad()
    def sample(
        self, n: int, condition: Any | None = None, seed: int | None = None
    ) -> list[list[float]]:
        g = torch.Generator().manual_seed(0 if seed is None else seed)
        z = torch.randn(n, self.latent, generator=g)
        return self.dec(z).tolist()


class MeanDistanceToTarget(SampleMetric):
    """Distance of the sample mean to the true data mean (an oracle-style sample metric)."""

    def compute(self, samples: Any) -> dict[str, float]:
        t = torch.tensor(samples)
        return {"mean_distance": float((t.mean(0) - TARGET_MEAN).norm())}
