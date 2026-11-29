"""`Task`: what one training step is. The unifier for discriminative and generative work.

A classifier task is forward + loss + optimizer step. A GAN task runs a D step then a G
step. A diffusion task samples a timestep and denoises. `Trainer` never knows which: it
only calls `step`, `eval_step` and the state methods below.

Batches are opaque (`Any`): the data loader and the task agree on their shape.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable


@dataclass
class StepResult:
    """Named scalars from one training step (e.g. `{"d_loss": .., "g_loss": ..}`)."""

    losses: dict[str, float]
    scalars: dict[str, float] = field(default_factory=dict)

    def flat(self) -> dict[str, float]:
        return {**self.losses, **self.scalars}


class Task(ABC):
    @abstractmethod
    def step(self, batch: Any) -> StepResult:
        """One optimisation step on `batch`; updates the task's own state."""

    @abstractmethod
    def eval_step(self, batch: Any) -> dict[str, Any]:
        """Model outputs for `batch`, for `Metric`s to consume.

        Convention: per-example values are returned as plain sequences (lists) of equal
        length; a per-batch scalar (e.g. a mean loss) is a float.
        """

    @abstractmethod
    def state_dict(self) -> dict[str, Any]:
        """Full training state (weights + optimizer/scheduler)."""

    @abstractmethod
    def load_state_dict(self, state: dict[str, Any]) -> None: ...

    def weights(self) -> dict[str, Any]:
        """Inference-only state. Defaults to the full state; override to drop optimizer."""
        return self.state_dict()


@runtime_checkable
class Sampler(Protocol):
    """Capability for generative tasks: draw samples, optionally conditioned.

    A capability rather than a base class: a classifier does not pretend to sample.
    """

    def sample(
        self, n: int, condition: Any | None = None, seed: int | None = None
    ) -> Sequence[Any]: ...
