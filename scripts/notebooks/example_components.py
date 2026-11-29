"""What notebooks 01 and 02 look like AFTER promotion: the same classes, moved out of cells.

Nothing here was rewritten: the cell bodies were cut and pasted, with their imports
gathered at the top and registration going to module-level registries. Notebook 03 imports
these instead of redefining them.
"""

import statistics
from typing import Any

import torch
from mlcore.core import Component, ComponentConfig, DatasetBuilder, Registry
from mlcore.torch import SupervisedTask
from torch import nn

builders: Registry[DatasetBuilder] = Registry("builder")
models: Registry[Component] = Registry("model")


class ZScoreConfig(ComponentConfig):
    feature: str
    label: str


@builders.register("zscore")
class ZScoreBuilder(DatasetBuilder):
    """Standardises one numeric feature using statistics from the fit rows only."""

    Config = ZScoreConfig

    def fit(self, rows: list[dict[str, Any]]) -> None:
        values = [r[self.config.feature] for r in rows]  # type: ignore[attr-defined]
        self.mean = statistics.fmean(values)
        self.std = statistics.pstdev(values) or 1.0

    def transform(self, rows: list[dict[str, Any]]) -> list[tuple[list[float], float]]:
        f, y = self.config.feature, self.config.label  # type: ignore[attr-defined]
        return [([(r[f] - self.mean) / self.std], float(r[y])) for r in rows]

    def featurization(self) -> dict[str, Any]:
        return {"method": "zscore", "mean": self.mean, "std": self.std}


class MLPConfig(ComponentConfig):
    in_dim: int
    hidden: int = 16
    lr: float = 1e-2


@models.register("mlp")
class MLP(Component):
    Config = MLPConfig

    def make_task(self, device: torch.device) -> SupervisedTask:
        c = self.config
        net = nn.Sequential(
            nn.Linear(c.in_dim, c.hidden),  # type: ignore[attr-defined]
            nn.ReLU(),
            nn.Linear(c.hidden, 1),  # type: ignore[attr-defined]
            nn.Flatten(start_dim=0),
        )
        optimizer = torch.optim.Adam(net.parameters(), lr=c.lr)  # type: ignore[attr-defined]
        return SupervisedTask(net, optimizer, nn.BCEWithLogitsLoss(), device)
