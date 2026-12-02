"""Run specs: which cell configs one instance runs, and the compute it wants. Pure resolution logic.

The launcher writes one spec per instance (`config/vast/generated/<experiment>_<i>.yaml`); the
instance-side runner reads it. Nothing here trains or talks to vast.ai.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field

from mlcore.runs.profile import ProjectProfile


class InstanceSpec(BaseModel):
    """Compute requested from vast.ai."""

    model_config = ConfigDict(extra="forbid")

    gpu_name: str = "A100_PCIE"
    num_gpus: int = 1
    # Ranked by host reliability, not price: a dropped instance loses its cell (no resume).
    min_reliability: float = 0.99
    min_inet_down_mbps: int = 500
    disk_gb: int = 50
    image: str = "pytorch/pytorch:2.7.1-cuda12.8-cudnn9-runtime"
    max_hours: float = 6.0  # hard wall-clock cap for the whole job
    grace_seconds: int = 120  # wait after a failure/timeout (log upload) before destroying


class PrepareStep(BaseModel):
    """A command that builds artifacts the cells need. Skipped when every `produces` file exists."""

    model_config = ConfigDict(extra="forbid")

    cmd: list[str]
    produces: list[Path]


class RunSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    group: str  # the W&B group of every cell (the experiment name)
    experiments: list[Path] = Field(min_length=1)  # repo-relative cell configs
    required_artifacts: list[Path] = []  # must exist before training starts (fail early)
    prepare: list[PrepareStep] = []
    instance: InstanceSpec = InstanceSpec()


def load_spec(path: str | Path, root: Path | None = None) -> RunSpec:
    p = Path(path)
    if root is not None and not p.is_absolute():
        p = root / p
    return RunSpec(**yaml.safe_load(p.read_text()))


def dump_spec(spec: RunSpec) -> str:
    return yaml.safe_dump(spec.model_dump(mode="json"), sort_keys=False)


@dataclass(frozen=True)
class Experiment:
    config_path: Path
    exp_id: str  # the config file's stem
    results_csv: Path
    group: str


def describe_experiment(config_path: Path, profile: ProjectProfile, group: str) -> Experiment:
    return Experiment(
        config_path, config_path.stem, profile.results_csv_for(config_path.stem), group
    )


def missing_configs(spec: RunSpec, root: Path) -> list[str]:
    return [str(p) for p in spec.experiments if not (root / p).is_file()]


def pending_experiments(
    experiments: list[Experiment],
    root: Path,
    finished: frozenset[str] | set[str] = frozenset(),
) -> list[Experiment]:
    """Skip-if-done: the train script has no resume. A cell is done if its results CSV exists
    locally or W&B already has a *finished* run of that name (what makes a relaunch idempotent)."""
    return [
        e for e in experiments if not (root / e.results_csv).is_file() and e.exp_id not in finished
    ]


def required_artifacts_missing(spec: RunSpec, root: Path) -> list[Path]:
    produced = {p for st in spec.prepare for p in st.produces}
    return [p for p in spec.required_artifacts if p not in produced and not (root / p).is_file()]


def pending_prepare_steps(spec: RunSpec, root: Path) -> list[PrepareStep]:
    return [st for st in spec.prepare if not all((root / p).is_file() for p in st.produces)]


def offer_query(instance: InstanceSpec) -> str:
    """The `vastai search offers` filter for this spec; sort with `-o 'reliability-'`."""
    return (
        f"gpu_name={instance.gpu_name} num_gpus={instance.num_gpus} "
        f"reliability>{instance.min_reliability} verified=true rentable=true "
        f"disk_space>={instance.disk_gb} inet_down>{instance.min_inet_down_mbps} "
        "direct_port_count>=1 cuda_vers>=12.4"
    )
