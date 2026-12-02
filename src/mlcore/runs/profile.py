"""Everything that differs between projects, in one validated file (`config/runs/profile.yaml`).

The launch / watch / analyse machinery never mentions a project name: labels, W&B projects,
environment-variable prefixes and the training entrypoint all come from here.
"""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field


class ProjectProfile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(pattern=r"^[a-z][a-z0-9-]*$")  # also the data-artifact prefix
    train_project: str  # W&B project that holds the training runs
    ops_project: str  # W&B project for launch manifests, status records, bundles, reports
    label_prefix: str  # vast.ai instance label prefix; the janitor only touches these
    env_prefix: str  # e.g. "AMPLINEAR_": names the env vars handed to an instance
    workdir: str  # where the code bundle is unpacked on the instance
    train_script: str  # repo-relative; called as `python <train_script> --config <cell yaml>`
    requirements_file: str  # repo-relative; `uv pip install -r` on the instance
    torch_version: str  # pinned; installed from the PyTorch index matching the host driver
    bundle_prefixes: list[str]  # tracked paths that ship in the code bundle
    bundle_files: list[str] = []
    wandb_pin: str = (
        "wandb==0.28.2"  # newer versions authenticate against a host the cloud proxy blocks
    )
    results_artifact_prefix: str = "cv_results"  # artifact a finished run must have logged
    results_csv: str = "reports/cv_results_{exp_id}.csv"  # the runner's "this cell is done" marker
    limits_path: Path = Path("config/runs/limits.yaml")
    cost_model_path: Path = Path("config/runs/cost_model.yaml")
    blocked_hosts_path: Path = Path("config/runs/blocked_hosts.yaml")
    generated_dir: Path = Path("config/vast/generated")
    profile_path: Path = Path("config/runs/profile.yaml")
    default_image: str = "pytorch/pytorch:2.7.1-cuda12.8-cudnn9-runtime"

    def env(self, suffix: str) -> str:
        """Name of an instance env var, e.g. `env("EXPERIMENT")` -> `AMPLINEAR_EXPERIMENT`."""
        return f"{self.env_prefix}{suffix}"

    def data_artifact(self, dataset: str) -> str:
        return f"{self.name}_{dataset}_data"

    def results_csv_for(self, exp_id: str) -> Path:
        return Path(self.results_csv.format(exp_id=exp_id))


def load_profile(
    path: str | Path = "config/runs/profile.yaml", root: Path | None = None
) -> ProjectProfile:
    p = Path(path)
    if root is not None and not p.is_absolute():
        p = root / p
    return ProjectProfile(**yaml.safe_load(p.read_text()))
