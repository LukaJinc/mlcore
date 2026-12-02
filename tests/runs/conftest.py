"""Shared fixtures: a profile for a pretend project."""

import pytest

from mlcore.runs.profile import ProjectProfile


@pytest.fixture
def profile() -> ProjectProfile:
    return ProjectProfile(
        name="demo",
        train_project="demo",
        ops_project="demo-ops",
        label_prefix="demo-",
        env_prefix="DEMO_",
        workdir="/workspace/demo",
        train_script="pipeline/train.py",
        requirements_file="scripts/vast/requirements-remote.txt",
        torch_version="2.7.1",
        bundle_prefixes=["src/", "pipeline/", "config/", "scripts/vast/"],
        bundle_files=["pyproject.toml"],
    )
