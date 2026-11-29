"""`RunContext`: one object recording what a run is, built once per run.

Single implementation of git SHA (+ dirty flag), seed and library versions, so every
checkpoint and report carries the same provenance.
"""

from __future__ import annotations

import importlib.metadata as md
import json
import os
import random
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from mlcore.core.errors import ReproducibilityError

GIT_SHA_ENV = "MLCORE_GIT_SHA"


@dataclass(frozen=True)
class GitState:
    sha: str
    dirty: bool


def git_state(repo: Path | None = None) -> GitState:
    """Current commit and whether the tree has uncommitted/untracked changes.

    `MLCORE_GIT_SHA` overrides (for containers/remote machines without `.git`); it
    asserts a clean tree.
    """
    override = os.environ.get(GIT_SHA_ENV)
    if override:
        return GitState(override, False)
    cwd = repo or Path.cwd()
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=cwd, capture_output=True, text=True, check=True
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain"], cwd=cwd, capture_output=True, text=True, check=True
        ).stdout
    except (subprocess.CalledProcessError, FileNotFoundError) as exc:
        raise ReproducibilityError(
            f"cannot read git state in {cwd}; set {GIT_SHA_ENV} or run inside a git repo"
        ) from exc
    return GitState(sha, bool(status.strip()))


def library_versions(packages: tuple[str, ...]) -> dict[str, str]:
    """Installed version per package; an absent package is recorded explicitly."""
    out: dict[str, str] = {}
    for pkg in packages:
        try:
            out[pkg] = md.version(pkg)
        except md.PackageNotFoundError:
            out[pkg] = "not-installed"
    return out


def seed_python(seed: int) -> None:
    """Seed the stdlib RNG. Framework adapters seed their own RNGs."""
    random.seed(seed)


@dataclass(frozen=True)
class RunContext:
    exp_id: str
    seed: int
    out_dir: Path | None
    config: dict[str, Any]
    git_sha: str | None
    git_dirty: bool | None
    versions: dict[str, str] = field(default_factory=dict)

    @classmethod
    def create(
        cls,
        *,
        exp_id: str,
        seed: int,
        out_dir: Path | None,
        config: dict[str, Any],
        packages: tuple[str, ...] = ("mlcore",),
        repo: Path | None = None,
        require_git: bool = True,
    ) -> RunContext:
        sha: str | None
        dirty: bool | None
        try:
            state = git_state(repo)
            sha, dirty = state.sha, state.dirty
        except ReproducibilityError:
            if require_git:
                raise
            sha, dirty = None, None
        return cls(
            exp_id=exp_id,
            seed=seed,
            out_dir=out_dir,
            config=config,
            git_sha=sha,
            git_dirty=dirty,
            versions=library_versions(packages),
        )

    @classmethod
    def interactive(
        cls,
        seed: int = 0,
        config: dict[str, Any] | None = None,
        exp_id: str = "scratch",
        packages: tuple[str, ...] = ("mlcore",),
    ) -> RunContext:
        """Context for notebooks: records git if available, never raises, needs no out_dir."""
        return cls.create(
            exp_id=exp_id,
            seed=seed,
            out_dir=None,
            config=config or {},
            packages=packages,
            require_git=False,
        )

    def metadata(self) -> dict[str, Any]:
        """JSON-able provenance embedded in every checkpoint and report."""
        return {
            "exp_id": self.exp_id,
            "seed": self.seed,
            "git_sha": self.git_sha,
            "git_dirty": self.git_dirty,
            "versions": dict(self.versions),
            "config": self.config,
        }

    def _default_path(self) -> Path:
        if self.out_dir is None:
            raise ReproducibilityError("RunContext has no out_dir; pass an explicit path")
        return self.out_dir / "run_context.json"

    def write(self, path: Path | None = None) -> Path:
        target = path if path is not None else self._default_path()
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.metadata(), indent=2, sort_keys=True, default=str))
        return target
