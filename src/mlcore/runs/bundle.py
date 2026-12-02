"""Code bundle: the tarball an instance downloads from W&B instead of being rsynced.

Only code and config ship (the data travels in its own artifact). Generated per-cell configs and
specs are untracked, so callers pass them via `extra`. Only `git ls-files` files qualify: whatever
the instance needs must be committed and pushed.
"""

from __future__ import annotations

import subprocess
import tarfile
from collections.abc import Iterable
from pathlib import Path

from mlcore.runs.profile import ProjectProfile


def tracked_files(root: Path) -> list[str]:
    out = subprocess.run(
        ["git", "ls-files", "-z"], cwd=root, capture_output=True, text=True, check=True
    ).stdout
    return [f for f in out.split("\0") if f]


def select_files(files: list[str], profile: ProjectProfile, extra: Iterable[str] = ()) -> list[str]:
    prefixes = tuple(profile.bundle_prefixes)
    keep = [f for f in files if f.startswith(prefixes) or f in profile.bundle_files]
    return sorted(set(keep) | set(extra))


def build_tarball(root: Path, files: list[str], out: Path) -> Path:
    missing = [f for f in files if not (root / f).is_file()]
    if missing:
        raise FileNotFoundError(f"bundle files missing on disk: {missing[:5]}")
    with tarfile.open(out, "w:gz") as tar:
        for f in files:
            tar.add(root / f, arcname=f)
    return out
