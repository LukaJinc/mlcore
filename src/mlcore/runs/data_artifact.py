"""Provenance for the W&B data artifact (pure logic; the project's publish script does the upload).

An instance restores `<name>_<dataset>_data` and trusts it, so the artifact says what it holds:
per-file size and sha256, project-supplied counts, and the git commit it was built from. A later
download can be checked file by file against this metadata.
"""

from __future__ import annotations

import csv
import hashlib
import subprocess
from pathlib import Path
from typing import Any


def sha256_of(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def git_state(root: Path) -> dict[str, Any]:
    """`{'sha': HEAD commit or None, 'dirty': True if tracked files differ from it}`."""

    def run(*args: str) -> str | None:
        try:
            return subprocess.run(
                ["git", *args], cwd=root, capture_output=True, text=True, check=True
            ).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return None

    sha = run("rev-parse", "HEAD")
    status = run("status", "--porcelain", "--untracked-files=no")
    return {"sha": sha, "dirty": bool(status) if status is not None else None}


def csv_counts(path: Path, columns: list[str], id_column: str | None = None) -> dict[str, Any]:
    """Row count, distinct ids and value counts of the named columns of a CSV."""
    counts: dict[str, dict[str, int]] = {c: {} for c in columns}
    ids: set[str] = set()
    rows = 0
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            rows += 1
            if id_column:
                ids.add(r[id_column])
            for c in columns:
                counts[c][r[c]] = counts[c].get(r[c], 0) + 1
    out: dict[str, Any] = {"rows": rows, **{c: dict(sorted(v.items())) for c, v in counts.items()}}
    if id_column:
        out[f"distinct_{id_column}"] = len(ids)
    return out


def build_metadata(
    dataset: str, root: Path, present_files: list[str], counts: dict[str, Any]
) -> dict[str, Any]:
    files = {
        f: {"bytes": (root / f).stat().st_size, "sha256": sha256_of(root / f)}
        for f in present_files
    }
    return {
        "dataset": dataset,
        "git": git_state(root),
        "counts": counts,
        "files": files,
        "note": "Instances restore every file under its repo-relative path (fetch_data).",
    }


def describe(meta: dict[str, Any]) -> str:
    git = meta["git"]
    dirty = " (uncommitted changes)" if git["dirty"] else ""
    return (
        f"{meta['dataset']}: counts {meta['counts']}, {len(meta['files'])} files; "
        f"git {str(git['sha'])[:8]}{dirty}"
    )


def verify_download(meta: dict[str, Any], root: Path) -> list[str]:
    """Problems found comparing restored files under `root` with the metadata (empty = all good)."""
    problems = []
    for f, info in meta["files"].items():
        p = root / f
        if not p.is_file():
            problems.append(f"missing: {f}")
        elif p.stat().st_size != info["bytes"]:
            problems.append(f"size differs: {f}")
        elif sha256_of(p) != info["sha256"]:
            problems.append(f"sha256 differs: {f}")
    return problems
