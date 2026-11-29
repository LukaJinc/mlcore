"""
A source file swallowed by .gitignore is never committed: it exists on your disk, so every
local check passes, and only a clean checkout (CI, another machine) breaks. This catches it locally.
"""

import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CODE_DIRS = ("src", "tests", "scripts", "config", "pipeline", "notebooks", "docs")


def test_no_source_file_is_git_ignored() -> None:
    if not (ROOT / ".git").exists():
        pytest.skip("not a git checkout")
    files = [
        p.relative_to(ROOT).as_posix()
        for d in CODE_DIRS
        if (ROOT / d).is_dir()
        for p in (ROOT / d).rglob("*")
        if p.is_file()
        and not any(part.startswith(".") or part == "__pycache__" for part in p.parts)
    ]
    result = subprocess.run(
        ["git", "check-ignore", "--stdin"],
        input="\n".join(files),
        cwd=ROOT,
        capture_output=True,
        text=True,
    )  # exit 0 = some path is ignored, 1 = none; the ignored paths are printed
    ignored = result.stdout.split()
    assert not ignored, (
        f"git-ignored but needed (they would be missing from a clean checkout): {ignored}"
    )
