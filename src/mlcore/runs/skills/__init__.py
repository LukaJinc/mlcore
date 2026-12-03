"""The generic (project-independent) skill texts, shipped as package data.

A project's own `.claude/skills/<name>/SKILL.md` holds only what is specific to the project and
tells the agent to run `python -m mlcore.runs.skills <name>` for the procedure.
"""

from __future__ import annotations

from importlib import resources

NAMES = ("analyze-experiment", "run-experiment")


def text(name: str) -> str:
    if name not in NAMES:
        raise KeyError(f"unknown skill {name!r}; one of {', '.join(NAMES)}")
    return (resources.files("mlcore.runs.skills") / f"{name}.md").read_text()
