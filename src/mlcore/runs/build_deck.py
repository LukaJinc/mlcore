"""Validate the agent's narrative, render figures + deck, publish the report (idempotent).

    python -m mlcore.runs.build_deck --dir reports/experiments/<exp>/<hash> [--no-publish]
    python -m mlcore.runs.build_deck --failure <experiment>   # nothing finished: short failure deck

Writes into --dir: figures/*.png, deck_spec.json (what the Slides artifact is made from) and
deck.pdf, then logs them as the W&B artifact `exp_report-<experiment>` (ops project) with metadata
`input_hash`. If that hash is already published the step prints UNCHANGED and does nothing, so
on-demand and scheduled triggers can both run it. Exit 2 = narrative rejected (problems printed;
fix narrative.json and re-run). A project passes `validate_request` so next-experiment drafts are
checked against its own request schema.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from mlcore.runs.analysis.deck import build_spec, write_pdf, write_spec
from mlcore.runs.analysis.figures import FIGURES, render_all
from mlcore.runs.analysis.narrative import validate_narrative
from mlcore.runs.analyze import failed_cells
from mlcore.runs.cli import load_env
from mlcore.runs.ledger import Manifest, WandbLedgerBackend
from mlcore.runs.profile import ProjectProfile, load_profile

log = logging.getLogger("build_deck")


def artifact_name(experiments: list[str]) -> str:
    return "exp_report-" + re.sub(r"[^A-Za-z0-9_.-]", "-", "__".join(experiments))


def published(profile: ProjectProfile, entity: str, name: str, input_hash: str) -> bool:
    import wandb

    try:
        arts = wandb.Api().artifacts("exp_report", f"{entity}/{profile.ops_project}/{name}")
        return any(a.metadata.get("input_hash") == input_hash for a in arts)
    except Exception:
        return False


def publish(
    profile: ProjectProfile,
    entity: str,
    name: str,
    input_hash: str,
    experiments: list[str],
    d: Path,
) -> str:
    import wandb

    run = wandb.init(
        entity=entity, project=profile.ops_project, job_type="exp_report",
        name=f"report-{name[11:]}-{input_hash}", group=experiments[0],
    )  # fmt: skip
    art = wandb.Artifact(
        name, type="exp_report", metadata={"input_hash": input_hash, "experiments": experiments}
    )
    for f in ("facts.json", "narrative.json", "deck_spec.json", "deck.pdf"):
        if (d / f).is_file():
            art.add_file(str(d / f), name=f)
    if (d / "figures").is_dir():
        art.add_dir(str(d / "figures"), name="figures")
    run.log_artifact(art).wait()
    ref = str(art.qualified_name)
    run.finish()
    return ref


def failure_facts(profile: ProjectProfile, experiment: str, entity: str) -> dict[str, Any]:
    rows = [
        m
        for m in WandbLedgerBackend(profile.ops_project, entity).launches()
        if m.get("experiment") == experiment
    ]
    m = Manifest.from_dict(max(rows, key=lambda r: r["created_at"]))
    failed = failed_cells(profile, experiment, set(), entity, datetime.now(UTC))
    return {
        "experiments": [experiment], "n_runs": 0, "runs": [], "ranking": [], "flags": [],
        "global_flags": [], "failed_cells": failed, "input_hash": f"failed-{m.created_at[:19]}",
    }  # fmt: skip


def main(
    argv: list[str] | None = None,
    validate_request: Callable[[dict[str, Any]], object] | None = None,
) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--profile", default="config/runs/profile.yaml")
    ap.add_argument("--dir", type=Path)
    ap.add_argument("--narrative", type=Path, help="default: <dir>/narrative.json (optional)")
    ap.add_argument("--failure", metavar="EXPERIMENT")
    ap.add_argument("--no-publish", action="store_true")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    import wandb

    root = Path.cwd()
    load_env(root)
    profile = load_profile(args.profile, root)
    entity = os.environ.get("WANDB_ENTITY") or wandb.Api().default_entity

    if args.failure:
        facts = failure_facts(profile, args.failure, entity)
        d = root / "reports" / "experiments" / args.failure / facts["input_hash"]
        d.mkdir(parents=True, exist_ok=True)
        (d / "facts.json").write_text(json.dumps(facts, indent=2))
        tidy = pd.DataFrame()
    else:
        if args.dir is None:
            ap.error("--dir (from analyze) or --failure is required")
        d = args.dir
        facts = json.loads((d / "facts.json").read_text())
        tidy = pd.read_csv(d / "metrics.csv")
    experiments = facts["experiments"]
    name, h = artifact_name(experiments), facts["input_hash"]

    if not args.no_publish and published(profile, entity, name, h):
        print(f"UNCHANGED: {name} input {h} already published")  # noqa: T201
        return 0

    narrative = None
    npath = args.narrative or (d / "narrative.json")
    if npath.is_file():
        raw = json.loads(npath.read_text())
        narrative, problems = validate_narrative(
            raw, facts, FIGURES | set(facts.get("breakdowns", {})), validate_request
        )
        if problems:
            print("NARRATIVE REJECTED:\n  - " + "\n  - ".join(problems))  # noqa: T201
            return 2
        if npath != d / "narrative.json":
            (d / "narrative.json").write_text(npath.read_text())
    else:
        log.warning("no narrative.json: building the facts-only deck")

    if facts["runs"]:
        render_all(facts, tidy, d / "figures")
    slides = build_spec(facts, narrative)
    write_spec(slides, d / "deck_spec.json")
    write_pdf(slides, d / "figures", d / "deck.pdf")
    log.info("deck: %d slides -> %s", len(slides), d / "deck.pdf")
    if args.no_publish:
        print(f"BUILT {d}")  # noqa: T201
        return 0
    print(f"PUBLISHED {publish(profile, entity, name, h, experiments, d)} dir={d}")  # noqa: T201
    return 0


if __name__ == "__main__":
    sys.exit(main())
