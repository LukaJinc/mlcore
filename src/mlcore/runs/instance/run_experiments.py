"""On-instance runner: execute every pending cell of a run spec.

Thin orchestration only: the project's train script stays the single training entrypoint; this
loops over it. One failed cell does not stop the others. The exit code is non-zero if any cell
failed. `--dry-run` resolves and prints the plan without training.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import subprocess
import sys
import time
from pathlib import Path

from mlcore.runs.profile import load_profile
from mlcore.runs.spec import (
    describe_experiment,
    load_spec,
    missing_configs,
    pending_experiments,
    pending_prepare_steps,
    required_artifacts_missing,
)

log = logging.getLogger("run_experiments")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", required=True)
    ap.add_argument("--spec", required=True)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    root = Path.cwd()
    profile = load_profile(args.profile, root)
    spec = load_spec(args.spec, root)
    missing = missing_configs(spec, root)
    if missing:
        log.error("cell configs not found: %s", missing)
        return 2
    experiments = [describe_experiment(p, profile, spec.group) for p in spec.experiments]
    finished: set[str] = set()
    if os.environ.get("WANDB_API_KEY"):
        from mlcore.runs.wandb_state import finished_run_names

        try:
            finished = finished_run_names(profile, spec.group)
        except Exception as e:  # never block training on a status lookup
            log.warning("could not read finished runs of group %s from wandb: %s", spec.group, e)
    pending = pending_experiments(experiments, root, finished)
    log.info("%d cells, %d pending", len(experiments), len(pending))
    for e in experiments:
        log.info("  %s %s", "TODO" if e in pending else "done", e.exp_id)

    absent = required_artifacts_missing(spec, root)
    if absent:
        log.error("required artifacts missing: %s", [str(p) for p in absent])
        return 2
    steps = pending_prepare_steps(spec, root)
    for st in steps:
        log.info("prepare step pending: %s", " ".join(st.cmd))
    if args.dry_run:
        return 0
    for st in steps:
        rc = subprocess.run(st.cmd, cwd=root).returncode
        if rc != 0 or not all((root / p).is_file() for p in st.produces):
            log.error("prepare step failed (rc=%d): %s", rc, " ".join(st.cmd))
            return 3

    status: dict[str, dict[str, int]] = {}
    out = root / "reports" / "vast_run_status.json"
    out.parent.mkdir(exist_ok=True)
    for e in pending:
        start = time.time()
        rc = subprocess.run(
            [sys.executable, profile.train_script, "--config", str(e.config_path)], cwd=root
        ).returncode
        status[e.exp_id] = {"returncode": rc, "seconds": round(time.time() - start)}
        log.info("%s finished rc=%d", e.exp_id, rc)
        # written after every cell, so a timeout/kill still leaves the completed cells on record
        out.write_text(json.dumps(status, indent=2))
    return 1 if any(s["returncode"] for s in status.values()) else 0


if __name__ == "__main__":
    sys.exit(main())
