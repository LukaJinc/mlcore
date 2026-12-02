"""Wiring of the real effects for the launch / watch / publish scripts.

A project's `scripts/exp/*.py` are thin: they build their own `LaunchPlan` from their request
type and call these helpers. Needs env `WANDB_API_KEY`, `WANDB_ENTITY` and `VAST_API_KEY`
(locally from a gitignored `.env`).
"""

from __future__ import annotations

import logging
import os
import subprocess
import tempfile
import time
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path

from mlcore.runs import data_artifact
from mlcore.runs.budget import estimate, load_cost_model, load_limits, violations
from mlcore.runs.bundle import build_tarball, select_files, tracked_files
from mlcore.runs.launcher import LaunchPlan, LaunchRefused, LaunchResult, launch
from mlcore.runs.ledger import Ledger, Manifest, WandbLedgerBackend, utc
from mlcore.runs.profile import ProjectProfile
from mlcore.runs.status import decide, janitor_targets
from mlcore.runs.vast import VastClient, load_blocked_host_ids
from mlcore.runs.wandb_state import WandbStatusBackend, finished_run_names

log = logging.getLogger("mlcore.runs")


def load_env(root: Path) -> None:
    """Read `root/.env` (KEY=VALUE lines) into the environment without overriding what is set."""
    env = root / ".env"
    if not env.is_file():
        return
    for line in env.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            if v.strip():
                os.environ.setdefault(k.strip(), v.strip().strip("'\""))


def git_sha(root: Path) -> str:
    sha = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True
    ).stdout.strip()
    dirty = subprocess.run(["git", "diff", "--quiet", "HEAD"], cwd=root).returncode != 0
    return sha + ("-dirty" if dirty else "")


def make_client(profile: ProjectProfile, root: Path) -> VastClient:
    return VastClient(
        profile.label_prefix,
        blocked_host_ids=load_blocked_host_ids(root / profile.blocked_hosts_path),
    )


def publish_bundle_factory(
    profile: ProjectProfile, root: Path, experiment: str, entity: str
) -> Callable[[list[str]], str]:
    def publish(extra: list[str]) -> str:
        import wandb

        files = select_files(tracked_files(root), profile, extra=extra)
        with tempfile.TemporaryDirectory() as d:
            tar = build_tarball(root, files, Path(d) / "code.tar.gz")
            run = wandb.init(
                entity=entity,
                project=profile.ops_project,
                job_type="code_bundle",
                name=f"bundle-{experiment}",
            )
            art = wandb.Artifact(f"code-{experiment}", type="code")
            art.add_file(str(tar), name="code.tar.gz")
            run.log_artifact(art).wait()
            ref = str(art.qualified_name)
            run.finish()
        log.info("code bundle: %d files -> %s", len(files), ref)
        return ref

    return publish


def plan_report(plan: LaunchPlan, profile: ProjectProfile, root: Path) -> int:
    """`--plan`: estimate and check the caps with no vast.ai/W&B access. 0 allowed, 1 refused."""
    limits, model = load_limits(profile, root), load_cost_model(profile, root)
    est = estimate(plan.cells, model, limits, min_instances=plan.parallel_instances or 1)
    log.info(
        "experiment %s (request %s): %d cells, dataset=%s",
        plan.experiment,
        plan.request_hash,
        len(plan.cells),
        plan.dataset,
    )
    by_label: dict[str, int] = {}
    for c in plan.cells:
        label = c.meta.get("model", c.cost_class)
        by_label[label] = by_label.get(label, 0) + 1
    for label, n in sorted(by_label.items()):
        log.info("  %-28s %d cells", label, n)
    log.info(
        "estimate: %.2f cell-hours on %d instance(s), %.2f h each incl. overhead, $%.2f incl. "
        "%.2fx margin (assumed $%.2f/h)",
        est.cell_hours,
        est.n_instances,
        est.hours_per_instance,
        est.cost_usd,
        limits.safety_margin,
        model.assumed_price_per_hour_usd,
    )
    problems = violations(est, limits, instances_running=0, spend_last_24h_usd=0.0)
    if problems:
        log.error("REFUSED:\n  - %s", "\n  - ".join(problems))
        return 1
    log.info("within all caps (live instance count and 24h spend are checked by --go)")
    return 0


def go(plan: LaunchPlan, profile: ProjectProfile, root: Path, *, publish_hint: str) -> int:
    """`--go`: re-check every cap against live state, then rent. Returns an exit code."""
    entity, key = os.environ.get("WANDB_ENTITY"), os.environ.get("WANDB_API_KEY")
    if not entity or not key:
        log.error("WANDB_ENTITY and WANDB_API_KEY must be set")
        return 2
    import wandb

    data_ref = f"{entity}/{profile.ops_project}/{profile.data_artifact(plan.dataset)}:latest"
    try:
        wandb.Api().artifact(data_ref)
    except Exception as e:
        log.error(
            "data artifact %s not found (%s). On the laptop run: %s", data_ref, e, publish_hint
        )
        return 2
    try:
        res: LaunchResult = launch(
            plan,
            profile=profile,
            client=make_client(profile, root),
            ledger=Ledger(WandbLedgerBackend(profile.ops_project, entity)),
            limits=load_limits(profile, root),
            cost_model=load_cost_model(profile, root),
            finished=finished_run_names(profile, plan.experiment, entity),
            publish_bundle=publish_bundle_factory(profile, root, plan.experiment, entity),
            data_ref=data_ref,
            entity=entity,
            wandb_api_key=key,
            git_sha=git_sha(root),
            repo_root=root,
        )
    except LaunchRefused as e:
        log.error("REFUSED (nothing was rented): %s", e)
        return 1
    if res.skipped_finished:
        log.info("skipped %d cell(s) already finished in W&B", len(res.skipped_finished))
    if not res.launched_cells or res.manifest is None:
        log.info("nothing to run: every cell of %s is already finished", plan.experiment)
        return 0
    log.info(
        "LAUNCHED %s: %d cell(s) on instance(s) %s, estimate $%.2f, deadline %s",
        plan.experiment,
        len(res.launched_cells),
        res.instance_ids,
        res.estimate_usd,
        res.manifest.deadline,
    )
    log.info(
        "results: W&B project %s, group %s; status: project %s. Verify teardown later: "
        "vastai show instances",
        profile.train_project,
        plan.experiment,
        profile.ops_project,
    )
    return 0


def latest_request(profile: ProjectProfile, experiment: str) -> dict[str, object]:
    """The request of the latest launch of `experiment`, from the W&B ledger (for --retry)."""
    entity = os.environ.get("WANDB_ENTITY") or None
    rows = [
        m
        for m in WandbLedgerBackend(profile.ops_project, entity).launches()
        if m.get("experiment") == experiment and m.get("request")
    ]
    if not rows:
        raise LookupError(f"no launch manifest with a stored request for experiment {experiment!r}")
    return dict(max(rows, key=lambda m: m["created_at"])["request"])


def watch_tick(profile: ProjectProfile, *, dry_run: bool, max_age_days: float) -> int:
    """One watcher tick: refresh every recent experiment, run the janitor, print action lines.

    ANALYZE <experiment>        all cells terminal, new results
    RETRY <experiment>          cells lost to infrastructure
    REPORT_FAILURE <experiment> nothing finished
    JANITOR destroyed <id> ...  an overdue/orphaned instance was destroyed
    STATUS ...                  informational
    """
    now = datetime.now(UTC)
    backend = WandbStatusBackend(profile)
    launches = WandbLedgerBackend(profile.ops_project, backend.entity).launches()
    manifests = [Manifest.from_dict(d) for d in launches]
    client = VastClient(profile.label_prefix, blocked_host_ids=frozenset())
    instances = client.list_instances()

    latest: dict[str, Manifest] = {}
    for m in sorted(manifests, key=lambda m: m.created_at):
        latest[m.experiment] = m  # the newest launch of an experiment decides its state
    recent = [m for m in latest.values() if now - utc(m.created_at) < timedelta(days=max_age_days)]

    for m in recent:
        d = decide(
            m,
            runs=backend.group_runs(m.experiment),
            status_records=backend.status_records(m.experiment),
            instances=instances,
            launches=launches,
            reports_done=backend.reports_done(m.experiment),
            now=now,
        )
        counts = {s: sum(v == s for v in d.cells.values()) for s in sorted(set(d.cells.values()))}
        detail = f" ({d.detail})" if d.detail else ""
        print(f"STATUS {m.experiment}: {d.state} {counts} -> {d.action}{detail}", flush=True)  # noqa: T201
        if d.action != "NONE":
            print(f"{d.action} {m.experiment}", flush=True)  # noqa: T201

    for iid, reason in janitor_targets(
        instances, manifests, now, time.time(), profile.label_prefix
    ):
        if dry_run:
            print(f"JANITOR would destroy {iid}: {reason}", flush=True)  # noqa: T201
        else:
            client.destroy_instance(iid)
            print(f"JANITOR destroyed {iid}: {reason}", flush=True)  # noqa: T201
    if not recent and not instances:
        print("STATUS nothing open", flush=True)  # noqa: T201
    return 0


def publish_data(
    profile: ProjectProfile,
    root: Path,
    dataset: str,
    files: list[str],
    counts: dict[str, object],
    *,
    dry_run: bool,
) -> int:
    """Upload `files` (repo-relative) as the data artifact `<name>_<dataset>_data`."""
    present = [f for f in files if (root / f).is_file()]
    for f in files:
        size = f"{(root / f).stat().st_size / 1e6:8.2f} MB" if f in present else "(absent)"
        log.info("%-60s %s", f, size)
    meta = data_artifact.build_metadata(dataset, root, present, dict(counts))
    log.info("%s", data_artifact.describe(meta))
    if meta["git"]["dirty"]:
        log.warning("tracked files have uncommitted changes: the recorded git sha is approximate")
    if dry_run:
        return 0
    import wandb

    run = wandb.init(
        entity=os.environ.get("WANDB_ENTITY"),
        project=profile.ops_project,
        job_type="publish_data",
        name=f"publish-{dataset}",
    )
    art = wandb.Artifact(
        profile.data_artifact(dataset),
        type="dataset",
        description=data_artifact.describe(meta),
        metadata=meta,
    )
    for f in present:
        art.add_file(str(root / f), name=f)
    run.log_artifact(art, aliases=["latest"]).wait()
    log.info("published %s", art.qualified_name)
    run.finish()
    return 0
