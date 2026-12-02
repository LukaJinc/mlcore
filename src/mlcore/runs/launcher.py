"""`--go`: turn a validated plan into rented, self-bootstrapping instances.

Every effect is injected (vast client, ledger, bundle publisher, finished-run lookup), so the
safety logic (caps re-checked against LIVE instance count and 24 h spend, idempotent skip of
finished cells, refuse-before-spend) is unit tested without a network. A project supplies a
`LaunchPlan` (its request expanded to cells, plus two callbacks for what only it knows) and the
CLI helpers wire the real implementations.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from mlcore.runs.budget import CostModel, Limits, estimate, violations
from mlcore.runs.cell import Cell
from mlcore.runs.launch_plan import build_onstart_cmd, instance_files, shard, spec_path_for
from mlcore.runs.ledger import Ledger, Manifest, deadline_for
from mlcore.runs.profile import ProjectProfile
from mlcore.runs.spec import InstanceSpec, RunSpec, dump_spec
from mlcore.runs.vast import VastClient

GRACE_SECONDS = 120


class LaunchRefused(Exception):
    """Raised BEFORE anything is rented; the message lists every reason."""


@dataclass
class LaunchPlan:
    """What a project hands to `launch`."""

    experiment: str
    request_hash: str
    request: dict[
        str, Any
    ]  # validated, JSON-able: stored in the manifest so a retry needs only W&B
    gpu_name: str
    parallel_instances: int | None
    dataset: str  # names the data artifact
    cells: list[Cell]
    #: write each cell's YAML under the repo root; returns the repo-relative paths in cell order
    write_cell_configs: Callable[[list[Cell], Path], list[Path]]
    #: the prepare/required-artifact part of a run spec
    required_artifacts: list[Path] = field(default_factory=list)


@dataclass
class LaunchResult:
    experiment: str
    skipped_finished: list[str] = field(default_factory=list)
    launched_cells: list[str] = field(default_factory=list)
    instance_ids: list[int] = field(default_factory=list)
    estimate_usd: float = 0.0
    manifest: Manifest | None = None


def launch(
    plan: LaunchPlan,
    *,
    profile: ProjectProfile,
    client: VastClient,
    ledger: Ledger,
    limits: Limits,
    cost_model: CostModel,
    finished: set[str],
    publish_bundle: Callable[[list[str]], str],  # extra files -> code artifact ref
    data_ref: str,
    entity: str,
    wandb_api_key: str,
    git_sha: str,
    repo_root: Path,
    now: datetime | None = None,
) -> LaunchResult:
    now = now or datetime.now(UTC)
    cells = plan.cells
    todo = [c for c in cells if c.exp_id not in finished]
    result = LaunchResult(
        plan.experiment, skipped_finished=[c.exp_id for c in cells if c.exp_id in finished]
    )
    if not todo:
        return result  # idempotent: everything already finished in W&B

    running = len(client.list_instances())
    spend = ledger.spend_last_24h(now)
    base = InstanceSpec(
        gpu_name=plan.gpu_name,
        image=profile.default_image,
        max_hours=limits.max_hours_per_instance,
        grace_seconds=GRACE_SECONDS,
    )
    offers = client.search_offers(base, limit=max(8, plan.parallel_instances or 0))
    if not offers:
        raise LaunchRefused("no vast.ai offers match the instance requirements")
    est = estimate(
        todo,
        cost_model,
        limits,
        price_per_hour_usd=offers[0].price_per_hour,
        instances_available=max(limits.max_concurrent_instances - running, 0),
        min_instances=plan.parallel_instances or 1,
    )
    problems = violations(est, limits, instances_running=running, spend_last_24h_usd=spend)
    if len(offers) < est.n_instances:
        problems.append(f"only {len(offers)} offers for {est.n_instances} instances")
    if problems:
        raise LaunchRefused("; ".join(problems))

    # --- past this point money is spent: materialize files, then rent ---
    shards = shard(todo, est.n_instances)
    max_hours = min(
        limits.max_hours_per_instance, max(0.5, math.ceil(est.hours_per_instance * 2 * 10) / 10)
    )
    instance = base.model_copy(update={"max_hours": max_hours})
    cell_paths = plan.write_cell_configs(todo, repo_root)
    path_of = {c.exp_id: p for c, p in zip(todo, cell_paths, strict=True)}
    extra: list[str] = [str(p) for p in cell_paths]
    for rel, text in instance_files(profile).items():
        (repo_root / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo_root / rel).write_text(text)
        extra.append(str(rel))
    spec_paths: list[Path] = []
    for i, part in enumerate(shards):
        sp = spec_path_for(profile, plan.experiment, i)
        spec = RunSpec(
            group=plan.experiment,
            experiments=[path_of[c.exp_id] for c in part],
            required_artifacts=plan.required_artifacts,
            instance=instance,
        )
        (repo_root / sp).parent.mkdir(parents=True, exist_ok=True)
        (repo_root / sp).write_text(dump_spec(spec))
        spec_paths.append(sp)
        extra.append(str(sp))
    code_ref = publish_bundle(extra)

    for i, (part, sp) in enumerate(zip(shards, spec_paths, strict=True)):
        iid = client.create_instance(
            offers[i].id,
            image=instance.image,
            disk_gb=instance.disk_gb,
            label=f"{profile.label_prefix}{plan.experiment}",
            onstart_cmd=build_onstart_cmd(
                profile,
                code_artifact=code_ref,
                data_artifact=data_ref,
                spec_path=str(sp),
                max_hours=instance.max_hours,
                grace_seconds=instance.grace_seconds,
            ),
            env={
                "WANDB_API_KEY": wandb_api_key,
                "WANDB_ENTITY": entity,
                profile.env("GIT_SHA"): git_sha,
                profile.env("EXPERIMENT"): plan.experiment,
                profile.env("SHARD"): str(i),
            },
        )
        result.instance_ids.append(iid)
        result.launched_cells += [c.exp_id for c in part]

    manifest = Manifest(
        experiment=plan.experiment,
        request_hash=plan.request_hash,
        created_at=now.isoformat(),
        deadline=deadline_for(
            now, max_hours=instance.max_hours, grace_seconds=instance.grace_seconds
        ).isoformat(),
        estimate_usd=est.cost_usd,
        git_sha=git_sha,
        cells=[c.exp_id for c in cells],
        instance_ids=result.instance_ids,
        request=plan.request,
    )
    ledger.record_launch(manifest)
    result.manifest, result.estimate_usd = manifest, est.cost_usd
    return result
