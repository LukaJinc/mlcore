"""W&B facts about cells and runs for the watcher and the runner (lazy wandb import)."""

from __future__ import annotations

import os
from datetime import UTC, datetime
from typing import Any

from mlcore.runs.profile import ProjectProfile
from mlcore.runs.status import RunInfo


def finished_run_names(profile: ProjectProfile, group: str, entity: str | None = None) -> set[str]:
    """Names of runs in `group` whose state is `finished`."""
    import wandb

    ent = entity or os.environ.get("WANDB_ENTITY")
    path = f"{ent}/{profile.train_project}" if ent else profile.train_project
    return {
        r.name for r in wandb.Api().runs(path, filters={"group": group}) if r.state == "finished"
    }


def _parse(ts: str | None) -> datetime | None:
    if not ts:
        return None
    try:
        return datetime.fromisoformat(ts.replace("Z", "+00:00")).astimezone(UTC)
    except ValueError:
        return None


class WandbStatusBackend:
    """The facts the watcher decides from. Thin IO; the decisions live in `mlcore.runs.status`."""

    def __init__(self, profile: ProjectProfile, entity: str | None = None):
        import wandb

        self._profile = profile
        self._api = wandb.Api()
        self.entity = entity or os.environ.get("WANDB_ENTITY") or self._api.default_entity

    def group_runs(self, experiment: str) -> dict[str, RunInfo]:
        out: dict[str, RunInfo] = {}
        prefix = self._profile.results_artifact_prefix
        for r in self._api.runs(
            f"{self.entity}/{self._profile.train_project}", filters={"group": experiment}
        ):
            version = ""
            if r.state == "finished":
                arts = [a.name for a in r.logged_artifacts() if a.name.startswith(prefix)]
                version = arts[0] if arts else ""
            out[r.name] = RunInfo(
                r.name,
                r.state,
                run_id=r.id,
                artifact_version=version,
                heartbeat_at=_parse(r._attrs.get("heartbeatAt")) or _parse(r.created_at),
            )
        return out

    def status_records(self, experiment: str) -> list[dict[str, Any]]:
        runs = self._api.runs(
            f"{self.entity}/{self._profile.ops_project}",
            filters={"group": experiment, "jobType": "instance_status"},
        )
        keys = ("rc", "cells", "instance_id", "shard", "finished_at")
        return [{k: r.config.get(k) for k in keys} for r in runs]

    def reports_done(self, experiment: str) -> set[str]:
        """`input_hash` of every delivered report (analysis or failure) for this experiment."""
        try:
            versions = self._api.artifacts(
                "exp_report",
                f"{self.entity}/{self._profile.ops_project}/exp_report-{experiment}",
            )
            return {a.metadata.get("input_hash") for a in versions if a.metadata.get("input_hash")}
        except Exception:
            return set()  # no report artifact yet
