"""Load CV runs from W&B into `RunData` (thin IO around `mlcore.runs.analysis.facts`).

Uses each run's *own* results artifact (matched by name prefix on the run's logged artifacts):
every run logs an artifact with that same name, so `<name>:latest` is project-wide and would
silently return whichever run logged last.
"""

from __future__ import annotations

import os
import tempfile
from typing import Any

import numpy as np
import pandas as pd

from mlcore.runs.analysis.definition import AnalysisDefinition
from mlcore.runs.analysis.facts import RunData
from mlcore.runs.profile import ProjectProfile


def binary_metrics(logits: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    """MCC, precision, recall, accuracy, F1 and AUROC at the 0.5 probability threshold."""
    y = labels.astype(int)
    pred = (logits > 0).astype(int)
    tp = float(((pred == 1) & (y == 1)).sum())
    tn = float(((pred == 0) & (y == 0)).sum())
    fp = float(((pred == 1) & (y == 0)).sum())
    fn = float(((pred == 0) & (y == 1)).sum())
    n = tp + tn + fp + fn
    den = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    ranks = pd.Series(logits).rank().to_numpy()
    n_pos, n_neg = y.sum(), len(y) - y.sum()
    auroc = (
        float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))
        if n_pos and n_neg
        else float("nan")
    )
    return {
        "mcc": float((tp * tn - fp * fn) / den) if den else 0.0,
        "precision": prec,
        "recall": rec,
        "accuracy": (tp + tn) / n if n else 0.0,
        "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0,
        "auroc": auroc,
    }


def snapshots_from_rows(rows: pd.DataFrame, epoch: int) -> pd.DataFrame:
    """Fallback for runs without a snapshots table: final-epoch metrics recomputed from the
    row-level logits (no loss: it was not stored). Needs val_fold_id, eval_group, logit,
    true_label_int."""
    out = []
    for (fold, group), g in rows.groupby(["val_fold_id", "eval_group"], sort=True):
        m = binary_metrics(g["logit"].to_numpy(), g["true_label_int"].to_numpy())
        out.append({"val_fold_id": int(fold), "epoch": epoch, "eval_group": group, **m})
    return pd.DataFrame(out)


def load_run(
    profile: ProjectProfile,
    run: Any,
    workdir: str | None = None,
    definition: AnalysisDefinition | None = None,
) -> RunData:
    workdir = workdir or tempfile.mkdtemp()
    prefix = profile.results_artifact_prefix
    art = next(a for a in run.logged_artifacts() if a.name.startswith(prefix))
    path = art.download(root=os.path.join(workdir, run.id))
    if any(f.endswith("cv_snapshots.table.json") for f in os.listdir(path)):
        t = art.get("cv_snapshots")
        snaps = pd.DataFrame(t.data, columns=t.columns)
        snaps["epoch"] = snaps["epoch"].astype(int)
        snaps["val_fold_id"] = snaps["val_fold_id"].astype(int)
    else:
        csv = next(
            f for f in os.listdir(path) if f.startswith("cv_results_") and f.endswith(".csv")
        )
        epochs = int(run.config.get("epochs") or run.config.get("max_iter") or 0) or 1
        snaps = snapshots_from_rows(pd.read_csv(os.path.join(path, csv)), epoch=epochs)
    tables: dict[str, pd.DataFrame] = {}
    for b in definition.breakdowns if definition else []:
        # an older run may not have logged this table: the breakdown then simply skips it
        if any(f.endswith(f"{b.table}.table.json") for f in os.listdir(path)):
            t = art.get(b.table)
            tables[b.name] = pd.DataFrame(t.data, columns=t.columns)
    return RunData(
        breakdowns=tables,
        name=run.name,
        run_id=run.id,
        config=dict(run.config),
        n_parameters=run.summary.get("n_parameters"),
        snapshots=snaps,
        artifact_version=art.name,
    )


def load_group(
    profile: ProjectProfile,
    api: Any,
    entity: str,
    group: str,
    workdir: str | None = None,
    definition: AnalysisDefinition | None = None,
) -> list[RunData]:
    runs = sorted(
        (
            r
            for r in api.runs(f"{entity}/{profile.train_project}", filters={"group": group})
            if r.state == "finished"
        ),
        key=lambda r: r.created_at,
    )
    return [load_run(profile, r, workdir, definition) for r in runs]


def load_named(
    profile: ProjectProfile,
    api: Any,
    entity: str,
    name: str,
    workdir: str | None = None,
    definition: AnalysisDefinition | None = None,
) -> RunData | None:
    """A finished run by name from anywhere in the project (e.g. a reference baseline)."""
    hits = sorted(
        (
            r
            for r in api.runs(f"{entity}/{profile.train_project}", filters={"display_name": name})
            if r.state == "finished"
        ),
        key=lambda r: r.created_at,
    )
    return load_run(profile, hits[-1], workdir, definition) if hits else None
