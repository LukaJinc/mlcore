"""Deterministic analysis of CV runs: tidy metrics, ranking, paired comparison, checks, breakdowns.

Pure functions on DataFrames (no W&B, no plotting), so everything is unit-tested and the same
inputs always give the same ``facts``. *What* is measured and how it is read comes from the
project's `AnalysisDefinition` (`mlcore.runs.analysis.definition`): metrics and their direction,
the selection metrics, the checks and their thresholds, the breakdowns. Epochs are the unit of
training length; for tree models one boosting round counts as one.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from mlcore.runs.analysis.definition import AnalysisDefinition, Breakdown

FACTS_VERSION = "2"


@dataclass
class RunData:
    name: str
    run_id: str
    config: dict  # the run's W&B config: architecture, representations, hyperparameters, seed ...
    n_parameters: float | None
    snapshots: pd.DataFrame  # val_fold_id, epoch, eval_group, <metrics>
    artifact_version: str = ""
    extra: dict = field(default_factory=dict)
    #: the project's breakdown tables by breakdown name (see `Breakdown`)
    breakdowns: dict[str, pd.DataFrame] = field(default_factory=dict)


def tidy(runs: list[RunData], definition: AnalysisDefinition | None = None) -> pd.DataFrame:
    """run, epoch, eval_group, metric, mean, std, n_folds -- mean/std over the CV folds."""
    d = definition or AnalysisDefinition.classification_default()
    frames = []
    for r in runs:
        cols = [m for m in d.metrics if m in r.snapshots.columns]
        long = r.snapshots.melt(
            id_vars=["val_fold_id", "epoch", "eval_group"],
            value_vars=cols,
            var_name="metric",
            value_name="value",
        )
        long["value"] = long["value"].astype(float)
        agg = (
            long.groupby(["epoch", "eval_group", "metric"])["value"]
            .agg(mean="mean", std="std", n_folds="count")
            .reset_index()
        )
        agg.insert(0, "run", r.name)
        frames.append(agg)
    return (
        pd.concat(frames, ignore_index=True)
        if frames
        else pd.DataFrame(
            columns=["run", "epoch", "eval_group", "metric", "mean", "std", "n_folds"]
        )
    )


def _at(t: pd.DataFrame, run: str, group: str, metric: str) -> pd.Series:
    s = t[(t.run == run) & (t.eval_group == group) & (t.metric == metric)].set_index("epoch")
    return s["mean"].astype(float).sort_index()


def _std_at(t: pd.DataFrame, run: str, group: str, metric: str, epoch: int) -> float:
    s = t[(t.run == run) & (t.eval_group == group) & (t.metric == metric) & (t.epoch == epoch)][
        "std"
    ]
    return float(s.iloc[0]) if len(s) and pd.notna(s.iloc[0]) else float("nan")


def _r(x: float | None, nd: int = 4) -> float | None:
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), nd)


def _flag(run: str, kind: str, severity: str, message: str) -> dict:
    return {
        "id": f"{run}:{kind}",
        "run": run,
        "kind": kind,
        "severity": severity,
        "message": message,
    }


def run_facts(r: RunData, t: pd.DataFrame, d: AnalysisDefinition) -> tuple[dict, list[dict]]:
    """Per-run summary + the run-level flags this run triggers."""
    flags: list[dict] = []
    g_train, g_eval = d.groups.train, d.groups.eval
    last = int(t[t.run == r.name].epoch.max())
    first = int(t[t.run == r.name].epoch.min())

    def val(group: str, metric: str, epoch: int = last):
        s = _at(t, r.name, group, metric)
        return float(s.loc[epoch]) if epoch in s.index else None

    stats = {}
    for group in (g_train, g_eval):
        for m in d.metrics:
            v = val(group, m)
            if v is not None:
                stats[f"{group}_{m}"] = {
                    "mean": _r(v),
                    "std": _r(_std_at(t, r.name, group, m, last)),
                }
    best = {}
    for s in d.selection:
        series = _at(t, r.name, s.group, s.metric)
        if len(series):
            lower = d.lower_is_better(s.metric)
            ep = int(series.idxmin() if lower else series.idxmax())
            best[s.name] = {"epoch": ep, "value": _r(series.loc[ep])}

    gaps: dict[str, float | None] = {}
    for c in d.checks_of("gap"):
        a, b = stats.get(f"{g_train}_{c.metric}"), stats.get(f"{g_eval}_{c.metric}")
        gaps[c.id] = _r(a["mean"] - b["mean"]) if a and b else None

    facts = {
        "name": r.name,
        "run_id": r.run_id,
        **{field_: r.config.get(key) for field_, key in d.run_keys.items()},
        "n_parameters": _r(r.n_parameters, 0),
        "last_epoch": last,
        "hparams": {
            k: r.config[k] for k in d.hparam_keys if k in r.config and r.config[k] is not None
        },
        "last": stats,
        "best": best,
        "gaps": gaps,
    }

    for c in d.checks:
        if c.kind == "gap":
            gap = gaps[c.id]
            if gap is not None and gap > c.above:
                flags.append(
                    _flag(
                        r.name, c.id, c.severity,
                        f"{g_train} {c.metric} exceeds {g_eval} {c.metric} by {gap:.3f} at epoch {last} (threshold {c.above:g})",
                    )
                )  # fmt: skip
        elif c.kind == "curve_rises":
            s = _at(t, r.name, g_eval, c.metric)
            if len(s) > 2:
                lower = d.lower_is_better(c.metric)
                ep_best = int(s.idxmin() if lower else s.idxmax())
                bestv, end = float(s.loc[ep_best]), float(s.iloc[-1])
                worse = end > c.ratio * bestv if lower else end < bestv / c.ratio
                if ep_best < c.before_fraction * last and worse:
                    flags.append(
                        _flag(
                            r.name, c.id, c.severity,
                            f"{g_eval} {c.metric} is best at epoch {ep_best} ({bestv:.3f}) and worsens to {end:.3f} by epoch {last}",
                        )
                    )  # fmt: skip
        elif c.kind == "drift":
            a, am = _at(t, r.name, g_eval, c.metric), _at(t, r.name, g_eval, c.matched_metric)
            if len(a) > 1 and len(am) > 1 and first != last:
                gain, gain_m = float(a.iloc[-1] - a.iloc[0]), float(am.iloc[-1] - am.iloc[0])
                if gain > c.min_gain and gain_m < c.max_matched_gain:
                    flags.append(
                        _flag(
                            r.name, c.id, c.severity,
                            f"{g_eval} {c.metric} rose {gain:+.3f} but {c.matched_metric} only {gain_m:+.3f}: calibration drift, not learning",
                        )
                    )  # fmt: skip
        elif c.kind == "noise":
            sd = stats.get(f"{g_eval}_{c.metric}", {}).get("std")
            if sd is not None and not np.isnan(sd) and sd > c.std_above:
                flags.append(
                    _flag(
                        r.name, c.id, c.severity,
                        f"{g_eval} {c.metric} std over folds is {sd:.3f}; small differences are not reliable",
                    )
                )  # fmt: skip
    return facts, flags


def _rank(values: dict[str, float | None], lower: bool) -> dict[str, int | None]:
    """Competition ranking (1, 1, 3): equal values share a rank, so input order never decides."""
    ok = {k: round(v, 6) for k, v in values.items() if v is not None}
    out: dict[str, int | None] = {k: None for k in values}
    for k, v in ok.items():
        out[k] = 1 + sum((o < v) if lower else (o > v) for o in ok.values())
    return out


def fold_values(r: RunData, group: str, metric: str, epoch: int) -> pd.Series:
    s = r.snapshots[(r.snapshots.eval_group == group) & (r.snapshots.epoch == epoch)]
    return s.set_index("val_fold_id")[metric].astype(float).sort_index()


def breakdown_facts(
    b: Breakdown, runs: list[RunData], per_run: dict[str, dict], d: AnalysisDefinition
) -> tuple[dict | None, list[dict], list[dict]]:
    """Results sliced by `b.key`: per run and key value (mean/std over folds), the best run per
    value, the spread of the headline across values, and this breakdown's flags and global flags.
    The section is None when no run logged the table."""
    have = [r for r in runs if b.name in r.breakdowns and len(r.breakdowns[b.name])]
    if not have:
        return None, [], []
    head = d.headline.metric
    g_train, g_eval = d.groups.train, d.groups.eval

    def has_group(df: pd.DataFrame) -> bool:
        return bool(b.group_column and b.group_column in df.columns)

    values = sorted({str(v) for r in have for v in r.breakdowns[b.name][b.key].unique()})
    by_run: dict[str, dict] = {}
    flags: list[dict] = []
    small: set[str] = set()
    for r in have:
        df = r.breakdowns[b.name]
        ev = df[df[b.group_column] == g_eval] if has_group(df) else df
        tr = df[df[b.group_column] == g_train] if has_group(df) else df.iloc[0:0]
        rows: dict[str, dict] = {}
        for val_, part in ev.groupby(b.key):
            row: dict[str, Any] = {
                "n_per_fold": _r(part[b.count_column].astype(float).mean(), 1)
                if b.count_column in part.columns
                else None,
                "n_folds": len(part),
            }
            for m in b.metrics:
                if m in part.columns:
                    v = part[m].astype(float)
                    row[m] = {
                        "mean": _r(v.mean()),
                        "std": _r(v.std(ddof=1) if len(v) > 1 else None),
                    }
            tp = tr[tr[b.key] == val_] if len(tr) else tr
            if len(tp) and head in tp.columns and head in row:
                row[f"{g_train}_{head}"] = _r(tp[head].astype(float).mean())
                row[f"gap_{head}"] = _r(row[f"{g_train}_{head}"] - row[head]["mean"])
            rows[str(val_)] = row
        by_run[r.name] = rows
        pooled = per_run.get(r.name, {}).get("last", {})
        pooled_head = pooled.get(f"{g_eval}_{head}", {}).get("mean")
        pooled_gap = None
        if f"{g_train}_{head}" in pooled and pooled_head is not None:
            pooled_gap = pooled[f"{g_train}_{head}"]["mean"] - pooled_head
        heads = {
            k: v[head]["mean"] for k, v in rows.items() if v.get(head, {}).get("mean") is not None
        }
        if b.weak_below_pooled_by is not None and heads and pooled_head is not None:
            worst = min(heads, key=lambda k: (heads[k], k))
            if pooled_head - heads[worst] > b.weak_below_pooled_by:
                flags.append(
                    _flag(
                        r.name, f"weak_{b.name}", "warn",
                        f"{worst} {g_eval} {head} {heads[worst]:.3f} is {pooled_head - heads[worst]:.3f} below the overall {pooled_head:.3f} (threshold {b.weak_below_pooled_by:g})",
                    )
                )  # fmt: skip
        gaps = {k: v[f"gap_{head}"] for k, v in rows.items() if v.get(f"gap_{head}") is not None}
        if b.gap_above_pooled_by is not None and gaps and pooled_gap is not None:
            worst = max(gaps, key=lambda k: (gaps[k], k))
            if gaps[worst] - pooled_gap > b.gap_above_pooled_by:
                flags.append(
                    _flag(
                        r.name, f"{b.name}_overfit", "warn",
                        f"{worst} {g_train}-minus-{g_eval} {head} gap {gaps[worst]:.3f} is {gaps[worst] - pooled_gap:.3f} above the overall gap {pooled_gap:.3f} (threshold {b.gap_above_pooled_by:g})",
                    )
                )  # fmt: skip
        if b.small_n_below is not None:
            small |= {
                k for k, v in rows.items()
                if v.get("n_per_fold") is not None and v["n_per_fold"] < b.small_n_below
            }  # fmt: skip
    best = {}
    for v in values:
        cand = {
            n: rows[v][head]["mean"]
            for n, rows in by_run.items()
            if v in rows and rows[v].get(head, {}).get("mean") is not None
        }
        if cand:
            top = max(sorted(cand), key=lambda n: cand[n])
            best[v] = {"run": top, head: _r(cand[top]), "n_runs": len(cand)}
    spread = {}
    for n, rows in by_run.items():
        hv = [x[head]["mean"] for x in rows.values() if x.get(head, {}).get("mean") is not None]
        if hv:
            spread[n] = {"min": _r(min(hv)), "max": _r(max(hv)), "range": _r(max(hv) - min(hv))}
    ranked = sorted(
        (n for n in by_run if per_run.get(n, {}).get("last", {}).get(d.headline_key)),
        key=lambda n: (-per_run[n]["last"][d.headline_key]["mean"], n),
    )
    pooled_best = ranked[0] if ranked else None
    section = {
        "key": b.key,
        "values": values,
        "runs": by_run,
        "best_per_value": best,
        "headline_spread": spread,
        "pooled_best_run": pooled_best,
        "values_where_pooled_best_loses": [
            v for v, x in best.items() if pooled_best is not None and x["run"] != pooled_best
        ],
    }
    glob = []
    if small:
        glob.append(
            {
                "id": f"small_{b.name}",
                "severity": "info",
                "message": f"{', '.join(sorted(small))}: fewer than {b.small_n_below:g} rows per fold, numbers are fragile",
            }
        )
    return section, flags, glob


def analyze(
    runs: list[RunData],
    *,
    baseline: str | None = None,
    definition: AnalysisDefinition | None = None,
    failed_cells: list[dict] | None = None,
) -> tuple[dict, pd.DataFrame]:
    """Facts dict + the tidy metrics table for these runs. `baseline` names the reference run for
    paired comparisons; if absent from the runs, the best-ranked run is used."""
    d = definition or AnalysisDefinition.classification_default()
    t = tidy(runs, d)
    per_run, flags = {}, []
    for r in runs:
        f, fl = run_facts(r, t, d)
        per_run[r.name] = f
        flags += fl

    # ranking on the selection metrics at each run's final epoch; a metric whose comparability
    # rule is violated (runs differ in the declared config key) drops out of the ranking
    names = [r.name for r in runs]
    broken = {
        c.metric for c in d.comparability if len({r.config.get(c.config_key) for r in runs}) > 1
    }
    ranks = {}
    for s in d.selection:
        vals = {n: per_run[n]["last"].get(s.name, {}).get("mean") for n in names}
        if s.metric in broken:
            vals = {n: None for n in names}
        ranks[s.name] = _rank(vals, d.lower_is_better(s.metric))
    ranking = []
    for n in names:
        rs = [ranks[s.name][n] for s in d.selection if ranks[s.name][n] is not None]
        ranking.append(
            {
                "run": n,
                **{f"rank_{s.name}": ranks[s.name][n] for s in d.selection},
                "consensus": _r(np.mean(rs), 2) if rs else None,
            }
        )
    ranking.sort(
        key=lambda x: (
            x["consensus"] is None,
            x["consensus"] if x["consensus"] is not None else 0,
            x["run"],
        )
    )

    by_name = {r.name: r for r in runs}
    base = baseline if baseline in by_name else (ranking[0]["run"] if ranking else None)
    vs = []
    if base is not None:
        b = by_name[base]
        for r in runs:
            if r.name == base:
                continue
            row = {"run": r.name, "baseline": base}
            for s in d.selection:
                if not d.metrics[s.metric].pairwise:
                    continue
                delta = (
                    fold_values(r, s.group, s.metric, per_run[r.name]["last_epoch"])
                    - fold_values(b, s.group, s.metric, per_run[base]["last_epoch"])
                ).dropna()
                if delta.empty:
                    continue
                noise = max(
                    per_run[r.name]["last"].get(s.name, {}).get("std") or 0.0,
                    per_run[base]["last"].get(s.name, {}).get("std") or 0.0,
                )
                sign = 1 if d.metrics[s.metric].higher_is_better else -1
                verdict = (
                    "tie"
                    if abs(delta.mean()) < noise
                    else ("better" if sign * delta.mean() > 0 else "worse")
                )
                row[f"delta_{s.metric}"] = {
                    "mean": _r(delta.mean()),
                    "folds_better": int((sign * delta > 0).sum()),
                    "folds_worse": int((sign * delta < 0).sum()),
                    "n_folds": len(delta),
                    "noise": _r(noise),
                    "verdict": verdict,
                }
            vs.append(row)

    global_flags = []
    seeds = {r.config.get(d.run_keys.get("seed", "seed")) for r in runs}
    for c in d.checks:
        if c.kind == "single_seed" and len(seeds) <= 1:
            global_flags.append(
                {
                    "id": c.id,
                    "severity": "info",
                    "message": "every run uses one seed: differences below the fold std are not evidence",
                }
            )
    for c in d.comparability:
        if c.metric in broken:
            global_flags.append({"id": c.id, "severity": "warn", "message": c.message})
    for c in d.checks:
        if c.kind == "epoch_budgets_differ" and len({per_run[n]["last_epoch"] for n in names}) > 1:
            global_flags.append(
                {
                    "id": c.id,
                    "severity": "info",
                    "message": "runs were trained for different numbers of epochs/rounds; each is compared at its own final epoch",
                }
            )
        if c.kind == "param_outlier":
            pars = {n: per_run[n]["n_parameters"] for n in names if per_run[n]["n_parameters"]}
            for n, p in pars.items():
                others = [v for k, v in pars.items() if k != n]
                if others and p > c.ratio * float(np.median(others)):
                    flags.append(
                        _flag(
                            n, c.id, "info",
                            f"{int(p)} parameters is >{c.ratio:g}x the median of the other runs",
                        )
                    )  # fmt: skip
    for c in failed_cells or []:
        global_flags.append(
            {
                "id": f"failed:{c['cell']}",
                "severity": "warn",
                "message": f"cell {c['cell']} {c['state']}"
                + (f" ({c['detail']})" if c.get("detail") else ""),
            }
        )

    breakdowns = {}
    for bd in d.breakdowns:
        section, bflags, bglobal = breakdown_facts(bd, runs, per_run, d)
        if section is not None:
            breakdowns[bd.name] = section
        flags += bflags
        global_flags += bglobal

    facts = {
        "version": FACTS_VERSION,
        "headline": {
            "metric": d.headline.metric,
            "train": d.groups.train,
            "eval": d.groups.eval,
            "key": d.headline_key,
        },
        "selection": [
            {
                "name": s.name,
                "group": s.group,
                "metric": s.metric,
                "lower_is_better": d.lower_is_better(s.metric),
            }
            for s in d.selection
        ],
        "n_runs": len(runs),
        "baseline": base,
        "runs": [per_run[n] for n in names],
        "ranking": ranking,
        "vs_baseline": vs,
        "flags": flags,
        "global_flags": global_flags,
        "failed_cells": failed_cells or [],
        "breakdowns": breakdowns,
    }
    return facts, t


def facts_hash(facts: dict) -> str:
    return hashlib.sha1(json.dumps(facts, sort_keys=True, default=str).encode()).hexdigest()[:8]
