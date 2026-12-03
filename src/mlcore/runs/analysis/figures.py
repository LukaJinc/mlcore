"""Phone-readable figures for the deck (matplotlib, Agg; deterministic given the facts).

Colour follows the dataviz skill's validated reference palette, used in its fixed slot order:
categorical slots 1..8 are assigned to *runs by name order* (an entity keeps its colour no
matter how the ranking changes), text uses ink tokens never series colours, one axis per
panel (no dual axes), thin marks, direct labels on bars, legend whenever >= 2 series.
Sizes are chosen for a phone screen: 10x5.6 in at 150 dpi, >= 14 pt text.
"""

from __future__ import annotations

import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e3e2de"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
MAX_SERIES = 6  # more lines than this stop being readable on a phone: show the best, say so
FIGURES = {"ranking", "fit_vs_val", "curves"}  # a project's breakdowns add `<name>` figures
SIZE = (10, 5.6)


def _style(ax) -> None:
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=13)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _short(name: str, n: int = 26) -> str:
    return name if len(name) <= n else name[: n - 1] + "…"


def _short_mid(name: str, n: int = 28) -> str:
    """Cut from the middle so the distinguishing tail (a hash, a seed) survives."""
    return name if len(name) <= n else name[: n - 9] + "…" + name[-8:]


def _key_label(value: object) -> str:
    """`Escherichia coli ATCC 25922` -> `E. coli 25922`; other values are shortened."""
    t = str(value).split()
    if len(t) >= 2 and t[0][:1].isupper() and t[1].islower():
        return f"{t[0][0]}. {t[1]}" + (f" {t[-1]}" if len(t) > 2 else "")
    return _short(str(value), 14)


_CELL = re.compile(r"^(?P<exp>.+?)__(?P<arch>[a-z]+)__(?P<rep>.+?)__(?P<hash>[0-9a-f]{6})$")


def _labels(names: list[str]) -> dict[str, str]:
    """Readable, distinguishing labels. Launcher-made run names (<experiment>__<arch>__<reps>__<hash>)
    become "<arch> · <reps>" (the hash is added only if two labels would collide); other names lose
    the prefix shared by all of them (cut at an underscore) so what is left tells runs apart."""
    out: dict[str, str] = {}
    for n in names:
        m = _CELL.match(n)
        if m:
            out[n] = f"{m['arch']} · {m['rep']}"
    dup = {v for v in out.values() if list(out.values()).count(v) > 1}
    for n, v in list(out.items()):
        if v in dup:
            out[n] = f"{v} · {_CELL.match(n)['hash']}"
    rest = [n for n in names if n not in out]
    pre = ""
    if len(rest) > 1:
        first = rest[0].split("_")
        for i in range(len(first)):
            cand = "_".join(first[: i + 1]) + "_"
            if all(n.startswith(cand) and len(n) > len(cand) for n in rest):
                pre = cand
            else:
                break
    out.update({n: n[len(pre) :] for n in rest})
    return {n: _short_mid(out[n], 28) for n in names}


def _colors(facts: dict) -> dict[str, str]:
    """Stable entity -> colour: by sorted run name, never by rank."""
    return {
        n: SERIES[i % len(SERIES)] for i, n in enumerate(sorted(r["name"] for r in facts["runs"]))
    }


def _head(facts: dict) -> dict:
    return facts.get("headline", {"metric": "mcc", "train": "fit", "eval": "val", "key": "val_mcc"})


def _curve_metrics(facts: dict) -> list[dict]:
    """The (at most two) distinct selection metrics drawn as curves, with their direction."""
    seen: dict[str, dict] = {}
    for s in facts.get("selection") or [
        {"metric": "loss", "lower_is_better": True},
        {"metric": "mcc", "lower_is_better": False},
    ]:
        seen.setdefault(s["metric"], s)
    return list(seen.values())[:2]


def _ranked(facts: dict) -> list[str]:
    return [r["run"] for r in facts["ranking"]]


def ranking(facts: dict, path: Path) -> Path:
    runs = {r["name"]: r for r in facts["runs"]}
    order = _ranked(facts)[:10]
    fig, ax = plt.subplots(figsize=SIZE, dpi=150, facecolor=SURFACE)
    _style(ax)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    y = range(len(order))
    hk = _head(facts)["key"]
    means = [runs[n]["last"][hk]["mean"] for n in order]
    stds = [runs[n]["last"][hk]["std"] or 0 for n in order]
    ax.barh(
        list(y),
        means,
        xerr=stds,
        color=SERIES[0],
        height=0.55,
        error_kw={"ecolor": INK2, "elinewidth": 1.2, "capsize": 3},
    )
    for i, (m, s) in enumerate(zip(means, stds)):
        ax.text(m + s + 0.008, i, f"{m:.3f}", va="center", color=INK, fontsize=14)
    lab = _labels(order)
    ax.set_yticks(
        list(y),
        [lab[n] + (" (baseline)" if n == facts.get("baseline") else "") for n in order],
        color=INK,
        fontsize=13,
    )
    ax.invert_yaxis()
    h = _head(facts)
    ax.set_xlabel(
        f"{h['eval']} {h['metric']}, mean ± std over folds (final epoch)", color=INK2, fontsize=14
    )
    ax.set_title(
        "Ranking by consensus of the selection metrics", color=INK, fontsize=17, loc="left"
    )
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)
    return path


def fit_vs_val(facts: dict, path: Path) -> Path:
    runs = {r["name"]: r for r in facts["runs"]}
    order = _ranked(facts)[:8]
    fig, ax = plt.subplots(figsize=SIZE, dpi=150, facecolor=SURFACE)
    _style(ax)
    w = 0.38
    xs = range(len(order))
    h = _head(facts)
    fit = [runs[n]["last"][f"{h['train']}_{h['metric']}"]["mean"] for n in order]
    val = [runs[n]["last"][h["key"]]["mean"] for n in order]
    ax.bar(
        [x - w / 2 - 0.01 for x in xs], fit, w, color=SERIES[0], label=f"{h['train']} (train folds)"
    )
    ax.bar(
        [x + w / 2 + 0.01 for x in xs],
        val,
        w,
        color=SERIES[1],
        label=f"{h['eval']} (held-out fold)",
    )
    for x, f, v in zip(xs, fit, val):
        ax.text(x - w / 2 - 0.01, f + 0.01, f"{f:.2f}", ha="center", color=INK, fontsize=12)
        ax.text(x + w / 2 + 0.01, v + 0.01, f"{v:.2f}", ha="center", color=INK, fontsize=12)
    lab = _labels(order)
    ax.set_xticks(
        list(xs), [lab[n] for n in order], rotation=25, ha="right", color=INK, fontsize=12
    )
    ax.set_ylabel(f"{h['metric']} (final epoch)", color=INK2, fontsize=14)
    ax.set_title(
        f"{h['train']} vs {h['eval']}: the gap is overfitting",
        color=INK,
        fontsize=17,
        loc="left",
        pad=34,
    )
    ax.legend(
        frameon=False,
        fontsize=13,
        labelcolor=INK,
        loc="lower left",
        bbox_to_anchor=(0, 1.0),
        ncol=2,
    )
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)
    return path


def curves(facts: dict, tidy: pd.DataFrame, path: Path) -> Path:
    """Two small multiples sharing the epoch axis: val loss (lower better) and val MCC (higher better)."""
    col = _colors(facts)
    shown = _ranked(facts)[:MAX_SERIES]
    lab = _labels(sorted(shown))
    fig, axes = plt.subplots(1, 2, figsize=SIZE, dpi=150, facecolor=SURFACE, sharex=True)
    h = _head(facts)
    cm = _curve_metrics(facts)
    for ax, metric, label in zip(
        axes, [c["metric"] for c in cm], [f"{h['eval']} {c['metric']}" for c in cm]
    ):
        _style(ax)
        for n in sorted(shown):
            s = tidy[
                (tidy.run == n) & (tidy.eval_group == h["eval"]) & (tidy.metric == metric)
            ].sort_values("epoch")
            if len(s) > 1:
                ax.plot(s["epoch"], s["mean"], color=col[n], linewidth=2, label=lab[n])
        ax.set_title(label, color=INK, fontsize=15, loc="left")
        ax.set_xlabel("epoch / boosting round", color=INK2, fontsize=13)
    axes[0].legend(frameon=False, fontsize=11, labelcolor=INK, loc="best")
    note = (
        ""
        if len(facts["runs"]) <= MAX_SERIES
        else f"  (top {MAX_SERIES} of {len(facts['runs'])} runs)"
    )
    fig.suptitle("Training curves" + note, color=INK, fontsize=17, x=0.02, ha="left")
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)
    return path


def breakdown_heatmap(facts: dict, name: str, path: Path) -> Path:
    """Heat map of the headline metric (mean over folds): ranked runs (rows) x key values (columns)."""
    bd, h = facts["breakdowns"][name], _head(facts)
    order = [n for n in _ranked(facts) if n in bd["runs"]][:10]
    cols = bd["values"]
    data = [
        [(bd["runs"][n].get(c, {}).get(h["metric"]) or {}).get("mean") for c in cols] for n in order
    ]
    fig, ax = plt.subplots(figsize=SIZE, dpi=150, facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    vals = [v for row in data for v in row if v is not None]
    lo, hi = (min(vals), max(vals)) if vals else (0.0, 1.0)
    ax.imshow(
        [[v if v is not None else float("nan") for v in row] for row in data],
        cmap="Blues", vmin=min(lo, 0.0), vmax=max(hi, 0.01), aspect="auto",
    )  # fmt: skip
    for i, row in enumerate(data):
        for j, v in enumerate(row):
            if v is not None:
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=13,
                        color="white" if v > (lo + hi) / 2 else INK)  # fmt: skip
    lab = _labels(order)
    ax.set_yticks(range(len(order)), [lab[n] for n in order], color=INK, fontsize=12)
    ax.set_xticks(range(len(cols)), [_key_label(c) for c in cols],
                  color=INK, fontsize=12, rotation=30, ha="right")  # fmt: skip
    ax.set_title(
        f"{h['eval']} {h['metric']} per {name} (mean over folds)",
        color=INK,
        fontsize=17,
        loc="left",
    )
    for sp in ax.spines.values():
        sp.set_visible(False)
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)
    return path


def render_all(facts: dict, tidy: pd.DataFrame, out_dir: Path) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    out = {
        "ranking": ranking(facts, out_dir / "ranking.png"),
        "fit_vs_val": fit_vs_val(facts, out_dir / "fit_vs_val.png"),
        "curves": curves(facts, tidy, out_dir / "curves.png"),
    }
    for name in facts.get("breakdowns", {}):
        out[name] = breakdown_heatmap(facts, name, out_dir / f"{name}.png")
    return out
