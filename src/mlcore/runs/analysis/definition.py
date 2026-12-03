"""What a project measures and how it reads its results: the *analysis definition*.

mlcore ships the engines (tidy table, ranking, paired comparison, checks, breakdowns, figures,
deck); a project declares the components they run on, in `config/analysis/definition.yaml`:

- `metrics`: names and direction (higher or lower is better);
- `groups`: the evaluation groups of the snapshot table (`train`, `eval`) and the `headline` metric;
- `selection`: the (group, metric) pairs a run is ranked on;
- `comparability`: a metric that is only comparable across runs sharing a config value;
- `run_keys` / `hparam_keys`: which W&B config keys describe a run;
- `checks`: suspicious-result checks from a generic library (`gap`, `curve_rises`, `drift`,
  `noise`, `param_outlier`, `single_seed`, `epoch_budgets_differ`), each with its threshold;
- `breakdowns`: the same results sliced by a key from an artifact table (a strain, a condition).

Nothing here knows about classification: `classification_default()` is just one definition.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

Severity = Literal["info", "warn"]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class MetricDef(_Strict):
    higher_is_better: bool
    #: paired per-fold deltas against the baseline are computed for selection metrics with this set
    pairwise: bool = True


class Groups(_Strict):
    train: str = "fit"
    eval: str = "val"


class Headline(_Strict):
    metric: str


class Selection(_Strict):
    group: str
    metric: str

    @property
    def name(self) -> str:
        return f"{self.group}_{self.metric}"


class Comparability(_Strict):
    """`metric` is not comparable between runs whose `config_key` values differ: its rank is dropped."""

    id: str
    metric: str
    config_key: str
    message: str


class GapCheck(_Strict):
    """train-group minus eval-group value of `metric` at the final epoch exceeds `above`."""

    kind: Literal["gap"]
    id: str
    metric: str
    above: float
    severity: Severity = "warn"


class CurveRisesCheck(_Strict):
    """The eval-group curve of `metric` is best before `before_fraction` of the run and ends worse
    than `ratio` x that best (a loss that rises again)."""

    kind: Literal["curve_rises"]
    id: str
    metric: str
    ratio: float
    before_fraction: float = 0.5
    severity: Severity = "warn"


class DriftCheck(_Strict):
    """`metric` gains more than `min_gain` over the run while `matched_metric` (the same score with
    the calibration removed) gains less than `max_matched_gain`: calibration drift, not learning."""

    kind: Literal["drift"]
    id: str
    metric: str
    matched_metric: str
    min_gain: float
    max_matched_gain: float
    severity: Severity = "warn"


class NoiseCheck(_Strict):
    """Std of `metric` over the folds exceeds `std_above`: small differences are not reliable."""

    kind: Literal["noise"]
    id: str
    metric: str
    std_above: float
    severity: Severity = "info"


class ParamOutlierCheck(_Strict):
    kind: Literal["param_outlier"]
    id: str
    ratio: float


class SingleSeedCheck(_Strict):
    kind: Literal["single_seed"]
    id: str


class EpochBudgetsCheck(_Strict):
    kind: Literal["epoch_budgets_differ"]
    id: str


Check = Annotated[
    GapCheck
    | CurveRisesCheck
    | DriftCheck
    | NoiseCheck
    | ParamOutlierCheck
    | SingleSeedCheck
    | EpochBudgetsCheck,
    Field(discriminator="kind"),
]


class Breakdown(_Strict):
    """The results sliced by `key`, read from the results artifact's table `table`.

    The table has one row per fold and key value: `val_fold_id`, the `key` column, the `metrics`,
    the `count_column` and (optional) a `group_column` holding the evaluation group of the row
    (rows without it are taken as eval-group rows).
    """

    name: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    table: str
    key: str
    metrics: list[str] = Field(min_length=1)
    group_column: str | None = "eval_group"
    count_column: str = "n"
    #: flag a key value whose headline is more than this below the run's pooled headline
    weak_below_pooled_by: float | None = None
    #: flag a key value whose train-minus-eval headline gap exceeds the pooled gap by this much
    gap_above_pooled_by: float | None = None
    #: info flag when a key value has fewer rows per fold than this: its numbers are fragile
    small_n_below: float | None = None


class AnalysisDefinition(_Strict):
    version: int = 1
    metrics: dict[str, MetricDef]
    groups: Groups = Field(default_factory=Groups)
    headline: Headline
    selection: list[Selection] = Field(min_length=1)
    comparability: list[Comparability] = Field(default_factory=list)
    #: facts field -> W&B config key (what describes a run in the report)
    run_keys: dict[str, str] = Field(default_factory=dict)
    hparam_keys: list[str] = Field(default_factory=list)
    checks: list[Check] = Field(default_factory=list)
    breakdowns: list[Breakdown] = Field(default_factory=list)

    @model_validator(mode="after")
    def _names_are_declared(self) -> AnalysisDefinition:
        def need(metric: str, where: str) -> None:
            if metric not in self.metrics:
                raise ValueError(f"{where}: metric {metric!r} is not declared in `metrics`")

        need(self.headline.metric, "headline")
        for s in self.selection:
            need(s.metric, "selection")
            if s.group not in (self.groups.train, self.groups.eval):
                raise ValueError(f"selection: group {s.group!r} is not in `groups`")
        for c in self.comparability:
            need(c.metric, f"comparability {c.id}")
        for chk in self.checks:
            for attr in ("metric", "matched_metric"):
                if hasattr(chk, attr):
                    need(getattr(chk, attr), f"check {chk.id}")
        for b in self.breakdowns:
            for m in b.metrics:
                need(m, f"breakdown {b.name}")
            need(self.headline.metric, f"breakdown {b.name} (headline)")
            if self.headline.metric not in b.metrics:
                raise ValueError(f"breakdown {b.name}: `metrics` must include the headline metric")
        ids = [c.id for c in self.checks] + [c.id for c in self.comparability]
        if len(ids) != len(set(ids)):
            raise ValueError("check/comparability ids must be unique")
        return self

    # ---- convenience ------------------------------------------------------------------------

    def lower_is_better(self, metric: str) -> bool:
        return not self.metrics[metric].higher_is_better

    def checks_of(self, kind: str) -> list:
        return [c for c in self.checks if c.kind == kind]

    @property
    def headline_key(self) -> str:
        """Facts key of the headline metric in the eval group, e.g. `val_mcc`."""
        return f"{self.groups.eval}_{self.headline.metric}"

    # ---- loading ----------------------------------------------------------------------------

    @classmethod
    def load(cls, path: str | Path, root: Path | None = None) -> AnalysisDefinition:
        p = Path(path)
        return cls(**yaml.safe_load(((root / p) if root else p).read_text()))

    @classmethod
    def classification_default(cls) -> AnalysisDefinition:
        """Binary classification, scored by MCC/F1/loss on fit and validation folds."""
        hi, lo = MetricDef(higher_is_better=True), MetricDef(higher_is_better=False, pairwise=False)
        return cls(
            metrics={
                "mcc": hi, "precision": hi, "recall": hi, "auroc": hi, "accuracy": hi, "f1": hi,
                "loss": lo, "f1_matched": hi, "mcc_matched": hi,
                "pred_active_rate": MetricDef(higher_is_better=True, pairwise=False),
            },
            headline=Headline(metric="mcc"),
            selection=[
                Selection(group="val", metric="loss"),
                Selection(group="val", metric="mcc"),
                Selection(group="val", metric="f1"),
            ],
            comparability=[
                Comparability(
                    id="mixed_class_weighting", metric="loss", config_key="class_balancing_mode",
                    message="runs differ in class weighting: val loss is not comparable across them and is excluded from the ranking",
                )
            ],
            run_keys={
                "architecture": "architecture", "peptide": "peptide_method",
                "organism": "organism_method", "seed": "seed",
                "class_balancing": "class_balancing_mode",
            },
            hparam_keys=[
                "learning_rate", "weight_decay", "batch_size", "epochs", "projection_dim",
                "hidden_dims", "organism_embed_dim", "num_attention_heads",
                "num_attention_layers", "max_iter", "max_leaf_nodes", "min_samples_leaf",
                "l2_regularization", "max_features",
            ],
            checks=[
                GapCheck(kind="gap", id="overfit_gap", metric="mcc", above=0.25),
                CurveRisesCheck(kind="curve_rises", id="val_loss_rises", metric="loss", ratio=1.10),
                DriftCheck(
                    kind="drift", id="calibration_drift", metric="f1", matched_metric="f1_matched",
                    min_gain=0.05, max_matched_gain=0.02,
                ),
                NoiseCheck(kind="noise", id="fold_noise", metric="mcc", std_above=0.05),
                ParamOutlierCheck(kind="param_outlier", id="param_outlier", ratio=10.0),
                SingleSeedCheck(kind="single_seed", id="single_seed"),
                EpochBudgetsCheck(kind="epoch_budgets_differ", id="epoch_budgets_differ"),
            ],
        )  # fmt: skip

    # ---- description (read by the generic skills) --------------------------------------------

    def describe(self) -> str:
        g = self.groups
        lines = [
            f"Evaluation groups: train = `{g.train}`, eval = `{g.eval}`; headline metric: {self.headline.metric}.",
            "Selection (a run is ranked on each, ties share a rank; metrics not named here are context only):",
        ]
        for s in self.selection:
            d = "lower" if self.lower_is_better(s.metric) else "higher"
            lines.append(f"  - {s.group} {s.metric} ({d} is better)")
        for c in self.comparability:
            lines.append(
                f"  - {c.metric} is only compared between runs with the same `{c.config_key}` ({c.id})"
            )
        lines.append("Checks (each raises a flag the narrative must account for):")
        for chk in self.checks:
            lines.append(f"  - {chk.id}: {_check_text(chk, g)}")
        if self.breakdowns:
            lines.append("Breakdowns (every one must be covered in the narrative):")
        for b in self.breakdowns:
            rules = []
            if b.weak_below_pooled_by is not None:
                rules.append(f"weak if {b.weak_below_pooled_by:g} below the pooled headline")
            if b.gap_above_pooled_by is not None:
                rules.append(
                    f"overfit if its gap exceeds the pooled gap by {b.gap_above_pooled_by:g}"
                )
            if b.small_n_below is not None:
                rules.append(f"fragile if fewer than {b.small_n_below:g} rows per fold")
            lines.append(
                f"  - by `{b.key}` (table {b.table}; metrics {', '.join(b.metrics)}): "
                + ("; ".join(rules) or "no flags")
                + f"; figure `{b.name}`"
            )
        return "\n".join(lines)


def _check_text(c: object, g: Groups) -> str:
    if isinstance(c, GapCheck):
        return f"{g.train} {c.metric} minus {g.eval} {c.metric} at the final epoch above {c.above:g} ({c.severity})"
    if isinstance(c, CurveRisesCheck):
        return (
            f"{g.eval} {c.metric} is best before {c.before_fraction:g} of the run and ends "
            f"{c.ratio:g}x worse than that best ({c.severity})"
        )
    if isinstance(c, DriftCheck):
        return (
            f"{c.metric} gains more than {c.min_gain:g} while {c.matched_metric} gains less than "
            f"{c.max_matched_gain:g}: calibration drift, not learning ({c.severity})"
        )
    if isinstance(c, NoiseCheck):
        return f"std of {g.eval} {c.metric} over folds above {c.std_above:g}: differences are fragile ({c.severity})"
    if isinstance(c, ParamOutlierCheck):
        return f"parameter count above {c.ratio:g}x the median of the other runs (info)"
    if isinstance(c, SingleSeedCheck):
        return "every run uses one seed (info)"
    return "runs trained for different numbers of epochs (info)"
