import subprocess
import sys

import pandas as pd
import pytest
import yaml
from pydantic import ValidationError

from mlcore.runs.analysis.deck import build_spec
from mlcore.runs.analysis.definition import AnalysisDefinition
from mlcore.runs.analysis.facts import RunData, analyze
from mlcore.runs.analysis.figures import render_all
from mlcore.runs.analysis.narrative import validate_narrative
from tests.runs_analysis.test_facts import DEF, FLAT, _run

# ---- the schema --------------------------------------------------------------------------------


def test_default_definition_round_trips_through_yaml(tmp_path):
    d = AnalysisDefinition.classification_default()
    p = tmp_path / "definition.yaml"
    p.write_text(yaml.safe_dump(d.model_dump(mode="json")))
    assert AnalysisDefinition.load(p) == d


def test_unknown_keys_and_undeclared_metrics_are_rejected():
    raw = AnalysisDefinition.classification_default().model_dump(mode="json")
    with pytest.raises(ValidationError):
        AnalysisDefinition(**raw, surprise=1)
    bad = {**raw, "selection": [{"group": "val", "metric": "nope"}]}
    with pytest.raises(ValidationError, match="not declared"):
        AnalysisDefinition(**bad)
    bad = {**raw, "selection": [{"group": "elsewhere", "metric": "mcc"}]}
    with pytest.raises(ValidationError, match="not in `groups`"):
        AnalysisDefinition(**bad)


def test_describe_lists_selection_checks_and_breakdowns():
    d = AnalysisDefinition(
        **{
            **AnalysisDefinition.classification_default().model_dump(mode="json"),
            "breakdowns": [
                {
                    "name": "strain",
                    "table": "by_organism",
                    "key": "organism",
                    "metrics": ["mcc"],
                    "weak_below_pooled_by": 0.15,
                }
            ],
        }
    )
    text = d.describe()
    assert "val loss (lower is better)" in text and "overfit_gap" in text
    assert "by `organism`" in text and "figure `strain`" in text


# ---- nothing classification-specific is left in the engines -----------------------------------


def _generation_run(name, validity, novelty, train_validity=None, seed=0):
    rows = []
    for fold in range(3):
        for ep, v in zip([1, 2, 3], validity, strict=True):
            for group, val in (("test", v), ("train", (train_validity or validity)[ep - 1])):
                rows.append(
                    {"val_fold_id": fold, "epoch": ep, "eval_group": group,
                     "validity": val, "novelty": novelty, "perplexity": 20 - ep}
                )  # fmt: skip
    return RunData(name, f"id-{name}", {"model": "lm", "seed": seed}, 100.0, pd.DataFrame(rows))


GEN = AnalysisDefinition(
    metrics={
        "validity": {"higher_is_better": True},
        "novelty": {"higher_is_better": True},
        "perplexity": {"higher_is_better": False, "pairwise": False},
    },
    groups={"train": "train", "eval": "test"},
    headline={"metric": "validity"},
    selection=[
        {"group": "test", "metric": "validity"},
        {"group": "test", "metric": "novelty"},
        {"group": "test", "metric": "perplexity"},
    ],
    run_keys={"model": "model", "seed": "seed"},
    checks=[
        {"kind": "gap", "id": "memorising", "metric": "validity", "above": 0.2},
        {"kind": "single_seed", "id": "single_seed"},
    ],
)


def test_a_generation_definition_ranks_flags_and_draws_without_any_mcc(tmp_path):
    a = _generation_run("a", [0.5, 0.6, 0.7], 0.9, train_validity=[0.6, 0.9, 0.99])
    b = _generation_run("b", [0.4, 0.5, 0.55], 0.95)
    facts, tidy = analyze([a, b], definition=GEN)
    assert "val_mcc" not in str(facts["ranking"]) and "mcc" not in str(facts["runs"][0]["last"])
    assert facts["headline"]["key"] == "test_validity"
    assert facts["ranking"][0]["run"] == "a"
    flags = {(f["run"], f["kind"]) for f in facts["flags"]}
    assert ("a", "memorising") in flags and ("b", "memorising") not in flags
    assert facts["runs"][0]["model"] == "lm"
    figs = render_all({**facts, "experiments": ["g"]}, tidy, tmp_path)
    assert set(figs) == {"ranking", "fit_vs_val", "curves"} and all(
        p.is_file() for p in figs.values()
    )
    titles = [s.title for s in build_spec({**facts, "experiments": ["g"], "input_hash": "x"}, None)]
    assert "train vs test" in titles


# ---- breakdowns --------------------------------------------------------------------------------

BD = {
    "name": "strain", "table": "cv_by_organism", "key": "organism", "metrics": ["mcc", "f1"],
    "weak_below_pooled_by": 0.15, "gap_above_pooled_by": 0.15, "small_n_below": 30,
}  # fmt: skip


def _with_table(run, mccs, fit_mccs=None, n=100):
    rows = []
    for fold in range(5):
        for strain, m in mccs.items():
            rows.append({"val_fold_id": fold, "organism": strain, "eval_group": "val", "n": n,
                         "mcc": m + (fold - 2) * 0.01, "f1": 0.7})  # fmt: skip
            if fit_mccs:
                rows.append({"val_fold_id": fold, "organism": strain, "eval_group": "fit", "n": n,
                             "mcc": fit_mccs[strain], "f1": 0.8})  # fmt: skip
    run.breakdowns["strain"] = pd.DataFrame(rows)
    return run


def _def_with_breakdown():
    raw = DEF.model_dump(mode="json")
    return AnalysisDefinition(**{**raw, "breakdowns": [BD]})


def test_breakdown_facts_best_per_value_and_weak_value_flag():
    d = _def_with_breakdown()
    a = _with_table(
        _run("a", val_mcc=[0.4] * 5), {"E. coli": 0.5, "S. aureus": 0.45, "K. pn": 0.05}
    )
    b = _with_table(_run("b", val_mcc=[0.3] * 5), {"E. coli": 0.3, "S. aureus": 0.6, "K. pn": 0.1})
    c = _run("c", val_mcc=[0.3] * 5)  # no table: simply absent
    facts, _ = analyze([a, b, c], definition=d)
    bd = facts["breakdowns"]["strain"]
    assert bd["values"] == ["E. coli", "K. pn", "S. aureus"] and set(bd["runs"]) == {"a", "b"}
    assert (
        bd["best_per_value"]["E. coli"]["run"] == "a"
        and bd["best_per_value"]["S. aureus"]["run"] == "b"
    )
    assert bd["runs"]["a"]["E. coli"]["mcc"]["mean"] == pytest.approx(0.5)
    assert bd["pooled_best_run"] == "a" and bd["values_where_pooled_best_loses"] == [
        "K. pn",
        "S. aureus",
    ]
    kinds = {(f["run"], f["kind"]) for f in facts["flags"]}
    assert ("a", "weak_strain") in kinds and ("c", "weak_strain") not in kinds


def test_breakdown_gap_flag_needs_train_rows_and_small_n_is_global_info():
    d = _def_with_breakdown()
    # pooled fit MCC == val MCC (gap 0); strain "x" fits at 0.9 vs val 0.3: overfit far above pooled
    r = _with_table(
        _run("r", val_mcc=FLAT, fit_mcc=FLAT), {"x": 0.3, "y": 0.3}, {"x": 0.9, "y": 0.3}, n=10
    )
    facts, _ = analyze([r], definition=d)
    assert ("r", "strain_overfit") in {(f["run"], f["kind"]) for f in facts["flags"]}
    assert facts["breakdowns"]["strain"]["runs"]["r"]["x"]["gap_mcc"] == pytest.approx(0.6)
    assert any(g["id"] == "small_strain" for g in facts["global_flags"])
    # no fit rows (older runs): same table without them raises no overfit flag
    old = _with_table(_run("o", val_mcc=FLAT, fit_mcc=FLAT), {"x": 0.3, "y": 0.3})
    facts2, _ = analyze([old], definition=d)
    assert not any(f["kind"] == "strain_overfit" for f in facts2["flags"])


def test_breakdown_figure_slide_and_narrative_whitelist(tmp_path):
    d = _def_with_breakdown()
    a = _with_table(_run("a", val_mcc=[0.4] * 5), {"E. coli": 0.5, "S. aureus": 0.45})
    facts, tidy = analyze([a], definition=d)
    facts.update(experiments=["g"], input_hash="x")
    assert (render_all(facts, tidy, tmp_path)["strain"]).is_file()
    slide = next(s for s in build_spec(facts, None) if s.title == "Per strain")
    assert slide.figure == "strain.png" and any("E. coli" in b for b in slide.bullets)
    raw = {
        "title": "t",
        "summary": ["ok"],
        "slides": [{"title": "s", "bullets": ["b"], "figure": "strain"}],
    }
    figs = {"ranking", "fit_vs_val", "curves"} | set(facts["breakdowns"])
    assert validate_narrative(raw, facts, figs)[1] == []
    assert validate_narrative(raw, facts, {"ranking"})[1] != []


# ---- the commands ------------------------------------------------------------------------------


def test_definition_and_skills_commands(tmp_path):
    p = tmp_path / "definition.yaml"
    p.write_text(yaml.safe_dump(DEF.model_dump(mode="json")))
    out = subprocess.run(
        [sys.executable, "-m", "mlcore.runs.definition", "--path", str(p)],
        capture_output=True, text=True, check=True,
    ).stdout  # fmt: skip
    assert "Selection" in out and "overfit_gap" in out
    for name in ("analyze-experiment", "run-experiment"):
        txt = subprocess.run(
            [sys.executable, "-m", "mlcore.runs.skills", name],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        assert txt.startswith("# ") and "generic procedure" in txt
    bad = subprocess.run([sys.executable, "-m", "mlcore.runs.skills", "nope"], capture_output=True)
    assert bad.returncode == 2
