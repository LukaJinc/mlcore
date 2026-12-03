# Cloud experiments: `mlcore.runs` (extra `runs`)

Launch training cells on rented vast.ai GPUs from a sentence (a phone session), under hard
spend caps, with W&B as the only durable state; watch them; analyse them into a report. The
machinery is project-independent: everything a project differs in lives in a `ProjectProfile`,
and a project supplies only its request schema and how a request expands to cells.

## What a project provides

| Piece | Where |
|---|---|
| `config/runs/profile.yaml` (`ProjectProfile`) | W&B projects (`train_project`, `ops_project`), instance label prefix, env-var prefix, work dir, train script, torch pin, bundle prefixes |
| `config/runs/{limits,cost_model,blocked_hosts}.yaml` | caps (per request, 24 h, instances, hours), timings by cost class, vast hosts never to rent |
| a request schema + `expand()` | request -> `list[Cell]` (deterministic `exp_id`) -> a `LaunchPlan` |
| the training entrypoint | `python <train_script> --config <cell yaml>`, logs a W&B run named `exp_id` in group `experiment` and a results artifact |
| `config/analysis/definition.yaml` (`AnalysisDefinition`) | what the project measures and how it reads results: see "The analysis definition" |
| `.claude/skills/{run,analyze}-experiment/SKILL.md` | the project's fill-ins; the generic procedure is `python -m mlcore.runs.skills <name>` |
| `scripts/exp/*.py` | thin wrappers calling the helpers below |

## The flow

1. `plan_report(plan, profile, root)` (`--plan`): estimate and check the caps with no network.
2. `go(plan, profile, root, publish_hint=...)` (`--go`): re-checks the caps against the **live**
   instance count and 24 h spend, skips cells that already have a finished W&B run, writes cell
   configs + per-instance run specs + `remote_main.sh` and `upload_status.py` (rendered from the
   profile), uploads a code bundle (`git ls-files` only) to the ops project, rents instances
   (offers ranked by reliability, not price), records a manifest. Refusal happens before any spend.
3. Each instance bootstraps itself from W&B artifacts (code bundle + `<name>_<dataset>_data`
   with sha256 verification), runs every pending cell (`mlcore.runs.instance.run_experiments`),
   uploads a status record, and destroys itself (EXIT trap; any early failure destroys it too).
4. `python -m mlcore.runs.watch` (hourly): prints `ANALYZE | RETRY | REPORT_FAILURE | JANITOR | STATUS`
   lines from W&B runs, status records, the manifest and `vastai show instances`; idempotent.
5. `python -m mlcore.runs.analyze` -> `facts.json`; the agent writes `narrative.json` from the
   facts only; `python -m mlcore.runs.build_deck` rejects any number not in the facts and
   publishes `exp_report-<experiment>` once per input hash.

## Rules baked in

- Caps are code: `Limits.lowered` can tighten, never loosen; loosening means editing the file.
- Secrets travel as container env at create time, never in the onstart text.
- `wandb` is pinned in the profile (`wandb_pin`): newer releases authenticate against a host the
  cloud proxy blocks.
- torch is installed from the PyTorch index matching the host driver only; a GPU host whose torch
  cannot use the GPU aborts (rc 11) instead of silently training on the CPU.
- Exit codes of `remote_main.sh`: 10 setup failed, 11 GPU unusable, 12 data fetch failed (these
  three get one automatic retry), 124 timeout, else the runner's (1 a cell failed, 2 required
  artifact missing, 3 prepare step failed).

## The analysis definition (mlcore declares the components, a project declares each)

The engines (tidy table, ranking, paired comparison, checks, breakdowns, figures, deck, narrative
validator) know nothing about a task. A project's `config/analysis/definition.yaml`
(`mlcore.runs.analysis.definition.AnalysisDefinition`, `extra="forbid"`) declares:

| Component | Declaration |
|---|---|
| metrics | `metrics: {name: {higher_is_better, pairwise}}` |
| evaluation groups, headline | `groups: {train, eval}`, `headline: {metric}` (ranking text, fit-vs-eval figure) |
| selection | `selection: [{group, metric}, ...]`; a run is ranked on each, ties share a rank |
| comparability | a metric is dropped from the ranking when runs differ in a config key (e.g. loss across class weightings) |
| run description | `run_keys` (facts field -> W&B config key), `hparam_keys` |
| checks | from a generic library: `gap`, `curve_rises`, `drift`, `noise`, `param_outlier`, `single_seed`, `epoch_budgets_differ`; each with its threshold and severity |
| breakdowns | the same results sliced by a key from an artifact table (a strain, a condition): per value mean/std over folds, best run per value, spread, `weak_below_pooled_by`, `gap_above_pooled_by`, `small_n_below` flags, a heat-map figure and a "Per <name>" slide |

`AnalysisDefinition.classification_default()` is one definition (MCC/F1/loss on `fit`/`val`), not a
built-in; a generation project declares e.g. validity/novelty on `train`/`test` and reuses every
engine (`tests/runs_analysis/test_definition.py` proves nothing classification-specific is left).
`python -m mlcore.runs.definition` prints the definition in prose. Facts carry `headline`,
`selection`, per-run `gaps` and `breakdowns`.

## Skills: generic vs project

The generic procedures ("run an experiment", "analyze an experiment") ship in the package
(`mlcore/runs/skills/*.md`, printed by `python -m mlcore.runs.skills <name>`). A project's
`SKILL.md` runs that command first and holds only what is the project's own: its data,
representations/architectures and design defaults (run), its mandatory breakdowns, caveats and
next-experiment rules (analyze). Numbers and thresholds live in the definition, never in skill text.

## Results contract (what `analyze` reads)

A finished run logs a W&B artifact whose name starts with `results_artifact_prefix`
(default `cv_results`) containing a table `cv_snapshots` with columns `val_fold_id`, `epoch`,
`eval_group` (the definition's `groups`) and one column per declared metric (the classification default:
`mcc, precision, recall, auroc, accuracy, f1, loss`, optional `f1_matched, mcc_matched, pred_active_rate`), and a run config with `architecture`,
`peptide_method`, `organism_method`, `seed`, `class_balancing_mode`, `epochs` and the
hyperparameters. A breakdown reads its own table from the same artifact (columns `val_fold_id`, the key,
the declared metrics, a count column and optionally the evaluation group). Without the snapshot table it falls back to `cv_results_<exp_id>.csv` with
`val_fold_id, eval_group, logit, true_label_int`.

Tests: `tests/runs/`, `tests/runs_analysis/` (fakes; the onstart and `remote_main.sh` scripts are
executed against stub binaries).
