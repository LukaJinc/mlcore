# Status

Last updated: 2026-12-02.

| Area | State |
|---|---|
| `core`: registry (rerun-safe, `from_spec`), component, config, context (+`interactive`), task, trainer, metrics, evaluator, checkpoint, stage, featurizer, logging | built, tested |
| `core`: data (`DatasetBuilder`, `batched`), splits, checks (`overfit_check`), cv (`cross_validate`), interactive (`fit`, `promote_cell`) | built, tested |
| `mlcore.torch`: device, seeding, serializer, collate (tuple inputs), `SupervisedTask` (tuple inputs, `pos_weight`) | built, tested |
| `mlcore.core`: class balance (`resolve_pos_weight`) | built, tested |
| `mlcore.sklearn`: `PartialFitTask`, `WarmStartBoostingTask`, `SingleFitTask` | built, tested |
| `mlcore.xgboost`: `XGBoostTask` (+ `pos_weight`) in a persistent worker process | built; tested next to torch + sklearn in one process |
| `mlcore.wandb`: `WandbLogger`, `init_run`, `log_json_artifact` | built; tested offline only |
| Example notebooks (`scripts/notebooks/01-04`) + execution test | built, executed by the test suite |
| Docs: architecture, notebook workflow, 16 component pages, 7 ADRs, drift test | written |
| CI workflow, pre-commit (incl. `nbstripout`) | written, never run |
| `ml-template` repo (`~/PycharmProjects/ml-template`) | built; instantiated and run end to end (bootstrap script, 3 stages, starter notebook) |
| Ops (ledger/budget/vast, narrative validator) | deferred; candidates in soamp `src/soamp/runs`, `analysis/narrative.py` |

## Known limits

- `DatasetBuilder`, `cross_validate` and `Task` are generalised from soamp (tabular/toy
  validation only); expect to revise after the first real project uses them.
- wandb is exercised offline; online behaviour and artifact download are untested.
- xgboost checkpoints are pickle (bytes inside); the torch serializer was not tried with them.
- The XGBoost worker handles binary classification margins only.
