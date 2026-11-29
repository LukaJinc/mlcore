# Architecture decision records

Short, dated "why" notes. One file per decision; supersede rather than edit.
Format: Context, Decision, Consequences.

| # | Decision |
|---|---|
| [0001](0001-registry-over-if-elif.md) | Registry + Component instead of hand-written dispatch |
| [0002](0002-task-as-unifier.md) | `Task` unifies discriminative and generative training |
| [0003](0003-framework-free-core.md) | `core` imports no ML framework |
| [0004](0004-isolated-xgboost-worker.md) | XGBoost runs in an isolated worker process |
| [0005](0005-no-silent-defaults.md) | No silent defaults |
| [0006](0006-notebook-first-promote-later.md) | Notebook first, promote later |
| [0007](0007-dataset-builder-fits-on-fit-group-only.md) | `DatasetBuilder` fits on the fit group only |
