# Architecture

mlcore is a small set of parent classes shared by every ML project: discriminative
(classifiers, regressors) and generative (VAE, GAN, diffusion, LMs). It has two layers.

```
mlcore.core          framework-free: stdlib + pydantic + PyYAML only
mlcore.torch         adapter (extra: torch)
mlcore.sklearn       adapter (extra: sklearn)
mlcore.xgboost       adapter (extra: xgboost), runs XGBoost in a worker process
mlcore.wandb         adapter (extra: wandb)
```

`core` never imports a framework. A test (`tests/core/test_import_boundary.py`) starts a
fresh interpreter, imports `mlcore.core` and fails if torch, sklearn, xgboost, wandb,
numpy, jax or tensorflow got loaded.

## How a run fits together

```
 config YAML ──load_config──▶ StageConfig ──▶ Stage.execute ──▶ RunContext (seed, git, versions, config)
                                                   │
                         ┌─────────────────────────┤
                         ▼                         ▼
                  Task (what a step is)     Checkpointer (files + provenance)
                         │                         ▲
   train data ──▶  Trainer (loop, cadence) ────────┘
                         │
                         ▼
   val data ──▶  Evaluator ──▶ Metric / SampleMetric ──▶ EvalReport ──▶ MetricLogger
```

| Concern | Component | Page |
|---|---|---|
| Selecting an implementation by name | `Registry`, `Component`, `SelectorConfig` | [registry-component](components/registry-component.md), [config](components/config.md) |
| A pipeline step with a CLI | `Stage`, `StageConfig` | [stage](components/stage.md) |
| Run provenance | `RunContext`, `git_state` | [context](components/context.md) |
| What one training step is | `Task`, `StepResult`, `Sampler` | [task-trainer](components/task-trainer.md) |
| The loop | `Trainer`, `TrainerConfig` | [task-trainer](components/task-trainer.md) |
| Scoring | `Metric`, `SampleMetric`, `Evaluator`, `EvalReport` | [metrics-evaluator](components/metrics-evaluator.md) |
| Saving/loading | `Checkpointer`, `Serializer` | [checkpoint](components/checkpoint.md) |
| Inputs to models | `Featurizer` | [featurizer](components/featurizer.md) |
| Datasets and batching | `DatasetBuilder`, `Bundle`, `batched` | [data](components/data.md) |
| Splits | `apply_split`, `assert_disjoint`, `group_report` | [splits](components/splits.md) |
| Sanity checks | `overfit_check` | [checks](components/checks.md) |
| Cross-validation | `cross_validate` | [cv](components/cv.md) |
| Notebook helpers | `interactive.fit`, `promote_cell`, `RunContext.interactive` | [interactive](components/interactive.md), [notebook workflow](notebook_workflow.md) |
| Logging | `configure_logging`, `MetricLogger` | [logging](components/logging.md) |
| Failure types | `MlcoreError` and subclasses | [errors](components/errors.md) |
| Framework glue | `mlcore.torch`, `mlcore.sklearn` | [adapters](components/adapters.md) |

## One structure for discriminative and generative work

The two families differ in three places, and each is an extension point; everything
else (data, configs, checkpoints, stages) is identical.

| | Discriminative | Generative |
|---|---|---|
| What a step optimises | one loss on `(x, y)` | one or several losses, possibly alternating (GAN: D step then G step) |
| What the model emits | predictions → `Metric` | samples → `SampleMetric`, via the `Sampler` capability |
| What evaluation scores | metrics against labels | properties of samples (validity, novelty, diversity, an oracle's score) |

`Task` absorbs the first difference: the `Trainer` only calls `task.step(batch)`, so a
GAN task simply runs two optimiser steps inside `step`. `Sampler` absorbs the second
(a capability, not a base class). `Evaluator` absorbs the third by accepting either
predictions or samples and producing the same `EvalReport`.

The acceptance test `tests/acceptance/test_one_trainer_four_tasks.py` runs a pure-Python
classifier, a torch classifier, an sklearn classifier and a torch VAE through one
`Trainer`/`Checkpointer`/`Evaluator`, unchanged. If a future model needs the `Trainer`
changed, that is a design signal to revisit `Task`, not to special-case the loop.

## Notebook-first

Components are written to be developed in a notebook cell and moved, unchanged, into a module:
see [notebook_workflow](notebook_workflow.md).

## Principles

1. **No silent defaults.** A missing selector, config key, git state or metric key raises
   (`ConfigError`, `ReproducibilityError`, `EvalError`, ...). Unknown YAML keys are
   rejected (`extra="forbid"`). Defaults live in pydantic classes only.
2. **Every gating value is config.** Schedules, thresholds, seeds, cadences. No bare
   literals in loop logic.
3. **Self-describing artifacts.** Components serialise to `{"method", "config"[, "state"]}`;
   checkpoints embed seed, git SHA (+dirty), library versions and the resolved config.
4. **Machinery stays visible.** `Stage` is a convention (config, inputs, outputs, `run`),
   not a framework that infers a DAG. The one-time lesson from soamp: a repo-wide
   lineage system that nobody could read was deleted.
5. **Abstract after the third case.** `Registry`, `Component`, `Stage`, `Task`, `Metric`
   and `Trainer` exist because the pattern was already duplicated. `Splitter` and
   `Conditioner` do not exist here yet, deliberately.

## Layout of a project built on mlcore

```
<project>/
├── config/<stage>/{base.yaml, exp_*.yaml}   # _base_ composition
├── src/<pkg>/                               # project-specific Tasks, Featurizers, Metrics
├── src/<pkg>/stages/*.py                    # Stage subclasses (importable, so testable)
├── pipeline/NN_*.py                         # one-line scripts: `raise SystemExit(MyStage.main())`
├── tests/                                   # mirrors src/
└── docs/
```

Project code subclasses mlcore classes and registers them; it never forks the loop.

## Decisions

See [decisions/](decisions/) for the reasoning behind: Registry over if/elif, Task as the
discriminative/generative unifier, a framework-free core, isolating XGBoost in a worker
process, no silent defaults, notebook-first/promote-later, and fit-group-only dataset building.
