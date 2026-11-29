# Notebook-first workflow

You develop splits, datasets and architectures in notebooks, not from the command line.
mlcore is built so that what you write in a cell is already a component, and finishing it
means moving it, not rewriting it.

```
cell prototype  ──promote_cell──▶  module in src/  ──import back, delete the cell──▶  pipeline Stage
 (same class)                       (same class)                                     (same class)
```

The four example notebooks in `scripts/notebooks/` show each step and are executed by
`tests/test_notebooks.py`, so they cannot rot:

| Notebook | Shows |
|---|---|
| `01_dataset_and_splits` | developing and auditing a split, a `DatasetBuilder` in a cell, `promote_cell` |
| `02_model_and_training` | a model component in a cell, `overfit_check`, `interactive.fit`, quick comparisons, a config dict |
| `03_cross_validation_and_tracking` | `cross_validate`, the promoted components (`example_components.py`), offline wandb |
| `04_generative` | a VAE `Task` that is also a `Sampler`, scored by a `SampleMetric` |

## Setup cell

```python
%load_ext autoreload
%autoreload 2
from mlcore.core import RunContext
ctx = RunContext.interactive(seed=0)    # git is recorded if available; never raises
```

`autoreload` means edits to a promoted module show up without restarting the kernel.
`RunContext.interactive` needs no output directory; give it `config=` when you want the run's
config tracked.

## The five promotion rules

1. **A component is a class with a pydantic config.** Subclass a mlcore base
   (`Component`, `DatasetBuilder`, `Task`, `Featurizer`, ...) and declare a
   `ComponentConfig`. Hyperparameters live in the config, not in `UPPER_CASE` constants.
2. **One self-contained cell.** Config class, component class and its `@registry.register`
   in one cell, tagged with a `# component: name` comment. Imports it needs go at the top of
   the notebook; the **registry itself** is project infrastructure created in the setup cell,
   never inside the component cell (otherwise the promoted module registers into a registry of
   its own).
3. **Data comes in through arguments.** Rows (plain dicts) or partitions are passed in; a
   component never reads a hardcoded path.
4. **Seeds and paths come from the context or config.** `RunContext`, a `StageConfig`, or an
   explicit argument. No `SEED = 42` that a second cell has to agree with.
5. **Promote = export, import back, delete.**
   `interactive.promote_cell("# component: zscore", path, header=imports)` writes the latest
   executed cell containing the marker to `path`. Review the file, import it in the notebook,
   delete the cell.

Re-running a component cell is safe: registering the same module and qualified class name
again replaces the entry; only a *different* class under an existing name raises.

## What each helper replaces

These came from soamp's notebooks, where each was re-written per notebook:

| Helper | Replaces |
|---|---|
| `DatasetBuilder.build(partitions)` | inline scaler/vocab fitting; guarantees fit-group-only statistics |
| `apply_split`, `assert_disjoint`, `group_report` | hand-written leak asserts and audit tables after every split |
| `overfit_check` | the "can it memorise 256 rows" smoke gate |
| `cross_validate` | the `train_and_evaluate` loop copy-pasted between notebooks (and drifted) |
| `interactive.fit` | 8 lines of `Trainer` wiring per experiment |
| `RunContext.interactive` + `mlcore.wandb.init_run` | hand-listed `hyperparams={...}` and a throwaway bundle just to start a tracker |

## Things that bit before (avoid)

- **Hand-copied config**: "transcribed by hand, keep in sync" metadata drifts. Take it from
  the object (`ctx.metadata()`, `component.to_artifact_dict()`).
- **Row-level instead of entity-level leak checks**: the same entity under two conditions in
  different groups is leakage. Use `assert_disjoint(parts, "entity_id")` and `id_key=` in
  `cross_validate`.
- **Hidden RNG coupling**: a featurizer that advances the global RNG changes the model init.
  Seed explicitly right before the thing that must be reproducible (`cross_validate` passes a
  per-fold seed to your `task_factory` for this).
- **Cells that only work in order, or depend on a variable from a different cell**: keep
  component cells self-contained; keep experiment cells top-to-bottom.
- **Paths like `/Users/...`**: pass paths through config or a function argument.
- **Committing outputs**: notebooks are committed without outputs (`nbstripout` pre-commit
  hook, and a test fails if outputs are present).
