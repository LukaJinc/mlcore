# 0006. Notebook first, promote later

Date: 2026-11-28. Status: accepted.

## Context
Splits, datasets and architectures are developed interactively in notebooks, and soamp's
notebooks showed what makes promotion painful: `train_and_evaluate` copy-pasted between
notebooks and drifting (a join-key mismatch silently mis-assigned folds); hyperparameters as
loose constants re-listed by hand into the tracker; hardcoded paths; global RNG coupling; cells
that only work in order. The things that promoted cleanly were functions taking in-memory data.

## Decision
- Components are classes with pydantic configs, written as one self-contained cell, so the
  cell body *is* the module body.
- The same functions serve notebook and pipeline: `DatasetBuilder.build`, `cross_validate`,
  `Trainer`. Notebook helpers (`interactive.fit`, `promote_cell`, `RunContext.interactive`)
  wrap them and add no second implementation.
- Re-running a component cell must work: `Registry.register` replaces a class with the same
  module and qualified name.
- `promote_cell` exports a tagged cell by reading IPython's input history (`inspect.getsource`
  cannot read notebook-defined classes).
- Example notebooks are executed by the test suite and committed without outputs.

## Consequences
- Promotion is export, import back, delete, with no rewrite. The five rules in
  `notebook_workflow.md` are the contract; the example notebook that violated one (a component
  cell that created its own registry) failed its own test.
- The registry must be project infrastructure created outside component cells.
- `promote_cell` depends on IPython's `In` list, so it only works in IPython/Jupyter and only
  for cells executed in the current session.
- Executing notebooks in CI adds Jupyter packages to the dev dependency group (not to runtime
  dependencies).
