# 0007. DatasetBuilder fits on the fit group only; one implementation for notebook and pipeline

Date: 2026-11-28. Status: accepted (generalised from soamp's `build_dataset(row_groups=...)`;
validated on tabular toys, not yet on a second real domain).

## Context
soamp's `build_dataset(row_groups={...})` took any in-memory partition and fitted the scaler,
vocabulary and featurizers only on the fit group; `pipeline/train.py` called the same function.
That single implementation covered k-fold, unseen-population tests and random subsets, with
leakage control built in rather than left to each notebook author.

## Decision
`DatasetBuilder.build(partitions, fit_group="fit")` is the only entry point. `fit` is called once
with the fit rows only; `transform` is then applied to every group. A builder instance is
single-use (a second `build` raises), because a builder fitted for one fold must not be reused
for the next. `Bundle(datasets, featurization)` carries the result and a JSON-able description
of what was fitted.

## Consequences
- Statistics cannot leak from validation or test rows into the fit, by construction.
- Callers need a fresh builder per build; `cross_validate` takes a `builder_factory`.
- `fit` implementations must replace their state rather than accumulate; this is a documented
  contract that the single-use rule backs up but cannot fully enforce.
- Rows are plain dicts; typed row objects were left out to keep notebooks quick. If bool/str
  dtype repairs (seen after wandb round trips in soamp) become a problem, a row schema could be
  added on top without changing `build`.
