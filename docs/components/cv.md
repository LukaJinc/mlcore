# Cross-validation

```python
result: CVResult = cross_validate(
    rows,
    "fold",  # folds come from a row column
    builder_factory=lambda: builders.from_spec(cfg["builder"]),
    task_factory=lambda bundle, seed: make_task(bundle, seed),
    trainer_config=TrainerConfig(...),
    evaluator_factory=lambda: Evaluator([BinaryAccuracy()]),
    batch_size=32,
    seed=0,
    id_key="peptide_id",  # optional leak guard
    collate=None,
    loggers=(),
    on_fold_end=None,
)
```

For each distinct fold value (sorted): the other folds become the `fit` rows and the fold the
`val` rows; a **fresh** builder builds on `fit` only; `task_factory(bundle, fold_seed)` makes a
fresh task; the `Trainer` trains it; the evaluator scores the held-out fold.

- **Seeds:** fold `i` uses `seed + i`, passed to `task_factory` and to batch shuffling, and
  recorded in the result.
- **`id_key`** asserts that no entity occurs in both the fit and validation rows of any fold
  (`SplitError`). Without it, a fold column assigned per row can put the same entity on both
  sides. This is the bug that silently mis-assigned folds in soamp's notebooks.
- Fewer than two folds, or rows without `fold_key`, raise `DataError`.
- Reported metrics are those of the **final** model state; best-checkpoint selection is not
  applied.

`CVResult.records()` is one flat dict per fold (`fold`, `seed`, `n_fit`, `n_val`, then the
metrics): `pandas.DataFrame(result.records())`. `CVResult.summary()` is `{metric: {"mean",
"std"}}` with the sample standard deviation (0.0 for one fold). `FoldResult` also carries the
fold's training `history`.

Tracking stays outside the loop: pass `on_fold_end=` (e.g. to log to wandb with
`step=fold.fold`) or `loggers=` for per-step metrics. Hyperparameters live in the factories you
pass, not in a 20-argument signature.

Tests: `tests/core/test_checks_cv_interactive.py`; used in notebook 03.
