# Errors

Every failure mode has its own type, all deriving from `MlcoreError`, so callers can
catch narrowly and nothing falls back silently (see
[ADR 0005](../decisions/0005-no-silent-defaults.md)).

| Error | Raised when |
|---|---|
| `RegistryError` | unknown name (message lists the known ones), duplicate or empty registration |
| `ArtifactError` | an artifact dict has no `method`/`config`, or does not match the component |
| `ConfigError` | missing or circular `_base_` file, non-mapping YAML, a `SelectorConfig` option with no matching field |
| `ReproducibilityError` | git state cannot be read and `require_git=True` |
| `StageError` | a declared stage input is missing before `run`, or a declared output is absent after |
| `TrainerError` | invalid `Trainer` setup, empty training data, or a `best_metric` the evaluator does not produce |
| `DataError` | a `DatasetBuilder` is reused, its fit group is missing or empty; invalid `batched` arguments; too few folds or a missing fold column in `cross_validate` |
| `SplitError` | a split has an out-of-range, duplicated or unassigned index, or an id occurs in more than one group |
| `CheckError` | `overfit_check` did not reach its target loss |
| `NotebookError` | `promote_cell` used outside IPython or no cell matches |
| `EvalError` | metric used with no data, missing key in eval output, duplicate metric keys, empty evaluation data |

Pydantic `ValidationError` (not wrapped) is raised for unknown or mistyped config keys
and for a `SelectorConfig` value outside its options.
