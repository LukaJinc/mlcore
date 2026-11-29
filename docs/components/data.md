# Data: DatasetBuilder, Bundle, Batches

Rows are plain dicts (`Row = dict[str, Any]`), grouped as `Partitions = dict[str, list[Row]]`,
for example `{"fit": [...], "val": [...], "test": [...]}`. This is the interchange format
between notebooks, splits and builders.

## DatasetBuilder

```python
class DatasetBuilder(Component):
    def fit(self, rows) -> None                  # learn state from the fit rows; replace, don't extend
    def transform(self, rows) -> Sequence[Any]   # rows -> model-ready examples
    def featurization(self) -> dict              # JSON-able description of what was fitted
    def build(self, partitions, fit_group="fit") -> Bundle

@dataclass
class Bundle:
    datasets: dict[str, Sequence[Any]]           # one per partition
    featurization: dict[str, Any]
```

`build` is the only way to use a builder, and it enforces the leakage rules structurally:

- `fit` is called **once, with the fit group's rows only**. Scaler statistics, vocabularies and
  other learned state cannot see validation or test data.
- every group, including the fit group, is then passed through `transform`.
- a builder instance is **single-use**: a second `build` raises `DataError`, so state fitted
  for one fold can never carry into the next. Create a fresh builder per build
  (`cross_validate` takes a `builder_factory` for this).
- a missing or empty fit group raises `DataError`.

Notebook and pipeline call the identical method (see
[ADR 0007](../decisions/0007-dataset-builder-fits-on-fit-group-only.md)).

## Batches / batched

```python
batches = batched(dataset, batch_size, shuffle=False, seed=None, collate=None, drop_last=False)
```

- **Re-iterable:** every `iter(batches)` starts a new pass (the `Trainer` loops over its
  training data repeatedly and rejects one-shot iterators).
- **Deterministic shuffling:** pass `k` is shuffled from `(seed, k)`, so a run reproduces
  exactly and each epoch differs. `shuffle=True` without a `seed` raises `DataError`.
- `collate` turns a list of examples into a batch (default: the list itself). For torch use
  `mlcore.torch.torch_collate`.
- `len(batches)` is the number of batches per pass.

Tests: `tests/core/test_data_splits.py`.
