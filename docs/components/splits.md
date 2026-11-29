# Splits

Split *algorithms* (clustering, stratification, ...) are domain specific and live in your
project. What repeats in every split notebook is applying a result and auditing it; that is
what is here.

```python
Split = dict[str, list[int]]                    # group name -> row indices

class Splitter(Protocol):
    def split(self, rows) -> Split

apply_split(rows, split, *, complete=True) -> Partitions
assert_disjoint(partitions, key) -> None
group_report(partitions, **columns) -> list[dict]
```

- **`apply_split`** materialises a `Split`. It raises `SplitError` for an index out of range, a
  row assigned twice (in one group or two), or, with `complete=True`, a row assigned nowhere.
- **`assert_disjoint(parts, "peptide_id")`** raises if any value of `row[key]` occurs in more
  than one group, and the message lists the groups and examples. Check the **entity** id, not
  the row: the same entity under two conditions in different groups is leakage even though
  the rows differ.
- **`group_report(parts, positive=lambda r: r["label"] == "active")`** returns per-group
  `n` and the mean of each column function, as a list of dicts (feeds `pandas.DataFrame`).
  Use it to compare class balance and size across groups.

A `Splitter` is a Protocol on purpose: it becomes a registered component once you have two
real splitters worth selecting between.

Tests: `tests/core/test_data_splits.py`.
