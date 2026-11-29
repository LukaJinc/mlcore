# Metrics and Evaluator

One report format for predictions and for generated samples.

## Metric (over eval outputs)

```python
class Metric(ABC):
    def update(self, out: Mapping[str, Any]) -> None   # one eval_step output
    def compute(self) -> dict[str, float]
    def reset(self) -> None
```

Shipped in core (framework-free):

| Class | Output key | Notes |
|---|---|---|
| `BinaryAccuracy(scores_key="scores", labels_key="labels")` | `accuracy` | `scores > 0` vs label 1; works for logits and margins |
| `MeanValue(key="loss", name=None)` | `name` or `key` | mean of a per-batch scalar across batches |
| `Grouped(factory, group_key)` | `<key>/<group>` | fresh inner metric per group, e.g. per organism |

AUROC, MCC, F1 and similar need numpy/sklearn and belong in an adapter or in the
project, not in `core`.

A missing key raises `EvalError` listing the keys that exist; `compute()` with no data
raises rather than returning NaN.

## SampleMetric (over generated samples)

```python
class SampleMetric(ABC):
    def compute(self, samples: Sequence[Any]) -> dict[str, float]
```

Core ships `UniqueFraction` (hashable samples). Validity, novelty, diversity and
"score under an oracle" (for example your classifier scoring generated peptides) are
project-specific `SampleMetric`s.

## Evaluator

```python
ev = Evaluator(metrics=[...], sample_metrics=[...])
ev.predictions(task, data) -> EvalReport     # runs task.eval_step over data
ev.samples(sampler, n, condition=None, seed=None) -> EvalReport
```

- Metrics are reset before each `predictions` call.
- Two metrics producing the same key raise `EvalError` (no silent overwrite).
- Empty data raises `EvalError`.
- `EvalReport.values` is the flat `dict[str, float]`; `.meta` records the kind
  (`predictions`/`samples`), batch count or sample count and seed; `.prefixed("val_")`
  and `.save(path)` (JSON) are provided.

Tests: `tests/core/test_metrics_trainer.py`.
