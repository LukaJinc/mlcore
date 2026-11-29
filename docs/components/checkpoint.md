# Checkpointer

```python
ck = Checkpointer(directory, ctx, serializer=None)   # default: PickleSerializer
ck.save_weights(task, iteration)        # <exp>_<iter>.pth             task.weights()
ck.save_best(task, iteration, metric, value)   # <exp>_best.pth        task.weights()
ck.save_full(task, iteration)           # <exp>_checkpoint_<iter>.pth  task.state_dict()
ck.restore(task, path) -> meta
```

- **Latest full state only:** `save_full` deletes the previous `<exp>_checkpoint_*.pth`
  for the same experiment. Iteration and best files are weights only.
- **Self-describing:** each file is `{"kind", "state", "meta"}`; `meta` is
  `RunContext.metadata()` (seed, git SHA, dirty flag, versions, resolved config) plus
  `iteration`, and for best files `best_metric` and `best_value`. A single file is
  enough to know how it was produced.
- **Serializer:** `Serializer` is a protocol with `save(obj, path)` and `load(path)`.
  `PickleSerializer` (core) must only load your own files. `mlcore.torch.TorchSerializer`
  uses `torch.save` and loads with `weights_only=True`, which restricts contents to
  tensors, dicts, lists and primitives (so `meta` must be JSON-like, as it is).
- `Checkpointer` does not decide *when* to save; the `Trainer` does, from config.

Tests: `tests/core/test_metrics_trainer.py` (naming, latest-only, provenance, restore),
`tests/acceptance/`.
