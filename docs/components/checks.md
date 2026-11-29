# Checks

## overfit_check

```python
losses = overfit_check(task, batch, steps=300, target=0.1, loss_key="loss")
```

Trains on **one small batch** and raises `CheckError` if the loss has not reached `target` by
the last step, or if the step result has no `loss_key`. Returns the loss per step. A model,
loss and optimiser wiring that cannot memorise a few dozen examples will not learn the real
task, so run this before a long job.

The task's state is snapshotted first and restored afterwards (in a `finally`), so the check
leaves no trace and can be run on the task you are about to train.

Generalised from soamp's `colab/01_smoke_overfit` gate. The "does the featurization have the
expected dimension" probe from that notebook is domain specific and is not included.

Tests: `tests/core/test_checks_cv_interactive.py`, `tests/xgboost/`.
