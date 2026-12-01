# Adapters

Optional, imported only when you need them. Install with the matching extra
(`uv sync --extra torch --extra sklearn`).

## `mlcore.torch` (extra: `torch`)

| Name | Purpose |
|---|---|
| `resolve_device(spec="auto")` | `auto` → cuda, else mps, else cpu. An explicit device that is unavailable raises `DeviceError` instead of falling back |
| `seed_everything(seed, deterministic=False)` | seeds python, numpy, torch (CPU and CUDA), exports `PYTHONHASHSEED`; `deterministic=True` also forces deterministic kernels |
| `TorchSerializer` | `torch.save`; loads with `weights_only=True` |
| `torch_collate`, `make_collate(x_dtype, y_dtype)` | collate `(x, y)` examples into tensors for `batched(..., collate=...)`. A tuple `x` gives a tuple of tensors, with `x_dtype` one dtype per position, e.g. `(torch.float32, torch.long)` |
| `SupervisedTask(model, optimizer, loss_fn, device, *, pos_weight=None)` | batch `(x, y)`, where `x` is a tensor or a tuple (the model is called `model(*x)`; every element needs `.to(device)`, so graph batches work). `loss_fn=None` means `BCEWithLogitsLoss`, class-weighted by `pos_weight` (see [class balance](class-balance.md)). `eval_step` returns per-example `scores`/`labels` and the batch-mean `loss`; `weights()` omits the optimiser |

## `mlcore.sklearn` (extra: `sklearn`)

| Name | Purpose |
|---|---|
| `PartialFitTask(estimator, classes)` | batch `(X, y)` numpy arrays; one step is one `partial_fit`. Reports the pre-update batch `error` (absent on the first, unfitted step). State is the pickled estimator, so load trusted checkpoints only |
| `WarmStartBoostingTask(estimator, pos_weight=None)` | batch is the FULL matrix `(X, y)`, passed every step (a changed batch raises `BoostingError`); one step adds one boosting round (`warm_start`, early stopping off), so N steps equal an N-round fit. For `HistGradientBoostingClassifier`. `eval_step` returns log-odds `scores`, `labels` and the class-weighted `loss`. Pickled state |
| `SingleFitTask(estimator, pos_weight=None)` | for estimators with no rounds (logistic regression, a decision tree): the first step fits, later steps only re-score, so run it with `max_steps=1`. Scores are `decision_function`, else clipped log-odds of `predict_proba` (finite for pure leaves). Pickled state |

## `mlcore.xgboost` (extra: `xgboost`)

`XGBoostTask(params, seed, n_rounds=None, pos_weight=None)`. `pos_weight` upweights positives in the fit and in the reported `loss`. XGBoost runs in a **persistent worker process**
(`_worker.py`, standard library + numpy + xgboost only, started with `python -I`); the parent
never imports `xgboost` (see [ADR 0004](../decisions/0004-isolated-xgboost-worker.md)). One
`step` is one boosting round; the batch is the full training matrix `(X, y)`, passed every step
(a one-element list as `train_data`), and a changed batch raises `XGBoostError`. `eval_step`
returns raw margins as `scores`, so `BinaryAccuracy` applies. State is the model's JSON bytes,
so use the default (pickle) serializer. Messages are length-prefixed `.npz` frames over
stdin/stdout, and stray prints from xgboost are redirected to stderr. Call `close()` to stop
the worker (it is also stopped on garbage collection). A worker that dies raises
`XGBoostError` with the exit code and a hint about xgboost/libomp.

## `mlcore.wandb` (extra: `wandb`)

| Name | Purpose |
|---|---|
| `init_run(project, ctx, run_name=None, mode=None, group=None, tags=None, **kw)` | starts a run whose config **is** `ctx.metadata()`, so the tracked config comes from the real objects |
| `WandbLogger(run)` | a `MetricLogger`; pass it to `Trainer(loggers=[...])` |
| `log_json_artifact(run, name, payload)` | log thresholds, split provenance, CV records as a versioned artifact |

`wandb` is imported on first use. `mode="offline"` records locally without network.
mlcore does not pin `wandb`; if your environment cannot reach newer versions' API host, pin it
in the project (soamp pins `0.28.2` because of a cloud proxy).

## Writing an adapter

1. Put it in `mlcore/<framework>/`, importing the framework at the top of its modules.
2. Add an extra to `pyproject.toml` and a pytest marker of the same name.
3. Guard its tests with `pytest.importorskip("<framework>")` at module level so the
   no-extras CI job still collects.
4. Never import an adapter from `mlcore.core`.
