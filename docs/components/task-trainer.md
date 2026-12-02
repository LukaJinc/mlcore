# Task, Sampler and Trainer

## Task: what one training step is

```python
class Task(ABC):
    def step(self, batch) -> StepResult              # one optimisation step
    def eval_step(self, batch) -> dict[str, Any]     # outputs for Metrics
    def state_dict(self) -> dict                     # full training state
    def load_state_dict(self, state) -> None
    def weights(self) -> dict                        # inference-only; defaults to state_dict()

@dataclass
class StepResult:
    losses: dict[str, float]
    scalars: dict[str, float] = {}
```

Batches are opaque (`Any`); the data loader and the task agree on their shape.

`eval_step` convention: per-example values are plain lists of equal length; a
per-batch scalar (a mean loss) is a float. This is what lets `Grouped` split outputs by
group and keeps `core` free of array types.

How different models fit:

| Model | `step` does |
|---|---|
| classifier | forward, loss, backward, optimiser step |
| GAN | discriminator step, then generator step; report `d_loss` and `g_loss` |
| diffusion | sample a timestep, noise, denoising loss, step |
| sklearn `partial_fit` model | one `partial_fit` call |
| boosted trees | one boosting round |

Make `eval_step` deterministic (e.g. use `z = mu` in a VAE), so restoring a checkpoint
reproduces the metrics.

## Sampler: a capability

```python
@runtime_checkable
class Sampler(Protocol):
    def sample(self, n, condition=None, seed=None) -> Sequence[Any]
```

A generative task implements `sample` and is then accepted by `Evaluator.samples`.
`condition` carries conditioning (e.g. a target organism). A classifier does not
implement it, and nothing requires it to.

## Trainer: the loop

```python
Trainer(task, config, train_data, *, val_data=None, evaluator=None,
        checkpointer=None, loggers=(), on_eval=None)
result: TrainResult = trainer.fit()
```

`TrainerConfig` (all required unless noted):

| Field | Meaning |
|---|---|
| `max_steps` | total steps |
| `log_every` | emit training scalars every N steps (prefixed `train_`) |
| `eval_every` | evaluate every N steps and at the last step (prefixed `val_`) |
| `checkpoint_every` | optional; save full state every N steps (latest only) |
| `best_metric` | optional; an evaluator key (no prefix) that selects the best step |
| `lower_is_better` | direction for `best_metric` |

Behaviour worth knowing:

- Step-based, not epoch-based. `train_data` must be re-iterable (a list or loader, not an
  iterator); it is cycled. A pass that yields no batches raises `TrainerError`.
- `val_data` and `evaluator` come together or not at all; `best_metric` needs both.
- `on_eval(step, task)` runs at every eval step, with or without `val_data`: use it to score the fit
  and validation groups per epoch (learning curves) without writing a second loop.
- A `best_metric` not produced by the evaluator raises at the first evaluation.
- With a `Checkpointer`: best weights are saved on improvement, full state every
  `checkpoint_every`, and final weights at the end.
- `TrainResult` has `steps`, `history` (one dict per evaluation), `best_step`,
  `best_value`.

The trainer owns the loop only. It does not build models, compute metrics itself, write
files itself or talk to a tracker; those are the task, evaluator, checkpointer and
`MetricLogger`.

Tests: `tests/core/test_metrics_trainer.py`, `tests/acceptance/`.
