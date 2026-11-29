# Logging

Two separate channels:

- **Process output** uses stdlib `logging`. `configure_logging(name, level=INFO,
  log_file=None)` attaches a stderr handler (and an optional file handler) and is
  idempotent: calling it again replaces mlcore's handlers instead of duplicating output.
  No `print()` in library or stage code (ruff's `T20` rule enforces this).
- **Experiment metrics** go through `MetricLogger`, a protocol with
  `log(metrics: Mapping[str, float], step: int)`. `StdlibMetricLogger` writes one line
  per call. A tracker adapter (the planned `mlcore.wandb`) implements the same protocol,
  so swapping or adding a backend changes the wiring in the stage, not the `Trainer`.

`Trainer` accepts a list of `MetricLogger`s and calls each one for training scalars and
evaluation metrics.
