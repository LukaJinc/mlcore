# 0004. XGBoost runs in an isolated worker process

Date: 2026-11-28. Status: accepted (carried over from soamp; adapter not built yet).

## Context
In soamp, XGBoost and PyTorch/scikit-learn each bring their own OpenMP runtime. On macOS
(Homebrew `libomp`) two runtimes in one process crash XGBoost: a segmentation fault when
torch loads first, a hang when all three are loaded. Reproduced with xgboost 3.4.1.

## Decision
The future `mlcore.xgboost` adapter fits and scores in a separate process, exchanging
numpy files in a job directory. The parent never imports xgboost, so it needs neither
xgboost nor libomp. Per-round margins are built incrementally so scoring costs O(rounds),
and the last round is checked against a full prediction.

## Consequences
- Works on every platform, at the price of process start-up and file I/O per fit.
- The worker must stay a plain script with no mlcore/torch imports.
- A missing xgboost surfaces as a worker error, which the adapter must translate into a
  clear message.
