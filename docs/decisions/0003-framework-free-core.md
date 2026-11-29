# 0003. `core` imports no ML framework

Date: 2026-11-28. Status: accepted.

## Context
soamp already trains torch MLPs, scikit-learn trees and XGBoost through two parallel
code paths (`cross_validation.py`, `tree_cv.py`) with the same return shape but different
signatures, because the loop was tied to torch.

## Decision
`mlcore.core` depends only on the standard library, pydantic and PyYAML. Framework code
lives in adapters (`mlcore.torch`, `mlcore.sklearn`, ...) behind pip extras. Per-example
values cross the `Task` -> `Metric` boundary as plain lists, not arrays or tensors.

## Enforcement
`tests/core/test_import_boundary.py` imports `mlcore.core` in a fresh interpreter and
fails if any ML framework is loaded. CI runs the core job with no extras installed.

## Consequences
- The same `Trainer` runs torch, sklearn and pure-Python tasks.
- Metrics that need numpy (AUROC, MCC) cannot live in `core`; they go in adapters or
  projects.
- Converting tensors to lists in `eval_step` costs some speed on large evaluation sets.
  If this becomes a bottleneck, add an array protocol to `core` rather than importing numpy.
