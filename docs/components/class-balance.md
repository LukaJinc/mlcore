# Class balance

`mlcore.core` (stdlib only), so torch, sklearn and xgboost tasks share one definition.

| Name | Purpose |
|---|---|
| `compute_pos_weight(labels)` | `n_negative / n_positive`; raises `ClassBalanceError` if a class is absent |
| `resolve_pos_weight(mode, fixed, labels)` | `auto` → `compute_pos_weight(labels)`, `fixed` → `fixed` (must be positive), `none` → `None`; unknown mode raises |
| `ClassBalanceError` | the weight is undefined or the mode is unknown |

Pass the **fit** labels only, so held-out folds never influence the weight. The result goes to
`SupervisedTask(..., pos_weight=w)` (torch), `WarmStartBoostingTask` / `SingleFitTask` /
`XGBoostTask(pos_weight=w)`. Every task counts positives `w` times in both the fit and the
reported `loss`, with the formula of `torch.nn.BCEWithLogitsLoss(pos_weight=w)`, so losses are
comparable across model families.
