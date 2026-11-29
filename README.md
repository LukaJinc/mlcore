# mlcore

Framework-free parent classes for ML projects (discriminative and generative):
`Registry`, `Component`, config loading with `_base_`, and (in progress) `Stage`,
`Task`, `Trainer`, `Metric`, `Evaluator`. Framework adapters (torch, sklearn,
xgboost, wandb) are optional extras imported lazily.

Built for a **notebook-first** workflow: develop splits, datasets and models in cells, then
promote them to modules unchanged (`docs/notebook_workflow.md`; examples in `scripts/notebooks/`).

## Install (development)

    uv sync --group dev                      # core only
    uv sync --group dev --extra torch        # with an adapter
    uv sync --group dev --all-extras         # everything (torch, sklearn, xgboost, wandb)

## Check

    uv run ruff check . && uv run mypy && uv run pytest

## Docs

- [Notebook workflow](docs/notebook_workflow.md): develop in cells, promote to modules
- [Architecture](docs/architecture.md): components, how a run fits together, discriminative vs generative
- [Component pages](docs/components/): contract, how to add one, required tests
- [Decisions](docs/decisions/): ADRs
- [Status](docs/status.md)
