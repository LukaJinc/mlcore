"""Exception types. Each failure mode is explicit; nothing falls back silently."""

from __future__ import annotations


class MlcoreError(Exception):
    """Base class for all mlcore errors."""


class RegistryError(MlcoreError):
    """Unknown or duplicate component name."""


class ConfigError(MlcoreError):
    """Bad config file, bad `_base_` chain, or invalid selector."""


class ArtifactError(MlcoreError):
    """A component artifact dict is malformed or names an unknown method."""


class ReproducibilityError(MlcoreError):
    """Run provenance (git state, seed) could not be established."""


class StageError(MlcoreError):
    """A stage's declared inputs are missing or its declared outputs were not produced."""


class TrainerError(MlcoreError):
    """Invalid trainer setup or an unusable training/eval data stream."""


class EvalError(MlcoreError):
    """Metric/evaluator misuse (no data, key collision, missing key)."""


class DataError(MlcoreError):
    """Dataset-builder or batching misuse (empty/missing fit group, reused builder, ...)."""


class SplitError(MlcoreError):
    """A split is malformed, incomplete, or leaks ids across groups."""


class CheckError(MlcoreError):
    """A sanity check (e.g. overfit on one batch) failed."""


class NotebookError(MlcoreError):
    """A notebook-only helper was used outside a notebook, or found nothing to act on."""
