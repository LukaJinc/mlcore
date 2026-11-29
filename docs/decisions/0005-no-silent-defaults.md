# 0005. No silent defaults

Date: 2026-11-28. Status: accepted.

## Context
soamp contains defaults that hide mistakes:
`vocab_data.get("method", DEFAULT_ORGANISM_METHOD)` in the dataset factory;
`.get("returncode", 0)` in run-status logic, which reads a missing return code as success;
defaults duplicated in pydantic classes and `base.yaml`, which can drift apart.

## Decision
- Unknown config keys are rejected (`extra="forbid"`).
- Missing selectors, metric keys, git state, best-metric names and data raise typed errors
  (`ConfigError`, `EvalError`, `ReproducibilityError`, `TrainerError`).
- Defaults live only in the pydantic class. Schedule values (`max_steps`, `eval_every`,
  `log_every`) have no default at all.
- When something is legitimately unavailable (no git repository), the caller opts out
  explicitly (`require_git=False`) and the absence is recorded (`git_sha=None`), not hidden.

## Consequences
- Configs are more verbose and a first run fails sooner. That is intended.
- Backward-compatible loading of old artifacts needs an explicit migration, not an
  implicit fallback.
