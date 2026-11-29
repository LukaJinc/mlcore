# 0001. Registry + Component instead of hand-written dispatch

Date: 2026-11-28. Status: accepted.

## Context
In soamp, "pluggable by name" was written by hand at least eight times
(`build_peptide_featurizer`, `build_organism_featurizer`, `organism_featurizer_from_artifact`,
`build_model`, `fit_tree`, `resolve_pos_weight`, plus an `is_tree` branch in the CV pipeline).
Adding one option meant editing a known-names tuple, a config sub-model and a builder,
and sometimes a frozenset, in different files. Forgetting one gave a late, confusing failure.

## Decision
Each family has one `Registry[T]`. Options are classes decorated with
`@registry.register("name")`, each carrying its own pydantic `Config`. Artifacts are
`{"method", "config"[, "state"]}` and rebuild via `Registry.from_artifact`.

## Consequences
- Adding an option is one decorator on one class.
- An unknown name fails immediately and lists the known names.
- A single `from_artifact` replaces the per-method reverse-dispatch chains.
- Registration happens at import time, so a module defining options must be imported
  before `build` is called. Projects import their option modules in the package `__init__`.
- Cost: a small amount of indirection. Accepted because the pattern already existed in
  eight places.
