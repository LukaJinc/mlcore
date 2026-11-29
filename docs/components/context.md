# RunContext

One object recording what a run is, built once. It replaces the git-SHA and seed logic
that was duplicated across soamp's scripts.

```python
ctx = RunContext.create(
    exp_id="e1",
    seed=42,
    out_dir=Path("out"),
    config=resolved_config_dict,
    packages=("mlcore", "torch"),
    repo=None,  # default: current directory
    require_git=True,
)
ctx.git_sha, ctx.git_dirty, ctx.versions, ctx.metadata(), ctx.write()
```

- **Git:** `git_state(repo)` returns `GitState(sha, dirty)`; uncommitted *or* untracked files make it dirty. If git is unavailable it raises `ReproducibilityError`, unless
  `require_git=False`, in which case `git_sha`/`git_dirty` are `None` (recorded
  explicitly, not hidden).
- **`MLCORE_GIT_SHA`:** overrides the SHA for machines without `.git` (containers, remote
  instances). It asserts a clean tree.
- **Versions:** `packages` names are looked up in the installed distributions; one that
  is absent is recorded as `"not-installed"` rather than skipped.
- **`metadata()`** is JSON-able and is what `Checkpointer` embeds in every checkpoint.
- **Seeds:** `seed_python(seed)` seeds the stdlib RNG only; `mlcore.torch.seed_everything`
  also seeds numpy and torch and exports `PYTHONHASHSEED` for subprocesses.

Tests: `tests/core/test_context_stage.py`.
