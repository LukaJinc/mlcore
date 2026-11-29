# Interactive helpers

Small conveniences for notebooks. None of them is a second implementation of anything.

## `interactive.fit`

```python
result = interactive.fit(task, train, val, metrics=[BinaryAccuracy()], steps=100, seed=0)
pandas.DataFrame(result.history)
```

A thin wrapper over `Trainer`: no checkpointer, metrics logged through stdlib logging
(`loggers=[]` silences it, or pass your own). `eval_every` and `log_every` default to
`max(1, steps // 10)`. `val` requires at least one metric (`ValueError` otherwise). `seed`
seeds the stdlib RNG only; seed your framework yourself (`mlcore.torch.seed_everything`).

## `interactive.promote_cell`

```python
interactive.promote_cell("# component: zscore", Path("src/pkg/builders.py"), header=imports)
```

Writes the most recent executed cell containing the marker to `path`, prefixed with `header`
(the imports and the registry import the cell relied on). IPython magic lines (`%...`) are
dropped; cells that themselves call `promote_cell` are skipped so the call never exports
itself. It reads IPython's input history because `inspect.getsource` cannot read classes
defined in a notebook cell. Outside IPython, or with no matching cell, it raises
`NotebookError`.

## `RunContext.interactive`

`RunContext.interactive(seed=0, config=None, exp_id="scratch")`: records git if available,
never raises, needs no output directory (`ctx.out_dir` is `None`; `ctx.write()` then needs an
explicit path). Pass `config=` so the tracked run config comes from the object.

## Re-running cells

`Registry.register` replaces an entry when the same module and qualified class name is
registered again, so re-running a component cell works. A different class under an existing
name still raises `RegistryError`.

See [notebook_workflow](../notebook_workflow.md) for how these fit together.
