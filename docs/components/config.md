# Config

Plain YAML validated by pydantic at load time. A typo is an error, never a default.

## `load_config(path, schema, root=None)`

- Reads YAML, resolves the `_base_` chain, deep-merges (dicts merge; lists and scalars
  in the child **replace** the parent), then `schema.model_validate`.
- Relative paths resolve against `root` (default: the current directory). There is no
  repo-root guessing from `__file__`.
- A circular `_base_` chain raises `ConfigError` naming the chain. A missing base file
  raises `ConfigError` naming the file that referenced it.

```yaml
# config/train/exp_foo.yaml
_base_: base.yaml
optim:
  lr: 0.0003
```

`_base_` is resolved relative to the file that declares it; chains are supported.
One base per file (multiple inheritance is not supported).

## `SelectorConfig`

One config block holding a selector string and one sub-config per option. It replaces
the repeated trio of known-names tuple, validator and `active_kwargs()`.

```python
class OrganismCfg(SelectorConfig):
    options: ClassVar[tuple[str, ...]] = ("vocab", "kmer")
    method: str = "vocab"  # selector field name: ClassVar `selector` (default "method")
    vocab: VocabCfg = VocabCfg()
    kmer: KmerCfg = KmerCfg()
```

- `cfg.chosen` is the selected name; `cfg.active_config()` / `cfg.active_kwargs()` its
  sub-config.
- A selector value outside `options` fails validation.
- An option without a matching field is a declaration error (`ConfigError`) raised at
  construction.

## Rules

- Defaults live in the pydantic class. `base.yaml` records the values a stage actually
  uses; do not duplicate a default in both places expecting them to stay in sync.
- Environment-specific values (endpoints, buckets, credentials) come from environment
  variables, not committed YAML.
- Seeds are config fields (`StageConfig.seed`), never literals in code.

Tests: `tests/core/test_config.py`.
