# Registry and Component

**Problem solved:** "pluggable by name" was hand-written as `if method == ...` chains,
and adding an option meant editing a known-names tuple, a config sub-model and a builder
in three files.

## Contract

```python
class Component(ABC):
    name: ClassVar[str]                      # set by Registry.register
    Config: ClassVar[type[ComponentConfig]]  # pydantic, extra="forbid"
    def __init__(self, config): ...          # rejects a config of the wrong type
    @classmethod from_config(config | dict | None) -> Self
    def to_artifact_dict(self) -> {"method": name, "config": {...}}
    @classmethod from_artifact_dict(data) -> Self

class Registry[T: Component]:
    register(name)        # class decorator; empty name or a *different* class under an existing name raises
                          # RegistryError; the same module+qualname again replaces (notebook cell re-run)
    get(name) / build(name, config=None)
    from_spec({"method": name, "config": {...}})   # the config-file shape; extra keys raise ConfigError
    from_artifact(data)   # dispatches on data["method"]
    names()
```

An unknown name raises `RegistryError` listing the known names. A typo in a config key
raises a pydantic `ValidationError`.

## Add a new option

```python
organisms: Registry[Featurizer] = Registry("organism featurizer")


class KmerConfig(ComponentConfig):
    k: int


@organisms.register("kmer")
class Kmer(Featurizer):
    Config = KmerConfig
    ...
```

That is the only edit. Nothing else lists the names.

## Components with fitted state

Override `to_artifact_dict` to add a `"state"` key and `from_artifact_dict` to read it
back. Fit on training items only; never fit on validation or test data.

## Required tests for a new component family

- build by name from a dict and from defaults
- unknown name lists the known ones
- a mistyped config key raises
- artifact round trip (`reg.from_artifact(c.to_artifact_dict())` has an equal config)

`tests/core/test_registry_component.py` is the template.
