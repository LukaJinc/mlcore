import pytest
from pydantic import ValidationError

from mlcore.core import (
    ArtifactError,
    Component,
    ComponentConfig,
    Registry,
    RegistryError,
)


class ScaleConfig(ComponentConfig):
    factor: float = 2.0


def make_registry() -> Registry[Component]:
    reg: Registry[Component] = Registry("featurizer")

    @reg.register("scale")
    class Scale(Component):
        Config = ScaleConfig

    @reg.register("identity")
    class Identity(Component):
        pass

    return reg


def test_build_by_name_with_dict_and_defaults() -> None:
    reg = make_registry()
    comp = reg.build("scale", {"factor": 3.0})
    assert comp.name == "scale"
    assert comp.config.factor == 3.0  # type: ignore[attr-defined]
    assert reg.build("scale").config.factor == 2.0  # type: ignore[attr-defined]


def test_unknown_name_lists_known() -> None:
    reg = make_registry()
    with pytest.raises(RegistryError, match="identity, scale"):
        reg.get("nope")


def test_duplicate_registration_rejected() -> None:
    reg = make_registry()
    with pytest.raises(RegistryError, match="already registered"):

        @reg.register("scale")
        class Again(Component):
            pass


def test_typo_in_config_key_raises() -> None:
    reg = make_registry()
    with pytest.raises(ValidationError):
        reg.build("scale", {"factr": 3.0})


def test_artifact_round_trip() -> None:
    reg = make_registry()
    original = reg.build("scale", {"factor": 5.0})
    data = original.to_artifact_dict()
    assert data == {"method": "scale", "config": {"factor": 5.0}}
    rebuilt = reg.from_artifact(data)
    assert type(rebuilt) is type(original)
    assert rebuilt.config == original.config


def test_artifact_without_method_raises() -> None:
    reg = make_registry()
    with pytest.raises(ArtifactError, match="method"):
        reg.from_artifact({"config": {}})


def test_wrong_config_type_rejected() -> None:
    reg = make_registry()
    scale_cls = reg.get("scale")
    with pytest.raises(TypeError):
        scale_cls(ComponentConfig())


def test_rerunning_a_cell_replaces_but_a_different_class_still_errors() -> None:
    reg: Registry[Component] = Registry("model")

    def define() -> type[Component]:  # same module + qualname each call, like a re-run cell
        @reg.register("net")
        class Net(Component):
            pass

        return Net

    first, second = define(), define()
    assert first is not second and reg.get("net") is second

    with pytest.raises(RegistryError, match="already registered"):

        @reg.register("net")
        class Other(Component):
            pass


def test_from_spec_builds_from_the_config_file_shape() -> None:
    from mlcore.core import ConfigError

    reg = make_registry()
    assert reg.from_spec({"method": "scale", "config": {"factor": 4.0}}).config.factor == 4.0  # type: ignore[attr-defined]
    assert reg.from_spec({"method": "scale"}).config.factor == 2.0  # type: ignore[attr-defined]
    with pytest.raises(ConfigError, match="spec must be"):
        reg.from_spec({"method": "scale", "confg": {}})
    with pytest.raises(ConfigError, match="spec must be"):
        reg.from_spec({"config": {}})
