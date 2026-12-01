import pytest

from mlcore.core import ClassBalanceError, compute_pos_weight, resolve_pos_weight


def test_compute_pos_weight_is_negatives_over_positives() -> None:
    assert compute_pos_weight([1, 0, 0, 0]) == 3.0


def test_modes() -> None:
    labels = [1, 1, 0, 0, 0, 0]
    assert resolve_pos_weight("auto", None, labels) == 2.0
    assert resolve_pos_weight("fixed", 5, labels) == 5.0
    assert resolve_pos_weight("none", None, labels) is None


@pytest.mark.parametrize(
    "args",
    [("auto", None, [1, 1]), ("auto", None, [0]), ("fixed", None, [1, 0]), ("x", None, [1, 0])],
)
def test_bad_inputs_raise(args) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(ClassBalanceError):
        resolve_pos_weight(*args)
