from typing import Any

import pytest

from mlcore.core import (
    Batches,
    DataError,
    DatasetBuilder,
    SplitError,
    apply_split,
    assert_disjoint,
    batched,
    group_report,
)


class MeanCenter(DatasetBuilder):
    """Toy builder: centres x by the fit-group mean. Records exactly what fit() received."""

    def __init__(self) -> None:
        super().__init__(self.Config())
        self.fit_ids: list[int] = []
        self.mean = 0.0

    def fit(self, rows: list[dict[str, Any]]) -> None:
        self.fit_ids = [r["id"] for r in rows]
        self.mean = sum(r["x"] for r in rows) / len(rows)

    def transform(self, rows: list[dict[str, Any]]) -> list[tuple[float, int]]:
        return [(r["x"] - self.mean, r["y"]) for r in rows]

    def featurization(self) -> dict[str, Any]:
        return {"method": "mean_center", "mean": self.mean}


def rows(n: int = 10) -> list[dict[str, Any]]:
    return [{"id": i, "x": float(i), "y": i % 2} for i in range(n)]


def test_builder_fits_on_fit_group_only_and_transforms_all() -> None:
    data = rows(10)
    partitions = {"fit": data[:6], "val": data[6:8], "test": data[8:]}
    builder = MeanCenter()
    bundle = builder.build(partitions)
    assert builder.fit_ids == [0, 1, 2, 3, 4, 5]  # no val/test row reached fit()
    assert bundle.featurization == {"method": "mean_center", "mean": 2.5}
    assert set(bundle.datasets) == {"fit", "val", "test"}
    assert bundle.datasets["val"][0] == (6.0 - 2.5, 0)  # val transformed with FIT statistics


def test_builder_cannot_be_reused() -> None:
    builder = MeanCenter()
    builder.build({"fit": rows(4)})
    with pytest.raises(DataError, match="already used"):
        builder.build({"fit": rows(4)})


def test_missing_or_empty_fit_group_raises() -> None:
    with pytest.raises(DataError, match="not in partitions"):
        MeanCenter().build({"train": rows(3)})
    with pytest.raises(DataError, match="empty"):
        MeanCenter().build({"fit": []})


def test_batches_are_reiterable_and_cover_everything_once() -> None:
    b = batched(list(range(10)), 4)
    assert isinstance(b, Batches) and len(b) == 3
    assert list(b) == list(b) == [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9]]


def test_batches_shuffle_is_deterministic_per_epoch() -> None:
    def epochs(seed: int) -> list[list[int]]:
        b = batched(list(range(20)), 5, shuffle=True, seed=seed)
        return [[x for batch in b for x in batch] for _ in range(2)]

    first, again = epochs(1), epochs(1)
    assert first == again  # reproducible
    assert first[0] != first[1]  # but reshuffled each epoch
    assert sorted(first[0]) == list(range(20))
    assert epochs(2) != first


def test_batches_options() -> None:
    with pytest.raises(DataError, match="seed"):
        batched([1, 2], 1, shuffle=True)
    with pytest.raises(DataError, match="positive"):
        batched([1], 0)
    dropped = batched(list(range(10)), 4, drop_last=True)
    assert len(dropped) == 2 and list(dropped) == [[0, 1, 2, 3], [4, 5, 6, 7]]
    assert list(batched([1, 2, 3], 2, collate=sum)) == [3, 3]


def test_apply_split_validates_indices() -> None:
    data = rows(6)
    parts = apply_split(data, {"fit": [0, 1, 2, 3], "val": [4, 5]})
    assert [r["id"] for r in parts["val"]] == [4, 5]
    with pytest.raises(SplitError, match="no group"):
        apply_split(data, {"fit": [0, 1]})
    assert len(apply_split(data, {"fit": [0, 1]}, complete=False)["fit"]) == 2
    with pytest.raises(SplitError, match="both"):
        apply_split(data, {"fit": [0, 1, 2], "val": [2, 3, 4, 5]})
    with pytest.raises(SplitError, match="out of range"):
        apply_split(data, {"fit": [0, 99]})


def test_assert_disjoint_catches_entity_leak_across_different_rows() -> None:
    fit = [{"peptide": "A", "organism": "ecoli"}, {"peptide": "B", "organism": "ecoli"}]
    val = [{"peptide": "A", "organism": "saureus"}]  # same peptide, different row
    with pytest.raises(SplitError, match=r"peptide.*leaks"):
        assert_disjoint({"fit": fit, "val": val}, "peptide")
    assert_disjoint({"fit": fit, "val": [{"peptide": "C", "organism": "x"}]}, "peptide")
    with pytest.raises(SplitError, match="no 'peptide'"):
        assert_disjoint({"fit": [{"id": 1}]}, "peptide")


def test_group_report() -> None:
    parts = {"fit": [{"y": 1}, {"y": 1}, {"y": 0}, {"y": 1}], "val": [{"y": 0}]}
    report = group_report(parts, positive=lambda r: r["y"] == 1)
    assert report == [
        {"group": "fit", "n": 4, "positive": 0.75},
        {"group": "val", "n": 1, "positive": 0.0},
    ]
