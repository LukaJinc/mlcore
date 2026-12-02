import hashlib
import subprocess
import tarfile

import pytest

from mlcore.runs.bundle import build_tarball, select_files
from mlcore.runs.data_artifact import (
    build_metadata,
    csv_counts,
    describe,
    git_state,
    sha256_of,
    verify_download,
)

CSV = (
    "peptide_id,organism,label,split\n"
    "1,E. coli,active,train\n1,S. aureus,inactive,train\n2,E. coli,active,test\n"
)


def test_select_keeps_code_and_config_drops_data_and_reports(profile):
    files = [
        "src/p/a.py", "pipeline/train.py", "config/x.yaml", "scripts/vast/r.sh",
        "scripts/EDA/n.ipynb", "data/big.csv", "reports/r.csv", "pyproject.toml", "slides/a.pdf",
    ]  # fmt: skip
    got = select_files(files, profile, extra=["config/generated/e/c.yaml"])
    assert got == sorted(
        ["src/p/a.py", "pipeline/train.py", "config/x.yaml", "scripts/vast/r.sh",
         "pyproject.toml", "config/generated/e/c.yaml"]
    )  # fmt: skip


def test_tarball_roundtrip_and_missing_file(tmp_path):
    (tmp_path / "config").mkdir()
    (tmp_path / "config/a.yaml").write_text("x: 1")
    out = build_tarball(tmp_path, ["config/a.yaml"], tmp_path / "code.tar.gz")
    with tarfile.open(out) as t:
        assert t.getnames() == ["config/a.yaml"]
    with pytest.raises(FileNotFoundError):
        build_tarball(tmp_path, ["nope.txt"], tmp_path / "x.tar.gz")


def test_sha256_matches_hashlib(tmp_path):
    p = tmp_path / "x"
    p.write_bytes(b"hello" * 100000)
    assert sha256_of(p) == hashlib.sha256(b"hello" * 100000).hexdigest()


def test_csv_counts(tmp_path):
    p = tmp_path / "d.csv"
    p.write_text(CSV)
    c = csv_counts(p, ["label", "split"], id_column="peptide_id")
    assert c == {
        "rows": 3, "label": {"active": 2, "inactive": 1}, "split": {"test": 1, "train": 2},
        "distinct_peptide_id": 2,
    }  # fmt: skip


def test_metadata_describe_and_verify_roundtrip(tmp_path):
    (tmp_path / "d.csv").write_text(CSV)
    (tmp_path / "f.csv").write_text("a,b\n1,2\n")
    files = ["d.csv", "f.csv"]
    meta = build_metadata("demo", tmp_path, files, csv_counts(tmp_path / "d.csv", ["label"]))
    assert set(meta["files"]) == set(files) and "2 files" in describe(meta)
    assert verify_download(meta, tmp_path) == []
    (tmp_path / "f.csv").write_text("a,b\n1,3\n")  # same size, different content
    assert verify_download(meta, tmp_path) == ["sha256 differs: f.csv"]
    (tmp_path / "f.csv").write_text("longer content")
    assert verify_download(meta, tmp_path) == ["size differs: f.csv"]
    (tmp_path / "f.csv").unlink()
    assert verify_download(meta, tmp_path) == ["missing: f.csv"]


def test_git_state_in_and_outside_a_repo(tmp_path):
    assert git_state(tmp_path) == {"sha": None, "dirty": None}
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q",
         "--allow-empty", "-m", "x"],
        cwd=tmp_path, check=True,
    )  # fmt: skip
    state = git_state(tmp_path)
    assert len(state["sha"]) == 40 and state["dirty"] is False
