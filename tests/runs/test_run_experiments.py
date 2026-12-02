import json
import sys
from pathlib import Path

import yaml

from mlcore.runs.instance.run_experiments import main
from mlcore.runs.spec import Experiment, pending_experiments


def _setup(profile, tmp_path: Path, monkeypatch, fail: str | None = None):
    (tmp_path / "pipeline").mkdir()
    (tmp_path / "pipeline/train.py").write_text(
        "import argparse, pathlib, sys\n"
        "a = argparse.ArgumentParser(); a.add_argument('--config'); c = a.parse_args().config\n"
        f"fail = {fail!r}\n"
        "stem = pathlib.Path(c).stem\n"
        "if fail and stem == fail: sys.exit(3)\n"
        "pathlib.Path('reports').mkdir(exist_ok=True)\n"
        "pathlib.Path(f'reports/cv_results_{stem}.csv').write_text('x')\n"
    )
    (tmp_path / "config/runs").mkdir(parents=True)
    (tmp_path / profile.profile_path).write_text(
        yaml.safe_dump(json.loads(profile.model_dump_json()))
    )
    for n in ("a", "b"):
        (tmp_path / "config/cells").mkdir(exist_ok=True)
        (tmp_path / f"config/cells/{n}.yaml").write_text("{}")
    spec = {"group": "g", "experiments": ["config/cells/a.yaml", "config/cells/b.yaml"]}
    (tmp_path / "spec.yaml").write_text(yaml.safe_dump(spec))
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("WANDB_API_KEY", raising=False)
    monkeypatch.setattr(sys, "executable", sys.executable)


def test_runs_every_pending_cell_and_records_status(profile, tmp_path, monkeypatch):
    _setup(profile, tmp_path, monkeypatch)
    assert main(["--profile", str(profile.profile_path), "--spec", "spec.yaml"]) == 0
    status = json.loads((tmp_path / "reports/vast_run_status.json").read_text())
    assert set(status) == {"a", "b"} and all(s["returncode"] == 0 for s in status.values())
    # second run: every cell has its results csv, nothing is pending
    assert main(["--profile", str(profile.profile_path), "--spec", "spec.yaml"]) == 0
    assert json.loads((tmp_path / "reports/vast_run_status.json").read_text()) == status


def test_one_failed_cell_does_not_stop_the_others(profile, tmp_path, monkeypatch):
    _setup(profile, tmp_path, monkeypatch, fail="a")
    assert main(["--profile", str(profile.profile_path), "--spec", "spec.yaml"]) == 1
    status = json.loads((tmp_path / "reports/vast_run_status.json").read_text())
    assert status["a"]["returncode"] == 3 and status["b"]["returncode"] == 0


def test_missing_required_artifact_stops_before_training(profile, tmp_path, monkeypatch):
    _setup(profile, tmp_path, monkeypatch)
    spec = yaml.safe_load((tmp_path / "spec.yaml").read_text())
    spec["required_artifacts"] = ["data/missing.csv"]
    (tmp_path / "spec.yaml").write_text(yaml.safe_dump(spec))
    assert main(["--profile", str(profile.profile_path), "--spec", "spec.yaml"]) == 2
    assert not (tmp_path / "reports/vast_run_status.json").exists()


def test_finished_wandb_runs_make_cells_not_pending(tmp_path):
    exps = [
        Experiment(Path("a.yaml"), "a", Path("ra.csv"), "g"),
        Experiment(Path("b.yaml"), "b", Path("rb.csv"), "g"),
    ]
    assert [e.exp_id for e in pending_experiments(exps, tmp_path, {"a"})] == ["b"]
    (tmp_path / "rb.csv").write_text("x")
    assert pending_experiments(exps, tmp_path, {"a"}) == []
    assert len(pending_experiments(exps, tmp_path)) == 1
