import subprocess
import time
from pathlib import Path

from mlcore.runs.cell import Cell
from mlcore.runs.launch_plan import (
    build_onstart_cmd,
    instance_files,
    render_remote_main,
    render_upload_status,
    shard,
    spec_path_for,
)


def test_shard_round_robin_no_empty_shards_and_complete():
    cells = [Cell(f"c{i}", "x", 1, {}) for i in range(5)]
    parts = shard(cells, 3)
    assert sorted(c.exp_id for p in parts for c in p) == sorted(c.exp_id for c in cells)
    assert len(shard(cells[:1], 4)) == 1


def _cmd(profile):
    return build_onstart_cmd(
        profile, code_artifact="ent/demo-ops/code-unit_exp:v3",
        data_artifact="ent/demo-ops/demo_v1_data:latest",
        spec_path=str(spec_path_for(profile, "unit_exp", 0)), max_hours=1.0, grace_seconds=120,
    )  # fmt: skip


def test_onstart_is_valid_bash_pins_wandb_and_keeps_secrets_out(profile):
    cmd = _cmd(profile)
    assert subprocess.run(["bash", "-n"], input=cmd, text=True).returncode == 0
    assert profile.wandb_pin in cmd and "remote_main.sh" in cmd
    assert "config/vast/generated/unit_exp_0.yaml" in cmd
    assert "DEMO_DATA_ARTIFACT=demo-ops" not in cmd  # the ref is the artifact, not the var name
    assert "DEMO_DATA_ARTIFACT=ent/demo-ops/demo_v1_data:latest" in cmd
    assert "'/workspace/demo'" in cmd and "__" not in cmd.replace("__init__", "")
    assert "WANDB_API_KEY" not in cmd


def _run_onstart(profile, tmp_path, curl_code: str, pip_rc: int = 0, py_rc: int = 0):
    """Execute the real script with stub binaries; return (rc, calls, output)."""
    bin_ = tmp_path / "bin"
    bin_.mkdir()
    calls = tmp_path / "calls.log"
    stubs = {
        "curl": f'echo "curl $*" >> {calls}; printf {curl_code}',
        "pip": f'echo "pip $*" >> {calls}; exit {pip_rc}',
        "python": f'echo "python" >> {calls}; cat > /dev/null; exit {py_rc}',
        "vastai": f'echo "vastai $*" >> {calls}',
        "timeout": 'shift; exec "$@"',
        "setsid": f'echo "setsid $*" >> {calls}',
        "yes": "cat > /dev/null; echo y",
    }
    for name, body in stubs.items():
        (bin_ / name).write_text(f"#!/bin/bash\n{body}\n")
        (bin_ / name).chmod(0o755)
    env = {"PATH": f"{bin_}:/usr/bin:/bin", "CONTAINER_ID": "123", "CONTAINER_API_KEY": "k"}
    script = (
        _cmd(profile)
        .replace("/workspace/demo", str(tmp_path))
        .replace("/workspace/_code", str(tmp_path / "_code"))
        .replace(">/workspace/onstart.log", f">{tmp_path}/onstart.log")
    )
    p = subprocess.run(
        ["/bin/bash", "-c", script], env=env, capture_output=True, text=True, timeout=30
    )
    time.sleep(0.5)  # the hand-over is a background job; let its stub log
    return p.returncode, calls.read_text() if calls.exists() else "", p.stdout + p.stderr


def test_onstart_destroys_instance_when_wandb_blocks_the_host(profile, tmp_path):
    rc, calls, out = _run_onstart(profile, tmp_path, curl_code="403")
    assert rc == 1 and "FATAL" in out
    assert "vastai destroy instance 123 --api-key k" in calls
    assert "python" not in calls and "setsid" not in calls


def test_onstart_destroys_instance_when_a_later_step_fails(profile, tmp_path):
    rc, calls, out = _run_onstart(profile, tmp_path, curl_code="404", py_rc=1)
    assert rc == 1 and "code bundle download failed" in out
    assert "vastai destroy instance 123" in calls and "setsid" not in calls


def test_onstart_destroys_instance_when_pip_install_fails(profile, tmp_path):
    rc, calls, out = _run_onstart(profile, tmp_path, curl_code="404", pip_rc=1)
    assert rc == 1 and "pip install wandb failed" in out and "vastai destroy instance 123" in calls


def test_onstart_hands_over_to_remote_main_when_everything_works(profile, tmp_path):
    rc, calls, out = _run_onstart(profile, tmp_path, curl_code="404")
    assert rc == 0 and "handed over" in out
    assert "setsid nohup bash config/vast/generated/remote_main.sh" in calls
    assert "vastai destroy" not in calls


def test_rendered_remote_main_is_valid_bash_with_project_names(profile):
    text = render_remote_main(profile)
    assert subprocess.run(["bash", "-n"], input=text, text=True).returncode == 0
    assert "@@" not in text
    for needle in ("DEMO_DATA_ARTIFACT", "DEMO_EXPERIMENT", "/workspace/demo", "2.7.1",
                   "scripts/vast/requirements-remote.txt", "config/runs/profile.yaml"):  # fmt: skip
        assert needle in text
    assert "mlcore.runs.instance.run_experiments" in text and "destroy" in text


def test_rendered_upload_status_reads_project_names(profile, tmp_path, monkeypatch):
    import importlib.util

    text = render_upload_status(profile)
    assert "@@" not in text
    f = tmp_path / "upload_status.py"
    f.write_text(text)
    spec = importlib.util.spec_from_file_location("upload_status_demo", f)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.OPS_PROJECT == "demo-ops"
    (tmp_path / "reports").mkdir()
    (tmp_path / "reports/vast_run_status.json").write_text(
        '{"c1": {"returncode": 0, "seconds": 5}}'
    )
    (tmp_path / "reports/vast_remote.log").write_text("\n".join(f"l{i}" for i in range(300)))
    monkeypatch.setenv("DEMO_EXPERIMENT", "e1")
    rec = mod.build_record(0, tmp_path)
    assert rec["experiment"] == "e1" and rec["cells"]["c1"]["seconds"] == 5
    assert len(rec["log_tail"]) == 100 and rec["log_tail"][-1] == "l299"
    assert mod.build_record(10, tmp_path / "empty")["cells"] == {}


def test_instance_files_cover_both_generated_files(profile):
    assert set(instance_files(profile)) == {
        Path("config/vast/generated/remote_main.sh"),
        Path("config/vast/generated/upload_status.py"),
    }
