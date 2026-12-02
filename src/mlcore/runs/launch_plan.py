"""Pure helpers for `--go`: shard cells over instances, build the self-bootstrapping onstart
command, and render the files an instance runs.

The cloud caller cannot SSH to a vast host, so the instance fetches everything itself from W&B
artifacts (code bundle + data) with the pinned wandb version, then hands over to the generated
`remote_main.sh` (which owns the timeout and the destroy-on-exit trap).
"""

from __future__ import annotations

import shlex
from importlib import resources
from pathlib import Path

from mlcore.runs.cell import Cell
from mlcore.runs.profile import ProjectProfile


def shard(cells: list[Cell], n: int) -> list[list[Cell]]:
    """Round-robin so every instance gets a similar mix; empty shards dropped."""
    if n < 1:
        raise ValueError("n must be >= 1")
    out = [cells[i::n] for i in range(n)]
    return [s for s in out if s]


_ONSTART = r"""
set -u
log() { echo "[onstart $(date -u +%H:%M:%S)] $*"; }
for v in CONTAINER_ID CONTAINER_API_KEY; do
  if [ -z "${!v:-}" ]; then
    val=$(tr '\0' '\n' </proc/1/environ | sed -n "s/^$v=//p" | head -1)
    [ -n "$val" ] && export "$v=$val"
  fi
done
# Nothing below may leave a rented-but-idle instance behind: any failure destroys it.
die() {
  log "FATAL: $*; destroying instance ${CONTAINER_ID:-?}"
  pip install -q vastai >/dev/null 2>&1
  yes | vastai destroy instance "${CONTAINER_ID:-}" --api-key "${CONTAINER_API_KEY:-}"
  exit 1
}
# Some hosts are blocked by W&B (api.wandb.ai answers 403 to everything): fail fast, cheaply.
code=$(curl -s -o /dev/null -w '%{http_code}' --max-time 20 https://api.wandb.ai/ || true)
case "$code" in 403|000|"") die "api.wandb.ai unreachable from this host (http '$code')";; esac
timeout 900 pip install -q '__WANDB_PIN__' || die "pip install wandb failed"
timeout 900 python - <<'PY' || die "code bundle download failed"
import os, tarfile, wandb
d = wandb.Api().artifact(__CODE_REF__).download('/workspace/_code')
os.makedirs(__WORKDIR_PY__, exist_ok=True)
tarfile.open(os.path.join(d, 'code.tar.gz')).extractall(__WORKDIR_PY__)
PY
cd __WORKDIR__ || die "code bundle missing"
# remote_main.sh owns the job timeout and its own destroy-on-exit trap from here on.
__DATA_VAR__=__DATA_REF_Q__ setsid nohup \
  bash __REMOTE_MAIN__ __SPEC_Q__ __MAX_HOURS__ __GRACE__ </dev/null >/workspace/onstart.log 2>&1 &
log "handed over to remote_main.sh"
"""


def remote_main_path(profile: ProjectProfile) -> Path:
    return profile.generated_dir / "remote_main.sh"


def upload_status_path(profile: ProjectProfile) -> Path:
    return profile.generated_dir / "upload_status.py"


def build_onstart_cmd(
    profile: ProjectProfile,
    *,
    code_artifact: str,
    data_artifact: str,
    spec_path: str,
    max_hours: float,
    grace_seconds: int,
) -> str:
    """Script vast runs when the container starts. Secrets (WANDB_API_KEY, ...) come from the
    container env set at create time, never from this text. Every early failure destroys the
    instance (see `die`), so a broken bootstrap cannot leave an idle instance billing."""
    return (
        _ONSTART.replace("__WANDB_PIN__", profile.wandb_pin)
        .replace("__CODE_REF__", repr(code_artifact))
        .replace("__WORKDIR_PY__", repr(profile.workdir))
        .replace("__WORKDIR__", profile.workdir)
        .replace("__DATA_VAR__", profile.env("DATA_ARTIFACT"))
        .replace("__DATA_REF_Q__", shlex.quote(data_artifact))
        .replace("__REMOTE_MAIN__", shlex.quote(str(remote_main_path(profile))))
        .replace("__SPEC_Q__", shlex.quote(spec_path))
        .replace("__MAX_HOURS__", str(max_hours))
        .replace("__GRACE__", str(grace_seconds))
    )


def spec_path_for(profile: ProjectProfile, experiment: str, shard_index: int) -> Path:
    return profile.generated_dir / f"{experiment}_{shard_index}.yaml"


def _package_text(name: str) -> str:
    return (resources.files("mlcore.runs") / name).read_text()


def render_remote_main(profile: ProjectProfile) -> str:
    return (
        _package_text("remote_main.sh")
        .replace("@@WORKDIR@@", profile.workdir)
        .replace("@@ENV_PREFIX@@", profile.env_prefix)
        .replace("@@GENERATED_DIR@@", str(profile.generated_dir))
        .replace("@@TORCH_VERSION@@", profile.torch_version)
        .replace("@@REQUIREMENTS@@", profile.requirements_file)
        .replace("@@PROFILE@@", str(profile.profile_path))
    )


def render_upload_status(profile: ProjectProfile) -> str:
    """The standalone (stdlib + wandb) status uploader, with this project's names filled in."""
    return (
        _package_text("instance/upload_status.py")
        .replace("@@OPS_PROJECT@@", profile.ops_project)
        .replace("@@ENV_PREFIX@@", profile.env_prefix)
    )


def instance_files(profile: ProjectProfile) -> dict[Path, str]:
    """Generated files the code bundle must carry, by repo-relative path."""
    return {
        remote_main_path(profile): render_remote_main(profile),
        upload_status_path(profile): render_upload_status(profile),
    }
