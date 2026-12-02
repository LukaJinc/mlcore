#!/usr/bin/env bash
# Runs ON the vast.ai instance, detached (nohup) so it survives the SSH session and the laptop
# being off. Guarantees the instance is destroyed however the job ends: success, failure, timeout,
# or this script being killed (EXIT trap). Generated per project by mlcore.runs.launch_plan.
#
# usage: remote_main.sh <spec.yaml> <max_hours> <grace_seconds>
# exit codes: 10 setup failed, 11 GPU present but unusable, 12 data artifact fetch failed,
#             124 timeout, else the runner's (1 some cell failed, 2 required artifact missing,
#             3 prepare step failed)
set -uo pipefail

SPEC="${1:?spec path}"; MAX_HOURS="${2:?max_hours}"; GRACE="${3:-120}"
cd "@@WORKDIR@@"
LOG=reports/vast_remote.log
mkdir -p reports

# SSH sessions don't inherit the container env; PID 1 does. Load the vast identity vars and the
# project's own vars from there if missing.
for v in CONTAINER_ID CONTAINER_API_KEY WANDB_API_KEY WANDB_ENTITY @@ENV_PREFIX@@GIT_SHA @@ENV_PREFIX@@EXPERIMENT @@ENV_PREFIX@@SHARD @@ENV_PREFIX@@DATA_ARTIFACT; do
  if [ -z "${!v:-}" ]; then
    val=$(tr '\0' '\n' </proc/1/environ | sed -n "s/^$v=//p" | head -1)
    [ -n "$val" ] && export "$v=$val"
  fi
done

# RunContext reads the code version from here (the bundle has no .git); a trailing "-dirty" marks
# the launcher's uncommitted changes and is kept out of the SHA.
if [ -n "${@@ENV_PREFIX@@GIT_SHA:-}" ]; then export MLCORE_GIT_SHA="${@@ENV_PREFIX@@GIT_SHA%-dirty}"; fi

# A destroyed instance leaves nothing behind: record rc, per-cell status and the log tail in W&B
# first. upload_status.py needs only stdlib + wandb, so it still works when the venv setup failed.
upload_status() {
  local py=/workspace/venv/bin/python
  [ -x "$py" ] || py=python3
  "$py" "@@GENERATED_DIR@@/upload_status.py" "${RC:-1}" >>"$LOG" 2>&1 || echo "[remote_main] status upload failed" >>"$LOG"
}

destroy() {
  echo "[remote_main] destroying instance in ${GRACE}s (rc=${RC:-unset})" | tee -a "$LOG"
  upload_status
  sleep "$GRACE"   # let wandb/log flushes finish
  pip install -q vastai >>"$LOG" 2>&1
  # `yes |`: destroy asks "[y/N]" and aborts without a tty.
  yes | vastai destroy instance "${CONTAINER_ID:?CONTAINER_ID unset}" \
    --api-key "${CONTAINER_API_KEY:?CONTAINER_API_KEY unset}" >>"$LOG" 2>&1
}
trap destroy EXIT

# The image's python may be older than the project needs: build a venv with uv. torch is pinned and
# installed from the PyTorch wheel index matching the host driver. The default PyPI wheel targets
# the newest CUDA, which the hosts' drivers often cannot run: torch.cuda.is_available() is then
# False and training silently falls back to the CPU. So install the wheel for the newest CUDA the
# driver supports, and refuse to continue if a GPU is present but torch cannot use it.
TORCH_VER="@@TORCH_VERSION@@"

install_torch() {
  if ! command -v nvidia-smi >/dev/null 2>&1; then
    uv pip install -q "torch==${TORCH_VER}"; return
  fi
  local drv
  drv=$(nvidia-smi | sed -n 's/.*CUDA Version: \([0-9]*\)\.\([0-9]*\).*/\1\2/p' | head -1)   # e.g. 128
  echo "[remote_main] driver supports CUDA ${drv}" | tee -a "$LOG"
  for c in 128 126 124 121; do
    [ "$c" -le "${drv:-0}" ] || continue
    # ONLY the PyTorch index (it mirrors torch's dependencies): with --extra-index-url PyPI, uv
    # searches the extra index first and installs PyPI's newest-CUDA build.
    if uv pip install -q "torch==${TORCH_VER}" --index-url "https://download.pytorch.org/whl/cu${c}"; then
      echo "[remote_main] installed torch ${TORCH_VER} from the cu${c} index" | tee -a "$LOG"; return 0
    fi
  done
  return 1
}

{
  pip install -q uv &&
  uv venv --python 3.12 /workspace/venv &&
  source /workspace/venv/bin/activate &&
  install_torch &&
  uv pip install -q -r "@@REQUIREMENTS@@" &&
  uv pip install -q -e . --no-deps
} >>"$LOG" 2>&1 || { RC=10; exit "$RC"; }

if command -v nvidia-smi >/dev/null 2>&1; then
  if ! python -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" >>"$LOG" 2>&1; then
    echo "[remote_main] GPU present but torch.cuda.is_available() is False; aborting instead of training on the CPU" | tee -a "$LOG"
    RC=11; exit "$RC"
  fi
  python -c "import torch; print('[remote_main] torch', torch.__version__, 'cuda', torch.version.cuda, torch.cuda.get_device_name(0))" | tee -a "$LOG"
fi

# Data comes from a W&B artifact (no rsync/SSH from the cloud). rc=12: fetch failed.
if [ -n "${@@ENV_PREFIX@@DATA_ARTIFACT:-}" ]; then
  python -m mlcore.runs.instance.fetch_data "$@@ENV_PREFIX@@DATA_ARTIFACT" . >>"$LOG" 2>&1 || { echo "[remote_main] data fetch failed" | tee -a "$LOG"; RC=12; exit "$RC"; }
fi

# Hard cap on the whole job; timeout exits 124 -> the EXIT trap still destroys.
timeout "${MAX_HOURS}h" python -m mlcore.runs.instance.run_experiments --profile "@@PROFILE@@" --spec "$SPEC" >>"$LOG" 2>&1
RC=$?
echo "[remote_main] runner rc=$RC" | tee -a "$LOG"
exit "$RC"
