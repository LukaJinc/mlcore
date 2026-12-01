"""XGBoost adapter (extra: `xgboost`). XGBoost runs in a separate worker process.

The parent process never imports `xgboost` (see docs/decisions/0004), so this works next
to torch and scikit-learn on every platform. One `step` is one boosting round.
"""

from __future__ import annotations

import io
import json
import struct
import subprocess
import sys
import weakref
from pathlib import Path
from typing import Any

import numpy as np

from mlcore.core import MlcoreError, StepResult, Task

_WORKER = Path(__file__).with_name("_worker.py")


class XGBoostError(MlcoreError):
    """The worker failed, died, or the task was used inconsistently."""


def _pack(meta: dict[str, Any], arrays: dict[str, Any]) -> bytes:
    buf = io.BytesIO()
    np.savez(buf, __meta__=np.frombuffer(json.dumps(meta).encode(), dtype=np.uint8), **arrays)
    data = buf.getvalue()
    return struct.pack("<Q", len(data)) + data


def _read_exact(stream: Any, n: int) -> bytes:
    chunks: list[bytes] = []
    while n:
        chunk = stream.read(n)
        if not chunk:
            raise EOFError
        chunks.append(chunk)
        n -= len(chunk)
    return b"".join(chunks)


def _stop(proc: subprocess.Popen[bytes]) -> None:
    if proc.poll() is None:
        try:
            if proc.stdin:
                proc.stdin.write(_pack({"cmd": "shutdown"}, {}))
                proc.stdin.flush()
            proc.wait(timeout=5)
        except (OSError, subprocess.TimeoutExpired):
            proc.kill()
    for stream in (proc.stdin, proc.stdout):
        if stream:
            stream.close()


class WorkerClient:
    """Talks to one worker process; starts it on construction (fails fast if unusable)."""

    def __init__(self) -> None:
        self._proc = subprocess.Popen(
            [sys.executable, "-I", str(_WORKER)], stdin=subprocess.PIPE, stdout=subprocess.PIPE
        )
        weakref.finalize(self, _stop, self._proc)
        self.call("ping")

    def call(
        self, cmd: str, arrays: dict[str, Any] | None = None, **meta: Any
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        proc = self._proc
        assert proc.stdin is not None and proc.stdout is not None
        try:
            proc.stdin.write(_pack({"cmd": cmd, **meta}, arrays or {}))
            proc.stdin.flush()
            length = struct.unpack("<Q", _read_exact(proc.stdout, 8))[0]
            body = _read_exact(proc.stdout, length)
        except (EOFError, BrokenPipeError):
            proc.wait()
            raise XGBoostError(
                f"xgboost worker exited with code {proc.returncode} during '{cmd}'; "
                "is xgboost installed (on macOS also libomp)?"
            ) from None
        with np.load(io.BytesIO(body), allow_pickle=False) as npz:
            reply = json.loads(npz["__meta__"].tobytes().decode())
            out = {k: npz[k] for k in npz.files if k != "__meta__"}
        if not reply.pop("ok"):
            raise XGBoostError(f"worker error in '{cmd}': {reply['error']}")
        return reply, out

    def close(self) -> None:
        _stop(self._proc)


class XGBoostTask(Task):
    """Boosted trees as a `Task`: batch is the FULL training matrix `(X, y)`, one step = one round.

    Pass the same full-matrix batch every step (a one-element list as `train_data`);
    a changed batch raises. `eval_step` returns raw margins as `scores` (log-odds), so
    `BinaryAccuracy` and other score-based metrics apply. State is the model's JSON bytes.
    Call `close()` (or rely on garbage collection) to stop the worker process.

    `pos_weight` counts positives that many times in the fit and in the reported `loss`
    (the same weighted BCE as `torch.nn.BCEWithLogitsLoss(pos_weight=...)`).
    """

    def __init__(
        self,
        params: dict[str, Any],
        seed: int,
        n_rounds: int | None = None,
        pos_weight: float | None = None,
    ) -> None:
        self._params = {**params, "seed": seed}
        self.n_rounds = n_rounds
        self.pos_weight = pos_weight
        self._client = WorkerClient()
        self.round = 0
        self._fingerprint: tuple[Any, ...] | None = None

    def step(self, batch: Any) -> StepResult:
        x, y = np.asarray(batch[0], dtype=np.float32), np.asarray(batch[1], dtype=np.float32)
        fingerprint = (x.shape, float(x.sum()), float(y.sum()))
        if self._fingerprint is None:
            arrays: dict[str, Any] = {"x": x, "y": y}
            if self.pos_weight is not None:
                arrays["w"] = np.where(y == 1, self.pos_weight, 1.0).astype(np.float32)
            self._client.call("init", arrays, params=self._params)
            self._fingerprint = fingerprint
        elif fingerprint != self._fingerprint:
            raise XGBoostError("XGBoostTask trains on one full matrix; the batch changed")
        if self.n_rounds is not None and self.round >= self.n_rounds:
            raise XGBoostError(f"already ran n_rounds={self.n_rounds}; lower max_steps")
        reply, _ = self._client.call("advance")
        self.round = int(reply["round"])
        return StepResult({"loss": float(reply["train_loss"])})

    def eval_step(self, batch: Any) -> dict[str, Any]:
        x, y = np.asarray(batch[0], dtype=np.float32), np.asarray(batch[1])
        _, arrays = self._client.call("predict", {"x": x})
        scores = arrays["scores"]
        w = 1.0 if self.pos_weight is None else self.pos_weight
        y_f = y.astype(float)
        loss = float(
            np.mean(w * y_f * np.logaddexp(0.0, -scores) + (1.0 - y_f) * np.logaddexp(0.0, scores))
        )
        return {"scores": scores.tolist(), "labels": y.tolist(), "loss": loss}

    def state_dict(self) -> dict[str, Any]:
        if self.round == 0:
            return {"booster": None, "round": 0}
        reply, arrays = self._client.call("save")
        return {"booster": arrays["raw"].tobytes(), "round": int(reply["round"])}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self._fingerprint = None  # the next step re-sends the training data and keeps the model
        self.round = int(state["round"])
        if state["booster"] is None:
            self._client.call("reset")
        else:
            raw = np.frombuffer(state["booster"], dtype=np.uint8)
            self._client.call("load", {"raw": raw}, round=self.round)

    def close(self) -> None:
        self._client.close()


__all__ = ["WorkerClient", "XGBoostError", "XGBoostTask"]
