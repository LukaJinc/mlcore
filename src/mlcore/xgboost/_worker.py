"""Isolated XGBoost worker: runs in its OWN process; speaks length-prefixed npz frames.

Deliberately imports only the standard library, numpy and xgboost (never mlcore, torch or
scikit-learn): XGBoost's OpenMP runtime collides with torch's/scikit-learn's in one process
on macOS (segfault / hang), so the parent never loads xgboost at all.

Frame: 8-byte little-endian length, then an .npz whose `__meta__` entry is UTF-8 JSON and
whose other entries are arrays. Commands (meta["cmd"]): ping, reset, init, advance,
predict, save, load, shutdown. Every reply carries meta["ok"]; on failure meta["error"].
"""

from __future__ import annotations

import io
import json
import os
import struct
import sys
from typing import Any

import numpy as np

DEFAULTS = {"objective": "binary:logistic", "tree_method": "hist", "device": "cpu", "verbosity": 0}


def _pack(meta: dict[str, Any], arrays: dict[str, Any]) -> bytes:
    buf = io.BytesIO()
    header = np.frombuffer(json.dumps(meta).encode(), dtype=np.uint8)
    np.savez(buf, __meta__=header, **arrays)
    data = buf.getvalue()
    return struct.pack("<Q", len(data)) + data


def _read_exact(stream: Any, n: int) -> bytes | None:
    chunks: list[bytes] = []
    while n:
        chunk = stream.read(n)
        if not chunk:
            return None
        chunks.append(chunk)
        n -= len(chunk)
    return b"".join(chunks)


def _unpack(stream: Any) -> tuple[dict[str, Any], dict[str, Any]] | None:
    head = _read_exact(stream, 8)
    if head is None:
        return None
    body = _read_exact(stream, struct.unpack("<Q", head)[0])
    if body is None:
        return None
    with np.load(io.BytesIO(body), allow_pickle=False) as npz:
        meta = json.loads(npz["__meta__"].tobytes().decode())
        return meta, {k: npz[k] for k in npz.files if k != "__meta__"}


def _handle(
    xgb: Any, state: dict[str, Any], meta: dict[str, Any], arrays: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, Any]]:
    cmd = meta["cmd"]
    if cmd == "ping":
        return {"xgboost": xgb.__version__}, {}
    if cmd == "reset":
        state.update(booster=None, round=0)
        return {}, {}
    if cmd == "init":
        state["params"] = {**DEFAULTS, **meta["params"]}
        weight = arrays.get("w")
        state["dtrain"] = xgb.DMatrix(arrays["x"], label=arrays["y"], weight=weight)
        return {}, {}
    if cmd == "advance":
        if state["dtrain"] is None:
            raise RuntimeError("advance before init: no training data")
        state["booster"] = xgb.train(
            state["params"], state["dtrain"], num_boost_round=1, xgb_model=state["booster"]
        )
        state["round"] += 1
        margin = state["booster"].predict(state["dtrain"], output_margin=True)
        y = state["dtrain"].get_label()
        weight = state["dtrain"].get_weight()  # empty when unweighted
        per_example = np.logaddexp(0.0, margin) - y * margin
        loss = float(np.mean(per_example * weight if weight.size else per_example))
        return {"round": state["round"], "train_loss": loss}, {}
    if cmd == "predict":
        if state["booster"] is None:
            raise RuntimeError("predict before any boosting round or load")
        scores = state["booster"].predict(xgb.DMatrix(arrays["x"]), output_margin=True)
        return {}, {"scores": scores.astype(np.float64)}
    if cmd == "save":
        if state["booster"] is None:
            raise RuntimeError("save with no model")
        raw = np.frombuffer(bytes(state["booster"].save_raw("json")), dtype=np.uint8)
        return {"round": state["round"]}, {"raw": raw}
    if cmd == "load":
        booster = xgb.Booster()
        booster.load_model(bytearray(arrays["raw"].tobytes()))
        state.update(booster=booster, round=int(meta["round"]))
        return {}, {}
    raise RuntimeError(f"unknown command '{cmd}'")


def main() -> None:
    import xgboost as xgb

    stdin = sys.stdin.buffer
    out = os.fdopen(os.dup(1), "wb", buffering=0)
    os.dup2(2, 1)  # stray prints from xgboost go to stderr, never into the frame stream
    state: dict[str, Any] = {"booster": None, "dtrain": None, "round": 0, "params": dict(DEFAULTS)}
    while True:
        message = _unpack(stdin)
        if message is None:
            return
        meta, arrays = message
        try:
            reply_meta, reply_arrays = _handle(xgb, state, meta, arrays)
            reply_meta["ok"] = True
        except Exception as exc:  # report to the parent instead of dying silently
            reply_meta, reply_arrays = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}, {}
        out.write(_pack(reply_meta, reply_arrays))
        if meta["cmd"] == "shutdown":
            return


if __name__ == "__main__":
    main()
