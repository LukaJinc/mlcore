from datetime import UTC, datetime
from pathlib import Path

import pytest
import yaml

from mlcore.runs.budget import CostModel, Limits
from mlcore.runs.cell import Cell
from mlcore.runs.launcher import LaunchPlan, LaunchRefused, launch
from mlcore.runs.ledger import Ledger
from mlcore.runs.spec import load_spec
from mlcore.runs.vast import Offer, VastClient, VastInstance

NOW = datetime(2026, 11, 24, 12, 0, tzinfo=UTC)
LIM = Limits(
    max_cost_per_request_usd=5, max_concurrent_instances=2, max_cost_per_24h_usd=20, max_cells=40,
    max_hours_per_instance=3, safety_margin=1.25,
)  # fmt: skip
MODEL = CostModel(
    minutes_per_100_epochs={"rdkit": 6.0},
    instance_overhead_minutes=15,
    assumed_price_per_hour_usd=0.5,
)


class FakeClient(VastClient):
    def __init__(self, running=0, offers=2, price=0.5):
        self.label_prefix = "demo-"
        self.created, self._running = [], running
        self._offers = [Offer(100 + i, "A100", price, 0.999, 900, "DE") for i in range(offers)]

    def search_offers(self, instance, limit=8):
        self.searched_gpu = instance.gpu_name
        return self._offers[:limit]

    def list_instances(self):
        return [VastInstance(i, "demo-x", "running", 0.5) for i in range(self._running)]

    def create_instance(self, offer_id, **kw):
        self.created.append((offer_id, kw))
        return 900 + len(self.created)


class FakeBackend:
    def __init__(self, rows=()):
        self.rows = list(rows)

    def log_launch(self, m):
        self.rows.append(m.to_dict())

    def launches(self):
        return list(self.rows)


def _write(cells: list[Cell], root: Path) -> list[Path]:
    out = []
    for c in cells:
        rel = Path("config/cells/unit_exp") / f"{c.exp_id}.yaml"
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(yaml.safe_dump({"_base_": "../../base.yaml", **c.config}))
        out.append(rel)
    return out


def _plan(n=2, parallel=None) -> LaunchPlan:
    cells = [Cell(f"unit_exp__c{i}", "rdkit", 5, {"exp_id": f"unit_exp__c{i}"}) for i in range(n)]
    return LaunchPlan(
        experiment="unit_exp", request_hash="h1", request={"experiment": "unit_exp"},
        gpu_name="A100_SXM4", parallel_instances=parallel, dataset="v1", cells=cells,
        write_cell_configs=_write, required_artifacts=[Path("data/x.csv")],
    )  # fmt: skip


def _go(profile, tmp_path, plan=None, client=None, backend=None, finished=(), limits=LIM):
    client = client or FakeClient()
    backend = backend or FakeBackend()
    published: list[list[str]] = []
    res = launch(
        plan or _plan(), profile=profile, client=client, ledger=Ledger(backend), limits=limits,
        cost_model=MODEL, finished=set(finished),
        publish_bundle=lambda extra: published.append(extra) or "ent/demo-ops/code-unit_exp:v0",
        data_ref="ent/demo-ops/demo_v1_data:latest", entity="ent", wandb_api_key="SECRET",
        git_sha="abc", repo_root=tmp_path, now=NOW,
    )  # fmt: skip
    return res, client, backend, published


def test_launch_rents_labels_and_records(profile, tmp_path):
    res, client, backend, published = _go(profile, tmp_path)
    assert len(res.launched_cells) == 2 and len(client.created) == 1
    _, kw = client.created[0]
    assert kw["label"] == "demo-unit_exp" and kw["env"]["DEMO_EXPERIMENT"] == "unit_exp"
    assert kw["env"]["WANDB_API_KEY"] == "SECRET" and "SECRET" not in kw["onstart_cmd"]
    assert (
        backend.rows[0]["instance_ids"] == res.instance_ids and backend.rows[0]["git_sha"] == "abc"
    )
    assert backend.rows[0]["request"] == {"experiment": "unit_exp"}
    # cell configs, the run spec and the generated instance files were written and shipped
    shipped = published[0]
    assert "config/vast/generated/unit_exp_0.yaml" in shipped
    assert "config/vast/generated/remote_main.sh" in shipped
    assert "config/vast/generated/upload_status.py" in shipped
    assert all((tmp_path / f).is_file() for f in shipped)
    spec = load_spec("config/vast/generated/unit_exp_0.yaml", tmp_path)
    assert spec.group == "unit_exp" and spec.required_artifacts == [Path("data/x.csv")]
    assert all(p.suffix == ".yaml" for p in spec.experiments)


def test_finished_cells_skipped_and_all_finished_launches_nothing(profile, tmp_path):
    ids = [c.exp_id for c in _plan().cells]
    res, _, _, _ = _go(profile, tmp_path, finished=ids[:1])
    assert res.skipped_finished == ids[:1] and len(res.launched_cells) == 1
    res2, client2, backend2, _ = _go(profile, tmp_path, finished=ids)
    assert res2.launched_cells == [] and client2.created == [] and backend2.rows == []


def test_refuses_before_renting_when_caps_hit(profile, tmp_path):
    spent = {
        "experiment": "o", "request_hash": "h", "created_at": NOW.isoformat(),
        "deadline": NOW.isoformat(), "estimate_usd": 19.9, "git_sha": "", "cells": [],
        "instance_ids": [],
    }  # fmt: skip
    for client, backend in [
        (FakeClient(running=2), None),  # concurrency
        (None, FakeBackend([spent])),  # 24 h spend
        (FakeClient(price=500.0), None),  # per-request cost
    ]:
        c = client or FakeClient()
        with pytest.raises(LaunchRefused):
            _go(profile, tmp_path, client=c, backend=backend)
        assert c.created == []


def test_refuses_without_offers(profile, tmp_path):
    with pytest.raises(LaunchRefused, match=r"no vast\.ai offers"):
        _go(profile, tmp_path, client=FakeClient(offers=0))


def test_gpu_is_passed_to_search_and_spec(profile, tmp_path):
    _, client, _, _ = _go(profile, tmp_path)
    assert client.searched_gpu == "A100_SXM4"
    spec = load_spec("config/vast/generated/unit_exp_0.yaml", tmp_path)
    assert spec.instance.gpu_name == "A100_SXM4"


def test_parallel_instances_one_instance_per_cell(profile, tmp_path):
    big = LIM.model_copy(update={"max_concurrent_instances": 10})
    client = FakeClient(offers=3)
    res, _, _, _ = _go(profile, tmp_path, plan=_plan(parallel=2), client=client, limits=big)
    assert len(client.created) == 2 and len(res.launched_cells) == 2
    assert len({kw["env"]["DEMO_SHARD"] for _, kw in client.created}) == 2


def test_parallel_beyond_the_cap_is_refused_before_renting(profile, tmp_path):
    tight = LIM.model_copy(update={"max_concurrent_instances": 1})
    client = FakeClient(offers=3)
    with pytest.raises(LaunchRefused, match="max_concurrent_instances"):
        _go(profile, tmp_path, plan=_plan(parallel=2), client=client, limits=tight)
    assert client.created == []
