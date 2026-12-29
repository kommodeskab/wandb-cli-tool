"""Unit tests for sweep parsing, best-run calculation, and WandbApiClient sweep/snapshot methods."""

from __future__ import annotations

from types import SimpleNamespace as NS

import pytest
import wandb

from wandb_cli_tool.api import RunInfo, RunRef, RunSnapshot, WandbApiClient
from wandb_cli_tool.sweeps import (
    best_sweep_run,
    build_sweep_panels,
    extract_sweep_params,
    parse_sweep_float,
    parse_sweep_node,
    validate_sweep_state_transition,
)


def test_parse_sweep_float_handles_scientific_strings_and_rejects_bools():
    assert parse_sweep_float("1e-05") == pytest.approx(1e-5)
    assert parse_sweep_float(0.25) == 0.25
    assert parse_sweep_float(4) == 4.0
    assert parse_sweep_float(True) is None
    assert parse_sweep_float("not-a-number") is None
    assert parse_sweep_float(float("inf")) is None
    assert parse_sweep_float("") is None


def test_extract_sweep_params_flattens_nested_and_flags_log_distributions():
    raw = {
        "dropout": {"distribution": "uniform", "min": 0, "max": 0.3},
        "model.optimizer.lr": {"distribution": "log_uniform_values", "min": "1e-05", "max": 0.001},
        "nested": {
            "parameters": {
                "batch_size": {"values": [16, 32, 64]},
                "temp": {"distribution": "q_log_uniform_values", "min": 0.02, "max": 0.5},
            }
        },
        "seed": 42,
    }
    params = {p.name: p for p in extract_sweep_params(raw)}
    assert set(params) == {"dropout", "model.optimizer.lr", "nested.batch_size", "nested.temp", "seed"}
    assert not params["dropout"].is_log and params["dropout"].min == 0.0 and params["dropout"].max == 0.3
    assert params["model.optimizer.lr"].is_log and params["model.optimizer.lr"].min == pytest.approx(1e-5)
    assert params["nested.batch_size"].values == (16, 32, 64)
    assert params["nested.temp"].is_log
    assert params["seed"].values == (42,)


def test_parse_sweep_node_and_best_run_honors_maximize_goal():
    # Mirrors real sweep 9r2hz9at where W&B's bestLoss returns the minimum (-1.51) despite goal=maximize.
    node = {
        "id": "U3dlZXA6OXIyaHo5YXQ=",
        "name": "9r2hz9at",
        "displayName": None,
        "method": "BAYES",
        "state": "RUNNING",
        "bestLoss": -1.51155,
        "runCount": 52,
        "runCountExpected": None,
        "createdAt": "2026-12-21T21:44:39Z",
        "updatedAt": "2026-12-21T21:44:39Z",
        "config": (
            "method: bayes\n"
            "name: three_layer_sweep\n"
            "metric:\n"
            "  goal: maximize\n"
            "  name: metrics/val/sweep_objective\n"
            "parameters:\n"
            "  dropout:\n"
            "    distribution: uniform\n"
            "    min: 0\n"
            "    max: 0.3\n"
            "  temperature_2:\n"
            "    distribution: log_uniform_values\n"
            "    min: 0.02\n"
            "    max: 0.5\n"
        ),
    }
    info = parse_sweep_node(node)
    assert info.id == "9r2hz9at"
    assert info.storage_id == "U3dlZXA6OXIyaHo5YXQ="
    assert info.name == "three_layer_sweep"
    assert info.state == "RUNNING"
    assert info.method == "bayes"
    assert info.metric_name == "metrics/val/sweep_objective"
    assert info.higher_is_better is True
    assert info.run_count == 52

    snaps = [
        RunSnapshot(RunInfo("r1", "run-1", "finished"), {"dropout": 0.1, "temperature_2": 0.1}, {"metrics/val/sweep_objective": -1.51155}),
        RunSnapshot(RunInfo("r2", "run-2", "finished"), {"dropout": 0.2, "temperature_2": 0.05}, {"metrics/val/sweep_objective": -1.18468}),
        RunSnapshot(RunInfo("r3", "run-3", "running"), {"dropout": 0.05, "temperature_2": 0.2}, {}),
    ]
    best_max = best_sweep_run(snaps, info.metric_name, higher_is_better=True)
    assert best_max is not None and best_max[0].id == "r2" and best_max[1] == pytest.approx(-1.18468)
    best_min = best_sweep_run(snaps, info.metric_name, higher_is_better=False)
    assert best_min is not None and best_min[0].id == "r1" and best_min[1] == pytest.approx(-1.51155)

    panels = build_sweep_panels(info, snaps)
    assert [p.name for p in panels] == ["Sweep", "Scatter"]
    assert [c.kind for c in panels[0].charts] == ["parallel", "pca", "scatter"]
    assert panels[0].charts[0].y == "metric:metrics/val/sweep_objective"
    assert panels[0].charts[0].log_axes == ("param:temperature_2",)
    assert panels[0].charts[0].higher_is_better is True
    assert panels[0].charts[1].y == "metric:metrics/val/sweep_objective"
    idx_scatter = panels[0].charts[2]
    assert idx_scatter.x == "run:index"
    assert idx_scatter.y == "metric:metrics/val/sweep_objective"
    assert idx_scatter.pareto == "max"
    assert idx_scatter.color_mode == "metric" and idx_scatter.color_by == "metric:metrics/val/sweep_objective"
    assert [c.x for c in panels[1].charts] == ["param:dropout", "param:temperature_2"]
    assert panels[1].charts[1].opts.logx is True
    assert all(c.regression is True and c.color_mode == "metric" and c.color_by == "metric:metrics/val/sweep_objective" for c in panels[1].charts)

    # Minimize sweep sets Pareto line to "min".
    from dataclasses import replace as dc_replace

    min_panels = build_sweep_panels(dc_replace(info, metric_goal="minimize"), snaps)
    assert min_panels[0].charts[2].pareto == "min"
    assert min_panels[0].charts[2].higher_is_better is False


def test_validate_sweep_state_transition():
    assert validate_sweep_state_transition("RUNNING", "PAUSED") == "PAUSED"
    assert validate_sweep_state_transition("PAUSED", "RUNNING") == "RUNNING"
    assert validate_sweep_state_transition("RUNNING", "CANCELED") == "CANCELED"
    assert validate_sweep_state_transition("PAUSED", "CANCELED") == "CANCELED"
    with pytest.raises(ValueError, match="finished"):
        validate_sweep_state_transition("FINISHED", "PAUSED")
    with pytest.raises(ValueError, match="canceled"):
        validate_sweep_state_transition("CANCELED", "RUNNING")
    with pytest.raises(ValueError, match="Unsupported"):
        validate_sweep_state_transition("RUNNING", "BOGUS")


def test_client_iter_sweeps_paginates_in_one_call_per_page_and_mutates_state(monkeypatch):
    nodes = [
        {"id": "sid1", "name": "aaa", "state": "FINISHED", "method": "GRID", "createdAt": "2024-01-01T00:00:00Z", "updatedAt": "2024-01-01T00:00:00Z", "config": "method: grid\nmetric:\n  name: loss\n  goal: minimize\n"},
        {"id": "sid2", "name": "bbb", "state": "RUNNING", "method": "BAYES", "createdAt": "2024-02-01T00:00:00Z", "updatedAt": "2024-02-02T00:00:00Z", "config": "method: bayes\nmetric:\n  name: acc\n  goal: maximize\n"},
    ]

    class FakeService:
        app_url = "https://wandb.example"

        def __init__(self):
            self.queries = []

        def execute_graphql(self, query, variables=None):
            self.queries.append((query, variables))
            if "mutation UpsertSweep" in query:
                nodes[1]["state"] = variables["state"]
                return {"upsertSweep": {"sweep": {"name": "bbb", "state": variables["state"]}}}
            if "sweep(sweepName:" in query:
                found = next((n for n in nodes if n["name"] == variables["name"]), None)
                return {"project": {"sweep": found}}
            if variables.get("cursor") is None:
                return {"project": {"sweeps": {"pageInfo": {"hasNextPage": True, "endCursor": "p2"}, "edges": [{"node": nodes[0]}]}}}
            return {"project": {"sweeps": {"pageInfo": {"hasNextPage": False, "endCursor": None}, "edges": [{"node": nodes[1]}]}}}

    class FakeApi:
        def __init__(self, api_key=None):
            self._service_api = FakeService()

    monkeypatch.setattr(wandb, "Api", FakeApi)
    client = WandbApiClient("key")
    sweeps = list(client.iter_sweeps("me", "sweeps"))
    assert [s.id for s in sweeps] == ["bbb", "aaa"]  # newest updated_at first
    assert len(client._api._service_api.queries) == 2  # 1 request per page, no N+1 reload
    assert client.sweep_url("me", "sweeps", "bbb") == "https://wandb.example/me/sweeps/sweeps/bbb"

    new_state = client.set_sweep_state("me", "sweeps", "bbb", "PAUSED")
    assert new_state == "PAUSED"
    mutation_call = client._api._service_api.queries[-1]
    assert mutation_call[1]["id"] == "sid2"
    assert mutation_call[1]["state"] == "PAUSED"


def test_client_uses_direct_public_run_when_project_is_named_sweeps(monkeypatch):
    import wandb.apis.public as public_mod

    seen = []

    class FakePublicRun:
        def __init__(self, service_api, entity, project, run_id, lazy=False, api_key=None):
            seen.append((entity, project, run_id, lazy))
            self._attrs = {"displayName": "ok", "state": "finished", "sweepName": "9r2hz9at"}

    class FakeWandbApi:
        __module__ = "wandb.apis.public.api"

        def __init__(self, api_key=None):
            self._service_api = object()

        def run(self, path):
            raise AssertionError("Api.run must not be called for real wandb.Api (corrupts /sweeps/ project names)")

    monkeypatch.setattr(wandb, "Api", FakeWandbApi)
    monkeypatch.setattr(public_mod, "Run", FakePublicRun)
    client = WandbApiClient("key")
    ref = RunRef("ent", "sweeps", "abc123")
    details = client.run_details(ref)
    assert seen == [("ent", "sweeps", "abc123", False)]
    assert details.sweep_id == "9r2hz9at"


def test_client_iter_run_snapshots_uses_lazy_false(monkeypatch):
    import wandb.apis.public as public_mod

    seen = []

    class FakeRuns:
        def __init__(self, service_api, entity, project, filters=None, order=None, per_page=None, lazy=True, api_key=None):
            seen.append((entity, project, filters, order, per_page, lazy))
            self._items = [
                NS(
                    id="r1", name="run-1", state="finished", heartbeat_at="2024-01-02T00:00:00",
                    created_at="2024-01-01T00:00:00", group="", tags=[], notes="", sweep_name="sw1",
                    config={"lr": 0.01}, summary_metrics={"loss": 0.5, "_step": 10},
                )
            ]

        def __iter__(self):
            return iter(self._items)

    class FakeApi:
        def __init__(self, api_key=None):
            self._service_api = object()
            self._runs = {"ent/sweeps": "stale"}

    monkeypatch.setattr(wandb, "Api", FakeApi)
    monkeypatch.setattr(public_mod, "Runs", FakeRuns)
    client = WandbApiClient("key")
    snaps = list(client.iter_run_snapshots("ent", "sweeps", sweep_id="sw1"))
    assert seen == [("ent", "sweeps", {"$and": [{"sweep": "sw1"}]}, "-created_at", 100, False)]
    assert client._api._runs == {}  # memoized listing cleared
    assert len(snaps) == 1 and snaps[0].metrics == {"loss": 0.5} and snaps[0].info.sweep_id == "sw1"
