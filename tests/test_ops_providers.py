"""Offline tests for the Operations console's provider places view."""

from __future__ import annotations

import asyncio
import importlib
import sys
from types import SimpleNamespace

import pytest
from pydantic import SecretStr

from lightrag.api.llm_pools import PoolRegistry
from lightrag.api.ops.providers import pool_queue_counts, provider_places
from lightrag.api.workspace_providers import (
    SYSTEM_RECORD_ID,
    PoolMemberSlot,
    SlotPoolConfig,
    WorkspaceProviderConfig,
    WorkspaceProviderStore,
)
from tests.test_ops_heartbeat import FakeRag, _heartbeat
from lightrag.api.ops.store import MemoryOpsStore

_original_argv = sys.argv[:]
sys.argv = [sys.argv[0]]
ops_routes = importlib.import_module("lightrag.api.routers.ops_routes")
sys.argv = _original_argv

pytestmark = pytest.mark.offline

KEY = "sk-places-secret-7777"


def _env(role: str) -> dict:
    return {
        "binding": "openai",
        "model": f"env-{role}",
        "host": "https://env.example/v1",
        "api_key": "sk-env",
        "provider_options": {},
        "timeout": 30,
    }


def _member(name, billing, host, **kw) -> PoolMemberSlot:
    return PoolMemberSlot(
        name=name,
        billing=billing,
        base_url=host,
        api_key=SecretStr(KEY),
        model=f"{name}-model",
        **kw,
    )


@pytest.fixture
def state(tmp_path):
    store = WorkspaceProviderStore(tmp_path, get_secret=lambda: "unit-test-secret")
    store.set(
        SYSTEM_RECORD_ID,
        WorkspaceProviderConfig(
            pools={
                "extraction": SlotPoolConfig(
                    enabled=True,
                    members=[
                        _member("flat", "subscription", "https://flat.example/v1"),
                        _member("paid", "payg", "https://paid.example/v1/x", limit=8),
                    ],
                ),
                "vision": SlotPoolConfig(
                    enabled=False,
                    members=[
                        _member("eyes", "subscription", "https://flat.example/v1")
                    ],
                ),
            }
        ),
    )
    registry = PoolRegistry(_env, workspace_limit=4)
    registry.sync(store.get(SYSTEM_RECORD_ID))
    rag = SimpleNamespace(
        get_llm_role_config=lambda role: {
            "model": f"single-{role}",
            "host": "https://single.example/v1",
        }
    )
    return SimpleNamespace(
        llm_pools=registry, workspace_provider_store=store, default_rag=rag
    )


async def _hold(state, workspace: str, calls: int, seconds: float = 0.2):
    """Start ``calls`` calls in ``workspace`` that each hold a place for a while."""
    pool = state.llm_pools.runner("extraction").pool

    async def slow(member):
        await asyncio.sleep(seconds)
        return member.name

    tasks = [
        asyncio.create_task(pool.run(slow, workspace=workspace)) for _ in range(calls)
    ]
    await asyncio.sleep(0.02)
    return tasks


async def test_places_show_who_holds_them_and_never_a_key_or_full_url(state):
    tasks = await _hold(state, "alpha", 3)
    tasks += await _hold(state, "beta", 2)
    body = provider_places(state)
    assert KEY not in str(body) and "/v1" not in str(body)
    assert body["sharing_available"] is True

    jobs = {job["slot"]: job for job in body["jobs"]}
    job = jobs["extraction"]
    assert job["shared"] is True and job["paused"] is False
    flat, paid = job["members"]
    assert (flat["name"], flat["host"], flat["model"]) == (
        "flat",
        "flat.example",
        "flat-model",
    )
    assert flat["in_flight"] == 1 and flat["limit"] == 1
    assert flat["holders"] == [{"workspace": "alpha", "places": 1}]
    assert paid["in_flight"] == 4 and paid["limit"] == 8
    assert paid["holders"] == [
        {"workspace": "alpha", "places": 2},
        {"workspace": "beta", "places": 2},
    ]
    assert job["waiting"] == 0
    assert job["workspaces"] == [
        {"workspace": "alpha", "running": 3, "waiting": 0},
        {"workspace": "beta", "running": 2, "waiting": 0},
    ]
    await asyncio.gather(*tasks)


async def test_a_job_on_one_provider_and_a_paused_job_are_told_apart(state):
    jobs = {job["slot"]: job for job in provider_places(state)["jobs"]}
    assert jobs["query"] == {
        "slot": "query",
        "shared": False,
        "configured": False,
        "paused": False,
        "single": {"model": "single-query", "host": "single.example"},
    }
    assert jobs["vision"]["shared"] is False
    assert jobs["vision"]["configured"] is True and jobs["vision"]["paused"] is True


def test_nothing_set_up_still_answers():
    body = provider_places(SimpleNamespace())
    assert body["sharing_available"] is False
    assert [job["shared"] for job in body["jobs"]] == [False, False, False]
    assert pool_queue_counts(SimpleNamespace()) == {}


async def test_heartbeat_counts_calls_that_go_through_a_pool(state):
    tasks = await _hold(state, "alpha", 4)
    tasks += await _hold(state, "gamma", 7)
    counts = pool_queue_counts(state)
    # A workspace may hold 4 places: alpha has 4, gamma 4 with 3 more waiting.
    assert counts["extract"]["running"] == 8
    assert counts["extract"]["queued"] == 3
    assert counts["extract"]["in_flight"] == 11

    state.workspace_manager = SimpleNamespace(
        loaded_instances=lambda: [FakeRag("alpha", 1, 0)]
    )
    heartbeat = _heartbeat(MemoryOpsStore(), app_state=state)
    queues = await heartbeat._queues()
    # One call running in alpha's own queue, plus the pool's eight.
    assert queues["queues"]["llm"]["running"] == 1 + 8
    assert queues["queues"]["llm"]["queued"] == 3
    assert queues["llm_roles"]["extract"]["running"] == 1 + 8
    top = {row["workspace"]: row for row in queues["top_instances"]}
    assert top["gamma"] == {"workspace": "gamma", "running": 4, "queued": 3}
    # Its own LLM and embedding queues (1 each) and 4 places in the pool.
    assert top["alpha"]["running"] == 2 + 4
    await asyncio.gather(*tasks)


def test_the_route_is_admin_only_and_answers(state):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from lightrag.api.dependencies import UserInfo, require_admin

    app = FastAPI()
    app.include_router(ops_routes.router)
    ops_routes.configure_ops(
        app, rag=SimpleNamespace(kv_storage="PGKVStorage"), workers=None, version="0295"
    )
    for name in ("llm_pools", "workspace_provider_store", "default_rag"):
        setattr(app.state, name, getattr(state, name))
    path = "/admin/ops/processing/providers"
    assert TestClient(app).get(path).status_code in (401, 403)

    app.dependency_overrides[require_admin] = lambda: UserInfo(
        username="alice", role="admin", workspace_id="alice", metadata={}
    )
    response = TestClient(app).get(path)
    assert response.status_code == 200, response.text
    data = response.json()
    assert KEY not in response.text
    assert [job["slot"] for job in data["jobs"]] == ["extraction", "query", "vision"]
    assert data["jobs"][0]["members"][1]["limit"] == 8
    assert "generated_at" in data
