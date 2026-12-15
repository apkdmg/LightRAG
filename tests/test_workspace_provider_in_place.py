"""A workspace's own provider is switched in place, never by rebuilding it.

Saving or clearing an own provider used to drop and rebuild the workspace's
instance. Done while that workspace was ingesting, it closed the storages
under the run and left the workspace marked busy with nothing running, until
the server restarted. These tests hold the fix: the roles are swapped on the
live instance and a run in progress finishes.
"""
# ruff: noqa: F811  (fixtures imported from another test module)

from __future__ import annotations

import asyncio
import importlib
import sys
from types import SimpleNamespace
from uuid import uuid4

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from lightrag import LightRAG
from lightrag.api.llm_pools import PoolRegistry, install_pool_registry
from lightrag.api.workspace_providers import (
    SYSTEM_RECORD_ID,
    PoolMemberSlot,
    SlotPoolConfig,
    WorkspaceProviderConfig,
    refresh_workspace_providers,
)
from lightrag.base import DocStatus
from lightrag.kg.shared_storage import get_namespace_data
from lightrag.usage import add_usage_sink, remove_usage_sink
from lightrag.utils import EmbeddingFunc, Tokenizer
from tests.test_system_provider import (  # noqa: F401
    ENV_HOST,
    _env,
    _real_rag,
    _slot,
    store,
)

_original_argv = sys.argv[:]
sys.argv = [sys.argv[0]]
provider_routes = importlib.import_module("lightrag.api.routers.provider_routes")
_dependencies = importlib.import_module("lightrag.api.dependencies")
sys.argv = _original_argv

pytestmark = pytest.mark.offline

OWN_HOST = "https://own.example/v1"


def _own(**kw):
    return _slot(host=OWN_HOST, key="sk-own-1234", model="own-model", **kw)


def _where(rag, role: str) -> tuple:
    config = rag.get_llm_role_config(role)
    return (config.get("host"), config.get("model"))


# ----------------------------------------------------------- switching roles


async def test_saving_an_own_provider_switches_the_role_in_place(tmp_path, store):
    rag = _real_rag(tmp_path)
    reconcile = refresh_workspace_providers
    store.set("real", WorkspaceProviderConfig(query=_own()))

    assert sorted(reconcile(rag, "real", store, _env)) == [
        "extract",
        "keyword",
        "query",
        "vlm",
    ]
    assert _where(rag, "query") == (OWN_HOST, "own-model")
    assert await rag.role_llm_funcs["query"]("q") == f"{OWN_HOST} own-model"
    # The other roles went to the server's settings, not the owner's.
    assert _where(rag, "extract")[0] == ENV_HOST

    # Nothing changed, so nothing is rebuilt the second time.
    wrapper = rag._role_llm_states["query"].wrapped
    assert reconcile(rag, "real", store, _env) == []
    assert rag._role_llm_states["query"].wrapped is wrapper
    await rag.wait_for_retired_llm_queues()


async def test_usage_is_billed_to_the_right_side_after_each_change(tmp_path, store):
    records = []
    add_usage_sink(records.append)
    try:
        rag = _real_rag(tmp_path)
        store.set("real", WorkspaceProviderConfig(query=_own()))
        refresh_workspace_providers(rag, "real", store, _env)
        await rag.role_llm_funcs["query"]("q")
        assert (records[-1].billing, records[-1].model) == ("byo", "own-model")

        store.delete("real", which="query")
        assert "query" in refresh_workspace_providers(rag, "real", store, _env)
        await rag.role_llm_funcs["query"]("q")
        assert (records[-1].billing, records[-1].model) == ("system", "env-query")
        await rag.wait_for_retired_llm_queues()
    finally:
        remove_usage_sink(records.append)


async def test_clearing_an_own_provider_equal_to_the_default_fixes_the_label(
    tmp_path, store
):
    """The own provider and the server default can be the same endpoint."""
    records = []
    add_usage_sink(records.append)
    try:
        rag = _real_rag(tmp_path)
        same = _slot()  # the server default and the workspace's own, identical
        store.set(SYSTEM_RECORD_ID, WorkspaceProviderConfig(query=same))
        store.set("real", WorkspaceProviderConfig(query=same))
        refresh_workspace_providers(rag, "real", store, _env)
        await rag.role_llm_funcs["query"]("q")
        assert records[-1].billing == "byo"

        store.delete("real")
        refresh_workspace_providers(rag, "real", store, _env)
        await rag.role_llm_funcs["query"]("q")
        assert records[-1].billing == "system"
        await rag.wait_for_retired_llm_queues()
    finally:
        remove_usage_sink(records.append)


async def test_clearing_an_own_provider_joins_the_shared_pool(tmp_path, store):
    registry = PoolRegistry(_env, workspace_limit=4)
    install_pool_registry(registry)
    try:
        rag = _real_rag(tmp_path)
        member = PoolMemberSlot(
            name="paid",
            billing="payg",
            base_url="https://paid.example/v1",
            api_key=_slot().api_key,
            model="paid-model",
        )
        store.set(
            SYSTEM_RECORD_ID,
            WorkspaceProviderConfig(
                pools={"extraction": SlotPoolConfig(enabled=True, members=[member])}
            ),
        )
        store.set("real", WorkspaceProviderConfig(extraction=_own()))
        refresh_workspace_providers(rag, "real", store, _env)
        assert rag._role_llm_states["extract"].pool is None
        assert _where(rag, "extract") == (OWN_HOST, "own-model")

        store.delete("real")
        refresh_workspace_providers(rag, "real", store, _env)
        assert rag._role_llm_states["extract"].pool is not None
        assert rag._role_llm_states["keyword"].pool is not None
        await rag.wait_for_retired_llm_queues()
    finally:
        install_pool_registry(None)


# ------------------------------------------------------- a run in progress


class _Tokenizer:
    def encode(self, content: str) -> list[int]:
        return [ord(ch) for ch in content]

    def decode(self, tokens: list[int]) -> str:
        return "".join(chr(t) for t in tokens)


async def _embed(texts: list[str]) -> np.ndarray:
    return np.ones((len(texts), 8), dtype=float)


def _one_chunk(tokenizer, content, *_args, **_kwargs) -> list[dict]:
    return [{"tokens": 1, "content": content, "chunk_order_index": 0}]


async def _ingesting_rag(tmp_path, calls: list[str]) -> LightRAG:
    """A real instance whose LLM is slow enough to change providers mid-run."""

    def built(metadata):
        async def call(*args, **kwargs):
            calls.append(str(metadata.get("host")))
            await asyncio.sleep(0.05)
            return "ok"

        return call

    env = _env("extract")
    rag = LightRAG(
        working_dir=str(tmp_path / "midrun"),
        workspace=f"midrun_{uuid4().hex[:8]}",
        llm_model_func=built(env),
        embedding_func=EmbeddingFunc(embedding_dim=8, max_token_size=8192, func=_embed),
        tokenizer=Tokenizer("mock", _Tokenizer()),
        chunking_func=_one_chunk,
        max_parallel_insert=1,
        enable_llm_cache_for_entity_extract=False,
    )
    rag.register_role_llm_builder(lambda role, meta: (built(dict(meta)), None))
    await rag.initialize_storages()
    return rag


async def _statuses(rag) -> dict[str, int]:
    docs = await rag.doc_status.get_docs_by_statuses(list(DocStatus))
    counts: dict[str, int] = {}
    for doc in docs.values():
        key = str(getattr(doc.status, "value", doc.status))
        counts[key] = counts.get(key, 0) + 1
    return counts


@pytest.mark.parametrize("change", ["save", "clear"])
async def test_a_run_in_progress_finishes_when_the_provider_changes(
    tmp_path, store, change
):
    calls: list[str] = []
    rag = await _ingesting_rag(tmp_path, calls)
    workspace = rag.workspace
    if change == "clear":
        store.set(workspace, WorkspaceProviderConfig(extraction=_own()))
        refresh_workspace_providers(rag, workspace, store, _env)
    try:
        await rag.apipeline_enqueue_documents(
            [f"document number {i} about topic {i}" for i in range(8)],
            file_paths=[f"doc_{i}.txt" for i in range(8)],
        )
        run = asyncio.create_task(rag.apipeline_process_enqueue_documents())
        await asyncio.sleep(0.12)  # a few documents in
        status = await get_namespace_data("pipeline_status", workspace=workspace)
        assert status.get("busy") is True

        if change == "save":
            store.set(workspace, WorkspaceProviderConfig(extraction=_own()))
        else:
            store.delete(workspace)
        changed = refresh_workspace_providers(rag, workspace, store, _env)
        assert "extract" in changed

        await asyncio.wait_for(run, 20)
        assert await _statuses(rag) == {"processed": 8}
        assert status.get("busy") is False
        # Both providers were used: the run crossed the change and carried on.
        assert {ENV_HOST, OWN_HOST} <= set(calls)
        last = OWN_HOST if change == "save" else ENV_HOST
        assert calls[-1] == last
    finally:
        await rag.wait_for_retired_llm_queues()
        await rag.finalize_storages()


# ------------------------------------------------------------------ routes


class _Manager:
    """Stands in for the workspace manager: one loaded instance, or none."""

    def __init__(self, rag=None):
        self.rag = rag
        self.invalidated: list[str] = []

    def loaded_instance(self, workspace_id):
        return self.rag

    async def invalidate(self, workspace_id):
        self.invalidated.append(workspace_id)
        return True

    async def get_lightrag_instance(self, workspace_id):
        return self.rag


def _client(store, manager, workspace="real") -> TestClient:
    app = FastAPI()
    app.include_router(provider_routes.create_provider_routes())
    app.state.workspace_provider_store = store
    app.state.env_role_llm_settings = _env
    user = _dependencies.UserInfo(
        username="owner", role="user", workspace_id=workspace, metadata={}
    )
    app.dependency_overrides[_dependencies.get_current_user] = lambda: user
    app.dependency_overrides[_dependencies.get_current_workspace] = lambda: workspace
    app.dependency_overrides[_dependencies.get_workspace_manager] = lambda: manager
    for route in app.routes:
        for dep in getattr(route, "dependencies", []):
            app.dependency_overrides[dep.dependency] = lambda: None
    return TestClient(app)


def test_saving_and_clearing_through_the_routes_never_rebuilds(tmp_path, store):
    rag = _real_rag(tmp_path)
    manager = _Manager(rag)
    client = _client(store, manager)

    saved = client.put(
        "/workspace/provider-config",
        json={
            "query": {
                "base_url": OWN_HOST,
                "api_key": "sk-own-1234",
                "model": "own-model",
            }
        },
    )
    assert saved.status_code == 200, saved.text
    assert "sk-own-1234" not in saved.text
    assert _where(rag, "query") == (OWN_HOST, "own-model")

    cleared = client.delete("/workspace/provider-config", params={"slot": "query"})
    assert cleared.status_code == 200, cleared.text
    assert _where(rag, "query") == (ENV_HOST, "env-query")
    assert manager.invalidated == []


def test_a_workspace_that_is_not_loaded_needs_nothing(store):
    manager = _Manager(None)
    response = _client(store, manager).put(
        "/workspace/provider-config",
        json={
            "query": {
                "base_url": OWN_HOST,
                "api_key": "sk-own-1234",
                "model": "own-model",
            }
        },
    )
    assert response.status_code == 200
    assert store.get("real").query.model == "own-model"
    assert manager.invalidated == []


def test_a_failed_switch_falls_back_to_a_rebuild_only_when_idle(
    tmp_path, store, monkeypatch
):
    def boom(*args, **kwargs):
        raise RuntimeError("builder failed")

    monkeypatch.setattr(provider_routes, "refresh_workspace_providers", boom)
    body = {
        "query": {"base_url": OWN_HOST, "api_key": "sk-own-1234", "model": "own-model"}
    }

    async def busy(workspace):
        return True

    async def idle(workspace):
        return False

    manager = _Manager(SimpleNamespace())
    monkeypatch.setattr(provider_routes, "_pipeline_busy", busy)
    assert (
        _client(store, manager).put("/workspace/provider-config", json=body).status_code
        == 200
    )
    assert manager.invalidated == []  # never under a running pipeline

    monkeypatch.setattr(provider_routes, "_pipeline_busy", idle)
    assert (
        _client(store, manager).put("/workspace/provider-config", json=body).status_code
        == 200
    )
    assert manager.invalidated == ["real"]
