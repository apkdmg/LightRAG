"""Offline tests for the provider pool as the server uses it.

Covers storing pool members, building the running pools, sending a real
instance's calls through them, what the usage record says, and the admin
routes. Providers are stand-ins with invented names.
"""
# ruff: noqa: F811  (fixtures imported from another test module)

from __future__ import annotations

import asyncio

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

import lightrag.api.llm_pools as llm_pools
from lightrag.api.llm_pools import PoolRegistry, install_pool_registry
from lightrag.api.workspace_providers import (
    SYSTEM_RECORD_ID,
    PoolMemberSlot,
    SlotPoolConfig,
    WorkspaceProviderConfig,
    apply_workspace_provider_overrides,
    reconcile_system_provider,
)
from lightrag.llm_pool import PoolExhaustedError
from lightrag.provider_rejection import classify_provider_rejection
from lightrag.usage import add_usage_sink, remove_usage_sink
from tests.test_system_provider import (  # noqa: F401
    ENV_HOST,
    ENV_KEY,
    UserInfo,
    _admin,
    _env,
    _FakeRag,
    _real_rag,
    _slot,
    app,
    get_current_user,
    store,
)

pytestmark = pytest.mark.offline

FLAT_HOST = "https://flat.example/v1"
PAID_HOST = "https://paid.example/v1"
FLAT_KEY = "sk-flat-secret-9999"
PAID_KEY = "sk-paid-secret-8888"


class StatusError(Exception):
    def __init__(self, status_code: int):
        super().__init__(f"Error code: {status_code}")
        self.status_code = status_code


def member(name, billing, host, key, model=None, **kw) -> PoolMemberSlot:
    return PoolMemberSlot(
        name=name,
        billing=billing,
        base_url=host,
        api_key=SecretStr(key),
        model=model or f"{name}-model",
        **kw,
    )


def flat(**kw) -> PoolMemberSlot:
    return member("flat", "subscription", FLAT_HOST, FLAT_KEY, **kw)


def slow(**kw) -> PoolMemberSlot:
    return member(
        "slow", "subscription", FLAT_HOST, FLAT_KEY, bulk_only=True, stream=True, **kw
    )


def paid(**kw) -> PoolMemberSlot:
    return member("paid", "payg", PAID_HOST, PAID_KEY, **kw)


def set_pool(store, *members, slot="extraction", enabled=True, **slots):
    store.set(
        SYSTEM_RECORD_ID,
        WorkspaceProviderConfig(
            pools={slot: SlotPoolConfig(enabled=enabled, members=list(members))},
            **slots,
        ),
    )


@pytest.fixture
def registry():
    registry = PoolRegistry(_env, workspace_limit=4)
    install_pool_registry(registry)
    yield registry
    install_pool_registry(None)


@pytest.fixture
def providers(monkeypatch):
    """Stand-in member functions: record who was called, fail on request."""

    class Providers:
        def __init__(self):
            self.calls: list[tuple[str, dict]] = []
            self.errors: dict[str, list[Exception]] = {}
            self.built: list[tuple[str, dict, float]] = []

        def fail(self, name, *errors):
            self.errors.setdefault(name, []).extend(errors)

    stand_in = Providers()

    def build(settings, options, timeout):
        stand_in.built.append((settings.name, dict(options), timeout))

        async def call(prompt, system_prompt=None, history_messages=None, **kwargs):
            stand_in.calls.append((settings.name, kwargs))
            queue = stand_in.errors.get(settings.name)
            if queue:
                raise queue.pop(0)
            tracker = kwargs.get("token_tracker")
            if tracker is not None:
                tracker.add_usage(
                    {"prompt_tokens": 10, "completion_tokens": 5, "cost": 0.25}
                )
            return f"answer from {settings.name}"

        return call

    monkeypatch.setattr(llm_pools, "_member_function", build)
    return stand_in


@pytest.fixture
def usage():
    records = []
    add_usage_sink(records.append)
    yield records
    remove_usage_sink(records.append)


# ------------------------------------------------------------------- storage


def test_pool_members_are_stored_with_encrypted_keys(store, tmp_path):
    set_pool(store, flat(limit=2, wait_budget=300), paid(limit=32))
    raw = next(tmp_path.rglob("*.json")).read_text(encoding="utf-8")
    assert FLAT_KEY not in raw and PAID_KEY not in raw

    pool = store.get(SYSTEM_RECORD_ID).pools["extraction"]
    assert pool.is_active()
    assert [m.name for m in pool.members] == ["flat", "paid"]
    assert pool.members[0].api_key.get_secret_value() == FLAT_KEY
    assert pool.members[0].wait_budget == 300 and pool.members[1].limit == 32


def test_returning_slots_to_env_keeps_the_pool(store):
    set_pool(store, flat(), paid(), query=_slot())
    store.delete(SYSTEM_RECORD_ID)
    config = store.get(SYSTEM_RECORD_ID)
    assert not config.query.is_active()
    assert config.pools["extraction"].is_active()

    set_pool(store, flat(), paid(), query=_slot())
    store.delete(SYSTEM_RECORD_ID, which="query")
    assert store.get(SYSTEM_RECORD_ID).pools["extraction"].is_active()


def test_a_record_without_pools_reads_as_before(store):
    store.set(SYSTEM_RECORD_ID, WorkspaceProviderConfig(query=_slot()))
    assert store.get(SYSTEM_RECORD_ID).pools == {}
    store.delete(SYSTEM_RECORD_ID)
    assert store.get(SYSTEM_RECORD_ID) is None


# ------------------------------------------------------------------ registry


def test_registry_builds_keeps_and_switches_off_a_pool(store, registry):
    assert registry.runner("extraction") is None
    set_pool(store, flat(limit=2), paid())
    registry.sync(store.get(SYSTEM_RECORD_ID))
    runner = registry.runner("extraction")
    assert [m.name for m in runner.pool.config.ordered()] == ["flat", "paid"]
    assert registry.runner("query") is None

    # A change reconfigures the same pool; calls in flight are not orphaned.
    set_pool(store, flat(limit=5), paid(enabled=False))
    registry.sync(store.get(SYSTEM_RECORD_ID))
    assert registry.runner("extraction") is runner
    assert [m.name for m in runner.pool.config.ordered()] == ["flat"]
    assert runner.pool.config.members[0].limit == 5

    set_pool(store, flat(), paid(), enabled=False)
    registry.sync(store.get(SYSTEM_RECORD_ID))
    assert registry.runner("extraction") is None
    assert registry.snapshot() == {}


def test_a_pool_is_refused_when_the_server_has_several_workers(store):
    registry = PoolRegistry(_env, workspace_limit=4, refused="2 workers")
    set_pool(store, flat(), paid())
    registry.sync(store.get(SYSTEM_RECORD_ID))
    assert registry.runner("extraction") is None


def test_a_member_without_a_key_is_not_used(store, registry):
    keyless = PoolMemberSlot(
        name="keyless", billing="subscription", base_url=FLAT_HOST, model="m"
    )
    set_pool(store, keyless, paid())
    registry.sync(store.get(SYSTEM_RECORD_ID))
    ordered = registry.runner("extraction").pool.config.ordered()
    assert [m.name for m in ordered] == ["paid"]


# ------------------------------------------------- a real instance's calls


async def test_pooled_calls_go_to_the_subscription_and_keep_the_cache_identity(
    tmp_path, store, registry, providers, usage
):
    rag = _real_rag(tmp_path)
    reconcile_system_provider(rag, "real", store, _env)  # on .env, no pool yet
    identity = rag._build_global_config()["llm_cache_identities"]["extract"]
    set_pool(store, paid(), flat())

    changed = reconcile_system_provider(rag, "real", store, _env)
    assert {"extract", "keyword"} <= set(changed)
    assert await rag.role_llm_funcs["extract"]("p") == "answer from flat"
    assert await rag.role_llm_funcs["keyword"]("p") == "answer from flat"
    assert await rag.role_llm_funcs["query"]("p") != "answer from flat"

    # The role's cache identity does not depend on the member that answers.
    after = rag._build_global_config()["llm_cache_identities"]["extract"]
    assert after == identity
    # Queue controls of the per-role queue never reach a member.
    await rag.role_llm_funcs["extract"]("p", _priority=5, _timeout=1)
    assert "_priority" not in providers.calls[-1][1]
    await rag.wait_for_retired_llm_queues()


async def test_usage_names_the_member_that_answered(
    tmp_path, store, registry, providers, usage
):
    rag = _real_rag(tmp_path)
    set_pool(store, flat(), paid())
    reconcile_system_provider(rag, "real", store, _env)

    await rag.role_llm_funcs["extract"]("p")
    record = usage[-1]
    assert (record.model, record.host) == ("flat-model", FLAT_HOST)
    assert record.cost == 0.0  # flat rate: nothing extra per call
    assert record.status == "ok" and record.prompt_tokens == 10

    providers.fail("flat", StatusError(429))
    await rag.role_llm_funcs["extract"]("p")
    record = usage[-1]
    assert (record.model, record.host) == ("paid-model", PAID_HOST)
    assert record.cost == 0.25
    assert record.status == "ok"
    await rag.wait_for_retired_llm_queues()


async def test_every_member_refusing_still_pauses_like_a_single_provider(
    tmp_path, store, registry, providers, usage
):
    rag = _real_rag(tmp_path)
    set_pool(store, flat(), paid())
    reconcile_system_provider(rag, "real", store, _env)
    providers.fail("flat", StatusError(402))
    providers.fail("paid", StatusError(402))
    with pytest.raises(PoolExhaustedError) as caught:
        await rag.role_llm_funcs["extract"]("p")
    assert classify_provider_rejection(caught.value).kind == "budget_exhausted"
    assert usage[-1].status == "error"
    await rag.wait_for_retired_llm_queues()


async def test_switching_the_pool_off_returns_the_role_to_its_own_queue(
    tmp_path, store, registry, providers
):
    rag = _real_rag(tmp_path)
    set_pool(store, flat(), paid())
    reconcile_system_provider(rag, "real", store, _env)
    assert rag._role_llm_states["extract"].pool is not None

    set_pool(store, flat(), paid(), enabled=False)
    assert "extract" in reconcile_system_provider(rag, "real", store, _env)
    assert rag._role_llm_states["extract"].pool is None
    assert await rag.role_llm_funcs["extract"]("p") != "answer from flat"
    assert (await rag.get_llm_queue_status())["extract"]["available"] is True
    # Nothing to do the second time.
    assert reconcile_system_provider(rag, "real", store, _env) == []
    await rag.wait_for_retired_llm_queues()


async def test_a_workspace_with_its_own_provider_is_never_pooled(
    tmp_path, store, registry, providers
):
    rag = _real_rag(tmp_path)
    set_pool(store, flat(), paid())
    store.set("real", WorkspaceProviderConfig(extraction=_slot(model="own-model")))
    reconcile_system_provider(rag, "real", store, _env)
    await apply_workspace_provider_overrides(rag, "real", store)
    assert rag._role_llm_states["extract"].pool is None
    assert await rag.role_llm_funcs["extract"]("p") == (
        "https://new.example/v1 own-model"
    )
    assert providers.calls == []
    await rag.wait_for_retired_llm_queues()


async def test_members_are_built_with_the_roles_options_and_timeouts(
    tmp_path, store, registry, providers
):
    rag = _real_rag(tmp_path)
    set_pool(store, flat(reasoning_effort="low"), slow(timeout=900), paid())
    reconcile_system_provider(rag, "real", store, _env)
    pool = registry.runner("extraction").pool
    timeouts = {m.name: m.timeout for m in pool.config.members}
    assert timeouts == {"flat": 360, "slow": 900, "paid": 360}
    assert [m.name for m in pool.config.ordered()] == ["flat", "slow", "paid"]

    await rag.role_llm_funcs["extract"]("p")
    name, options, timeout = providers.built[0]
    assert name == "flat" and timeout == 180
    assert options == {"temperature": 0.0, "reasoning_effort": "low"}
    await rag.wait_for_retired_llm_queues()


# ------------------------------------------------------ one attempt, no retry


async def test_a_member_call_is_a_single_attempt_and_joins_a_stream(monkeypatch):
    import lightrag.llm.openai as openai_binding

    seen = {}

    class FakeBinding:
        @staticmethod
        def retry_with(**retry):
            seen["retry"] = retry

            async def one(model, prompt, **kwargs):
                seen["kwargs"] = kwargs
                seen["model"] = model
                if not kwargs.get("stream"):
                    return "whole"

                async def pieces():
                    for piece in ("a", "b", "c"):
                        yield piece

                return pieces()

            return one

    monkeypatch.setattr(openai_binding, "openai_complete_if_cache", FakeBinding)
    plain = llm_pools._member_function(flat(), {"temperature": 0.0}, 180)
    assert await plain("p") == "whole"
    assert seen["retry"]["reraise"] is True
    assert seen["retry"]["stop"].max_attempt_number == 1
    assert seen["kwargs"]["openai_client_configs"] == {"max_retries": 0}
    assert seen["kwargs"]["timeout"] == 180 and seen["kwargs"]["temperature"] == 0.0
    assert seen["kwargs"]["api_key"] == FLAT_KEY
    assert seen["kwargs"]["base_url"] == FLAT_HOST and seen["model"] == "flat-model"

    streamed = llm_pools._member_function(slow(), {}, 900)
    assert await streamed("p") == "abc"
    assert seen["kwargs"]["stream"] is True


async def test_the_real_binding_makes_one_request_when_rejected(monkeypatch):
    import httpx
    import openai

    import lightrag.llm.openai as openai_binding

    requests = []
    configs = []

    class Completions:
        async def create(self, **kwargs):
            requests.append(kwargs)
            raise openai.RateLimitError(
                "Error code: 429",
                response=httpx.Response(429, request=httpx.Request("POST", FLAT_HOST)),
                body={"error": "Too many concurrent requests"},
            )

    class Client:
        chat = type("Chat", (), {"completions": Completions()})()

        async def close(self):
            pass

    def make_client(**kwargs):
        configs.append(kwargs.get("client_configs"))
        return Client()

    monkeypatch.setattr(openai_binding, "create_openai_async_client", make_client)
    call = llm_pools._member_function(flat(), {}, 180)
    with pytest.raises(openai.RateLimitError):
        await call("p")
    assert len(requests) == 1
    assert configs == [{"max_retries": 0}]


# --------------------------------------------------------------- admin routes


@pytest.fixture
def pool_app(app, registry):  # noqa: F811
    app.state.llm_pools = registry
    return app


def _member_body(name="flat", billing="subscription", host=FLAT_HOST, **kw):
    return {
        "name": name,
        "billing": billing,
        "base_url": host,
        "model": f"{name}-model",
        **kw,
    }


def _put(pool_app, *members, slot="extraction", enabled=True):
    return TestClient(pool_app).put(
        f"/admin/system-provider/pools/{slot}",
        json={"enabled": enabled, "members": list(members)},
    )


@pytest.mark.parametrize(
    "user",
    [UserInfo("bob", "user", "bob", {}), _admin(auth_mode="api_key")],
    ids=["not-admin", "api-key"],
)
@pytest.mark.parametrize(
    "method,path",
    [
        ("GET", "/pools"),
        ("PUT", "/pools/extraction"),
        ("PATCH", "/pools/extraction"),
        ("PATCH", "/pools/extraction/members/flat"),
        ("DELETE", "/pools/extraction"),
    ],
)
def test_only_signed_in_admins_can_use_the_pool_routes(pool_app, user, method, path):
    pool_app.dependency_overrides[get_current_user] = lambda: user
    response = TestClient(pool_app).request(
        method, f"/admin/system-provider{path}", json={"enabled": True, "members": []}
    )
    assert response.status_code == 403


def test_setting_a_pool_applies_it_now_and_never_returns_a_key(pool_app, store):
    response = _put(
        pool_app,
        _member_body(api_key=FLAT_KEY, limit=2, wait_budget=300),
        # No key given: the key already in use for this base URL is reused.
        _member_body("paid", "payg", ENV_HOST, limit=32),
    )
    assert response.status_code == 200, response.text
    assert FLAT_KEY not in response.text and ENV_KEY not in response.text
    data = response.json()
    assert data["available"] is True
    pool = data["pools"]["extraction"]
    assert pool["enabled"] and pool["running"]
    assert [m["name"] for m in pool["members"]] == ["flat", "paid"]
    assert pool["members"][0]["api_key_preview"] == "...9999"
    assert [m["name"] for m in pool["live"]["members"]] == ["flat", "paid"]

    stored = store.get(SYSTEM_RECORD_ID).pools["extraction"]
    assert stored.members[1].api_key.get_secret_value() == ENV_KEY
    # Loaded instances are on the pool already.
    assert pool_app.state.loaded_rag.pools["extract"] is not None
    assert pool_app.state.loaded_rag.pools.get("query") is None
    assert pool_app.state.emails and FLAT_KEY not in str(pool_app.state.emails)


def test_a_member_on_a_new_host_needs_its_own_key(pool_app, store):
    response = _put(pool_app, _member_body(host="https://elsewhere.example/v1"))
    assert response.status_code == 400
    assert "needs its own API key" in response.json()["detail"]
    assert store.get(SYSTEM_RECORD_ID) is None


def test_invalid_pool_settings_are_refused(pool_app):
    assert _put(pool_app, _member_body(api_key="k"), slot="nope").status_code == 400
    twice = _put(pool_app, _member_body(api_key="k"), _member_body(api_key="k"))
    assert twice.status_code == 400
    assert _put(pool_app, _member_body(api_key="k", limit=0)).status_code == 422
    assert _put(pool_app, _member_body(billing="free", api_key="k")).status_code == 422
    bad_url = _put(pool_app, _member_body(host="ftp://x", api_key="k"))
    assert bad_url.status_code == 400


def test_an_admin_can_deactivate_and_retune_a_member_live(pool_app, registry):
    _put(
        pool_app, _member_body(api_key=FLAT_KEY), _member_body("paid", "payg", ENV_HOST)
    )
    client = TestClient(pool_app)

    off = client.patch(
        "/admin/system-provider/pools/extraction/members/flat",
        json={"enabled": False},
    )
    assert off.status_code == 200, off.text
    ordered = registry.runner("extraction").pool.config.ordered()
    assert [m.name for m in ordered] == ["paid"]

    tuned = client.patch(
        "/admin/system-provider/pools/extraction/members/flat",
        json={"enabled": True, "limit": 4, "wait_budget": 120},
    )
    members = tuned.json()["pools"]["extraction"]["live"]["members"]
    assert (members[0]["limit"], members[0]["wait_budget"]) == (4, 120)
    # The key was kept through both changes.
    assert tuned.json()["pools"]["extraction"]["members"][0]["api_key_set"] is True

    missing = client.patch(
        "/admin/system-provider/pools/extraction/members/ghost", json={"limit": 2}
    )
    assert missing.status_code == 404


def test_the_pool_can_be_switched_off_and_removed(pool_app, registry, store):
    _put(pool_app, _member_body(api_key=FLAT_KEY))
    client = TestClient(pool_app)

    off = client.patch(
        "/admin/system-provider/pools/extraction", json={"enabled": False}
    )
    assert off.json()["pools"]["extraction"]["running"] is False
    assert registry.runner("extraction") is None
    assert pool_app.state.loaded_rag.pools["extract"] is None
    assert len(store.get(SYSTEM_RECORD_ID).pools["extraction"].members) == 1

    on = client.patch("/admin/system-provider/pools/extraction", json={"enabled": True})
    assert on.json()["pools"]["extraction"]["running"] is True

    gone = client.delete("/admin/system-provider/pools/extraction")
    assert gone.json()["pools"]["extraction"]["members"] == []
    assert store.get(SYSTEM_RECORD_ID) is None
    assert (
        client.patch(
            "/admin/system-provider/pools/extraction", json={"enabled": True}
        ).status_code
        == 404
    )


def test_the_view_says_why_pools_cannot_run(pool_app):
    pool_app.state.llm_pools = PoolRegistry(
        _env, workspace_limit=4, refused="2 workers"
    )
    data = TestClient(pool_app).get("/admin/system-provider/pools").json()
    assert data["available"] is False and data["reason"] == "2 workers"


# ------------------------------------------------- calls that hold a lock


async def test_holding_a_keyed_lock_is_visible_to_the_task_that_holds_it(tmp_path):
    from lightrag.kg.shared_storage import (
        get_storage_keyed_lock,
        holding_storage_lock,
        initialize_share_data,
    )

    initialize_share_data()
    assert holding_storage_lock() is False
    outside = asyncio.create_task(asyncio.sleep(0, result=None))
    async with get_storage_keyed_lock(["a"], namespace="pooltest"):
        assert holding_storage_lock() is True
        async with get_storage_keyed_lock(["b"], namespace="pooltest"):
            assert holding_storage_lock() is True
        assert holding_storage_lock() is True

        async def other_task():
            return holding_storage_lock()

        # Work started on the holder's behalf counts as holding it too.
        assert await asyncio.create_task(other_task()) is True
    assert holding_storage_lock() is False
    await outside
    with pytest.raises(RuntimeError):
        async with get_storage_keyed_lock(["c"], namespace="pooltest"):
            raise RuntimeError("released on error")
    assert holding_storage_lock() is False


async def test_calls_holding_an_entity_lock_never_queue_in_a_real_pipeline(tmp_path):
    """Summaries during merging hold the entity's lock; extraction does not."""
    import numpy as np

    from lightrag import LightRAG
    from lightrag.kg.shared_storage import holding_storage_lock
    from lightrag.llm_pool import (
        PAYG,
        SUBSCRIPTION,
        PoolConfig,
        PoolMember,
        ProviderPool,
    )
    from lightrag.utils import EmbeddingFunc, Tokenizer

    delimiter = "<|#|>"
    calls: list[tuple[bool, bool, str, float]] = []

    class Runner:
        def __init__(self):
            self.pool = ProviderPool(
                PoolConfig(
                    members=(
                        PoolMember("flat", SUBSCRIPTION, limit=1, wait_budget=60),
                        PoolMember("paid", PAYG, limit=32),
                    )
                )
            )
            self.pool._states["flat"].call_seconds = 0.02
            real_run = self.pool.run

            async def run(call, *, workspace="", interactive=False):
                locked = holding_storage_lock()
                result = await real_run(
                    call, workspace=workspace, interactive=interactive
                )
                calls.append(
                    (locked, interactive, result.member.name, result.queue_seconds)
                )
                return result

            self.pool.run = run

        def member_details(self, member):
            return {"model": member.name, "host": "local"}

        def member_call(self, role, member):
            async def call(prompt, system_prompt=None, history_messages=None, **kw):
                await asyncio.sleep(0.02)
                if holding_storage_lock():
                    return "One merged description."
                n = len(calls)
                return (
                    f"entity{delimiter}Central Office{delimiter}organization"
                    f"{delimiter}Central Office handles matter {n}.\n"
                    f"entity{delimiter}Person {n}{delimiter}person"
                    f"{delimiter}Person {n} works with the office.\n<|COMPLETE|>"
                )

            return call

    class _Tokenizer:
        def encode(self, content):
            return [ord(ch) for ch in content]

        def decode(self, tokens):
            return "".join(chr(t) for t in tokens)

    async def embed(texts):
        return np.ones((len(texts), 8))

    async def unused(*args, **kwargs):
        return "unused"

    rag = LightRAG(
        working_dir=str(tmp_path / "locks"),
        workspace="lockcheck",
        llm_model_func=unused,
        embedding_func=EmbeddingFunc(embedding_dim=8, max_token_size=8192, func=embed),
        tokenizer=Tokenizer("mock", _Tokenizer()),
        chunking_func=lambda tok, content, *a, **k: [
            {"tokens": 1, "content": content, "chunk_order_index": 0}
        ],
        max_parallel_insert=4,
        enable_llm_cache_for_entity_extract=False,
        force_llm_summary_on_merge=3,
        entity_extract_max_gleaning=0,
    )
    await rag.initialize_storages()
    try:
        rag.set_role_llm_pool("extract", Runner())
        await rag.ainsert([f"Document {i}: the Central Office met." for i in range(6)])
        counts = await rag.doc_status.get_status_counts()
        assert counts["processed"] == 6 and counts["failed"] == 0
    finally:
        await rag.finalize_storages()

    locked = [c for c in calls if c[0]]
    free = [c for c in calls if not c[0]]
    assert locked and free
    # Holding a lock means the pool is told not to queue, and it does not.
    assert all(interactive for _, interactive, _, _ in locked)
    assert all(queued < 0.01 for _, _, _, queued in locked)
    # Extraction holds no lock: it queues for the subscription and gets it.
    assert not any(interactive for _, interactive, _, _ in free)
    assert {member for _, _, member, _ in free} == {"flat"}
