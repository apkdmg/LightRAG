"""
Admin routes for the server default LLM / Vision-LLM provider.

The server default is what every workspace without its own provider uses. Admins
can set it per role group (see ``provider_routes.py`` for the groups) from the
WebUI, without access to the server's ``.env``, which stays as the fallback.

Changes apply with **no server restart** and without rebuilding any instance, so
running pipelines keep going. Saving also resumes ingestion that was paused
because the provider rejected the previous key.

This setting decides where document text is sent, so sign-ins only: API keys and
client-credentials tokens are refused, and every change is logged and emailed to
the admins.

Registered only when both multi-tenancy and ``ENABLE_WORKSPACE_PROVIDERS`` are
enabled. Fork-only and self-contained.
"""

import asyncio
import logging
import time
from collections import Counter
from datetime import datetime, timezone
from typing import Any, Literal, Optional

import httpx
from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from pydantic import BaseModel, Field, SecretStr

from lightrag.api.dependencies import UserInfo, require_admin
from lightrag.api.ops.audit import admin_audit
from lightrag.api.provider_alerts import _ROLE_SLOTS, email_system_provider_change
from lightrag.api.routers.provider_routes import (
    ProviderSlotInput,
    UpdateProviderConfigRequest,
    _get_store,
    _lift_provider_pause,
    _merge_slot,
    _normalize_reasoning,
    _validate_base_url,
)
from lightrag.api.startup_resume import MAX_CONCURRENT_RESUMES, _candidate_workspaces
from lightrag.api.workspace_deletion import persisted_workspaces
from lightrag.api.workspace_providers import (
    SLOT_ROLES,
    SYSTEM_RECORD_ID,
    PoolMemberSlot,
    ProviderSlot,
    SlotPoolConfig,
    WorkspaceProviderConfig,
    WorkspaceProviderError,
    WorkspaceProviderStore,
    _mask_key,
    masked_pool,
    reconcile_loaded_instances,
    resolve_server_slot_key,
    slot_effective_view,
)
from lightrag.exceptions import PipelineNotInitializedError
from lightrag.kg.shared_storage import get_namespace_data
from lightrag.pipeline import PROVIDER_PAUSE_KEY
from lightrag.usage import emit_event

logger = logging.getLogger("lightrag.api.system_provider_routes")

_TEST_TIMEOUT_SECONDS = 30.0
_TEST_MAX_TOKENS = 16
# An 8x8 white PNG, to check that a vision model accepts images.
_TEST_IMAGE = (
    "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAgAAAAICAIAAABLbSncAAAAFUlEQVR4"
    "nGP8//8/AzbAhFV00EoAAFbUAw037MyjAAAAAElFTkSuQmCC"
)

# Strong references so background emails are not garbage-collected mid-send.
_email_tasks: set[asyncio.Task] = set()
_resume_runs: set[asyncio.Task] = set()


class PoolMemberInput(BaseModel):
    """One member of a slot's provider pool, as submitted."""

    name: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9 _.\-]{0,63}$")
    billing: Literal["subscription", "payg"]
    base_url: str
    # Omit to keep the stored key, or to reuse the key in use for this base URL.
    api_key: Optional[str] = None
    model: str = Field(min_length=1, max_length=255)
    limit: int = Field(1, ge=1, le=1000)
    enabled: bool = True
    bulk_only: bool = False
    stream: bool = False
    wait_budget: float = Field(0.0, ge=0, le=86400)
    timeout: Optional[float] = Field(None, gt=0, le=7200)
    reasoning_effort: Optional[str] = None


class PoolInput(BaseModel):
    """A slot's whole pool. Replaces what is stored for the slot."""

    enabled: bool = True
    members: list[PoolMemberInput] = Field(max_length=16)


class PoolMemberPatch(BaseModel):
    """Changes to one member. Omitted fields are left as they are."""

    enabled: Optional[bool] = None
    billing: Optional[Literal["subscription", "payg"]] = None
    model: Optional[str] = Field(None, min_length=1, max_length=255)
    limit: Optional[int] = Field(None, ge=1, le=1000)
    bulk_only: Optional[bool] = None
    stream: Optional[bool] = None
    wait_budget: Optional[float] = Field(None, ge=0, le=86400)
    timeout: Optional[float] = Field(None, gt=0, le=7200)


class PoolSwitch(BaseModel):
    enabled: bool


class ProviderTestRequest(ProviderSlotInput):
    """A slot as it stands in the form, to test before saving."""

    slot: Literal["extraction", "query", "vision"]


async def require_signed_in_admin(
    user: UserInfo = Depends(require_admin),
) -> UserInfo:
    """Admin role, and a person signed in rather than a service account."""
    if user.metadata.get("auth_mode") in ("api_key", "client_credentials"):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="The server default can only be changed by a signed-in admin",
        )
    return user


def _build_slot(
    name: str,
    incoming: ProviderSlotInput,
    config: WorkspaceProviderConfig,
    env_settings,
) -> ProviderSlot:
    """Merge a submitted slot, reusing the key in use if the provider is the same."""
    existing = config.slot(name)
    base_url = incoming.base_url or existing.base_url
    if not base_url:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "base_url is required")
    _validate_base_url(base_url)
    key: Optional[SecretStr] = None
    if not incoming.api_key:
        key = resolve_server_slot_key(name, base_url, config, env_settings)
        if key is None:
            raise HTTPException(
                status.HTTP_400_BAD_REQUEST,
                f"This provider needs its own API key: no key is in use for {base_url}",
            )
    return _merge_slot(existing.model_copy(update={"api_key": key}), incoming)


def _provider_error_message(resp: httpx.Response, api_key: str) -> str:
    """The provider's own error text, shortened, and never containing the key."""
    try:
        data = resp.json()
        error = data.get("error") if isinstance(data, dict) else None
        message = error.get("message") if isinstance(error, dict) else error
        message = str(message or data)
    except ValueError:
        message = resp.text
    return message.replace(api_key, "***")[:300]


async def _test_provider(slot: ProviderSlot, vision: bool) -> dict[str, Any]:
    """Send a very short real completion, to prove the key and the model work.

    Listing ``/models`` can't tell whether this model exists or accepts images.
    A failure the provider may recover from can still be applied anyway; one
    that says this configuration is wrong can't.
    """
    api_key = slot.api_key.get_secret_value()
    prompt = "Reply with OK."
    content: Any = (
        [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": _TEST_IMAGE}},
        ]
        if vision
        else prompt
    )
    body: dict[str, Any] = {
        "model": slot.model,
        "messages": [{"role": "user", "content": content}],
        "max_tokens": _TEST_MAX_TOKENS,
    }
    if slot.reasoning_effort:
        body["reasoning_effort"] = slot.reasoning_effort
    url = slot.base_url.rstrip("/") + "/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}"}
    started = time.perf_counter()

    def result(
        outcome: str,
        message: str = "",
        status_code: Optional[int] = None,
        can_apply_anyway: bool = False,
    ) -> dict[str, Any]:
        return {
            "ok": outcome == "ok",
            "outcome": outcome,
            "status_code": status_code,
            "message": message,
            "latency_ms": int((time.perf_counter() - started) * 1000),
            "can_apply_anyway": can_apply_anyway,
        }

    try:
        async with httpx.AsyncClient(timeout=_TEST_TIMEOUT_SECONDS) as client:
            resp = await client.post(url, json=body, headers=headers)
            # Newer OpenAI models refuse max_tokens by name.
            if resp.status_code == 400 and "max_tokens" in resp.text:
                body["max_completion_tokens"] = body.pop("max_tokens")
                resp = await client.post(url, json=body, headers=headers)
    except httpx.HTTPError as e:
        return result(
            "unreachable", str(e).replace(api_key, "***")[:300], can_apply_anyway=True
        )

    code = resp.status_code
    if code in (401, 403):
        return result("invalid_key", _provider_error_message(resp, api_key), code)
    if code in (402, 412):
        return result("spend_limit", _provider_error_message(resp, api_key), code)
    if code in (400, 404, 422):
        return result("model_rejected", _provider_error_message(resp, api_key), code)
    if code != 200:
        return result(
            "provider_error",
            _provider_error_message(resp, api_key),
            code,
            can_apply_anyway=True,
        )
    # A wrong base URL can answer 200 with a web page; some routers put errors
    # in a 200 response.
    try:
        data = resp.json()
    except ValueError:
        data = None
    if not isinstance(data, dict) or not data.get("choices"):
        return result("model_rejected", _provider_error_message(resp, api_key), code)
    return result("ok", status_code=code)


async def _own_providers(store: WorkspaceProviderStore) -> dict[str, list[str]]:
    """Reads and decrypts a file per workspace, so it stays off the event loop."""
    return await asyncio.to_thread(store.workspaces_with_own_provider)


async def _paused_on_system_key(
    request: Request, own: dict[str, list[str]]
) -> list[dict[str, Any]]:
    """Workspaces whose ingestion is paused on a key the server default controls."""
    app_state = request.app.state
    try:
        workspaces = await _candidate_workspaces(
            app_state.default_rag, app_state.workspace_registry, True
        )
    except Exception as e:
        logger.warning(f"Could not list workspaces to check for pauses: {e}")
        return []
    own_sets = {slot: set(ids) for slot, ids in own.items()}
    paused: list[dict[str, Any]] = []
    for workspace in workspaces:
        try:
            pipeline_status = await get_namespace_data(
                "pipeline_status", workspace=workspace
            )
        except PipelineNotInitializedError:
            continue
        pause = pipeline_status.get(PROVIDER_PAUSE_KEY)
        if not pause:
            continue
        slot = _ROLE_SLOTS.get(pause.get("role"))
        if slot is None or workspace in own_sets[slot]:
            continue
        paused.append(
            {
                "workspace": workspace,
                "slot": slot,
                "kind": pause.get("kind"),
                "status_code": pause.get("status_code"),
                "since": pause.get("since"),
            }
        )
    return paused


def _pause_summary(paused: list[dict[str, Any]]) -> dict[str, Any]:
    """Counts rather than names, since an outage can pause thousands."""
    reasons = Counter((p["kind"], p["status_code"]) for p in paused)
    sinces = [p["since"] for p in paused if p["since"] is not None]
    return {
        "total": len(paused),
        "by_slot": {
            slot: sum(p["slot"] == slot for p in paused) for slot in SLOT_ROLES
        },
        "reasons": [
            {"kind": kind, "status_code": code, "count": count}
            for (kind, code), count in reasons.most_common()
        ],
        "since": min(sinces, default=None),
    }


async def _run_resumed_pipelines(app_state: Any, workspaces: list[str]) -> None:
    """Restart pipelines a few at a time, for the same reasons as at startup.

    Each run holds a slot until its workspace's queue is empty, so an outage
    ending can't send every waiting document to the provider at once.
    """
    manager = app_state.workspace_manager
    semaphore = asyncio.Semaphore(min(MAX_CONCURRENT_RESUMES, manager.max_instances))

    async def run(workspace: str) -> None:
        async with semaphore:
            try:
                # The unnamed default workspace only exists on the default instance.
                rag = (
                    await manager.get_lightrag_instance(workspace)
                    if workspace
                    else app_state.default_rag
                )
                await rag.apipeline_process_enqueue_documents()
            except Exception as e:
                logger.error(f"Could not resume ingestion for '{workspace}': {e}")

    await asyncio.gather(*(run(workspace) for workspace in workspaces))


async def _resume_paused(request: Request, slots: set[str]) -> int:
    """Lift pauses on these slots and restart their pipelines in the background.

    Returns how many workspaces were resumed, without waiting for their pipelines.
    """
    store: WorkspaceProviderStore = request.app.state.workspace_provider_store
    lifted = [
        pause["workspace"]
        for pause in await _paused_on_system_key(request, await _own_providers(store))
        if pause["slot"] in slots and await _lift_provider_pause(pause["workspace"])
    ]
    if lifted:
        logger.info(f"Server default changed: resuming {len(lifted)} workspace(s)")
        task = asyncio.create_task(_run_resumed_pipelines(request.app.state, lifted))
        _resume_runs.add(task)
        task.add_done_callback(_resume_runs.discard)
    return len(lifted)


async def _view(request: Request) -> dict[str, Any]:
    """Everything the server default page shows. Never includes a full key."""
    app_state = request.app.state
    store: WorkspaceProviderStore = app_state.workspace_provider_store
    env_settings = app_state.env_role_llm_settings
    masked = store.get_masked(SYSTEM_RECORD_ID)
    for name, roles in SLOT_ROLES.items():
        role = roles[0]
        slot = masked[name]
        env = env_settings(role)
        env_preview = _mask_key(env["api_key"] or "")
        slot["effective"] = {
            **slot_effective_view(
                app_state.default_rag.get_llm_role_config(role), slot["active"]
            ),
            "source": "webui" if slot["active"] else "env",
            "api_key_preview": slot["api_key_preview"]
            if slot["active"]
            else env_preview,
        }
        slot["env"] = {
            "binding": env["binding"],
            "host": env["host"],
            "model": env["model"],
            "api_key_preview": env_preview,
        }

    if not store.has_secret():
        record_status = "no_secret"
    elif store.is_unreadable(SYSTEM_RECORD_ID):
        record_status = "unreadable"
    else:
        record_status = "ok"

    _, total = app_state.workspace_manager.list_workspaces(
        page=1, page_size=1, persisted=await persisted_workspaces(request.app)
    )
    own = await _own_providers(store)
    return {
        **masked,
        "status": record_status,
        "impact": {
            "total_workspaces": total,
            "own_provider_by_slot": {slot: len(ids) for slot, ids in own.items()},
            "own_provider_total": len({w for ids in own.values() for w in ids}),
        },
        "paused": _pause_summary(await _paused_on_system_key(request, own)),
    }


def _in_use(request: Request, role: str) -> dict[str, Optional[str]]:
    config = request.app.state.default_rag.get_llm_role_config(role)
    return {"host": config.get("host"), "model": config.get("model")}


def _record_change(
    actor: str,
    before: dict[str, dict[str, Optional[str]]],
    request: Request,
) -> None:
    """Log and email what changed. Called after the change has been applied."""
    changes = {
        slot: {"old": old, "new": _in_use(request, SLOT_ROLES[slot][0])}
        for slot, old in before.items()
    }
    changes = {s: c for s, c in changes.items() if c["old"] != c["new"]}
    for slot, change in changes.items():
        emit_event(
            "system_provider_change",
            slot=slot,
            by=actor,
            old_model=change["old"]["model"],
            new_model=change["new"]["model"],
        )
        logger.info(
            f"Server default for '{slot}' changed by '{actor}': "
            f"{change['old']} -> {change['new']}"
        )
    if changes:
        task = asyncio.create_task(email_system_provider_change(actor, changes))
        _email_tasks.add(task)
        task.add_done_callback(_email_tasks.discard)


def _require_slot(slot: str) -> None:
    if slot not in SLOT_ROLES:
        raise HTTPException(
            status.HTTP_400_BAD_REQUEST, f"slot must be one of {list(SLOT_ROLES)}"
        )


def _pool_member_key(
    slot: str,
    incoming: PoolMemberInput,
    config: WorkspaceProviderConfig,
    env_settings,
) -> SecretStr:
    """The key for a submitted member: the one given, or one already in use.

    A blank key is filled from the stored member of the same name, then from
    any pool member, slot or ``.env`` role on the same base URL. A key is never
    reused for a different base URL.
    """
    if incoming.api_key:
        return SecretStr(incoming.api_key)

    def same_host(url: Optional[str]) -> bool:
        return (url or "").rstrip("/") == incoming.base_url.rstrip("/")

    stored = [m for pool in config.pools.values() for m in pool.members]
    named = [
        m
        for m in config.pools.get(slot, SlotPoolConfig()).members
        if m.name == incoming.name
    ]
    for member in (*named, *stored):
        if same_host(member.base_url) and member.api_key:
            return member.api_key
    key = resolve_server_slot_key(slot, incoming.base_url, config, env_settings)
    if key is None:
        raise HTTPException(
            status.HTTP_400_BAD_REQUEST,
            f"Member '{incoming.name}' needs its own API key: no key is in use "
            f"for {incoming.base_url}",
        )
    return key


def _pool_summary(pool: Optional[SlotPoolConfig]) -> dict[str, Optional[str]]:
    """Where a pool sends text, for the change log and email. Never a key."""
    if pool is None or not pool.is_active():
        return {"host": "pool off", "model": None}
    members = [m for m in pool.members if m.is_usable()]
    return {
        "host": "; ".join(m.base_url for m in members),
        "model": "; ".join(m.model for m in members),
    }


def _pools_view(request: Request) -> dict[str, Any]:
    """Stored pool settings (no keys) with the live state of each pool."""
    app_state = request.app.state
    store: WorkspaceProviderStore = app_state.workspace_provider_store
    registry = getattr(app_state, "llm_pools", None)
    config = store.get(SYSTEM_RECORD_ID) or WorkspaceProviderConfig()
    live = registry.snapshot() if registry is not None else {}
    refused = registry.refused if registry is not None else "pools are not set up"
    return {
        "available": not refused,
        "reason": refused,
        "pools": {
            slot: {
                **masked_pool(config.pools.get(slot, SlotPoolConfig())),
                "running": slot in live,
                "live": live.get(slot),
            }
            for slot in SLOT_ROLES
        },
    }


async def _save_pools(
    request: Request,
    user: UserInfo,
    action: str,
    slot: str,
    change,
) -> dict[str, Any]:
    """Apply ``change`` to the stored pools, then to the running server.

    ``change`` receives the stored config and edits ``config.pools`` in place.
    """
    store = _get_store(request)
    if not store.has_secret():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Server is missing WORKSPACE_PROVIDER_SECRET; cannot store "
            "provider credentials securely.",
        )
    app_state = request.app.state
    # Audited by slot and counts only: never base URLs, models or keys.
    async with admin_audit(request, user, action, params={"slot": slot}) as audit:
        config = store.get(SYSTEM_RECORD_ID) or WorkspaceProviderConfig()
        before = _pool_summary(config.pools.get(slot))
        change(config)
        pool = config.pools.get(slot)
        config.updated_at = datetime.now(timezone.utc).isoformat()
        config.updated_by = user.username
        try:
            if config.is_empty():
                store.delete(SYSTEM_RECORD_ID, keep_pools=False)
            else:
                store.set(SYSTEM_RECORD_ID, config)
        except WorkspaceProviderError as e:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(e)
            )
        await reconcile_loaded_instances(
            app_state.default_rag,
            app_state.workspace_manager,
            store,
            app_state.env_role_llm_settings,
        )
        resumed = await _resume_paused(request, {slot})
        audit.result_params.update(
            resumed=resumed,
            enabled=bool(pool and pool.enabled),
            members=len(pool.members) if pool else 0,
        )
        after = _pool_summary(pool)
        if before != after:
            emit_event("system_pool_change", slot=slot, by=user.username)
            logger.info(
                f"Provider pool for '{slot}' changed by '{user.username}': "
                f"{before} -> {after}"
            )
            task = asyncio.create_task(
                email_system_provider_change(
                    user.username,
                    {f"{slot} (provider pool)": {"old": before, "new": after}},
                )
            )
            _email_tasks.add(task)
            task.add_done_callback(_email_tasks.discard)
        return {**_pools_view(request), "resumed": resumed}


def create_system_provider_routes() -> APIRouter:
    router = APIRouter(prefix="/admin/system-provider", tags=["providers"])

    @router.get("/pools")
    async def get_pools(
        request: Request, _: UserInfo = Depends(require_signed_in_admin)
    ):
        """Each slot's provider pool: its members and what they are doing now."""
        _get_store(request)
        return _pools_view(request)

    @router.put("/pools/{slot}")
    async def set_pool(
        request: Request,
        slot: str,
        body: PoolInput,
        user: UserInfo = Depends(require_signed_in_admin),
    ):
        """Replace a slot's pool and apply it now, with no restart."""
        _require_slot(slot)
        names = [m.name for m in body.members]
        if len(set(names)) != len(names):
            raise HTTPException(
                status.HTTP_400_BAD_REQUEST, "Member names must be unique"
            )
        for member in body.members:
            _validate_base_url(member.base_url)
        env_settings = request.app.state.env_role_llm_settings

        def change(config: WorkspaceProviderConfig) -> None:
            members = [
                PoolMemberSlot(
                    **m.model_dump(exclude={"api_key", "reasoning_effort"}),
                    api_key=_pool_member_key(slot, m, config, env_settings),
                    reasoning_effort=_normalize_reasoning(m.reasoning_effort),
                )
                for m in body.members
            ]
            config.pools[slot] = SlotPoolConfig(enabled=body.enabled, members=members)

        return await _save_pools(request, user, "system_pool_set", slot, change)

    @router.patch("/pools/{slot}")
    async def switch_pool(
        request: Request,
        slot: str,
        body: PoolSwitch,
        user: UserInfo = Depends(require_signed_in_admin),
    ):
        """Switch a slot's pool on or off, keeping its members."""
        _require_slot(slot)

        def change(config: WorkspaceProviderConfig) -> None:
            if slot not in config.pools:
                raise HTTPException(
                    status.HTTP_404_NOT_FOUND, f"No pool is set for '{slot}'"
                )
            config.pools[slot].enabled = body.enabled

        return await _save_pools(request, user, "system_pool_switch", slot, change)

    @router.patch("/pools/{slot}/members/{name}")
    async def update_pool_member(
        request: Request,
        slot: str,
        name: str,
        body: PoolMemberPatch,
        user: UserInfo = Depends(require_signed_in_admin),
    ):
        """Activate, deactivate or retune one member of a slot's pool."""
        _require_slot(slot)
        changes = body.model_dump(exclude_unset=True)

        def change(config: WorkspaceProviderConfig) -> None:
            pool = config.pools.get(slot)
            index = (
                next((i for i, m in enumerate(pool.members) if m.name == name), None)
                if pool
                else None
            )
            if index is None:
                raise HTTPException(
                    status.HTTP_404_NOT_FOUND,
                    f"No member '{name}' in the pool for '{slot}'",
                )
            pool.members[index] = pool.members[index].model_copy(update=changes)

        return await _save_pools(request, user, "system_pool_member", slot, change)

    @router.delete("/pools/{slot}")
    async def delete_pool(
        request: Request,
        slot: str,
        user: UserInfo = Depends(require_signed_in_admin),
    ):
        """Remove a slot's pool. The slot goes back to its single provider."""
        _require_slot(slot)

        def change(config: WorkspaceProviderConfig) -> None:
            config.pools.pop(slot, None)

        return await _save_pools(request, user, "system_pool_delete", slot, change)

    @router.get("")
    async def get_server_default(
        request: Request, _: UserInfo = Depends(require_signed_in_admin)
    ):
        """The server default, what's in use, and who a change would affect."""
        _get_store(request)
        return await _view(request)

    @router.get("/status")
    async def get_availability(
        request: Request, _: UserInfo = Depends(require_signed_in_admin)
    ):
        """Whether this feature is on. Cheap, unlike the full view."""
        _get_store(request)
        return {"available": True}

    @router.get("/own-providers")
    async def list_own_providers(
        request: Request,
        search: Optional[str] = None,
        page: int = Query(1, ge=1),
        page_size: int = Query(20, ge=1, le=100),
        _: UserInfo = Depends(require_signed_in_admin),
    ):
        """The workspaces a server default doesn't reach, one page at a time."""
        own = await _own_providers(_get_store(request))
        slots_by_workspace: dict[str, list[str]] = {}
        for slot, workspaces in own.items():
            for workspace in workspaces:
                slots_by_workspace.setdefault(workspace, []).append(slot)
        needle = (search or "").lower()
        matching = sorted(w for w in slots_by_workspace if needle in w.lower())
        start = (page - 1) * page_size
        return {
            "workspaces": [
                {"workspace_id": w, "slots": slots_by_workspace[w]}
                for w in matching[start : start + page_size]
            ],
            "total": len(matching),
            "page": page,
            "page_size": page_size,
        }

    @router.post("/test")
    async def test_server_default(
        request: Request,
        body: ProviderTestRequest,
        _: UserInfo = Depends(require_signed_in_admin),
    ):
        """Try a slot as it stands in the form. Saves nothing."""
        store = _get_store(request)
        config = store.get(SYSTEM_RECORD_ID) or WorkspaceProviderConfig()
        slot = _build_slot(
            body.slot, body, config, request.app.state.env_role_llm_settings
        )
        return await _test_provider(slot, vision=body.slot == "vision")

    @router.put("")
    async def update_server_default(
        request: Request,
        body: UpdateProviderConfigRequest,
        user: UserInfo = Depends(require_signed_in_admin),
    ):
        """Set the server default for the given slots, and apply it now."""
        store = _get_store(request)
        if not store.has_secret():
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Server is missing WORKSPACE_PROVIDER_SECRET; cannot store "
                "provider credentials securely.",
            )
        provided = {
            name: getattr(body, name)
            for name in SLOT_ROLES
            if getattr(body, name) is not None
        }
        if not provided:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Provide at least one of {list(SLOT_ROLES)}",
            )

        app_state = request.app.state
        env_settings = app_state.env_role_llm_settings
        # Audited by slot name only: never base URLs, models or keys.
        async with admin_audit(
            request,
            user,
            "system_provider_set",
            params={"slots": sorted(provided)},
        ) as audit:
            before = {name: _in_use(request, SLOT_ROLES[name][0]) for name in provided}
            config = store.get(SYSTEM_RECORD_ID) or WorkspaceProviderConfig()
            for name, incoming in provided.items():
                setattr(config, name, _build_slot(name, incoming, config, env_settings))
            config.updated_at = datetime.now(timezone.utc).isoformat()
            config.updated_by = user.username
            try:
                store.set(SYSTEM_RECORD_ID, config)
            except WorkspaceProviderError as e:
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(e)
                )

            await reconcile_loaded_instances(
                app_state.default_rag, app_state.workspace_manager, store, env_settings
            )
            resumed = await _resume_paused(request, set(provided))
            audit.result_params["resumed"] = resumed
            _record_change(user.username, before, request)
            return {**await _view(request), "resumed": resumed}

    @router.delete("")
    async def clear_server_default(
        request: Request,
        slot: str = "all",
        user: UserInfo = Depends(require_signed_in_admin),
    ):
        """Return a slot (or ``all``) to the ``.env`` configuration."""
        if slot != "all" and slot not in SLOT_ROLES:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"slot must be 'all' or one of {list(SLOT_ROLES)}",
            )
        store = _get_store(request)
        app_state = request.app.state
        slots = set(SLOT_ROLES) if slot == "all" else {slot}
        async with admin_audit(
            request,
            user,
            "system_provider_clear",
            params={"slots": sorted(slots)},
        ) as audit:
            before = {name: _in_use(request, SLOT_ROLES[name][0]) for name in slots}
            store.delete(SYSTEM_RECORD_ID, which=slot)
            await reconcile_loaded_instances(
                app_state.default_rag,
                app_state.workspace_manager,
                store,
                app_state.env_role_llm_settings,
            )
            resumed = await _resume_paused(request, slots)
            audit.result_params["resumed"] = resumed
            _record_change(user.username, before, request)
            return {**await _view(request), "resumed": resumed}

    return router
