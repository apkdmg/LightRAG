"""The server's live provider pools, built from the server default record.

A pool (``lightrag/llm_pool.py``) is shared by every workspace that has no
provider of its own for a slot. This module turns the stored pool settings
into running pools, keeps them in step when an admin changes the settings, and
knows how to make one attempt on each member.

One registry exists per server process. The pool's counters live in that
process, so pools stay off when the server runs more than one worker.

Fork-only and self-contained.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Awaitable, Callable, Optional

from lightrag.api.workspace_providers import (
    OVERRIDE_BINDING,
    SLOT_ROLES,
    PoolMemberSlot,
    SlotPoolConfig,
    WorkspaceProviderConfig,
)
from lightrag.constants import DEFAULT_LLM_TIMEOUT
from lightrag.llm_pool import PoolConfig, PoolMember, ProviderPool
from lightrag.utils import logger

EnvSettings = Callable[[str], dict[str, Any]]


def _role_timeout(env: dict[str, Any]) -> float:
    return float(env.get("timeout") or DEFAULT_LLM_TIMEOUT)


def _fingerprint(pool: Optional[SlotPoolConfig]) -> str:
    """Changes whenever anything about the pool's settings does, keys included."""
    if pool is None:
        return ""
    members = []
    for member in pool.members:
        key = member.api_key.get_secret_value() if member.api_key else ""
        members.append(
            {
                **member.model_dump(exclude={"api_key"}),
                "key": hashlib.sha256(key.encode("utf-8")).hexdigest(),
            }
        )
    return json.dumps({"enabled": pool.enabled, "members": members}, sort_keys=True)


def _member_function(
    member: PoolMemberSlot, options: dict[str, Any], timeout: float
) -> Callable[..., Awaitable[Any]]:
    """One attempt on an OpenAI-compatible member, with no retry of its own.

    The pool decides what happens after a failure, so both the binding's
    retries and the SDK's hidden ones are switched off here.
    """
    from tenacity import stop_after_attempt

    from lightrag.llm.openai import openai_complete_if_cache

    single_attempt = openai_complete_if_cache.retry_with(
        stop=stop_after_attempt(1), reraise=True
    )
    api_key = member.api_key.get_secret_value() if member.api_key else ""

    async def member_complete(
        prompt, system_prompt=None, history_messages=None, **kwargs
    ):
        kwargs["timeout"] = timeout
        if options:
            kwargs.update(options)
        client_configs = dict(kwargs.get("openai_client_configs") or {})
        client_configs["max_retries"] = 0
        kwargs["openai_client_configs"] = client_configs
        if member.stream:
            kwargs["stream"] = True
        result = await single_attempt(
            member.model,
            prompt,
            system_prompt=system_prompt,
            history_messages=history_messages or [],
            base_url=member.base_url,
            api_key=api_key,
            **kwargs,
        )
        if hasattr(result, "__aiter__"):
            # The place in the pool is held until the whole answer is in.
            result = "".join([piece async for piece in result])
        return result

    return member_complete


class SlotPool:
    """A slot's running pool, and how to call each of its members."""

    def __init__(self, slot: str, env_settings: EnvSettings, workspace_limit: int):
        self.slot = slot
        self._env_settings = env_settings
        self._workspace_limit = workspace_limit
        self._members: dict[str, PoolMemberSlot] = {}
        self._calls: dict[tuple[str, str], Callable[..., Awaitable[Any]]] = {}
        self.pool = ProviderPool(
            PoolConfig(members=(), workspace_limit=workspace_limit), name=slot
        )

    def _slot_timeout(self) -> float:
        return max(
            _role_timeout(self._env_settings(role)) for role in SLOT_ROLES[self.slot]
        )

    def configure(self, settings: SlotPoolConfig) -> None:
        role_timeout = self._slot_timeout()
        self._members = {m.name: m for m in settings.members}
        self._calls.clear()
        self.pool.reconfigure(
            PoolConfig(
                members=tuple(
                    PoolMember(
                        name=m.name,
                        billing=m.billing,
                        limit=m.limit,
                        enabled=m.is_usable(),
                        bulk_only=m.bulk_only,
                        wait_budget=m.wait_budget,
                        # One attempt is bounded as a call is today: twice the
                        # role's timeout, unless the member sets its own.
                        timeout=m.timeout or 2 * role_timeout,
                    )
                    for m in settings.members
                ),
                workspace_limit=self._workspace_limit,
            )
        )

    def member_call(
        self, role: str, member: PoolMember
    ) -> Callable[..., Awaitable[Any]]:
        key = (role, member.name)
        call = self._calls.get(key)
        if call is None:
            settings = self._members.get(member.name)
            if settings is None:
                # Removed by an admin between taking the place and calling.
                raise ConnectionError(f"Pool member '{member.name}' was removed")
            env = self._env_settings(role)
            # Options written for another binding don't apply here.
            options = (
                dict(env["provider_options"] or {})
                if env["binding"] == OVERRIDE_BINDING
                else {}
            )
            if settings.reasoning_effort:
                options["reasoning_effort"] = settings.reasoning_effort
            call = _member_function(
                settings, options, settings.timeout or _role_timeout(env)
            )
            self._calls[key] = call
        return call

    def member_details(self, member: PoolMember) -> dict[str, Any]:
        settings = self._members.get(member.name)
        if settings is None:
            return {}
        return {"model": settings.model, "host": settings.base_url}


class PoolRegistry:
    """Every slot's pool in this process."""

    def __init__(
        self,
        env_settings: EnvSettings,
        *,
        workspace_limit: int,
        refused: str = "",
    ):
        self._env_settings = env_settings
        self._workspace_limit = max(1, workspace_limit)
        # Why pools cannot run here at all; empty when they can.
        self.refused = refused
        self._pools: dict[str, SlotPool] = {}
        self._active: dict[str, bool] = {}
        self._fingerprints: dict[str, str] = {}

    def sync(self, system: Optional[WorkspaceProviderConfig]) -> None:
        """Bring the running pools in line with the stored settings.

        Cheap when nothing changed, so it can be called for every instance.
        """
        for slot in SLOT_ROLES:
            settings = system.pools.get(slot) if system is not None else None
            fingerprint = _fingerprint(settings)
            if self._fingerprints.get(slot) == fingerprint:
                continue
            self._fingerprints[slot] = fingerprint
            active = bool(settings and settings.is_active() and not self.refused)
            if settings is not None and settings.is_active() and self.refused:
                logger.warning(
                    f"Provider pool for '{slot}' is configured but not used: "
                    f"{self.refused}"
                )
            if not active:
                if self._active.get(slot):
                    logger.info(f"Provider pool for '{slot}' switched off")
                self._active[slot] = False
                continue
            try:
                pool = self._pools.get(slot)
                if pool is None:
                    pool = SlotPool(slot, self._env_settings, self._workspace_limit)
                pool.configure(settings)
                self._pools[slot] = pool
            except Exception as e:
                # A bad setting must leave the slot on its single provider.
                logger.error(f"Provider pool for '{slot}' could not be applied: {e}")
                self._active[slot] = False
                continue
            names = ", ".join(m.name for m in pool.pool.config.ordered())
            logger.info(f"Provider pool for '{slot}' is on: {names}")
            self._active[slot] = True

    def runner(self, slot: str) -> Optional[SlotPool]:
        """The slot's pool when it is on, else None (the single provider)."""
        return self._pools.get(slot) if self._active.get(slot) else None

    def snapshot(self) -> dict[str, Any]:
        """Live state of every pool that is on."""
        return {
            slot: pool.pool.snapshot()
            for slot, pool in self._pools.items()
            if self._active.get(slot)
        }


_registry: Optional[PoolRegistry] = None


def install_pool_registry(registry: Optional[PoolRegistry]) -> None:
    """Set (or clear) this process's registry. Called once at server start."""
    global _registry
    _registry = registry


def pool_registry() -> Optional[PoolRegistry]:
    return _registry
