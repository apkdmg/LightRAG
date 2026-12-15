"""Provider places for the Operations console (Processing > Providers).

For each job this reports the providers that take its calls, how many places
on each are in use, which workspaces hold them and how many calls are waiting.
A job that shares providers (``lightrag/llm_pool.py``) reports the running
pool; a job on a single provider reports that provider, whose calls are queued
per workspace and counted by the Performance tab instead.

Read-only, from this process's memory and the stored settings. It never
returns a key or a full base URL.
"""

from __future__ import annotations

from typing import Any, Optional
from urllib.parse import urlparse

from lightrag.api.workspace_providers import SLOT_ROLES, SYSTEM_RECORD_ID

# The usage purpose (role) a slot's shared calls are counted under.
SLOT_PURPOSE = {slot: roles[0] for slot, roles in SLOT_ROLES.items()}


def _host(url: Optional[str]) -> str:
    if not url:
        return ""
    return urlparse(url).netloc or url


def provider_places(app_state: Any) -> dict[str, Any]:
    """The body of ``GET /admin/ops/processing/providers``."""
    registry = getattr(app_state, "llm_pools", None)
    store = getattr(app_state, "workspace_provider_store", None)
    rag = getattr(app_state, "default_rag", None)
    live = registry.snapshot() if registry is not None else {}
    system = None
    if store is not None:
        try:
            system = store.get(SYSTEM_RECORD_ID)
        except Exception:
            system = None

    jobs = []
    for slot in SLOT_ROLES:
        stored = system.pools.get(slot) if system is not None else None
        settings = {m.name: m for m in stored.members} if stored is not None else {}
        snapshot = live.get(slot)
        job: dict[str, Any] = {
            "slot": slot,
            "shared": snapshot is not None,
            "configured": bool(settings),
            "paused": bool(settings) and not stored.enabled,
        }
        if snapshot is not None:
            members = []
            for member in snapshot["members"]:
                setting = settings.get(member["name"])
                members.append(
                    {
                        **{
                            k: member[k]
                            for k in (
                                "name",
                                "billing",
                                "limit",
                                "enabled",
                                "bulk_only",
                                "in_flight",
                                "resting_seconds",
                                "resting_for",
                                "answered",
                                "rejected",
                                "failed",
                                "holders",
                                "holder_count",
                            )
                        },
                        "model": setting.model if setting else "",
                        "host": _host(setting.base_url) if setting else "",
                    }
                )
            job.update(
                members=members,
                waiting=snapshot["waiting"],
                waiting_interactive=snapshot["waiting_interactive"],
                workspace_limit=snapshot["workspace_limit"],
                workspaces=snapshot["workspaces"],
                workspace_count=snapshot["workspace_count"],
            )
        else:
            single: dict[str, Any] = {}
            if rag is not None:
                try:
                    config = rag.get_llm_role_config(SLOT_PURPOSE[slot])
                    single = {
                        "model": config.get("model") or "",
                        "host": _host(config.get("host")),
                    }
                except Exception:
                    single = {}
            job["single"] = single
        jobs.append(job)

    reason = registry.refused if registry is not None else "not_set_up"
    return {"sharing_available": not reason, "sharing_reason": reason, "jobs": jobs}


def pool_queue_counts(app_state_or_registry: Any) -> dict[str, dict[str, Any]]:
    """Running and waiting calls of each running pool, by usage purpose.

    Calls that go through a pool bypass the per-workspace queues the heartbeat
    sums, so it adds these to keep "running and queued" complete.
    """
    registry = getattr(app_state_or_registry, "llm_pools", app_state_or_registry)
    if registry is None or not hasattr(registry, "snapshot"):
        return {}
    out: dict[str, dict[str, Any]] = {}
    for slot, snapshot in registry.snapshot().items():
        running = sum(m["in_flight"] for m in snapshot["members"])
        out[SLOT_PURPOSE.get(slot, slot)] = {
            "running": running,
            # As the per-workspace queues count it: accepted and not finished.
            "in_flight": running + snapshot["waiting"],
            "queued": snapshot["waiting"],
            "workspaces": snapshot["workspaces"],
        }
    return out
