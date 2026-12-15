"""Admin-only API behind the Operations tab. Every route needs the admin role.

The router is always mounted, next to the Insights router. Routes report what
is available rather than failing when a feature cannot run (for example
without Postgres storage), and never instantiate a workspace or loop over the
shared pipeline state.

Conventions for every route here:

- ``Cache-Control: no-store`` on every response, errors included.
- Successful payloads carry ``generated_at`` (UTC, ISO 8601).
- Errors are ``{"detail": <code>, "request_id": <id>}``. An unexpected
  exception is logged with its traceback (redacted by the log handlers) and
  answered with ``internal_error``; its text never reaches the client.
"""

from __future__ import annotations

import asyncio
import logging
import os
import sys
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Optional

from fastapi import APIRouter, Body, Depends, Path, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from fastapi.routing import APIRoute
from pydantic import BaseModel, Field
from starlette.exceptions import HTTPException as StarletteHTTPException

from lightrag.api.dependencies import UserInfo, require_admin
from lightrag.api.ops import log_sink as ops_log_sink
from lightrag.api.ops import logs as ops_logs
from lightrag.api.ops import actions as ops_actions
from lightrag.api.ops import alerts as ops_alerts
from lightrag.api.ops import gpu as ops_gpu
from lightrag.api.ops import jsonl as ops_jsonl
from lightrag.api.ops import prom as ops_prom
from lightrag.api.ops.audit import (
    SearchAudit,
    audit_csv,
    audit_view,
    filters_digest,
    write_audit,
)
from lightrag.api.ops.auth import (
    is_operator,
    require_live_admin,
    require_operator,
    require_ops_client,
)
from lightrag.api.ops.health import dep_card
from lightrag.api.ops.providers import provider_places
from lightrag.api.ops.context import (
    REQUEST_ID_HEADER,
    current_request_id,
    new_request_id,
)
from lightrag.api.ops.service import (
    AUDIT_EVENT_KIND,
    DEFAULT_THRESHOLDS,
    EVENT_KINDS,
    RUN_EVENT_KIND,
    OpsBadRequest,
    OpsDataUnavailable,
    OpsNotFound,
    OpsService,
    SEARCH_MAX_LENGTH,
    validate_workspace,
)
from lightrag.api.ops.perf import PerfBadRequest
from lightrag.api.ops.probes import SMTP_TEST_INTERVAL_S, recheck_limit
from lightrag.api.ops.redact import redact, sanitize_config
from lightrag.api.ops.snapshot import NamespaceReader
from lightrag.api.ops.store import BACKLOG_STATUSES, AuditFilter, Page
from lightrag.kg import shared_storage

logger = logging.getLogger("lightrag.api.ops")

POSTGRES_KV_STORAGE = "PGKVStorage"
_WORKERS_LIVE_TTL_S = 10.0
DEFAULT_PAGE_SIZE = 50
MAX_PAGE_SIZE = 200
_DOC_STATUSES = (*BACKLOG_STATUSES, "processed", "preprocessed")

_STATUS_CODES = {
    400: "bad_request",
    401: "unauthorized",
    403: "forbidden",
    404: "not_found",
    405: "method_not_allowed",
    409: "conflict",
    422: "invalid_request",
    429: "rate_limited",
    500: "internal_error",
    503: "unavailable",
}


@dataclass(frozen=True)
class OpsServerInfo:
    """What the ops routes need from the server that mounted them."""

    rag: Any
    workers: Optional[int]
    version: str
    # Returns the server's status block (``/health`` configuration shape).
    status_provider: Optional[Callable[[], Any]] = None


def configure_ops(
    app: Any,
    *,
    rag: Any,
    workers: Optional[int],
    version: Any,
    status_provider: Optional[Callable[[], Any]] = None,
) -> None:
    """Record the server's own LightRAG instance and process settings."""
    app.state.ops_server = OpsServerInfo(
        rag=rag,
        workers=workers,
        version=str(version or ""),
        status_provider=status_provider,
    )


def _no_store(headers: Optional[dict[str, str]] = None) -> dict[str, str]:
    merged = dict(headers or {})
    merged["Cache-Control"] = "no-store"
    return merged


def _err(
    status_code: int, code: str, headers: Optional[dict[str, str]] = None
) -> JSONResponse:
    """The one error shape: ``{"detail": code, "request_id": id}``."""
    request_id = current_request_id()
    extra = dict(headers or {})
    if request_id is None:
        # Mounted without RequestIdMiddleware (tests, embedding apps): still
        # hand the caller a reference and echo it like the middleware would.
        request_id = new_request_id()
        extra[REQUEST_ID_HEADER] = request_id
    return JSONResponse(
        status_code=status_code,
        content={"detail": code, "request_id": request_id},
        headers=_no_store(extra),
    )


def _http_error_code(exc: StarletteHTTPException) -> str:
    # Details raised by our own dependencies are fixed strings; anything else
    # (lists, dicts) is replaced by a code for its status.
    if isinstance(exc.detail, str) and exc.detail:
        return exc.detail
    return _STATUS_CODES.get(exc.status_code, "error")


class OpsRoute(APIRoute):
    """Applies the error shape and ``no-store`` to a route, dependencies included."""

    def get_route_handler(self) -> Callable[[Request], Any]:
        original = super().get_route_handler()
        path = self.path

        async def handler(request: Request) -> Response:
            try:
                response = await original(request)
            except StarletteHTTPException as exc:
                return _err(
                    exc.status_code,
                    _http_error_code(exc),
                    headers=getattr(exc, "headers", None),
                )
            except RequestValidationError:
                return _err(422, "invalid_request")
            except Exception:
                logger.error(
                    "Operations console request failed on %s", path, exc_info=True
                )
                return _err(500, "internal_error")
            response.headers["Cache-Control"] = "no-store"
            return response

        return handler


router = APIRouter(
    prefix="/admin/ops",
    tags=["ops"],
    dependencies=[Depends(require_admin)],
    route_class=OpsRoute,
)


# Every POST: a live admin (not only the token's role) and the CSRF checks.
_POST_GUARDS = [Depends(require_live_admin), Depends(require_ops_client)]


def _generated_at() -> str:
    return datetime.now(timezone.utc).isoformat()


def _server_info(request: Request) -> Optional[OpsServerInfo]:
    return getattr(request.app.state, "ops_server", None)


def _data_rag(request: Request) -> Any:
    """The instance whose storages hold every workspace's rows.

    Multi-tenant servers keep it in ``app.state.default_rag``; a single-tenant
    server has only its own instance.
    """
    rag = getattr(request.app.state, "default_rag", None)
    if rag is not None:
        return rag
    info = _server_info(request)
    return info.rag if info is not None else None


def _kv_storage_name(rag: Any) -> Optional[str]:
    name = getattr(rag, "kv_storage", None) if rag is not None else None
    return name if isinstance(name, str) else None


def process_mode() -> str:
    """``gunicorn`` under the Gunicorn arbiter (any entry point), else ``uvicorn``."""
    if "LIGHTRAG_GUNICORN_MODE" in os.environ or "gunicorn.arbiter" in sys.modules:
        return "gunicorn"
    return "uvicorn"


def _expected_workers(mode: str, configured: Optional[int]) -> int:
    if mode != "gunicorn":
        return 1
    if isinstance(configured, int) and configured > 0:
        return configured
    try:
        return max(1, int(os.getenv("WORKERS", "1")))
    except ValueError:
        return 1


_workers_live_cache: dict[str, Any] = {"at": 0.0, "value": None}
_workers_live_lock = threading.Lock()


def _count_gunicorn_workers() -> Optional[int]:
    """Live children of this worker's Gunicorn master, counted by the OS.

    The master also owns the shared-state Manager process, which is not a
    worker; when its PID is not known the count is unknown rather than one
    too high (a dead worker would otherwise read as healthy). Host-local and
    cached briefly; the heartbeat table replaces it once workers report
    themselves.
    """
    now = time.monotonic()
    with _workers_live_lock:
        if now - _workers_live_cache["at"] < _WORKERS_LIVE_TTL_S:
            return _workers_live_cache["value"]
    value: Optional[int]
    try:
        import psutil

        manager = shared_storage.manager_pid()
        if manager is None:
            value = None
        else:
            master = psutil.Process(os.getppid())
            value = sum(
                1
                for child in master.children(recursive=False)
                if child.pid != manager and child.status() != psutil.STATUS_ZOMBIE
            )
    except Exception:
        value = None
    with _workers_live_lock:
        _workers_live_cache["at"] = now
        _workers_live_cache["value"] = value
    return value


def _service(request: Request) -> OpsService:
    """This worker's ops service, or an unavailable one when ops did not start.

    The unavailable service still answers every route (with empty data and
    ``available: false``), so the console degrades instead of failing.
    """
    runtime = getattr(request.app.state, "ops", None)
    service = getattr(runtime, "service", None)
    if isinstance(service, OpsService):
        return service
    fallback = getattr(request.app.state, "ops_fallback_service", None)
    if not isinstance(fallback, OpsService):
        on_postgres = _kv_storage_name(_data_rag(request)) == POSTGRES_KV_STORAGE
        fallback = OpsService(
            store=None,
            reader=NamespaceReader(),
            app_state=request.app.state,
            unavailable_reason="not_started" if on_postgres else "postgres_required",
        )
        request.app.state.ops_fallback_service = fallback
    return fallback


def _workers(request: Request) -> dict[str, Any]:
    info = _server_info(request)
    mode = process_mode()
    return {
        "mode": mode,
        "expected": _expected_workers(mode, info.workers if info else None),
        "live": 1 if mode == "uvicorn" else _count_gunicorn_workers(),
    }


def _page(page: int, page_size: int) -> Page:
    return Page(limit=page_size, offset=(page - 1) * page_size)


def _payload(
    service: OpsService, body: dict[str, Any], *, needs_docs: bool = True
) -> dict[str, Any]:
    return {
        "generated_at": _generated_at(),
        **service.meta(needs_docs=needs_docs),
        **body,
    }


async def _answer(
    service: OpsService, call, empty: dict[str, Any], *, needs_docs: bool = True
) -> Any:
    """Run a service call and map its failures to the ops error shape.

    Without a working store the route answers ``empty`` with
    ``available: false`` rather than an error. ``needs_docs`` is False for
    routes that read only the ops tables (KV, audit, usage events), which
    work while doc status lives in another storage.
    """
    ready = service.docs_available if needs_docs else service.available
    if not ready and empty is not None:
        return _payload(service, empty, needs_docs=needs_docs)
    try:
        return _payload(service, await call(), needs_docs=needs_docs)
    except OpsBadRequest as e:
        return _err(400, e.code)
    except OpsNotFound:
        return _err(404, "not_found")
    except OpsDataUnavailable:
        return _err(503, "data_unavailable")


def _empty_page(page: int, page_size: int, **extra: Any) -> dict[str, Any]:
    return {"items": [], "page": page, "page_size": page_size, "total": 0, **extra}


def _csv_set(value: Optional[str]) -> frozenset[str]:
    if not value:
        return frozenset()
    return frozenset(p.strip() for p in value.split(",") if p.strip())


def _parse_time(value: Optional[str], default: datetime) -> datetime:
    if not value:
        return default
    try:
        moment = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as e:
        raise OpsBadRequest("invalid_time") from e
    return moment if moment.tzinfo else moment.replace(tzinfo=timezone.utc)


@router.get("/status")
async def status(
    request: Request, user: UserInfo = Depends(require_admin)
) -> dict[str, Any]:
    """Availability, features and process mode; also the UI's admin probe."""
    info = _server_info(request)
    kv_storage = _kv_storage_name(_data_rag(request))
    available = kv_storage == POSTGRES_KV_STORAGE
    mode = process_mode()
    expected = _expected_workers(mode, info.workers if info else None)
    workers_live = 1 if mode == "uvicorn" else _count_gunicorn_workers()
    service = _service(request)
    heartbeat_live = await service.live_workers()
    if heartbeat_live is not None:
        workers_live = heartbeat_live
    actions_on = ops_actions.actions_enabled()
    log_trgm = (await ops_logs.trgm_state(service))["index_valid"]
    payload: dict[str, Any] = {
        "generated_at": _generated_at(),
        "available": available,
        "features": {
            "durable": service.available,
            "processing": service.docs_available,
            "runs": service.durable_runs,
            "logs": service.available,
            "log_sink": _log_sink(request) is not None,
            "probes": service.probes is not None,
            "heartbeats": service.heartbeat is not None,
            # Alert rows (OPS_ALERTS_ENABLED) and their email
            # (OPS_ALERT_EMAIL, record-only while off).
            "alerts": service.available and ops_alerts.alerts_enabled(),
            "alert_email": ops_alerts.email_enabled(),
            # INFO capture needs the log sink in this process.
            "log_capture": _log_sink(request) is not None,
            "insights": getattr(request.app.state, "insights", None) is not None,
            # Admin actions and the audited reveal (OPS_ACTIONS_ENABLED);
            # releasing a stale busy slot only exists under Gunicorn, and
            # needs run tracking: without owner keys no owner can be
            # confirmed dead.
            "actions": actions_on,
            "release_busy": actions_on and mode == "gunicorn" and service.durable_runs,
            # A dead worker's scanning flag and pending_enqueues share (OQ-12):
            # the same conditions (the shares are written by run tracking).
            "release_reservations": actions_on
            and mode == "gunicorn"
            and service.durable_runs,
            "audit": service.available,
            # The nvidia_gpu_exporter sidecar (OPS_GPU_EXPORTER_URL, D5).
            "gpu": ops_gpu.gpu_enabled(),
            # Text search beyond 24 h: the pg_trgm index on log messages is
            # valid (V7).
            "log_trgm": log_trgm,
            # Per-process JSONL files and the live INFO tail (OPS_JSONL_LOGS).
            "log_tail": _jsonl(request) is not None,
            # GET /admin/ops/metrics in Prometheus text (OPS_PROMETHEUS).
            "prometheus": ops_prom.prometheus_enabled(),
            # HTTP, embed/rerank and sign-in metrics recorded in this worker.
            "metrics": getattr(getattr(request.app.state, "ops", None), "metrics", None)
            is not None,
        },
        "process": {
            "mode": mode,
            "expected_workers": expected,
            "workers_live": workers_live,
            "manager": service.reader.state,
        },
        "operator": is_operator(user),
        "version": info.version if info else "",
    }
    if not available:
        payload["unavailable_reason"] = "postgres_required"
    return payload


# -- Overview and processing (read-only) ----------------------------------------


@router.get("/overview")
async def overview(request: Request) -> dict[str, Any]:
    """State, KPI tiles, attention list, top active jobs and recent markers."""
    service = _service(request)
    try:
        body = await service.overview(_workers(request))
    except OpsDataUnavailable:
        return _err(503, "data_unavailable")
    return {"generated_at": _generated_at(), **body}


@router.get("/processing/summary")
async def processing_summary(request: Request) -> dict[str, Any]:
    service = _service(request)
    return await _answer(
        service,
        service.summary,
        {
            "backlog": None,
            "active": [],
            "active_count": 0,
            "stuck": {"runs": 0, "docs": 0, "reservations": 0},
            "email_queue": None,
            "pauses": {"count": 0, "by_slot_kind": {}, "capped": False},
            "thresholds": dict(DEFAULT_THRESHOLDS),
            "approximate": True,
        },
    )


@router.get("/processing/active")
async def processing_active(request: Request) -> dict[str, Any]:
    """Running runs with live flags; without run tracking, in-flight documents
    plus shared state (approximate)."""
    service = _service(request)
    return await _answer(
        service, service.active, {"runs": [], "approximate": True, "checked": 0}
    )


@router.get("/processing/stuck")
async def processing_stuck(
    request: Request,
    doc_older_than_min: Optional[int] = Query(None, ge=1, le=10080),
    page: int = Query(1, ge=1, le=10000),
    page_size: int = Query(DEFAULT_PAGE_SIZE, ge=1, le=MAX_PAGE_SIZE),
) -> dict[str, Any]:
    service = _service(request)
    return await _answer(
        service,
        lambda: service.stuck(doc_older_than_min, _page(page, page_size)),
        {
            "orphaned": [],
            "hung": [],
            "busy_without_run": [],
            "reservations": [],
            "stale_docs": _empty_page(page, page_size),
            "thresholds": {
                "doc_minutes": doc_older_than_min
                or DEFAULT_THRESHOLDS["stale_doc_minutes"],
                "hung_minutes": DEFAULT_THRESHOLDS["hung_minutes"],
                "hung_serious_minutes": DEFAULT_THRESHOLDS["hung_serious_minutes"],
                "orphan_seconds": DEFAULT_THRESHOLDS["orphan_seconds"],
                "reservation_minutes": DEFAULT_THRESHOLDS["reservation_minutes"],
                "busy_without_run_minutes": DEFAULT_THRESHOLDS[
                    "busy_without_run_minutes"
                ],
            },
            "checked_classes": [],
            "durable": False,
        },
    )


@router.get("/processing/workspaces")
async def processing_workspaces(
    request: Request,
    q: Optional[str] = Query(None, max_length=SEARCH_MAX_LENGTH),
    has: Optional[str] = Query(None, max_length=64),
    sort: str = Query("oldest", max_length=32),
    dir: str = Query("asc", pattern="^(asc|desc)$"),
    page: int = Query(1, ge=1, le=10000),
    page_size: int = Query(DEFAULT_PAGE_SIZE, ge=1, le=MAX_PAGE_SIZE),
) -> dict[str, Any]:
    """Workspaces with backlog: server-side search, filters, sort and paging."""
    service = _service(request)
    return await _answer(
        service,
        lambda: service.workspaces(
            q=q,
            has=_csv_set(has),
            sort=sort,
            descending=dir == "desc",
            page=_page(page, page_size),
        ),
        _empty_page(page, page_size, sort=sort, dir=dir),
    )


@router.get("/processing/failures")
async def processing_failures(
    request: Request,
    window: str = Query("24h", max_length=8),
    group: str = Query("error_kind", max_length=32),
    include_cancelled: bool = False,
) -> dict[str, Any]:
    service = _service(request)
    return await _answer(
        service,
        lambda: service.failures(window, group, include_cancelled),
        {
            "window": window,
            "group": group,
            "groups": [],
            "durable": False,
            "legacy": [],
            "excluded": {"dup": 0, "cancelled": 0},
        },
    )


@router.get("/processing/failures/docs")
async def processing_failure_docs(
    request: Request,
    key: Optional[str] = Query(None, max_length=255),
    group: str = Query("signature", max_length=32),
    window: str = Query("24h", max_length=8),
    page: int = Query(1, ge=1, le=10000),
    page_size: int = Query(DEFAULT_PAGE_SIZE, ge=1, le=MAX_PAGE_SIZE),
    source: Optional[str] = Query(None, max_length=16),
) -> dict[str, Any]:
    """Documents of a failure group: classified (durable) groups, or message
    signatures and workspaces of older failures (``source=legacy``)."""
    service = _service(request)
    return await _answer(
        service,
        lambda: service.failure_docs(
            key or "", group, window, _page(page, page_size), source
        ),
        _empty_page(page, page_size),
    )


@router.get("/email-queue")
async def email_queue(
    request: Request,
    page: int = Query(1, ge=1, le=10000),
    page_size: int = Query(DEFAULT_PAGE_SIZE, ge=1, le=MAX_PAGE_SIZE),
) -> dict[str, Any]:
    """Waiting email re-syncs per workspace (counts only, never content)."""
    service = _service(request)
    return await _answer(
        service,
        lambda: service.email_queue(_page(page, page_size)),
        {
            "total": 0,
            "workspaces": 0,
            "bad": 0,
            "longest_pending_s": None,
            "scanned_at": None,
            "items": [],
            "page": page,
            "page_size": page_size,
            "total_items": 0,
        },
        needs_docs=False,
    )


@router.get("/pauses")
async def pauses(
    request: Request,
    page: int = Query(1, ge=1, le=10000),
    page_size: int = Query(DEFAULT_PAGE_SIZE, ge=1, le=MAX_PAGE_SIZE),
) -> dict[str, Any]:
    """Provider pauses by slot and kind (capped candidate set, approximate)."""
    service = _service(request)
    return await _answer(
        service,
        lambda: service.pauses(_page(page, page_size)),
        {
            "by_slot_kind": {},
            "items": [],
            "total": 0,
            "checked": 0,
            "capped": False,
            "approximate": True,
            "page": page,
            "page_size": page_size,
        },
    )


@router.get("/processing/providers")
async def processing_providers(request: Request) -> dict[str, Any]:
    """Provider places: in use, held by which workspaces, and calls waiting.

    Read from this process's memory, so it answers without the ops store.
    """
    service = _service(request)
    body = provider_places(request.app.state)
    return {"generated_at": _generated_at(), "manager": service.reader.state, **body}


@router.get("/workspaces/{ws}")
async def workspace_detail(request: Request, ws: str) -> dict[str, Any]:
    """Workspace drawer. Never loads the workspace; idle ones show SQL counts."""
    service = _service(request)
    return await _answer(service, lambda: service.workspace(ws), None)


@router.get("/workspaces/{ws}/feed")
async def workspace_feed(
    request: Request,
    ws: str,
    offset: Optional[int] = Query(None, ge=0),
    limit: int = Query(200, ge=1, le=200),
) -> dict[str, Any]:
    """Redacted slice of the workspace's live pipeline messages."""
    service = _service(request)
    return await _answer(service, lambda: service.feed(ws, offset, limit), None)


@router.get("/workspaces/{ws}/documents")
async def workspace_documents(
    request: Request,
    ws: str,
    status: Optional[str] = Query(None, max_length=32),
    page: int = Query(1, ge=1, le=10000),
    page_size: int = Query(DEFAULT_PAGE_SIZE, ge=1, le=MAX_PAGE_SIZE),
) -> dict[str, Any]:
    service = _service(request)
    if status is not None and status not in _DOC_STATUSES:
        return _err(400, "invalid_status")
    return await _answer(
        service,
        lambda: service.documents(ws, status, _page(page, page_size)),
        _empty_page(page, page_size),
    )


@router.get("/workspaces/{ws}/documents/{doc_id}")
async def workspace_document(request: Request, ws: str, doc_id: str) -> dict[str, Any]:
    """Document drawer: masked file name, stage timeline, its LLM calls."""
    service = _service(request)
    return await _answer(
        service,
        lambda: service.document(ws, doc_id),
        {"doc": None, "failures": [], "calls": [], "calls_available": False},
    )


@router.get("/events")
async def events(
    request: Request,
    from_: Optional[str] = Query(None, alias="from", max_length=40),
    to: Optional[str] = Query(None, max_length=40),
    kinds: Optional[str] = Query(None, max_length=256),
) -> dict[str, Any]:
    """Timeline markers: system events merged with ops actions, newest first."""
    service = _service(request)
    now = datetime.now(timezone.utc)

    async def call() -> dict[str, Any]:
        end = _parse_time(to, now)
        start = _parse_time(from_, end - timedelta(hours=6))
        wanted = sorted(_csv_set(kinds)) or None
        return await service.events(start, end, wanted)

    return await _answer(
        service,
        call,
        {"items": [], "kinds": [*EVENT_KINDS, AUDIT_EVENT_KIND, RUN_EVENT_KIND]},
        needs_docs=False,
    )


# -- Run history ------------------------------------------------------------------


@router.get("/runs")
async def runs(
    request: Request,
    workspace: Optional[str] = Query(None, max_length=255),
    kind: Optional[str] = Query(None, max_length=24),
    status: Optional[str] = Query(None, max_length=16),
    before: Optional[str] = Query(None, max_length=64),
    limit: int = Query(DEFAULT_PAGE_SIZE, ge=1, le=MAX_PAGE_SIZE),
) -> dict[str, Any]:
    """Run history (30 days), newest first; ``next_before`` pages back."""
    service = _service(request)
    return await _answer(
        service,
        lambda: service.runs_page(
            workspace=workspace, kind=kind, status=status, before=before, limit=limit
        ),
        {"items": [], "next_before": None, "limit": limit, "tracking": False},
        needs_docs=False,
    )


@router.get("/runs/{run_id}")
async def run_detail(request: Request, run_id: str) -> dict[str, Any]:
    """Run drawer: the run, its failed documents (up to 200), live flags."""
    service = _service(request)
    return await _answer(
        service,
        lambda: service.run_detail(run_id),
        {"run": None, "failures": [], "failures_capped": False, "log_count": None},
        needs_docs=False,
    )


# -- Logs and correlate -------------------------------------------------------------

_EXPORTS_PER_MINUTE = 5
_export_times: dict[str, list[float]] = {}
_export_lock = threading.Lock()


def _log_sink(request: Request) -> Any:
    return getattr(getattr(request.app.state, "ops", None), "log_sink", None)


async def _sink_meta(request: Request, service: OpsService) -> dict[str, Any]:
    """Whether this worker stores log lines, and the last redaction audit."""
    sink = _log_sink(request)
    audit = None
    if service.available:
        try:
            audit = await service.cache.get(
                ("log_redaction_audit",),
                60.0,
                lambda: service.store.kv_get(ops_log_sink.AUDIT_KEY, None),
            )
        except Exception:
            audit = None
    capture = None
    if service.available:
        try:
            capture = ops_log_sink.capture_view(
                await service.cache.get(
                    ("log_capture",),
                    5.0,
                    lambda: service.store.kv_get(ops_log_sink.CAPTURE_KEY, None),
                ),
                time.time(),
            )
        except Exception:
            capture = None
    return {
        "enabled": sink is not None,
        "sink": {
            "enabled": sink is not None,
            "level": logging.getLevelName(sink.level) if sink else None,
            "retention_days": ops_log_sink.retention_days(),
            "redaction_audit": audit if isinstance(audit, dict) else None,
            "capture": capture,
        },
    }


def _search_audit(service: OpsService) -> SearchAudit:
    audit = getattr(service, "search_audit", None)
    if audit is None:
        audit = service.search_audit = SearchAudit()
    return audit


def _query_filters(**values: Optional[str]) -> dict[str, Any]:
    return {k: v for k, v in values.items() if v not in (None, "")}


@router.get("/logs")
async def logs(
    request: Request,
    user: UserInfo = Depends(require_admin),
    level: Optional[str] = Query(None, max_length=16),
    from_: Optional[str] = Query(None, alias="from", max_length=40),
    to: Optional[str] = Query(None, max_length=40),
    workspace: Optional[str] = Query(None, max_length=255),
    logger_name: Optional[str] = Query(None, alias="logger", max_length=128),
    module: Optional[str] = Query(None, max_length=128),
    request_id: Optional[str] = Query(None, max_length=64),
    run_id: Optional[str] = Query(None, max_length=36),
    track_id: Optional[str] = Query(None, max_length=255),
    doc_id: Optional[str] = Query(None, max_length=255),
    fingerprint: Optional[str] = Query(None, max_length=16),
    worker_id: Optional[str] = Query(None, max_length=36),
    q: Optional[str] = Query(None, max_length=ops_logs.Q_MAX),
    before: Optional[str] = Query(None, max_length=80),
    after_ts: Optional[str] = Query(None, max_length=40),
    limit: int = Query(ops_logs.PAGE_DEFAULT, ge=1, le=ops_logs.PAGE_MAX),
) -> dict[str, Any]:
    """WARNING+ log lines, newest first, on the ``(ts, id)`` keyset.

    ``before`` (``"<ts>,<id>"`` from ``next_before``) pages older rows;
    ``after_ts`` (follow mode) returns the newest rows at or after a time.
    At most 7 days per query, 24 h with ``q``. Searches are audited.
    """
    service = _service(request)

    async def call() -> dict[str, Any]:
        # 24 h for a text search, 7 days once the pg_trgm index is valid.
        text_window_s = await ops_logs.text_search_window(service)
        f = ops_logs.parse_filter(
            _query_filters(
                level=level,
                to=to,
                workspace=workspace,
                logger=logger_name,
                module=module,
                request_id=request_id,
                run_id=run_id,
                track_id=track_id,
                doc_id=doc_id,
                fingerprint=fingerprint,
                worker_id=worker_id,
                q=q,
                **{"from": from_},
            ),
            text_window_s=text_window_s,
        )
        body = await ops_logs.LogsReader(service).page(
            f,
            before=ops_logs.parse_before(before),
            after=ops_logs.parse_time(after_ts, "invalid_after_ts"),
            limit=limit,
        )
        await _search_audit(service).record(
            service.store,
            user=user,
            action="log_search",
            filters=ops_logs.search_fields(f),
            request=request,
        )
        return {
            **body,
            **await _sink_meta(request, service),
            "text_search_window_s": text_window_s,
        }

    return await _answer(
        service,
        call,
        {
            "items": [],
            "next_before": None,
            "newest_ts": None,
            "enabled": _log_sink(request) is not None,
        },
        needs_docs=False,
    )


@router.get("/logs/groups")
async def log_groups(
    request: Request,
    user: UserInfo = Depends(require_admin),
    hours: int = Query(24, ge=1, le=ops_logs.GROUPS_MAX_HOURS),
    workspace: Optional[str] = Query(None, max_length=255),
    level: Optional[str] = Query(None, max_length=16),
) -> dict[str, Any]:
    """Log lines grouped by call site (fingerprint), largest first (a log
    search: audited with hashed filters, like /logs)."""
    service = _service(request)

    async def call() -> dict[str, Any]:
        ws = validate_workspace(workspace) if workspace else None
        min_level = ops_logs.parse_level(level)
        body = await ops_logs.LogsReader(service).groups(hours, ws, min_level)
        await _search_audit(service).record(
            service.store,
            user=user,
            action="log_groups",
            filters={"workspace": ws, "level": min_level, "hours": body["hours"]},
            request=request,
        )
        return body

    return await _answer(
        service, call, {"hours": hours, "groups": [], "capped": False}, needs_docs=False
    )


# -- Live tail of the per-process JSONL files (OPS_JSONL_LOGS) --------------------------------


def _jsonl(request: Request) -> Any:
    return getattr(getattr(request.app.state, "ops", None), "jsonl", None)


@router.get("/logs/tail")
async def log_tail(
    request: Request,
    user: UserInfo = Depends(require_admin),
    lines: int = Query(ops_jsonl.TAIL_DEFAULT_LINES, ge=1, le=ops_jsonl.TAIL_MAX_LINES),
    level: Optional[str] = Query(None, max_length=16),
    module: Optional[str] = Query(None, max_length=128),
) -> dict[str, Any]:
    """The newest INFO+ lines across this host's server processes, merged by
    time, newest first (bounded reads from the files' ends, redacted again).

    Works without Postgres; ``enabled: false`` while ``OPS_JSONL_LOGS`` is
    off in this process. Audited like a log search (when the ops store is
    available, once per actor and filters every few minutes).
    """
    try:
        min_level = ops_logs.parse_level(level or "INFO")
        name = (
            ops_logs._token(module, ops_logs._NAME, "invalid_module")
            if module
            else None
        )
    except OpsBadRequest as e:
        return _err(400, e.code)
    jsonl = _jsonl(request)
    base: dict[str, Any] = {
        "generated_at": _generated_at(),
        "enabled": jsonl is not None,
        "level": logging.getLevelName(min_level),
        "module": name,
    }
    if jsonl is None:
        return {**base, "items": [], "sources": [], "lines": lines, "newest_ts": None}
    directory = os.path.dirname(jsonl.handler.baseFilename)
    try:
        body = await asyncio.to_thread(
            ops_jsonl.tail, directory, lines=lines, level=min_level, module=name
        )
    except OSError as e:
        logger.warning("Ops log tail unreadable (%s)", type(e).__name__)
        return _err(503, "log_files_unavailable")
    service = _service(request)
    if service.available:
        await _search_audit(service).record(
            service.store,
            user=user,
            action="log_tail",
            filters={"level": min_level, "module": name},
            request=request,
        )
    return {**base, **body}


# -- INFO capture (Logs tab) ------------------------------------------------------------------


def _lightrag_logger_level() -> str:
    return logging.getLevelName(logging.getLogger("lightrag").getEffectiveLevel())


@router.get("/logs/capture")
async def log_capture(request: Request) -> dict[str, Any]:
    """The running INFO capture (any worker started it), the modules that
    can be captured and the limits."""
    service = _service(request)
    sink = _log_sink(request)

    async def call() -> dict[str, Any]:
        value = await service._q(
            lambda: service.store.kv_get(ops_log_sink.CAPTURE_KEY, None)
        )
        view = ops_log_sink.capture_view(value, time.time())
        return {
            "capture": view,
            "active": view,
            "modules": list(ops_log_sink.CAPTURE_MODULES),
            "max_minutes": ops_log_sink.CAPTURE_MAX_MINUTES,
            "sink_enabled": sink is not None,
            "logger_level": _lightrag_logger_level(),
        }

    return await _answer(
        service,
        call,
        {
            "capture": None,
            "active": None,
            "modules": list(ops_log_sink.CAPTURE_MODULES),
            "max_minutes": ops_log_sink.CAPTURE_MAX_MINUTES,
            "sink_enabled": sink is not None,
            "logger_level": _lightrag_logger_level(),
        },
        needs_docs=False,
    )


class CaptureRequest(BaseModel):
    module: Optional[str] = Field(None, max_length=64)
    minutes: int = Field(..., ge=0, le=ops_log_sink.CAPTURE_MAX_MINUTES)
    reason: str = Field(..., min_length=3, max_length=512)


@router.post(
    "/logs/capture",
    dependencies=[*_POST_GUARDS, Depends(require_operator)],
)
async def start_log_capture(
    request: Request,
    body: CaptureRequest = Body(...),
    user: UserInfo = Depends(require_live_admin),
) -> Any:
    """Store INFO lines of one allowlisted module for ``minutes`` (at most
    60; 0 stops a running capture) on every worker (operator, audited). It
    ends by itself; captured lines are redacted and capped like any other."""
    service = _service(request)
    sink = _log_sink(request)
    actions = _alert_actions(request)

    async def call() -> dict[str, Any]:
        if sink is None:
            raise ops_alerts.AlertActionRefused(409, "log_sink_off")
        if body.minutes and body.module not in ops_log_sink.CAPTURE_MODULES:
            raise ops_alerts.AlertActionRefused(400, "invalid_module")
        reason = ops_alerts.clean_reason(body.reason)
        now = time.time()
        identity = user.username

        async def change() -> dict[str, Any]:
            if body.minutes:
                value = {
                    "module": body.module,
                    "until": now + body.minutes * 60,
                    "minutes": body.minutes,
                    "started_at": now,
                    "actor": identity,
                    "reason": reason,
                    "id": new_request_id(),
                }
            else:
                current = ops_log_sink.capture_view(
                    await service.store.kv_get(ops_log_sink.CAPTURE_KEY, None), now
                )
                if current is None:
                    return {"result": "not_active", "capture": None, "expires_at": None}
                value = {
                    "module": None,
                    "until": 0,
                    "stopped_at": now,
                    "actor": identity,
                }
            await service._q(
                lambda: service.store.kv_put(ops_log_sink.CAPTURE_KEY, value)
            )
            service.cache.forget(("log_capture",))
            view = sink.apply_capture(value)
            return {
                "result": "started" if body.minutes else "stopped",
                "capture": view,
                "expires_at": view["until"] if view else None,
                "logger_level": _lightrag_logger_level(),
            }

        return await actions.audited(
            user=user,
            request=request,
            action="log_capture_start" if body.minutes else "log_capture_stop",
            reason=reason,
            params={"module": body.module, "minutes": body.minutes},
            target=body.module or "log_capture",
            body=change,
        )

    return await _alert_act(call)


@router.get("/logs/{log_id}")
async def log_entry(
    request: Request, log_id: int = Path(..., ge=1, le=2**62)
) -> dict[str, Any]:
    """One log line with its redacted traceback and pivot links."""
    service = _service(request)
    return await _answer(
        service,
        lambda: ops_logs.LogsReader(service).entry(log_id),
        {"entry": None, "exc_withheld": False, "links": {}},
        needs_docs=False,
    )


class LogExportRequest(BaseModel):
    filters: dict[str, Any] = Field(default_factory=dict)
    reason: str = Field(..., min_length=3, max_length=512)
    include_exc: bool = False
    format: str = Field("ndjson", pattern="^(ndjson|csv)$")
    limit: int = Field(ops_logs.EXPORT_MAX, ge=1, le=ops_logs.EXPORT_MAX)


async def _export_retry_after(service: OpsService, actor: str) -> Optional[float]:
    """None when this export may go ahead, else seconds to wait.

    Counted host-wide in the ops KV (like the actions' limit), so N Gunicorn
    workers still allow 5 exports a minute per actor; the in-process count
    is the fallback when the store cannot be reached.
    """
    key = (actor or "-").strip().lower()
    try:
        allowed, retry_after = await service.store.rate_hit(
            f"ratelimit:export:{key}", _EXPORTS_PER_MINUTE, 60.0, time.time()
        )
    except Exception as e:
        logger.warning("Ops export rate limit unavailable (%s)", type(e).__name__)
        return None if _export_allowed(key) else 60.0
    return None if allowed else max(1.0, retry_after)


def _export_allowed(actor: str) -> bool:
    now = time.monotonic()
    with _export_lock:
        recent = [t for t in _export_times.get(actor, []) if now - t < 60.0]
        if len(recent) >= _EXPORTS_PER_MINUTE:
            _export_times[actor] = recent
            return False
        recent.append(now)
        _export_times[actor] = recent
        if len(_export_times) > 1024:
            for key in list(_export_times)[:512]:
                _export_times.pop(key, None)
        return True


@router.post(
    "/logs/export",
    dependencies=[*_POST_GUARDS, Depends(require_operator)],
)
async def log_export(
    request: Request,
    body: LogExportRequest = Body(...),
    user: UserInfo = Depends(require_live_admin),
) -> Response:
    """Redacted export of the current filters (operator-only, audited).

    At most 10 000 rows, newest first; tracebacks only when asked for, and
    then at most 2 000 rows.
    NDJSON by default, or CSV with formula-safe cells. The intent is audited
    before any row is read (no audit, no export) and the outcome after.
    """
    service = _service(request)
    if not service.available:
        return _err(503, "data_unavailable")
    retry_after = await _export_retry_after(service, user.username)
    if retry_after is not None:
        return _rate_limited(retry_after)
    try:
        f = ops_logs.parse_filter(
            {str(k): None if v is None else str(v) for k, v in body.filters.items()},
            text_window_s=await ops_logs.text_search_window(service),
        )
    except OpsBadRequest as e:
        return _err(400, e.code)
    params = {
        **filters_digest(ops_logs.search_fields(f)),
        "window_s": int((f.end - f.start).total_seconds()),
        "format": body.format,
        "include_exc": body.include_exc,
        "limit": min(
            body.limit,
            ops_logs.EXPORT_MAX_WITH_EXC if body.include_exc else ops_logs.EXPORT_MAX,
        ),
    }
    reason = redact(body.reason.strip(), 512)
    if len(reason) < 3:
        return _err(400, "invalid_reason")
    try:
        audit_id = await write_audit(
            service.store,
            user=user,
            action="log_export",
            phase="intent",
            request=request,
            params=params,
            reason=reason,
        )
    except Exception as e:
        logger.warning("Ops export refused: audit write failed (%s)", type(e).__name__)
        return _err(503, "audit_unavailable")
    try:
        rows = await ops_logs.LogsReader(service).export_rows(
            f, include_exc=body.include_exc, limit=body.limit
        )
        outcome = "ok"
    except OpsDataUnavailable:
        rows, outcome = None, "failed"
    try:
        await write_audit(
            service.store,
            user=user,
            action="log_export",
            phase="result",
            request=request,
            params={**params, "intent_id": audit_id, "rows": len(rows or [])},
            reason=reason,
            outcome=outcome,
        )
    except Exception as e:
        logger.warning("Ops export result audit failed (%s)", type(e).__name__)
    if rows is None:
        return _err(503, "data_unavailable")
    # Serialising up to 10k rows takes a while: off the event loop.
    content = await asyncio.to_thread(
        ops_logs.export_body, rows, body.format, body.include_exc
    )
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    extension = "csv" if body.format == "csv" else "ndjson"
    return Response(
        content=content,
        media_type="text/csv; charset=utf-8"
        if body.format == "csv"
        else "application/x-ndjson",
        headers={
            "Content-Disposition": f'attachment; filename="ops-logs-{stamp}.{extension}"',
            "X-Ops-Export-Rows": str(len(rows)),
            "X-Ops-Audit-Id": str(audit_id),
        },
    )


@router.get("/correlate")
async def correlate(
    request: Request,
    user: UserInfo = Depends(require_admin),
    id: Optional[str] = Query(None, max_length=ops_logs.CORRELATE_INPUT_MAX),
) -> dict[str, Any]:
    """Resolve a request, run, track, document or log ID, a workspace or an
    owner email into at most ten matches with drill-down links (audited)."""
    service = _service(request)

    async def call() -> dict[str, Any]:
        body = await ops_logs.correlate(service, id or "")
        if id and id.strip():
            await _search_audit(service).record(
                service.store,
                user=user,
                action="correlate",
                filters={"id": id.strip()},
                request=request,
                extra={"kinds": body["kinds"]},
            )
        return body

    return await _answer(
        service, call, {"query": None, "kinds": [], "matches": []}, needs_docs=False
    )


# -- Health and workers ----------------------------------------------------------


@router.get("/health")
async def health(request: Request) -> dict[str, Any]:
    """Dependency grid: latest probe, 48-slot availability strip, detail."""
    service = _service(request)
    return _payload(service, await service.health(process_mode()), needs_docs=False)


@router.get("/health/{dep}")
async def health_dependency(
    request: Request, dep: str, hours: int = Query(24, ge=1, le=168)
) -> dict[str, Any]:
    """Dependency drawer: latency series, recent results, error classes and,
    for Postgres, blocked and blocking backends (never query text)."""
    service = _service(request)
    try:
        body = await service.dependency(dep, hours, process_mode())
    except OpsBadRequest as e:
        return _err(400, e.code)
    except OpsNotFound:
        return _err(404, "not_found")
    except OpsDataUnavailable:
        return _err(503, "data_unavailable")
    return _payload(service, body, needs_docs=False)


@router.get("/workers")
async def workers(request: Request) -> dict[str, Any]:
    """Every worker that reported in the last day, live ones first."""
    service = _service(request)
    try:
        body = await service.workers_view(_workers(request))
    except OpsDataUnavailable:
        return _err(503, "data_unavailable")
    return _payload(service, body, needs_docs=False)


@router.get("/workers/{worker_id}/history")
async def worker_history(
    request: Request, worker_id: str, hours: int = Query(24, ge=1, le=168)
) -> dict[str, Any]:
    """Per-minute RSS, CPU, loop lag and pool wait of one worker."""
    service = _service(request)
    return await _answer(
        service,
        lambda: service.worker_history(worker_id, hours),
        {"worker_id": worker_id, "hours": hours, "items": []},
        needs_docs=False,
    )


@router.get("/config")
async def config(request: Request) -> dict[str, Any]:
    """The server's configuration block: secrets redacted, URLs without userinfo."""
    info = _server_info(request)
    provider = info.status_provider if info is not None else None
    if provider is None:
        return {
            "generated_at": _generated_at(),
            "configuration": {},
            "unavailable_reason": "not_configured",
        }
    status_block = provider()
    if hasattr(status_block, "__await__"):
        status_block = await status_block
    status_block = sanitize_config(dict(status_block or {}))
    return {
        "generated_at": _generated_at(),
        "configuration": status_block.get("configuration") or {},
        "working_directory": status_block.get("working_directory"),
        "input_directory": status_block.get("input_directory"),
        "core_version": status_block.get("core_version"),
        "api_version": status_block.get("api_version"),
    }


def _rate_limited(retry_after: float) -> JSONResponse:
    return _err(429, "rate_limited", headers={"Retry-After": str(int(retry_after))})


@router.post("/health/{dep}/probe", dependencies=_POST_GUARDS)
async def recheck_dependency(request: Request, dep: str) -> dict[str, Any]:
    """Check one dependency now.

    Host-wide limit: once per 10 s per dependency; once a minute for the
    slow-cadence probes, and SMTP shares the SMTP test's once-a-minute claim.
    """
    service = _service(request)
    runner = service.probes
    if runner is None:
        return _err(503, "probes_disabled")
    try:
        spec = service.known_dep(dep)
    except OpsBadRequest as e:
        return _err(400, e.code)
    if spec is None:
        return _err(404, "not_found")
    if not spec.checkable or spec.passive:
        return _err(400, "not_checkable")
    claim, interval_s = recheck_limit(spec)
    if not await runner.claim(claim, interval_s):
        return _rate_limited(interval_s)
    record = await runner.probe_now(dep)
    service.cache.forget(("probe_records",))
    service.cache.forget(("dependency", dep, 24))
    if record is None:
        return _err(503, "probe_failed")
    card = dep_card(spec, record, None, service.clock())
    card.pop("strip", None)
    return {"generated_at": _generated_at(), **card}


@router.post("/smtp/test", dependencies=_POST_GUARDS)
async def smtp_test(request: Request) -> dict[str, Any]:
    """Connect, EHLO, STARTTLS and NOOP against the configured SMTP server.

    Never logs in and never sends mail. Host-wide limit: once a minute.
    """
    service = _service(request)
    runner = service.probes
    if runner is None:
        return _err(503, "probes_disabled")
    spec = runner.specs.get("smtp")
    if spec is None:
        return {
            "generated_at": _generated_at(),
            "ok": False,
            "error_class": "not_configured",
            "latency_ms": None,
            "detail": {"configured": False},
        }
    if not await runner.claim("smtp_test", SMTP_TEST_INTERVAL_S):
        return _rate_limited(SMTP_TEST_INTERVAL_S)
    record = await runner.probe_now("smtp")
    service.cache.forget(("probe_records",))
    if record is None:
        return _err(503, "probe_failed")
    if record["status"] in ("ok", "warn") and service.available:
        # A passing check ends the "alert email is not being delivered" state
        # left by failed sends; pending alerts are retried at the next cycle.
        try:
            await ops_alerts.clear_send_failures(service.store, service)
        except Exception as e:
            logger.warning(
                "Ops alert email state could not be cleared (%s)", type(e).__name__
            )
    return {
        "generated_at": _generated_at(),
        "ok": record["status"] in ("ok", "warn"),
        "status": record["status"],
        "error_class": record.get("error_class"),
        "latency_ms": record.get("latency_ms"),
        "detail": record.get("detail") or {},
        "checked_at": record.get("checked_at"),
    }


# -- Performance and sign-in ------------------------------------------------------


async def _perf_answer(
    service: OpsService,
    call: Callable[[], Any],
    empty: dict[str, Any],
    *,
    needs_store: bool = True,
) -> Any:
    """Answer a Performance route: ``empty`` (``available: false``) without
    the ops store when the view needs it, 400 on a bad parameter, 503 when
    the database cannot answer."""
    if needs_store and not service.available:
        return _payload(service, empty, needs_docs=False)
    try:
        body = await call()
    except PerfBadRequest as e:
        return _err(400, e.code)
    except OpsBadRequest as e:
        return _err(400, e.code)
    except OpsDataUnavailable:
        return _err(503, "data_unavailable")
    return _payload(service, body, needs_docs=False)


_WINDOW = Query("1h", max_length=8)


@router.get("/performance/llm")
async def performance_llm(
    request: Request,
    window: str = _WINDOW,
    group: str = Query("purpose", max_length=16),
) -> dict[str, Any]:
    """LLM p50/p95/p99 per purpose or model from usage calls (≤24 h); the
    7 d window reads hourly rollups and shows average and max only."""
    service = _service(request)
    return await _perf_answer(
        service,
        lambda: service.perf.llm(window, group),
        {},
        needs_store=False,
    )


@router.get("/performance/deps")
async def performance_deps(request: Request, window: str = _WINDOW) -> dict[str, Any]:
    """Embedding and rerank latency and errors (timed inside the queue), with
    vLLM running/waiting/KV cache from the probes."""
    service = _service(request)
    return await _perf_answer(
        service,
        lambda: service.perf.deps(window),
        {
            "window": window,
            "series": {"embed": [], "rerank": []},
            "models": {"embed": [], "rerank": []},
            "totals": {},
            "vllm": {"embed": None, "rerank": None},
        },
    )


@router.get("/performance/gpu")
async def performance_gpu(request: Request, window: str = _WINDOW) -> dict[str, Any]:
    """Per-GPU utilisation, memory, temperature and power from the
    nvidia_gpu_exporter sidecar (latest probe, plus history from the probe
    rows); ``enabled: false`` without ``OPS_GPU_EXPORTER_URL``."""
    service = _service(request)
    return await _perf_answer(
        service,
        lambda: ops_gpu.gpu_view(service, window),
        {},
        needs_store=False,
    )


@router.get("/performance/http")
async def performance_http(request: Request, window: str = _WINDOW) -> dict[str, Any]:
    """Latency, rate and 5xx share per route template (``<unmatched>`` for
    requests no route matched)."""
    service = _service(request)
    return await _perf_answer(
        service,
        lambda: service.perf.http(window),
        {"window": window, "routes": [], "top_p95": [], "series": [], "totals": {}},
    )


@router.get("/performance/concurrency")
async def performance_concurrency(request: Request) -> dict[str, Any]:
    """Queue sums per role over every live worker, and the top 10 instances
    by queued work (from heartbeats; no workspace is loaded)."""
    service = _service(request)
    return await _perf_answer(service, service.perf.concurrency, {}, needs_store=False)


@router.get("/performance/throughput")
async def performance_throughput(
    request: Request, days: int = Query(7, ge=1, le=30)
) -> dict[str, Any]:
    """Documents processed and failed per hour, email batches per hour and
    LLM calls per minute (last 24 h)."""
    service = _service(request)
    return await _perf_answer(
        service,
        lambda: service.perf.throughput(days),
        {"days": days, "docs": [], "email_batches": [], "llm_calls_per_min": []},
    )


@router.get("/performance/top-workspaces")
async def performance_top_workspaces(
    request: Request,
    metric: str = Query("llm_calls", max_length=32),
    window: str = Query("24h", max_length=8),
) -> dict[str, Any]:
    """Top 20 workspaces by LLM calls, processing minutes, failures or runs."""
    service = _service(request)
    return await _perf_answer(
        service,
        lambda: service.perf.top_workspaces(metric, window),
        {"metric": metric, "window": window, "items": []},
    )


@router.get("/metrics")
async def prometheus_metrics(request: Request) -> Response:
    """Host-wide console numbers in the Prometheus text format (admin only;
    404 unless ``OPS_PROMETHEUS=true``). No workspace, user, route or worker
    labels."""
    if not ops_prom.prometheus_enabled():
        return _err(404, "not_found")
    service = _service(request)
    text = await ops_prom.render(service, _workers(request))
    return Response(content=text, media_type=ops_prom.CONTENT_TYPE)


@router.get("/signin")
async def signin(
    request: Request, window: str = Query("24h", max_length=8)
) -> dict[str, Any]:
    """Sign-in health: SSO callback errors, 401s and lockouts (counts only,
    never who), for the window and the last 15 minutes."""
    service = _service(request)
    return await _perf_answer(
        service,
        lambda: service.perf.signin(window),
        {
            "window": window,
            "sso_errors": 0,
            "token_401": 0,
            "lockouts": 0,
            "last_15m": None,
            "series": [],
        },
    )


# -- Admin actions and the audited reveal (OPS_ACTIONS_ENABLED) ----------------------


async def require_actions_enabled() -> None:
    """Without ``OPS_ACTIONS_ENABLED`` the action routes do not exist (404)."""
    if not ops_actions.actions_enabled():
        raise StarletteHTTPException(404, "not_found")


# Flag first (a disabled feature is not found for anyone), then the POST guards.
_ACTION_GUARDS = [Depends(require_actions_enabled), *_POST_GUARDS]


class ActionRequest(BaseModel):
    reason: str = Field(..., min_length=3, max_length=512)


class RunRequest(BaseModel):
    # Optional for the dry run (a preview changes nothing); required to run.
    reason: Optional[str] = Field(None, max_length=512)
    dry_run: bool = False
    override_pause: bool = False


class ReleaseBusyRequest(ActionRequest):
    expected_run_id: Optional[str] = Field(None, max_length=64)
    expected_job_start: Optional[str] = Field(None, max_length=64)
    # The workspace name, typed by the operator.
    confirm: str = Field(..., min_length=1, max_length=255)


class ReleaseReservationsRequest(ActionRequest):
    # The dead worker whose reservations are released (its worker_id).
    worker_id: str = Field(..., min_length=32, max_length=36)
    # What the operator saw: the scan it owns (None when it owns none) and
    # its share of pending_enqueues.
    expected_scan_started_at: Optional[str] = Field(None, max_length=64)
    expected_pending: int = Field(0, ge=0, le=100000)
    # The workspace name, typed by the operator.
    confirm: str = Field(..., min_length=1, max_length=255)


class RevealRequest(ActionRequest):
    kind: str = Field(..., max_length=32)
    workspace: str = Field(..., min_length=1, max_length=255)
    id: Optional[str] = Field(None, max_length=255)


def _actions(request: Request) -> ops_actions.OpsActions:
    service = _service(request)
    actions = getattr(service, "actions", None)
    if not isinstance(actions, ops_actions.OpsActions):
        actions = service.actions = ops_actions.OpsActions(service)
    return actions


async def _act(call: Callable[[], Any]) -> Any:
    """Run one action and map its refusals to the ops error shape."""
    try:
        body = await call()
    except ops_actions.ActionRefused as e:
        if e.status == 429:
            return _rate_limited(e.retry_after or 60)
        return _err(e.status, e.code)
    except OpsBadRequest as e:
        return _err(400, e.code)
    except OpsNotFound:
        return _err(404, "not_found")
    except OpsDataUnavailable:
        return _err(503, "data_unavailable")
    return {"generated_at": _generated_at(), **body}


@router.post("/workspaces/{ws}/actions/cancel", dependencies=_ACTION_GUARDS)
async def action_cancel(
    request: Request,
    ws: str,
    body: ActionRequest = Body(...),
    user: UserInfo = Depends(require_live_admin),
) -> Any:
    """Soft cancel of the running pipeline (no-op when it is not busy)."""
    actions = _actions(request)

    async def call() -> dict[str, Any]:
        action = ops_actions.build_call(
            user=user,
            request=request,
            action="cancel",
            workspace=ws,
            reason=body.reason,
        )
        return await actions.cancel(action)

    return await _act(call)


@router.post("/workspaces/{ws}/actions/run", dependencies=_ACTION_GUARDS)
async def action_run(
    request: Request,
    ws: str,
    body: RunRequest = Body(...),
    user: UserInfo = Depends(require_live_admin),
) -> Any:
    """Run the pipeline now for one workspace; ``dry_run`` returns what it
    would process (pending, failed incl. user-cancelled) and changes nothing."""
    actions = _actions(request)

    async def call() -> dict[str, Any]:
        if body.dry_run:
            try:
                validate_workspace(ws)
            except OpsBadRequest:
                raise ops_actions.ActionRefused(400, "invalid_workspace")
            return await actions.run_preview(ws)
        action = ops_actions.build_call(
            user=user,
            request=request,
            action="run",
            workspace=ws,
            reason=body.reason,
            params={"override_pause": body.override_pause},
        )
        return await actions.run(action, body.override_pause)

    return await _act(call)


@router.post("/workspaces/{ws}/actions/drain-email", dependencies=_ACTION_GUARDS)
async def action_drain_email(
    request: Request,
    ws: str,
    body: ActionRequest = Body(...),
    user: UserInfo = Depends(require_live_admin),
) -> Any:
    """Ask the email re-sync drainer to retry now (once a minute per workspace)."""
    actions = _actions(request)

    async def call() -> dict[str, Any]:
        action = ops_actions.build_call(
            user=user,
            request=request,
            action="drain_email",
            workspace=ws,
            reason=body.reason,
        )
        return await actions.drain_email(action)

    return await _act(call)


@router.post(
    "/workspaces/{ws}/actions/release-busy",
    dependencies=[*_ACTION_GUARDS, Depends(require_operator)],
)
async def action_release_busy(
    request: Request,
    ws: str,
    body: ReleaseBusyRequest = Body(...),
    user: UserInfo = Depends(require_live_admin),
) -> Any:
    """Release the busy slot of a dead worker (operator, Gunicorn only, typed
    workspace name, compare-and-set on the run and its start time)."""
    actions = _actions(request)

    async def call() -> dict[str, Any]:
        if body.confirm.strip() != ws:
            raise ops_actions.ActionRefused(400, "confirm_mismatch")
        action = ops_actions.build_call(
            user=user,
            request=request,
            action="release_busy",
            workspace=ws,
            reason=body.reason,
            params={
                "expected_run_id": body.expected_run_id,
                "expected_job_start": body.expected_job_start,
            },
        )
        return await actions.release_busy(
            action,
            mode=process_mode(),
            expected_run_id=body.expected_run_id,
            expected_job_start=body.expected_job_start,
        )

    return await _act(call)


@router.post(
    "/workspaces/{ws}/actions/release-reservations",
    dependencies=[*_ACTION_GUARDS, Depends(require_operator)],
)
async def action_release_reservations(
    request: Request,
    ws: str,
    body: ReleaseReservationsRequest = Body(...),
    user: UserInfo = Depends(require_live_admin),
) -> Any:
    """Release a dead worker's ``scanning`` flag and its share of
    ``pending_enqueues`` (operator, Gunicorn only, typed workspace name,
    compare-and-set on what the operator saw)."""
    actions = _actions(request)

    async def call() -> dict[str, Any]:
        if body.confirm.strip() != ws:
            raise ops_actions.ActionRefused(400, "confirm_mismatch")
        worker_id = ops_logs.parse_hex_id(body.worker_id, "invalid_worker_id")
        action = ops_actions.build_call(
            user=user,
            request=request,
            action="release_reservations",
            workspace=ws,
            reason=body.reason,
            params={
                "worker_id": worker_id,
                "expected_scan_started_at": body.expected_scan_started_at,
                "expected_pending": body.expected_pending,
            },
            target=ws,
        )
        return await actions.release_reservations(
            action,
            mode=process_mode(),
            worker_id=worker_id,
            expected_scan_started_at=body.expected_scan_started_at,
            expected_pending=body.expected_pending,
        )

    return await _act(call)


@router.post("/reveal", dependencies=[*_ACTION_GUARDS, Depends(require_operator)])
async def reveal(
    request: Request,
    body: RevealRequest = Body(...),
    user: UserInfo = Depends(require_live_admin),
) -> Any:
    """One document field (file name, error) or the live job name, unmasked
    but still secret-redacted (operator, reason, audited)."""
    actions = _actions(request)

    async def call() -> dict[str, Any]:
        if body.kind not in ops_actions.REVEAL_KINDS:
            raise ops_actions.ActionRefused(400, "invalid_kind")
        action = ops_actions.build_call(
            user=user,
            request=request,
            action="reveal",
            workspace=body.workspace,
            reason=body.reason,
            params={"kind": body.kind, "id": body.id},
            target=body.id or body.workspace,
        )
        return await actions.reveal(action, body.kind, body.id)

    return await _act(call)


# -- Audit (Activity tab) -------------------------------------------------------------

AUDIT_DEFAULT_DAYS = 30
AUDIT_MAX_DAYS = 400
AUDIT_PAGE_DEFAULT = 50
AUDIT_PAGE_MAX = 200
AUDIT_EXPORT_MAX = 10000
_AUDIT_PHASES = ("intent", "result")


def _audit_filter(values: dict[str, Any]) -> AuditFilter:
    now = datetime.now(timezone.utc)
    end = _parse_time(values.get("to"), now)
    start = _parse_time(values.get("from"), end - timedelta(days=AUDIT_DEFAULT_DAYS))
    if end <= start or end - start > timedelta(days=AUDIT_MAX_DAYS):
        raise OpsBadRequest("invalid_range")
    phase = values.get("phase") or None
    if phase is not None and phase not in _AUDIT_PHASES:
        raise OpsBadRequest("invalid_phase")
    out: dict[str, Any] = {"start": start, "end": end, "phase": phase}
    for name, limit in (("actor", 255), ("action", 48), ("workspace", 255)):
        value = values.get(name)
        if value is None or value == "":
            continue
        value = str(value).strip()
        if not value or len(value) > limit:
            raise OpsBadRequest(f"invalid_{name}")
        out[name] = value
    return AuditFilter(**out)


def _audit_cursor(item: dict[str, Any]) -> str:
    return f"{item['ts']},{item['id']}"


@router.get("/audit")
async def audit(
    request: Request,
    actor: Optional[str] = Query(None, max_length=255),
    action: Optional[str] = Query(None, max_length=48),
    workspace: Optional[str] = Query(None, max_length=255),
    phase: Optional[str] = Query(None, max_length=8),
    from_: Optional[str] = Query(None, alias="from", max_length=40),
    to: Optional[str] = Query(None, max_length=40),
    before: Optional[str] = Query(None, max_length=80),
    limit: int = Query(AUDIT_PAGE_DEFAULT, ge=1, le=AUDIT_PAGE_MAX),
) -> dict[str, Any]:
    """Audit rows (console actions, reveals, exports, searches and the
    existing admin mutations), newest first on the ``(ts, id)`` keyset;
    ``next_before`` pages back. Default window 30 days, at most 400."""
    service = _service(request)

    async def call() -> dict[str, Any]:
        f = _audit_filter(
            {
                "actor": actor,
                "action": action,
                "workspace": workspace,
                "phase": phase,
                "from": from_,
                "to": to,
            }
        )
        cursor = ops_logs.parse_before(before)
        rows = await service._q(lambda: service.store.audit_page(f, cursor, limit + 1))
        items = [audit_view(r) for r in rows[:limit]]
        return {
            "items": items,
            "next_before": _audit_cursor(items[-1]) if len(rows) > limit else None,
            "limit": limit,
            "from": f.start.isoformat(),
            "to": f.end.isoformat(),
        }

    return await _answer(
        service,
        call,
        {"items": [], "next_before": None, "limit": limit},
        needs_docs=False,
    )


class AuditExportRequest(BaseModel):
    filters: dict[str, Any] = Field(default_factory=dict)
    reason: str = Field(..., min_length=3, max_length=512)


@router.post(
    "/audit/export",
    dependencies=[*_POST_GUARDS, Depends(require_operator)],
)
async def audit_export(
    request: Request,
    body: AuditExportRequest = Body(...),
    user: UserInfo = Depends(require_live_admin),
) -> Response:
    """CSV of the audit rows matching ``filters`` (at most 10 000, newest
    first), formula-escaped. Operator-only; the export is itself audited and
    refused when its intent row cannot be written."""
    service = _service(request)
    if not service.available:
        return _err(503, "data_unavailable")
    retry_after = await _export_retry_after(service, user.username)
    if retry_after is not None:
        return _rate_limited(retry_after)
    try:
        f = _audit_filter(
            {
                str(k): None if v is None else str(v)
                for k, v in body.filters.items()
                if k in ("actor", "action", "workspace", "phase", "from", "to")
            }
        )
    except OpsBadRequest as e:
        return _err(400, e.code)
    try:
        reason = ops_actions.clean_reason(body.reason)
    except ops_actions.ActionRefused as e:
        return _err(e.status, e.code)
    params = {
        **filters_digest(
            {
                "actor": f.actor,
                "action": f.action,
                "workspace": f.workspace,
                "phase": f.phase,
            }
        ),
        "window_s": int((f.end - f.start).total_seconds()),
        "format": "csv",
    }
    try:
        audit_id = await write_audit(
            service.store,
            user=user,
            action="audit_export",
            phase="intent",
            request=request,
            params=params,
            reason=reason,
        )
    except Exception as e:
        logger.warning("Ops audit export refused: audit failed (%s)", type(e).__name__)
        return _err(503, "audit_unavailable")
    try:
        rows = await service._q(
            lambda: service.store.audit_page(f, None, AUDIT_EXPORT_MAX)
        )
        outcome = "ok"
    except OpsDataUnavailable:
        rows, outcome = None, "failed"
    try:
        await write_audit(
            service.store,
            user=user,
            action="audit_export",
            phase="result",
            request=request,
            params={**params, "intent_id": audit_id, "rows": len(rows or [])},
            reason=reason,
            outcome=outcome,
        )
    except Exception as e:
        logger.warning("Ops audit export result audit failed (%s)", type(e).__name__)
    if rows is None:
        return _err(503, "data_unavailable")
    items = [audit_view(r) for r in rows]
    content = await asyncio.to_thread(audit_csv, items)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    return Response(
        content=content,
        media_type="text/csv; charset=utf-8",
        headers={
            "Content-Disposition": f'attachment; filename="ops-audit-{stamp}.csv"',
            "X-Ops-Export-Rows": str(len(items)),
            "X-Ops-Audit-Id": str(audit_id),
        },
    )


# -- Alerts, maintenance and the incident export (Activity tab) ---------------------------

ALERTS_PAGE_DEFAULT = 50
ALERT_HISTORY = 20
ALERTS_PAGE_MAX = 200
_ALERT_STATES = ("open", "resolved", "all")


def _alert_actions(request: Request) -> ops_alerts.AlertActions:
    service = _service(request)
    actions = getattr(service, "alert_actions", None)
    if not isinstance(actions, ops_alerts.AlertActions):
        actions = service.alert_actions = ops_alerts.AlertActions(service)
    return actions


async def _alert_act(call: Callable[[], Any]) -> Any:
    """Run one alert action and map its refusals to the ops error shape."""
    try:
        body = await call()
    except ops_alerts.AlertActionRefused as e:
        if e.status == 429:
            return _rate_limited(e.retry_after or 60)
        return _err(e.status, e.code)
    except OpsDataUnavailable:
        return _err(503, "data_unavailable")
    return {"generated_at": _generated_at(), **body}


async def _alert_meta(service: OpsService, now: float) -> dict[str, Any]:
    """Maintenance, mutes and the email channel, for every alerts payload."""
    mutes = await ops_alerts.mutes_state(service, now)
    channel = await ops_alerts.channel_state(service)
    return {
        "enabled": ops_alerts.alerts_enabled(),
        "email_enabled": ops_alerts.email_enabled(),
        "maintenance": await ops_alerts.maintenance_state(service, now),
        "mutes": sorted(mutes.values(), key=lambda m: m["rule"]),
        "channel": channel,
        "email": channel,
    }


def _view(row: dict[str, Any], meta: dict[str, Any], now: float) -> dict[str, Any]:
    mutes = {m["rule"]: m for m in meta.get("mutes") or []}
    channel = meta.get("channel") or {}
    return ops_alerts.alert_view(
        row,
        mutes,
        now,
        email_on=bool(meta.get("email_enabled")),
        maintenance=meta.get("maintenance") is not None,
        failing=bool(channel.get("failures")),
    )


def _alert_counts(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_severity = {s: 0 for s in ("critical", "serious", "warning")}
    for row in rows:
        if row.get("severity") in by_severity:
            by_severity[row["severity"]] += 1
    return {
        "open": len(rows),
        "acked": sum(1 for r in rows if r.get("acked_at") is not None),
        "by_severity": by_severity,
    }


def _empty_alert_meta() -> dict[str, Any]:
    return {
        "enabled": ops_alerts.alerts_enabled(),
        "email_enabled": ops_alerts.email_enabled(),
        "maintenance": None,
        "mutes": [],
        "channel": None,
        "email": None,
    }


@router.get("/alerts")
async def alerts(
    request: Request,
    state: str = Query("open", max_length=8),
    before: Optional[int] = Query(None, ge=1),
    limit: int = Query(ALERTS_PAGE_DEFAULT, ge=1, le=ALERTS_PAGE_MAX),
) -> dict[str, Any]:
    """Alert rows, newest first on the ``id`` keyset (``next_before`` pages
    back): ``open`` (default), ``resolved`` (history, 180 days) or ``all``;
    with maintenance, mutes, the email channel and open counts."""
    service = _service(request)

    async def call() -> dict[str, Any]:
        if state not in _ALERT_STATES:
            raise OpsBadRequest("invalid_state")
        now = time.time()
        store = service.store
        rows = await service._q(
            lambda: store.alerts_page(
                None if state == "all" else state, before, limit + 1
            )
        )
        meta = await _alert_meta(service, now)
        items = [_view(r, meta, now) for r in rows[:limit]]
        open_rows = await service._q(lambda: store.alerts_open(ops_alerts.OPEN_LIMIT))
        return {
            "items": items,
            "next_before": items[-1]["id"] if len(rows) > limit else None,
            "state": state,
            "limit": limit,
            "counts": _alert_counts(open_rows),
            **meta,
        }

    return await _answer(
        service,
        call,
        {
            "items": [],
            "next_before": None,
            "state": state,
            "limit": limit,
            "counts": _alert_counts([]),
            **_empty_alert_meta(),
        },
        needs_docs=False,
    )


@router.get("/alerts/rules")
async def alert_rules(
    request: Request, user: UserInfo = Depends(require_admin)
) -> dict[str, Any]:
    """Every rule with its condition, severities, whether it is emailed, its
    runbook (and link), current thresholds with their bounds, and its mute."""
    service = _service(request)

    async def call() -> dict[str, Any]:
        now = time.time()
        thresholds = await service.thresholds()
        stored = await service._q(lambda: service.store.kv_get("thresholds"))
        mutes = await ops_alerts.mutes_state(service, now)
        return {
            "rules": ops_alerts.rules_view(thresholds, stored, mutes),
            "operator": is_operator(user),
            **(await _alert_meta(service, now)),
        }

    return await _answer(
        service,
        call,
        {
            "rules": ops_alerts.rules_view(dict(DEFAULT_THRESHOLDS), {}, {}),
            "operator": is_operator(user),
            **_empty_alert_meta(),
        },
        needs_docs=False,
    )


class ThresholdsRequest(BaseModel):
    # Flat ``{key: value}`` and/or per rule ``{rule: {key: value}}``.
    thresholds: Optional[dict[str, Any]] = Field(None, max_length=64)
    rules: Optional[dict[str, Any]] = Field(None, max_length=64)
    reason: str = Field(..., min_length=3, max_length=512)


@router.put("/alerts/rules", dependencies=[*_POST_GUARDS, Depends(require_operator)])
async def update_alert_rules(
    request: Request,
    body: ThresholdsRequest = Body(...),
    user: UserInfo = Depends(require_live_admin),
) -> Any:
    """Edit thresholds (operator, audited): a number overrides the default,
    null restores it; unknown keys and values outside their bounds are
    refused. Every worker uses the new values within a minute."""
    actions = _alert_actions(request)
    service = _service(request)

    async def call() -> dict[str, Any]:
        try:
            changes = ops_alerts.flatten_changes(body.thresholds, body.rules)
        except ops_alerts.ThresholdError as e:
            raise ops_alerts.AlertActionRefused(400, e.code) from e
        out = await actions.update_thresholds(
            user=user, request=request, changes=changes, reason=body.reason
        )
        thresholds = await service.thresholds()
        stored = await service._q(lambda: service.store.kv_get("thresholds"))
        mutes = await ops_alerts.mutes_state(service, time.time())
        return {**out, "rules": ops_alerts.rules_view(thresholds, stored, mutes)}

    return await _alert_act(call)


@router.get("/alerts/{alert_id}")
async def alert_detail(
    request: Request, alert_id: int = Path(..., ge=1)
) -> dict[str, Any]:
    """One alert (the Alert drawer, and the target of email links)."""
    service = _service(request)

    async def call() -> dict[str, Any]:
        now = time.time()
        store = service.store
        row = await service._q(lambda: store.alert_get(alert_id))
        if row is None:
            raise OpsNotFound()
        meta = await _alert_meta(service, now)
        history = await service._q(
            lambda: store.alerts_history(row["fingerprint"], ALERT_HISTORY + 1)
        )
        thresholds = await service.thresholds()
        stored = await service._q(lambda: store.kv_get("thresholds"))
        mutes = {m["rule"]: m for m in meta["mutes"]}
        rule = next(
            (
                r
                for r in ops_alerts.rules_view(thresholds, stored, mutes)
                if r["rule"] == row["rule"]
            ),
            None,
        )
        return {
            "alert": _view(row, meta, now),
            "rule": rule,
            # Earlier occurrences of the same fingerprint, newest first.
            "history": [
                _view(r, meta, now) for r in history if int(r["id"]) != alert_id
            ][:ALERT_HISTORY],
            **meta,
        }

    return await _answer(
        service,
        call,
        {"alert": None, "rule": None, "history": [], **_empty_alert_meta()},
        needs_docs=False,
    )


class AckRequest(BaseModel):
    reason: str = Field(..., min_length=3, max_length=512)


@router.post("/alerts/{alert_id}/ack", dependencies=_POST_GUARDS)
async def ack_alert(
    request: Request,
    alert_id: int = Path(..., ge=1),
    body: AckRequest = Body(...),
    user: UserInfo = Depends(require_live_admin),
) -> Any:
    """Acknowledge an open alert: records who and the note; the alert stays
    firing (no reminders are emailed for it) until its rule clears."""
    actions = _alert_actions(request)
    return await _alert_act(
        lambda: actions.ack(
            user=user, request=request, alert_id=alert_id, reason=body.reason
        )
    )


class MuteRequest(BaseModel):
    minutes: int = Field(..., ge=0, le=ops_alerts.MUTE_MAX_MINUTES)
    reason: str = Field(..., min_length=3, max_length=512)


@router.post("/alerts/rules/{rule}/mute", dependencies=_POST_GUARDS)
async def mute_rule(
    request: Request,
    rule: str = Path(..., max_length=64),
    body: MuteRequest = Body(...),
    user: UserInfo = Depends(require_live_admin),
) -> Any:
    """Mute a rule's email for ``minutes`` (at most 7 days; 0 unmutes).
    Muted alerts are still recorded and shown."""
    actions = _alert_actions(request)
    return await _alert_act(
        lambda: actions.mute(
            user=user,
            request=request,
            rule=rule,
            minutes=body.minutes,
            reason=body.reason,
        )
    )


class MaintenanceRequest(BaseModel):
    # 0 ends maintenance mode (as POST /maintenance/end does).
    minutes: int = Field(..., ge=0, le=ops_alerts.MAINTENANCE_MAX_MINUTES)
    reason: str = Field(..., min_length=3, max_length=512)


@router.post("/maintenance", dependencies=_POST_GUARDS)
async def start_maintenance(
    request: Request,
    body: MaintenanceRequest = Body(...),
    user: UserInfo = Depends(require_live_admin),
) -> Any:
    """Maintenance mode for ``minutes`` (0 ends it): no alert email (alerts
    are still recorded) and the Overview shows Maintenance. Starting it
    again replaces the window."""
    actions = _alert_actions(request)
    return await _alert_act(
        lambda: actions.maintenance(
            user=user, request=request, minutes=body.minutes, reason=body.reason
        )
    )


@router.post("/maintenance/end", dependencies=_POST_GUARDS)
async def end_maintenance(
    request: Request,
    body: AckRequest = Body(...),
    user: UserInfo = Depends(require_live_admin),
) -> Any:
    """End maintenance mode now (``not_active`` when none runs)."""
    actions = _alert_actions(request)
    return await _alert_act(
        lambda: actions.maintenance(
            user=user, request=request, minutes=0, reason=body.reason
        )
    )


class ActivityExportRequest(BaseModel):
    from_: Optional[str] = Field(None, alias="from", max_length=40)
    to: Optional[str] = Field(None, max_length=40)
    reason: str = Field(..., min_length=3, max_length=512)

    model_config = {"populate_by_name": True}


@router.post(
    "/activity/export",
    dependencies=[*_POST_GUARDS, Depends(require_operator)],
)
async def activity_export(
    request: Request,
    body: ActivityExportRequest = Body(...),
    user: UserInfo = Depends(require_live_admin),
) -> Response:
    """Incident timeline as NDJSON (operator, audited): a meta line, then
    alerts, audit rows, runs and markers in the window (default the last
    24 h, at most 31 days), oldest first, at most 10 000 lines. No log text;
    already redacted. Refused when its intent row cannot be written."""
    service = _service(request)
    if not service.available:
        return _err(503, "data_unavailable")
    retry_after = await _export_retry_after(service, user.username)
    if retry_after is not None:
        return _rate_limited(retry_after)
    now = datetime.now(timezone.utc)
    try:
        start = _parse_time(body.from_, None) if body.from_ else None
        end = _parse_time(body.to, now) if body.to else None
        start, end = ops_alerts.export_window(start, end, now)
        reason = ops_alerts.clean_reason(body.reason)
    except OpsBadRequest as e:
        return _err(400, e.code)
    except ops_alerts.AlertActionRefused as e:
        return _err(e.status, e.code)
    params = {"window_s": int((end - start).total_seconds()), "format": "ndjson"}
    try:
        audit_id = await write_audit(
            service.store,
            user=user,
            action="activity_export",
            phase="intent",
            request=request,
            params=params,
            reason=reason,
        )
    except Exception as e:
        logger.warning(
            "Ops activity export refused: audit failed (%s)", type(e).__name__
        )
        return _err(503, "audit_unavailable")
    try:
        lines, meta = await ops_alerts.timeline_lines(service, start, end)
        outcome = "ok"
    except OpsDataUnavailable:
        lines, meta, outcome = None, None, "failed"
    try:
        await write_audit(
            service.store,
            user=user,
            action="activity_export",
            phase="result",
            request=request,
            params={
                **params,
                "intent_id": audit_id,
                "rows": len(lines or []),
                "truncated": (meta or {}).get("truncated") or [],
            },
            reason=reason,
            outcome=outcome,
        )
    except Exception as e:
        logger.warning("Ops activity export result audit failed (%s)", type(e).__name__)
    if lines is None or meta is None:
        return _err(503, "data_unavailable")
    meta["audit_id"] = audit_id
    content = await asyncio.to_thread(ops_alerts.ndjson, lines, meta)
    stamp = now.strftime("%Y%m%d-%H%M%S")
    return Response(
        content=content,
        media_type="application/x-ndjson",
        headers={
            "Content-Disposition": f'attachment; filename="ops-incident-{stamp}.ndjson"',
            "X-Ops-Export-Rows": str(len(lines)),
            "X-Ops-Audit-Id": str(audit_id),
        },
    )
