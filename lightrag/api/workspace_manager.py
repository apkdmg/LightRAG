"""
Workspace Manager for Multi-Tenant LightRAG Server.

Provides workspace management with LRU caching of LightRAG instances, enabling a
single server to serve multiple users with isolated workspaces.

Instances are produced by an injected ``instance_factory`` callable, so this
module stays fully decoupled from how a LightRAG instance is constructed — the
server owns that logic and passes a factory in.
"""

import asyncio
import logging
import re
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Dict, List, Optional, Tuple

from fastapi import HTTPException, status

from lightrag import LightRAG

logger = logging.getLogger("lightrag.api.workspace_manager")


@dataclass
class WorkspaceInfo:
    """Information about a workspace."""

    workspace_id: str
    """Unique identifier for the workspace (derived from username)."""

    owner_username: str
    """Username of the workspace owner."""

    created_at: float
    """Unix timestamp when the workspace was created."""

    last_accessed_at: float
    """Unix timestamp when the workspace was last accessed."""

    access_count: int
    """Number of times the workspace has been accessed."""

    is_active: bool
    """Whether the workspace is currently loaded in memory."""


class WorkspaceDeletionInProgress(HTTPException):
    """Raised for requests to a workspace that is being deleted."""

    def __init__(self, workspace_id: str):
        super().__init__(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Workspace '{workspace_id}' is being deleted",
        )


def sanitize_workspace_id(username: str) -> str:
    """
    Convert a username to a valid workspace ID.

    Replaces invalid characters with underscores and ensures the ID
    is safe for use in file paths and database identifiers.

    Args:
        username: The username to sanitize.

    Returns:
        A sanitized workspace ID string.
    """
    # Replace @ and . with underscores, remove other special chars
    workspace_id = re.sub(r"[^a-zA-Z0-9_-]", "_", username.lower())
    # Remove consecutive underscores
    workspace_id = re.sub(r"_+", "_", workspace_id)
    # Remove leading/trailing underscores
    workspace_id = workspace_id.strip("_")
    # Ensure non-empty
    if not workspace_id:
        workspace_id = "default"
    return workspace_id


class WorkspaceManager:
    """
    Manages LightRAG instances for multiple workspaces with LRU caching.

    Maintains a pool of active LightRAG instances, creating new ones on demand
    via the injected ``instance_factory`` and evicting the least-recently-used
    instance when the pool reaches capacity. Native multimodal processing is a
    property of each LightRAG instance (LightRAG 1.5.0), so the manager itself
    is engine-agnostic.

    Attributes:
        max_instances: Maximum number of LightRAG instances to keep in memory.
        ttl_minutes: Time-to-live for inactive instances (not currently enforced).
    """

    def __init__(
        self,
        instance_factory: Callable[[str], LightRAG],
        max_instances: int = 100,
        ttl_minutes: int = 60,
        on_instance_ready: Optional[Callable[[LightRAG, str], Awaitable[None]]] = None,
        instance_is_stale: Optional[Callable[[str, float], Awaitable[bool]]] = None,
    ):
        """
        Initialize the WorkspaceManager.

        Args:
            instance_factory: Callable that builds an un-initialized LightRAG
                instance for a given workspace id. The manager calls
                ``initialize_storages()`` on the result and owns its lifecycle
                (eviction / shutdown call ``finalize_storages()``).
            max_instances: Maximum number of instances to keep in memory.
            ttl_minutes: Time-to-live for inactive instances.
            on_instance_ready: Optional async hook invoked with
                ``(rag, workspace_id)`` right after ``initialize_storages()``,
                before the instance is served. Used to apply per-workspace
                provider overrides; kept generic so the manager stays decoupled.
            instance_is_stale: Optional async check ``(workspace_id,
                created_at) -> bool`` run on a cache hit. True rebuilds the
                instance; used to drop instances of a workspace another worker
                deleted after they were built.
        """
        self._instance_factory = instance_factory
        self._max_instances = max_instances
        self._ttl_minutes = ttl_minutes
        self._on_instance_ready = on_instance_ready
        self._instance_is_stale = instance_is_stale

        # LRU cache: workspace_id -> (LightRAG, created_at, last_accessed, access_count)
        self._instances: OrderedDict[str, Tuple[LightRAG, float, float, int]] = (
            OrderedDict()
        )
        self._lock = asyncio.Lock()

        # Track workspace metadata (persists even after eviction)
        self._workspace_metadata: Dict[str, Dict[str, Any]] = {}

        # Workspaces being deleted: no instance is served or rebuilt for them
        self._deleting: set[str] = set()

        logger.info(
            f"WorkspaceManager initialized with max_instances={max_instances}, "
            f"ttl_minutes={ttl_minutes}"
        )

    @property
    def active_instance_count(self) -> int:
        """Return the number of active LightRAG instances in memory."""
        return len(self._instances)

    @property
    def max_instances(self) -> int:
        """Return the maximum number of instances allowed."""
        return self._max_instances

    def loaded_instances(self) -> list[LightRAG]:
        """Instances already in memory. Reading this loads nothing."""
        return [entry[0] for entry in self._instances.values()]

    def loaded_instance(self, workspace_id: str) -> Optional[LightRAG]:
        """The workspace's instance if it is in memory, else None. Loads nothing."""
        entry = self._instances.get(workspace_id)
        return entry[0] if entry is not None else None

    async def _create_instance(self, workspace_id: str) -> LightRAG:
        """Build and initialize a new LightRAG instance for a workspace."""
        rag = self._instance_factory(workspace_id)
        await rag.initialize_storages()
        if self._on_instance_ready is not None:
            try:
                await self._on_instance_ready(rag, workspace_id)
            except Exception as e:
                # An override-application failure must not take the instance
                # down; it simply continues on the system-default provider.
                logger.error(
                    f"on_instance_ready hook failed for workspace '{workspace_id}': {e}"
                )
        logger.info(
            f"LightRAG instance created and initialized for workspace: {workspace_id}"
        )
        return rag

    async def invalidate(self, workspace_id: str) -> bool:
        """Finalize and drop a cached instance WITHOUT deleting its data/metadata.

        Used to apply per-workspace configuration changes (e.g. BYO provider
        credentials) with no server restart: the next request for the workspace
        rebuilds a fresh instance, which re-runs ``on_instance_ready`` and picks
        up the new configuration. Returns True if an instance was evicted.

        This is non-destructive (unlike :meth:`delete_workspace`): the
        workspace's stored data and metadata are untouched.
        """
        async with self._lock:
            entry = self._instances.pop(workspace_id, None)
            if entry is None:
                return False
            rag = entry[0]
            try:
                await rag.finalize_storages()
            except Exception as e:
                logger.error(
                    f"Error finalizing storage during invalidate for "
                    f"{workspace_id}: {e}"
                )
            logger.info(f"Invalidated cached instance for workspace: {workspace_id}")
            return True

    async def get_instance(self, workspace_id: str) -> LightRAG:
        """
        Get or create a LightRAG instance for the specified workspace.

        If an instance exists in the cache it is moved to the most-recently-used
        position; otherwise a new instance is created and LRU eviction runs if
        the pool is at capacity.

        Args:
            workspace_id: The workspace identifier (typically a sanitized username).

        Returns:
            The LightRAG instance for the workspace.
        """
        async with self._lock:
            if workspace_id in self._deleting:
                raise WorkspaceDeletionInProgress(workspace_id)

            if workspace_id in self._instances and self._instance_is_stale:
                created_at = self._instances[workspace_id][1]
                if await self._instance_is_stale(workspace_id, created_at):
                    logger.info(
                        f"Rebuilding stale instance for workspace: {workspace_id}"
                    )
                    await self._finalize(
                        self._instances.pop(workspace_id)[0], workspace_id
                    )

            if workspace_id in self._instances:
                # Move to end (most recently used) and update access time
                rag, created_at, _, count = self._instances.pop(workspace_id)
                self._instances[workspace_id] = (
                    rag,
                    created_at,
                    time.time(),
                    count + 1,
                )
                logger.debug(f"Cache hit for workspace: {workspace_id}")
                return rag

            logger.info(f"Creating new LightRAG instance for workspace: {workspace_id}")
            rag = await self._create_instance(workspace_id)

            # Evict LRU if over capacity
            while len(self._instances) >= self._max_instances:
                await self._evict_lru()

            now = time.time()
            self._instances[workspace_id] = (rag, now, now, 1)

            # Update metadata
            if workspace_id not in self._workspace_metadata:
                self._workspace_metadata[workspace_id] = {
                    "created_at": now,
                    "owner_username": workspace_id,  # may be set properly by caller
                }
            self._workspace_metadata[workspace_id]["last_accessed_at"] = now

            return rag

    async def get_lightrag_instance(self, workspace_id: str) -> LightRAG:
        """
        Get the LightRAG instance for a workspace.

        Retained as a distinct name for callers (e.g. graph routes) that
        previously needed to distinguish RAG engines; with native multimodal it
        is simply equivalent to :meth:`get_instance`.
        """
        return await self.get_instance(workspace_id)

    async def _evict_lru(self) -> None:
        """
        Evict the least recently used instance from the cache.

        This properly finalizes the storage before removing the instance.
        """
        if not self._instances:
            return

        # Get oldest (first item in OrderedDict)
        workspace_id, (rag, created_at, last_accessed, count) = next(
            iter(self._instances.items())
        )

        logger.info(
            f"Evicting LRU workspace: {workspace_id} "
            f"(created: {created_at:.0f}, last_access: {last_accessed:.0f}, "
            f"access_count: {count})"
        )

        # Finalize storages before eviction
        try:
            await rag.finalize_storages()
        except Exception as e:
            logger.error(f"Error finalizing storage for workspace {workspace_id}: {e}")

        del self._instances[workspace_id]

    async def create_workspace(
        self, workspace_id: str, owner_username: str
    ) -> WorkspaceInfo:
        """
        Create a new workspace and pre-initialize its instance (admin API).

        Args:
            workspace_id: The workspace identifier.
            owner_username: The username of the workspace owner.

        Returns:
            Information about the created workspace.
        """
        now = time.time()

        # Store metadata
        self._workspace_metadata[workspace_id] = {
            "created_at": now,
            "last_accessed_at": now,
            "owner_username": owner_username,
        }

        # Pre-initialize the instance
        await self.get_instance(workspace_id)

        return WorkspaceInfo(
            workspace_id=workspace_id,
            owner_username=owner_username,
            created_at=now,
            last_accessed_at=now,
            access_count=1,
            is_active=True,
        )

    def is_known(self, workspace_id: str) -> bool:
        """Whether this process has served or created the workspace."""
        return workspace_id in self._workspace_metadata

    async def begin_deletion(self, workspace_id: str) -> LightRAG:
        """Mark a workspace as being deleted and return its instance.

        Until :meth:`end_deletion`, requests for the workspace get HTTP 409 and
        no new instance is built, so nothing recreates storage mid-purge. The
        returned instance is the one the purge drops storages through; once
        they are dropped, :meth:`discard_instance` closes it.
        """
        rag = await self.get_instance(workspace_id)
        async with self._lock:
            if workspace_id in self._deleting:
                raise WorkspaceDeletionInProgress(workspace_id)
            self._deleting.add(workspace_id)
        return rag

    async def discard_instance(self, workspace_id: str) -> None:
        """Finalize and forget a deleted workspace's instance and metadata."""
        async with self._lock:
            entry = self._instances.pop(workspace_id, None)
            if entry is not None:
                await self._finalize(entry[0], workspace_id)
            self._workspace_metadata.pop(workspace_id, None)

    async def end_deletion(self, workspace_id: str) -> None:
        """Serve the workspace again (after a purge, a fresh, empty one)."""
        async with self._lock:
            self._deleting.discard(workspace_id)

    @staticmethod
    async def _finalize(rag: LightRAG, workspace_id: str) -> None:
        try:
            await rag.finalize_storages()
        except Exception as e:
            logger.error(f"Error finalizing storage for workspace {workspace_id}: {e}")

    def _workspace_info(
        self, workspace_id: str, persisted: Optional[Dict[str, Any]] = None
    ) -> WorkspaceInfo:
        """Combine this process's metadata with what storage recorded."""
        metadata = self._workspace_metadata.get(workspace_id, {})
        persisted = persisted or {}
        is_active = workspace_id in self._instances
        access_count = 0
        if is_active:
            _, _, _, access_count = self._instances[workspace_id]

        return WorkspaceInfo(
            workspace_id=workspace_id,
            owner_username=persisted.get("owner_username")
            or metadata.get("owner_username", workspace_id),
            created_at=persisted.get("created_at") or metadata.get("created_at", 0),
            last_accessed_at=max(
                metadata.get("last_accessed_at", 0),
                persisted.get("last_accessed_at", 0),
            ),
            access_count=access_count,
            is_active=is_active,
        )

    def list_workspaces(
        self,
        page: int = 1,
        page_size: int = 50,
        persisted: Optional[Dict[str, Dict[str, Any]]] = None,
        search: Optional[str] = None,
    ) -> Tuple[List[WorkspaceInfo], int]:
        """
        List all known workspaces with pagination.

        Args:
            page: Page number (1-indexed).
            page_size: Number of items per page.
            persisted: Workspaces found in storage, by id. This process only
                remembers workspaces it has served since startup, so without
                this the list is incomplete after a restart.
            search: Keep only workspaces whose id or owner contains this,
                ignoring case.

        Returns:
            Tuple of (list of WorkspaceInfo, total count after the search).
        """
        persisted = persisted or {}
        all_workspaces = [
            self._workspace_info(workspace_id, persisted.get(workspace_id))
            for workspace_id in {*self._workspace_metadata, *persisted}
        ]
        if search:
            needle = search.lower()
            all_workspaces = [
                w
                for w in all_workspaces
                if needle in w.workspace_id.lower()
                or needle in (w.owner_username or "").lower()
            ]

        # Most recently accessed first; the id keeps pages stable on ties
        all_workspaces.sort(key=lambda w: (-w.last_accessed_at, w.workspace_id))

        # Paginate
        total = len(all_workspaces)
        start = (page - 1) * page_size
        end = start + page_size

        return all_workspaces[start:end], total

    def get_workspace_info(
        self, workspace_id: str, persisted: Optional[Dict[str, Any]] = None
    ) -> Optional[WorkspaceInfo]:
        """
        Get information about a specific workspace.

        Args:
            workspace_id: The workspace identifier.
            persisted: This workspace's record from storage, if it has one.

        Returns:
            WorkspaceInfo if found, None otherwise.
        """
        if workspace_id not in self._workspace_metadata and persisted is None:
            return None

        return self._workspace_info(workspace_id, persisted)

    async def shutdown(self) -> None:
        """
        Gracefully shut down the workspace manager.

        Finalizes all active instances and clears the cache.
        """
        logger.info("Shutting down WorkspaceManager...")

        async with self._lock:
            for workspace_id, (rag, _, _, _) in list(self._instances.items()):
                try:
                    logger.info(f"Finalizing workspace: {workspace_id}")
                    await rag.finalize_storages()
                except Exception as e:
                    logger.error(
                        f"Error finalizing workspace {workspace_id} during shutdown: {e}"
                    )

            self._instances.clear()

        logger.info("WorkspaceManager shutdown complete")
