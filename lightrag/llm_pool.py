"""A shared pool of LLM providers for one job, used by every workspace.

A pool holds an ordered list of members. Each member is one provider endpoint
with a limit on how many calls it runs at a time. The rule the pool applies:

* Subscription members (flat rate: a call costs nothing extra) are always
  tried before pay-as-you-go members. Inside each kind the configured order
  holds.
* An ingestion call may queue for subscription capacity, for as long as each
  member's wait budget allows, before a pay-as-you-go member is used.
* An interactive call takes a subscription place only if one is free at that
  moment; otherwise it goes to pay-as-you-go at once. It never uses a
  bulk-only member.
* A member that rejects a call is rested, for a time that doubles on every
  further rejection, and is tried again with a single call afterwards.

Nothing here knows a provider by name. A member is described by generic
properties, and outcomes are judged from the HTTP status of the error.

The pool lives in one event loop of one process. Calls run in the caller's own
task: nothing is parked on a worker, so cancelling the caller cancels the wait.
A response that is an async iterator is returned as it is and its place is
released at once; pooled jobs are expected not to stream to the caller.
"""

from __future__ import annotations

import asyncio
import time
from collections import deque
from dataclasses import dataclass, field, replace
from typing import (
    Any,
    Awaitable,
    Callable,
    Generic,
    Iterable,
    Optional,
    Protocol,
    TypeVar,
)

from lightrag.utils import logger

T = TypeVar("T")

SUBSCRIPTION = "subscription"
PAYG = "payg"
BILLING_KINDS = (SUBSCRIPTION, PAYG)

# What an error from a member means for the pool.
REJECTED = "rejected"  # too many calls or rate limited: rest briefly, next member
QUOTA = "quota"  # plan or budget used up: rest long, quietly, next member
DENIED = "denied"  # key refused: rest long, next member
UNAVAILABLE = "unavailable"  # timeout, connection, server error: next member
FATAL = "fatal"  # the call itself is at fault: no other member would help

_REST_BASE = {REJECTED: 5.0, UNAVAILABLE: 5.0, QUOTA: 600.0, DENIED: 600.0}
_REST_CAP = {REJECTED: 300.0, UNAVAILABLE: 300.0, QUOTA: 3600.0, DENIED: 3600.0}
# A member is rested for being unavailable only after this many failures in a row.
_UNAVAILABLE_STREAK = 3
# When every usable member is resting, a call waits for the first to return
# only if that is this close; otherwise it fails so the caller can pause.
_MAX_REST_WAIT = 60.0
_DEFAULT_CALL_SECONDS = 10.0
_CALL_SECONDS_WEIGHT = 0.2


@dataclass(frozen=True)
class PoolMember:
    """One provider endpoint in a pool.

    ``name`` identifies the member in records and in the admin API; it is not
    interpreted. ``wait_budget`` is how long an ingestion call may queue for
    this member, in seconds; zero means never queue for it.
    """

    name: str
    billing: str
    limit: int
    enabled: bool = True
    bulk_only: bool = False
    wait_budget: float = 0.0
    timeout: Optional[float] = None

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("A pool member needs a name")
        if self.billing not in BILLING_KINDS:
            raise ValueError(
                f"Member {self.name!r}: billing must be one of {BILLING_KINDS}"
            )
        if self.limit < 1:
            raise ValueError(f"Member {self.name!r}: limit must be at least 1")
        if self.wait_budget < 0:
            raise ValueError(f"Member {self.name!r}: wait_budget cannot be negative")
        if self.timeout is not None and self.timeout <= 0:
            raise ValueError(f"Member {self.name!r}: timeout must be positive")


@dataclass(frozen=True)
class PoolConfig:
    """Members in their configured order, and the per-workspace cap.

    ``workspace_limit`` is the most calls one workspace may have running in
    the pool at a time, counted apart for interactive and ingestion calls so
    that ingestion cannot shut a workspace's own queries out.
    """

    members: tuple[PoolMember, ...]
    workspace_limit: int = 8

    def __post_init__(self) -> None:
        names = [m.name for m in self.members]
        if len(set(names)) != len(names):
            raise ValueError("Pool member names must be unique")
        if self.workspace_limit < 1:
            raise ValueError("workspace_limit must be at least 1")

    def ordered(self) -> tuple[PoolMember, ...]:
        """Enabled members, subscriptions first, configured order inside each."""
        live = [m for m in self.members if m.enabled]
        return tuple(
            [m for m in live if m.billing == SUBSCRIPTION]
            + [m for m in live if m.billing == PAYG]
        )


@dataclass(frozen=True)
class PoolAttempt:
    """One try on one member that did not produce the answer."""

    member: str
    outcome: str
    error: str


@dataclass(frozen=True)
class PoolResult(Generic[T]):
    """An answer, the member that gave it, and what it took to get there."""

    value: T
    member: PoolMember
    queue_seconds: float
    call_seconds: float
    attempts: tuple[PoolAttempt, ...] = ()


class PoolExhaustedError(RuntimeError):
    """No member could take the call.

    Raised ``from`` the last provider error, so code that walks the cause
    chain for an HTTP status (the provider rejection pause) still finds it.
    """

    def __init__(self, message: str, attempts: Iterable[PoolAttempt] = ()):
        super().__init__(message)
        self.attempts = tuple(attempts)


def _status_code(exc: BaseException) -> Optional[int]:
    code = getattr(exc, "status_code", None)
    if isinstance(code, int):
        return code
    code = getattr(getattr(exc, "response", None), "status_code", None)
    return code if isinstance(code, int) else None


def classify_error(exc: BaseException) -> str:
    """Judge a member's error from generic signals only.

    The HTTP status decides when there is one. Without a status, a timeout or
    a connection failure means the member is unavailable; anything else is
    the call's own fault.
    """
    seen: set[int] = set()
    current: Optional[BaseException] = exc
    while current is not None and id(current) not in seen and len(seen) < 16:
        seen.add(id(current))
        code = _status_code(current)
        if code is not None:
            if code == 429:
                return REJECTED
            if code in (402, 412):
                return QUOTA
            if code in (401, 403):
                return DENIED
            if code in (408, 409, 425) or code >= 500:
                return UNAVAILABLE
            return FATAL
        if isinstance(current, (asyncio.TimeoutError, TimeoutError, ConnectionError)):
            return UNAVAILABLE
        name = type(current).__name__
        if "Timeout" in name or "Connection" in name:
            return UNAVAILABLE
        current = current.__cause__ or current.__context__
    return FATAL


def _short(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"[:200]


@dataclass
class _MemberState:
    in_flight: int = 0
    rest_until: float = 0.0
    rest_started: float = float("-inf")
    rest_seconds: float = 0.0
    rest_outcome: str = ""
    probing: bool = False
    probe_out: bool = False
    failures_in_a_row: int = 0
    call_seconds: float = _DEFAULT_CALL_SECONDS
    last_error: Optional[BaseException] = None
    answered: int = 0
    rejected: int = 0
    failed: int = 0


@dataclass(eq=False)
class _Waiter:
    workspace: str
    interactive: bool
    members: frozenset[str]
    future: "asyncio.Future[Optional[PoolMember]]" = field(repr=False, default=None)  # type: ignore[assignment]


class ProviderPool:
    """Share a job's providers between all workspaces. See the module docstring."""

    def __init__(
        self,
        config: PoolConfig,
        *,
        classify: Callable[[BaseException], str] = classify_error,
        clock: Callable[[], float] = time.monotonic,
        name: str = "llm",
    ):
        self._config = config
        self._classify = classify
        self._clock = clock
        self.name = name
        self._states: dict[str, _MemberState] = {
            m.name: _MemberState() for m in config.members
        }
        # (interactive, workspace) -> waiters in arrival order.
        self._queues: dict[tuple[bool, str], deque[_Waiter]] = {}
        self._running: dict[tuple[bool, str], int] = {}
        # Higher means served more recently; workspaces never served sort first.
        self._served: dict[str, int] = {}
        self._turn = 0
        # Member name -> calls queued that would take a place on it.
        self._waiting_on: dict[str, int] = {}
        # Member name -> workspace -> places that workspace holds on it now.
        self._held: dict[str, dict[str, int]] = {}
        self._timer: Optional[asyncio.TimerHandle] = None

    # ------------------------------------------------------------------ config

    @property
    def config(self) -> PoolConfig:
        return self._config

    def reconfigure(self, config: PoolConfig) -> None:
        """Apply a new configuration to the running pool.

        State is kept for members that keep their name. Calls already running
        finish on the member they hold. Waiting calls are matched again against
        the new members.
        """
        for member in config.members:
            self._states.setdefault(member.name, _MemberState())
        kept = {m.name for m in config.members}
        for name in list(self._states):
            if name not in kept and self._states[name].in_flight == 0:
                del self._states[name]
        self._config = config
        self._release_stranded()
        self._dispatch()

    # ------------------------------------------------------------------- state

    def _member(self, name: str) -> Optional[PoolMember]:
        for member in self._config.members:
            if member.name == name:
                return member
        return None

    def _resting(self, name: str) -> bool:
        return self._states[name].rest_until > self._clock()

    def _capacity(self, member: PoolMember) -> int:
        state = self._states[member.name]
        if self._resting(member.name):
            return 0
        if state.probing:
            return 0 if state.probe_out else 1
        return max(0, member.limit - state.in_flight)

    def _estimated_wait(self, member: PoolMember) -> float:
        """Calls ahead times the measured call time, divided by the limit."""
        if self._capacity(member) > 0:
            return 0.0
        ahead = self._waiting_on.get(member.name, 0)
        return (ahead + 1) * self._states[member.name].call_seconds / member.limit

    def _usable(self, member: PoolMember, interactive: bool) -> bool:
        return member.enabled and not (interactive and member.bulk_only)

    # ---------------------------------------------------------------- dispatch

    def _dispatch(self) -> None:
        """Give every free place to the waiter whose turn it is."""
        for member in self._config.ordered():
            while self._capacity(member) > 0:
                waiter = self._next_waiter(member)
                if waiter is None:
                    break
                self._grant(waiter, member)
        self._arm_timer()

    def _next_waiter(self, member: PoolMember) -> Optional[_Waiter]:
        for interactive in (True, False):
            if interactive and member.bulk_only:
                continue
            keys = [
                key
                for key, queue in self._queues.items()
                if key[0] is interactive
                and queue
                and self._running.get(key, 0) < self._config.workspace_limit
            ]
            keys.sort(key=lambda key: self._served.get(key[1], 0))
            for key in keys:
                for waiter in self._queues[key]:
                    if member.name in waiter.members:
                        return waiter
        return None

    def _grant(self, waiter: _Waiter, member: PoolMember) -> None:
        key = (waiter.interactive, waiter.workspace)
        self._remove(waiter)
        state = self._states[member.name]
        state.in_flight += 1
        if state.probing:
            state.probe_out = True
        self._running[key] = self._running.get(key, 0) + 1
        held = self._held.setdefault(member.name, {})
        held[waiter.workspace] = held.get(waiter.workspace, 0) + 1
        self._turn += 1
        self._served[waiter.workspace] = self._turn
        if not waiter.future.done():
            waiter.future.set_result(member)

    def _remove(self, waiter: _Waiter) -> None:
        key = (waiter.interactive, waiter.workspace)
        queue = self._queues.get(key)
        if queue is None:
            return
        try:
            queue.remove(waiter)
        except ValueError:
            return
        if not queue:
            del self._queues[key]
        for name in waiter.members:
            left = self._waiting_on.get(name, 0) - 1
            if left > 0:
                self._waiting_on[name] = left
            else:
                self._waiting_on.pop(name, None)

    def _release_stranded(self) -> None:
        """Wake waiters whose members have all rested or gone.

        They look at the pool again: another member may do, or the call fails.
        """
        for queue in list(self._queues.values()):
            for waiter in list(queue):
                alive = False
                for name in waiter.members:
                    member = self._member(name)
                    if (
                        member is not None
                        and self._usable(member, waiter.interactive)
                        and not self._resting(name)
                    ):
                        alive = True
                        break
                if not alive:
                    self._remove(waiter)
                    if not waiter.future.done():
                        waiter.future.set_result(None)

    def _arm_timer(self) -> None:
        """Wake the dispatcher when the next rest ends, if anyone is waiting."""
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None
        if not self._queues:
            return
        now = self._clock()
        ends = [s.rest_until for s in self._states.values() if s.rest_until > now]
        if not ends:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        self._timer = loop.call_later(max(0.0, min(ends) - now) + 0.001, self._dispatch)

    async def _acquire(
        self,
        members: list[PoolMember],
        *,
        workspace: str,
        interactive: bool,
        max_wait: Optional[float],
    ) -> Optional[PoolMember]:
        """Take a place on one of ``members``.

        ``max_wait`` of 0 takes a place only if one is free now; ``None`` waits
        without limit. Returns None when the wait ran out, or when every one
        of ``members`` rested or was disabled in the meantime.
        """
        waiter = _Waiter(
            workspace=workspace,
            interactive=interactive,
            members=frozenset(m.name for m in members),
            future=asyncio.get_running_loop().create_future(),
        )
        self._queues.setdefault((interactive, workspace), deque()).append(waiter)
        for name in waiter.members:
            self._waiting_on[name] = self._waiting_on.get(name, 0) + 1
        self._dispatch()
        if not waiter.future.done():
            if max_wait is not None and max_wait <= 0:
                self._remove(waiter)
                return None
            try:
                if max_wait is None:
                    await waiter.future
                else:
                    await asyncio.wait_for(asyncio.shield(waiter.future), max_wait)
            except asyncio.TimeoutError:
                self._remove(waiter)
                if not waiter.future.done():
                    waiter.future.cancel()
                    return None
                # Granted in the same instant the wait ran out: keep the place.
            except asyncio.CancelledError:
                self._remove(waiter)
                if waiter.future.done() and not waiter.future.cancelled():
                    granted = waiter.future.result()
                    if granted is not None:
                        self._release(granted.name, workspace, interactive)
                else:
                    waiter.future.cancel()
                raise
        return waiter.future.result()

    def _release(self, name: str, workspace: str, interactive: bool) -> None:
        state = self._states.get(name)
        if state is not None:
            state.in_flight = max(0, state.in_flight - 1)
            if state.probing and state.in_flight == 0:
                state.probe_out = False
            if state.in_flight == 0 and self._member(name) is None:
                del self._states[name]
        held = self._held.get(name)
        if held is not None:
            places = held.get(workspace, 0) - 1
            if places > 0:
                held[workspace] = places
            else:
                held.pop(workspace, None)
                if not held:
                    del self._held[name]
        key = (interactive, workspace)
        left = self._running.get(key, 0) - 1
        if left > 0:
            self._running[key] = left
        else:
            self._running.pop(key, None)
        self._dispatch()

    # ---------------------------------------------------------------- outcomes

    def _succeeded(self, name: str, seconds: float, began: float) -> None:
        state = self._states.get(name)
        if state is None:
            return
        state.answered += 1
        state.call_seconds += _CALL_SECONDS_WEIGHT * (seconds - state.call_seconds)
        if began < state.rest_started:
            # Started before the member was rested: says nothing about now.
            return
        state.failures_in_a_row = 0
        if state.probing:
            logger.info(f"LLM pool {self.name}: member {name} is answering again")
        state.probing = False
        state.probe_out = False
        state.rest_seconds = 0.0
        state.rest_outcome = ""
        state.last_error = None

    def _failed(
        self, name: str, outcome: str, exc: BaseException, began: float
    ) -> None:
        state = self._states.get(name)
        if state is None:
            return
        state.last_error = exc
        if outcome == UNAVAILABLE:
            state.failed += 1
        else:
            state.rejected += 1
        if began < state.rest_started:
            # Part of a burst the member is already resting for.
            return
        if outcome == UNAVAILABLE:
            state.failures_in_a_row += 1
            if not state.probing and state.failures_in_a_row < _UNAVAILABLE_STREAK:
                return
        self._rest(name, outcome, exc)

    def _rest(self, name: str, outcome: str, exc: BaseException) -> None:
        state = self._states[name]
        now = self._clock()
        base, cap = _REST_BASE[outcome], _REST_CAP[outcome]
        if state.rest_seconds and state.rest_outcome == outcome:
            state.rest_seconds = min(cap, state.rest_seconds * 2)
        else:
            state.rest_seconds = base
        state.rest_outcome = outcome
        state.rest_started = now
        state.rest_until = now + state.rest_seconds
        state.probing = True
        state.probe_out = False
        message = (
            f"LLM pool {self.name}: member {name} rested for "
            f"{state.rest_seconds:.0f}s ({outcome}: {_short(exc)})"
        )
        if outcome == QUOTA:
            logger.info(message)
        else:
            logger.warning(message)
        self._release_stranded()

    # --------------------------------------------------------------------- run

    async def run(
        self,
        call: Callable[[PoolMember], Awaitable[T]],
        *,
        workspace: str = "",
        interactive: bool = False,
    ) -> PoolResult[T]:
        """Run ``call`` on the member the rule picks, moving on when one fails.

        ``call`` receives the member and makes one attempt on it, without
        retries of its own. Each member is tried at most once per call.
        """
        queued = 0.0
        attempts: list[PoolAttempt] = []
        tried: set[str] = set()
        last_error: Optional[BaseException] = None

        while True:
            wait_from = self._clock()
            member = await self._choose(workspace, interactive, tried)
            if member is None:
                error, cause = self._exhausted(interactive, tried, last_error)
                raise PoolExhaustedError(error, attempts) from cause
            queued += self._clock() - wait_from
            tried.add(member.name)
            call_from = self._clock()
            try:
                if member.timeout is not None:
                    value = await asyncio.wait_for(call(member), member.timeout)
                else:
                    value = await call(member)
            except asyncio.CancelledError:
                self._release(member.name, workspace, interactive)
                raise
            except Exception as exc:
                outcome = self._classify(exc)
                if outcome == FATAL:
                    self._release(member.name, workspace, interactive)
                    raise
                self._failed(member.name, outcome, exc, call_from)
                self._release(member.name, workspace, interactive)
                attempts.append(PoolAttempt(member.name, outcome, _short(exc)))
                last_error = exc
                continue
            seconds = self._clock() - call_from
            self._succeeded(member.name, seconds, call_from)
            self._release(member.name, workspace, interactive)
            return PoolResult(
                value=value,
                member=member,
                queue_seconds=queued,
                call_seconds=seconds,
                attempts=tuple(attempts),
            )

    async def _choose(
        self, workspace: str, interactive: bool, tried: set[str]
    ) -> Optional[PoolMember]:
        while True:
            usable = [
                m
                for m in self._config.ordered()
                if m.name not in tried and self._usable(m, interactive)
            ]
            if not usable:
                return None
            awake = [m for m in usable if not self._resting(m.name)]
            subscriptions = [m for m in awake if m.billing == SUBSCRIPTION]

            # Subscriptions first: a free place now, or a queue short enough.
            if subscriptions:
                if interactive:
                    worth_waiting, budget = subscriptions, 0.0
                else:
                    worth_waiting = [
                        m
                        for m in subscriptions
                        if self._estimated_wait(m) <= m.wait_budget
                    ]
                    budget = max((m.wait_budget for m in worth_waiting), default=0.0)
                if worth_waiting:
                    member = await self._acquire(
                        worth_waiting,
                        workspace=workspace,
                        interactive=interactive,
                        max_wait=budget,
                    )
                    if member is not None:
                        return member
                    # The state moved while waiting; look at the members again.
                    awake = [m for m in usable if not self._resting(m.name)]

            if awake:
                # Any place at all. Subscriptions stay in, so a call queued
                # behind a full pay-as-you-go member still takes a free one;
                # so do resting members, for when their rest ends.
                member = await self._acquire(
                    usable, workspace=workspace, interactive=interactive, max_wait=None
                )
                if member is not None:
                    return member
                continue

            # Every usable member is resting.
            now = self._clock()
            soonest = min(self._states[m.name].rest_until for m in usable) - now
            if soonest > _MAX_REST_WAIT:
                return None
            await asyncio.sleep(max(0.0, soonest) + 0.001)

    def _exhausted(
        self,
        interactive: bool,
        tried: set[str],
        last_error: Optional[BaseException],
    ) -> tuple[str, Optional[BaseException]]:
        usable = [m for m in self._config.ordered() if self._usable(m, interactive)]
        if not usable:
            return f"LLM pool {self.name}: no member is enabled for this call", None
        if last_error is None:
            # Nothing was tried: every member was already resting. Report the
            # last pay-as-you-go error if there is one; it is what an admin
            # has to act on.
            for member in reversed(usable):
                last_error = self._states[member.name].last_error
                if last_error is not None:
                    break
        names = ", ".join(m.name for m in usable)
        return (
            f"LLM pool {self.name}: no member could take the call ({names})",
            last_error,
        )

    # ------------------------------------------------------------------ status

    def snapshot(self, top: int = 10) -> dict[str, Any]:
        """A plain view of the pool for the admin API.

        Workspaces are listed busiest first and cut to ``top``, so the answer
        stays small however many workspaces share the pool.
        """
        now = self._clock()
        waiting = sum(len(q) for q in self._queues.values())
        members = []
        for member in self._config.members:
            state = self._states[member.name]
            holders = sorted(
                self._held.get(member.name, {}).items(), key=lambda h: (-h[1], h[0])
            )
            members.append(
                {
                    **{
                        k: getattr(member, k)
                        for k in (
                            "name",
                            "billing",
                            "limit",
                            "enabled",
                            "bulk_only",
                            "wait_budget",
                            "timeout",
                        )
                    },
                    "in_flight": state.in_flight,
                    "resting_seconds": round(max(0.0, state.rest_until - now), 1),
                    "resting_for": state.rest_outcome if state.rest_until > now else "",
                    "call_seconds": round(state.call_seconds, 2),
                    "answered": state.answered,
                    "rejected": state.rejected,
                    "failed": state.failed,
                    "holders": [
                        {"workspace": workspace, "places": places}
                        for workspace, places in holders[:top]
                    ],
                    "holder_count": len(holders),
                }
            )
        # Per workspace: places held on any member, and calls queued.
        activity: dict[str, dict[str, int]] = {}
        for (_, workspace), count in self._running.items():
            row = activity.setdefault(workspace, {"running": 0, "waiting": 0})
            row["running"] += count
        for (_, workspace), queue in self._queues.items():
            row = activity.setdefault(workspace, {"running": 0, "waiting": 0})
            row["waiting"] += len(queue)
        busiest = sorted(
            activity.items(),
            key=lambda a: (-(a[1]["running"] + a[1]["waiting"]), a[0]),
        )
        return {
            "name": self.name,
            "workspace_limit": self._config.workspace_limit,
            "waiting": waiting,
            "waiting_interactive": sum(
                len(q) for (interactive, _), q in self._queues.items() if interactive
            ),
            "members": members,
            "workspaces": [
                {"workspace": workspace, **counts}
                for workspace, counts in busiest[:top]
            ],
            "workspace_count": len(activity),
        }


class PoolRunner(Protocol):
    """What a role needs in order to send its calls through a pool.

    The owner of the pool implements this: it knows how to call each member
    for a role, and what model and host a member stands for.
    """

    pool: ProviderPool

    def member_call(
        self, role: str, member: PoolMember
    ) -> Callable[..., Awaitable[Any]]:
        """The function that makes one attempt on ``member`` for ``role``."""
        ...

    def member_details(self, member: PoolMember) -> dict[str, Any]:
        """``model`` and ``host`` of ``member``, for usage records."""
        ...


def member_with(member: PoolMember, **changes: Any) -> PoolMember:
    """A copy of ``member`` with some fields changed (validated again)."""
    return replace(member, **changes)
