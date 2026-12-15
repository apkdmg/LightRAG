"""Offline tests for the shared LLM provider pool.

Every provider here is a stand-in with an invented name: the pool must work
from generic member properties alone.
"""

import asyncio
from collections import Counter
from pathlib import Path

import pytest

import lightrag.llm_pool as llm_pool
from lightrag.llm_pool import (
    DENIED,
    FATAL,
    PAYG,
    QUOTA,
    REJECTED,
    SUBSCRIPTION,
    UNAVAILABLE,
    PoolConfig,
    PoolExhaustedError,
    PoolMember,
    ProviderPool,
    classify_error,
    member_with,
)
from lightrag.provider_rejection import classify_provider_rejection

pytestmark = pytest.mark.offline

TICK = 0.02


class StatusError(Exception):
    def __init__(self, status_code: int, message: str = "refused"):
        super().__init__(f"Error code: {status_code} - {message}")
        self.status_code = status_code


class Providers:
    """Stand-in providers: scripted per member, counting calls in flight."""

    def __init__(self, **seconds: float):
        self.seconds = seconds
        self.errors: dict[str, list[Exception]] = {}
        self.in_flight: Counter[str] = Counter()
        self.peak: Counter[str] = Counter()
        self.answered: list[str] = []
        self.started: list[str] = []

    def fail(self, member: str, *errors: Exception) -> None:
        self.errors.setdefault(member, []).extend(errors)

    async def __call__(self, member: PoolMember) -> str:
        name = member.name
        self.started.append(name)
        self.in_flight[name] += 1
        self.peak[name] = max(self.peak[name], self.in_flight[name])
        try:
            await asyncio.sleep(self.seconds.get(name, TICK))
            queue = self.errors.get(name)
            if queue:
                raise queue.pop(0)
            self.answered.append(name)
            return name
        finally:
            self.in_flight[name] -= 1


def flat(name="flat", limit=1, **kw) -> PoolMember:
    return PoolMember(name=name, billing=SUBSCRIPTION, limit=limit, **kw)


def paid(name="paid", limit=8, **kw) -> PoolMember:
    return PoolMember(name=name, billing=PAYG, limit=limit, **kw)


def pool_of(*members: PoolMember, workspace_limit: int = 8) -> ProviderPool:
    return ProviderPool(PoolConfig(members=members, workspace_limit=workspace_limit))


@pytest.fixture
def quick_rests(monkeypatch):
    for outcome in (REJECTED, UNAVAILABLE, QUOTA, DENIED):
        monkeypatch.setitem(llm_pool._REST_BASE, outcome, 3 * TICK)
        monkeypatch.setitem(llm_pool._REST_CAP, outcome, 40 * TICK)


# ------------------------------------------------------------------ precedence


async def test_subscription_goes_first_whatever_the_configured_order():
    providers = Providers()
    pool = pool_of(paid("p1"), flat("f1"), paid("p2"), flat("f2"))
    assert [m.name for m in pool.config.ordered()] == ["f1", "f2", "p1", "p2"]
    result = await pool.run(providers)
    assert result.member.name == "f1"
    assert result.value == "f1"
    assert result.attempts == ()


async def test_overflow_goes_to_payg_at_once_without_a_wait_budget():
    providers = Providers()
    pool = pool_of(flat(limit=1), paid())
    results = await asyncio.gather(*(pool.run(providers) for _ in range(4)))
    assert Counter(r.member.name for r in results) == {"flat": 1, "paid": 3}
    assert providers.peak["flat"] == 1


async def test_ingestion_queues_for_the_subscription_inside_its_budget():
    providers = Providers()
    pool = pool_of(flat(limit=1, wait_budget=60), paid())
    pool._states["flat"].call_seconds = TICK
    results = await asyncio.gather(*(pool.run(providers) for _ in range(4)))
    assert {r.member.name for r in results} == {"flat"}
    assert providers.peak["flat"] == 1
    assert max(r.queue_seconds for r in results) >= 2 * TICK


async def test_a_queue_longer_than_the_budget_sends_the_call_to_payg():
    providers = Providers(flat=5 * TICK)
    pool = pool_of(flat(limit=1, wait_budget=1.0), paid())
    # Measured call time of 10 s: one call ahead already means a 10 s wait.
    results = await asyncio.gather(*(pool.run(providers) for _ in range(3)))
    assert Counter(r.member.name for r in results) == {"flat": 1, "paid": 2}


async def test_a_wait_that_runs_out_falls_through_to_payg():
    providers = Providers(flat=10 * TICK)
    pool = pool_of(flat(limit=1, wait_budget=3 * TICK), paid())
    pool._states["flat"].call_seconds = TICK  # the estimate says "worth waiting"
    first = asyncio.create_task(pool.run(providers))
    await asyncio.sleep(0)
    second = await pool.run(providers)
    assert second.member.name == "paid"
    assert 2 * TICK <= second.queue_seconds < 9 * TICK
    assert (await first).member.name == "flat"


async def test_interactive_takes_a_free_subscription_place_but_never_waits():
    providers = Providers(flat=5 * TICK)
    pool = pool_of(flat(limit=1, wait_budget=60), paid())
    pool._states["flat"].call_seconds = TICK
    free = await pool.run(providers, interactive=True)
    assert free.member.name == "flat"
    busy = asyncio.create_task(pool.run(providers))
    await asyncio.sleep(0)
    urgent = await pool.run(providers, interactive=True)
    assert urgent.member.name == "paid"
    assert urgent.queue_seconds < TICK
    await busy


async def test_bulk_only_member_is_for_ingestion_alone():
    providers = Providers(fast=5 * TICK)
    pool = pool_of(flat("fast", limit=1), flat("slow", limit=1, bulk_only=True), paid())
    holder = asyncio.create_task(pool.run(providers))
    await asyncio.sleep(0)
    bulk = await pool.run(providers)
    assert bulk.member.name == "slow"
    urgent = await pool.run(providers, interactive=True)
    assert urgent.member.name == "paid"
    await holder


async def test_three_members_fill_in_order():
    providers = Providers(fast=5 * TICK, slow=5 * TICK)
    pool = pool_of(paid(), flat("slow", limit=2, bulk_only=True), flat("fast", limit=1))
    # Configured order inside a kind holds: "slow" is listed before "fast".
    results = await asyncio.gather(*(pool.run(providers) for _ in range(5)))
    assert Counter(r.member.name for r in results) == {"slow": 2, "fast": 1, "paid": 2}


# ------------------------------------------------------------------ rejections


async def test_rejected_call_moves_on_and_the_member_rests(quick_rests):
    providers = Providers()
    providers.fail("flat", StatusError(429, "Too many concurrent requests"))
    pool = pool_of(flat(limit=2), paid())
    result = await pool.run(providers)
    assert result.member.name == "paid"
    assert [(a.member, a.outcome) for a in result.attempts] == [("flat", REJECTED)]
    # While resting the member is skipped without being called.
    again = await pool.run(providers)
    assert again.member.name == "paid" and again.attempts == ()
    assert providers.started.count("flat") == 1
    assert pool.snapshot()["members"][0]["resting_for"] == REJECTED


async def test_after_a_rest_one_probe_call_decides(quick_rests):
    providers = Providers(flat=4 * TICK)
    providers.fail("flat", StatusError(429))
    pool = pool_of(flat(limit=3), paid())
    await pool.run(providers)
    await asyncio.sleep(4 * TICK)  # rest over
    results = await asyncio.gather(*(pool.run(providers) for _ in range(3)))
    # Only the probe is let through; the others overflow.
    assert Counter(r.member.name for r in results) == {"flat": 1, "paid": 2}
    assert providers.peak["flat"] == 1
    # The probe answered, so the full limit is back.
    results = await asyncio.gather(*(pool.run(providers) for _ in range(3)))
    assert {r.member.name for r in results} == {"flat"}


async def test_rest_doubles_when_the_probe_is_rejected_too(quick_rests):
    providers = Providers()
    providers.fail("flat", StatusError(429), StatusError(429), StatusError(429))
    pool = pool_of(flat(), paid())
    rests = []
    for _ in range(3):
        await pool.run(providers)
        rests.append(pool._states["flat"].rest_seconds)
        await asyncio.sleep(pool._states["flat"].rest_seconds + TICK)
    assert rests == [3 * TICK, 6 * TICK, 12 * TICK]
    ok = await pool.run(providers)
    assert ok.member.name == "flat"
    assert pool._states["flat"].rest_seconds == 0


async def test_a_burst_of_rejections_counts_once(quick_rests):
    providers = Providers()
    providers.fail("flat", *(StatusError(429) for _ in range(4)))
    pool = pool_of(flat(limit=4), paid())
    results = await asyncio.gather(*(pool.run(providers) for _ in range(4)))
    assert {r.member.name for r in results} == {"paid"}
    assert pool._states["flat"].rest_seconds == 3 * TICK
    assert pool._states["flat"].rejected == 4


async def test_success_from_before_the_rest_does_not_end_it(quick_rests):
    providers = Providers(flat=2 * TICK)
    pool = pool_of(flat(limit=2), paid())
    slow_ok = asyncio.create_task(pool.run(providers))
    await asyncio.sleep(0)
    providers.fail("flat", StatusError(429))
    providers.seconds["flat"] = 0
    rejected = await pool.run(providers)
    assert rejected.member.name == "paid"
    assert (await slow_ok).member.name == "flat"
    assert pool._states["flat"].probing is True


async def test_used_up_subscription_hands_over_to_payg(quick_rests):
    providers = Providers()
    providers.fail("flat", StatusError(402, "weekly limit reached"))
    pool = pool_of(flat(), paid())
    result = await pool.run(providers)
    assert result.member.name == "paid"
    assert result.attempts[0].outcome == QUOTA
    assert pool.snapshot()["members"][0]["resting_for"] == QUOTA


async def test_every_member_refusing_fails_with_the_provider_error_as_cause():
    providers = Providers()
    providers.fail("flat", StatusError(402))
    providers.fail("paid", StatusError(402, "budget exhausted"))
    pool = pool_of(flat(), paid())
    with pytest.raises(PoolExhaustedError) as caught:
        await pool.run(providers)
    assert [a.member for a in caught.value.attempts] == ["flat", "paid"]
    rejection = classify_provider_rejection(caught.value)
    assert rejection is not None and rejection.kind == "budget_exhausted"
    # Both members now rest for a long time: the next call fails at once,
    # still carrying the pay-as-you-go member's error.
    with pytest.raises(PoolExhaustedError) as again:
        await pool.run(providers)
    assert again.value.attempts == ()
    assert classify_provider_rejection(again.value).status_code == 402
    assert providers.started == ["flat", "paid"]


async def test_a_short_rest_of_every_member_is_waited_out(quick_rests):
    providers = Providers()
    providers.fail("paid", StatusError(429))
    pool = pool_of(paid())
    with pytest.raises(PoolExhaustedError):
        await pool.run(providers)
    result = await pool.run(providers)  # arrives during the rest
    assert result.member.name == "paid"
    assert result.queue_seconds >= 2 * TICK


async def test_the_calls_own_fault_is_raised_and_not_retried_elsewhere():
    providers = Providers()
    providers.fail("flat", StatusError(400, "context length exceeded"))
    pool = pool_of(flat(), paid())
    with pytest.raises(StatusError):
        await pool.run(providers)
    assert providers.started == ["flat"]
    assert pool.snapshot()["members"][0]["in_flight"] == 0


async def test_unavailable_member_is_skipped_and_rested_after_a_streak(quick_rests):
    providers = Providers()
    providers.fail("flat", *(ConnectionError("reset") for _ in range(3)))
    pool = pool_of(flat(), paid())
    for expected_rest in (False, False, True):
        result = await pool.run(providers)
        assert result.member.name == "paid"
        assert result.attempts[0].outcome == UNAVAILABLE
        assert (pool._states["flat"].rest_seconds > 0) is expected_rest


async def test_member_timeout_bounds_one_attempt():
    providers = Providers(flat=50 * TICK)
    pool = pool_of(flat(timeout=2 * TICK), paid())
    result = await pool.run(providers)
    assert result.member.name == "paid"
    assert result.attempts[0].outcome == UNAVAILABLE
    assert providers.in_flight["flat"] == 0


def test_error_classification_uses_generic_signals():
    assert classify_error(StatusError(429)) == REJECTED
    assert classify_error(StatusError(402)) == QUOTA
    assert classify_error(StatusError(412)) == QUOTA
    assert classify_error(StatusError(401)) == DENIED
    assert classify_error(StatusError(403)) == DENIED
    assert classify_error(StatusError(503)) == UNAVAILABLE
    assert classify_error(StatusError(400)) == FATAL
    assert classify_error(asyncio.TimeoutError()) == UNAVAILABLE
    assert classify_error(ConnectionResetError()) == UNAVAILABLE
    assert classify_error(ValueError("bad json")) == FATAL
    wrapped = RuntimeError("retries exhausted")
    wrapped.__cause__ = StatusError(429)
    assert classify_error(wrapped) == REJECTED


# ------------------------------------------------------- workspaces and turns


async def test_workspace_cap_bounds_one_workspaces_running_calls():
    providers = Providers()
    pool = pool_of(flat(limit=10), paid(limit=10), workspace_limit=2)
    await asyncio.gather(*(pool.run(providers, workspace="a") for _ in range(7)))
    assert providers.peak["flat"] + providers.peak["paid"] <= 2
    assert len(providers.answered) == 7


async def test_interactive_calls_have_their_own_workspace_allowance():
    providers = Providers(flat=5 * TICK)
    pool = pool_of(flat(limit=10), workspace_limit=1)
    bulk = asyncio.create_task(pool.run(providers, workspace="a"))
    await asyncio.sleep(0)
    urgent = await pool.run(providers, workspace="a", interactive=True)
    assert urgent.queue_seconds < TICK
    await bulk


async def test_a_busy_workspace_does_not_starve_a_quiet_one():
    providers = Providers()
    pool = pool_of(flat(limit=1, wait_budget=60))
    pool._states["flat"].call_seconds = 0.001
    order: list[str] = []

    async def one(workspace: str) -> None:
        await pool.run(providers, workspace=workspace)
        order.append(workspace)

    flood = [asyncio.create_task(one("busy")) for _ in range(10)]
    await asyncio.sleep(0)
    late = asyncio.create_task(one("quiet"))
    await asyncio.gather(*flood, late)
    assert order.index("quiet") <= 2


async def test_interactive_waiters_are_served_before_ingestion():
    providers = Providers(paid=3 * TICK)
    pool = pool_of(paid(limit=1))
    order: list[str] = []

    async def one(label: str, interactive: bool) -> None:
        await pool.run(providers, workspace=label, interactive=interactive)
        order.append(label)

    first = asyncio.create_task(one("holder", False))
    await asyncio.sleep(0)
    bulk = asyncio.create_task(one("bulk", False))
    await asyncio.sleep(0)
    urgent = asyncio.create_task(one("urgent", True))
    await asyncio.gather(first, bulk, urgent)
    assert order == ["holder", "urgent", "bulk"]


# ---------------------------------------------------------------- cancellation


async def test_cancelling_a_waiting_call_leaves_no_trace():
    providers = Providers(paid=5 * TICK)
    pool = pool_of(paid(limit=1))
    holder = asyncio.create_task(pool.run(providers))
    await asyncio.sleep(0)
    waiting = asyncio.create_task(pool.run(providers))
    await asyncio.sleep(TICK)
    assert pool.snapshot()["waiting"] == 1
    waiting.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiting
    assert pool.snapshot()["waiting"] == 0
    await holder
    assert (await pool.run(providers)).member.name == "paid"
    assert providers.started.count("paid") == 2


async def test_cancelling_a_running_call_frees_its_place():
    providers = Providers(paid=50 * TICK)
    pool = pool_of(paid(limit=1))
    running = asyncio.create_task(pool.run(providers, workspace="a"))
    await asyncio.sleep(TICK)
    running.cancel()
    with pytest.raises(asyncio.CancelledError):
        await running
    snapshot = pool.snapshot()
    assert snapshot["members"][0]["in_flight"] == 0
    assert pool._running == {}


# --------------------------------------------------------------- admin control


async def test_disabling_a_member_takes_effect_on_the_running_pool():
    providers = Providers(flat=5 * TICK)
    members = (flat(limit=1, wait_budget=60), paid())
    pool = pool_of(*members)
    pool._states["flat"].call_seconds = TICK
    running = asyncio.create_task(pool.run(providers))
    await asyncio.sleep(0)
    queued = asyncio.create_task(pool.run(providers))
    await asyncio.sleep(TICK)
    pool.reconfigure(
        PoolConfig(members=(member_with(members[0], enabled=False), members[1]))
    )
    # The queued call stops waiting for the disabled member.
    assert (await queued).member.name == "paid"
    # The call already running finishes where it is.
    assert (await running).member.name == "flat"
    assert (await pool.run(providers)).member.name == "paid"
    assert pool.snapshot()["members"][0]["enabled"] is False


async def test_raising_a_limit_serves_waiting_calls_at_once():
    providers = Providers(paid=6 * TICK)
    pool = pool_of(paid(limit=1))
    tasks = [asyncio.create_task(pool.run(providers)) for _ in range(3)]
    await asyncio.sleep(TICK)
    assert providers.peak["paid"] == 1
    pool.reconfigure(PoolConfig(members=(paid(limit=3),)))
    await asyncio.sleep(TICK)
    assert providers.peak["paid"] == 3
    await asyncio.gather(*tasks)


async def test_removing_a_member_with_calls_in_flight_is_safe():
    providers = Providers(flat=4 * TICK)
    pool = pool_of(flat(), paid())
    running = asyncio.create_task(pool.run(providers))
    await asyncio.sleep(TICK)
    pool.reconfigure(PoolConfig(members=(paid(),)))
    assert (await running).member.name == "flat"
    assert "flat" not in pool._states
    assert [m["name"] for m in pool.snapshot()["members"]] == ["paid"]


async def test_no_enabled_member_fails_clearly():
    pool = pool_of(flat(enabled=False), paid(enabled=False))
    with pytest.raises(PoolExhaustedError, match="no member is enabled"):
        await pool.run(Providers())
    only_bulk = pool_of(flat(bulk_only=True))
    with pytest.raises(PoolExhaustedError, match="no member is enabled"):
        await only_bulk.run(Providers(), interactive=True)


def test_configuration_is_validated():
    with pytest.raises(ValueError, match="billing"):
        PoolMember(name="x", billing="free", limit=1)
    with pytest.raises(ValueError, match="limit"):
        PoolMember(name="x", billing=PAYG, limit=0)
    with pytest.raises(ValueError, match="unique"):
        PoolConfig(members=(paid("same"), flat("same")))


# ----------------------------------------------------------------------- scale


async def test_three_thousand_workspaces_share_the_pool():
    providers = Providers(flat=0, paid=0)
    pool = pool_of(flat(limit=2, wait_budget=0.5), paid(limit=32), workspace_limit=8)
    pool._states["flat"].call_seconds = 0.0001
    started = asyncio.get_running_loop().time()
    results = await asyncio.gather(
        *(pool.run(providers, workspace=f"ws{i % 3000}") for i in range(9000))
    )
    elapsed = asyncio.get_running_loop().time() - started
    assert len(results) == 9000
    assert providers.peak["flat"] <= 2 and providers.peak["paid"] <= 32
    assert pool.snapshot()["waiting"] == 0 and pool._running == {}
    assert elapsed < 20, f"9000 calls took {elapsed:.1f}s"


def test_the_pool_names_no_provider():
    source = Path(llm_pool.__file__).read_text(encoding="utf-8").lower()
    for word in ("synthetic", "requesty", "openai", "deepseek"):
        assert word not in source


# -------------------------------------------------------------- who holds what


async def test_snapshot_says_which_workspace_holds_each_place():
    providers = Providers(flat=6 * TICK, paid=6 * TICK)
    pool = pool_of(flat(limit=2), paid(limit=2), workspace_limit=8)
    tasks = [asyncio.create_task(pool.run(providers, workspace="a")) for _ in range(3)]
    tasks += [asyncio.create_task(pool.run(providers, workspace="b")) for _ in range(3)]
    await asyncio.sleep(TICK)
    snapshot = pool.snapshot()
    by_name = {m["name"]: m for m in snapshot["members"]}
    assert by_name["flat"]["holders"] == [{"workspace": "a", "places": 2}]
    assert by_name["paid"]["holders"] == [
        {"workspace": "a", "places": 1},
        {"workspace": "b", "places": 1},
    ]
    assert by_name["paid"]["holder_count"] == 2
    assert snapshot["waiting"] == 2 and snapshot["waiting_interactive"] == 0
    assert snapshot["workspaces"] == [
        {"workspace": "a", "running": 3, "waiting": 0},
        {"workspace": "b", "running": 1, "waiting": 2},
    ]
    assert snapshot["workspace_count"] == 2
    await asyncio.gather(*tasks)
    done = pool.snapshot()
    assert all(m["holders"] == [] for m in done["members"])
    assert done["workspaces"] == [] and pool._held == {}


async def test_snapshot_stays_small_with_many_workspaces():
    providers = Providers(paid=4 * TICK)
    pool = pool_of(paid(limit=50), workspace_limit=8)
    tasks = [
        asyncio.create_task(pool.run(providers, workspace=f"ws{i:03d}"))
        for i in range(200)
    ]
    await asyncio.sleep(TICK)
    snapshot = pool.snapshot()
    member = snapshot["members"][0]
    assert len(member["holders"]) == 10 and member["holder_count"] == 50
    assert len(snapshot["workspaces"]) == 10 and snapshot["workspace_count"] == 200
    assert snapshot["waiting"] == 150
    await asyncio.gather(*tasks)


async def test_a_cancelled_or_failed_call_gives_its_place_back_in_the_snapshot():
    failing = Providers()
    failing.fail("flat", StatusError(400))
    pool = pool_of(flat())
    with pytest.raises(StatusError):
        await pool.run(failing, workspace="a")
    assert pool._held == {}

    slow = Providers(paid=50 * TICK)
    pool = pool_of(paid(limit=1))
    running = asyncio.create_task(pool.run(slow, workspace="a"))
    await asyncio.sleep(3 * TICK)
    assert pool.snapshot()["members"][0]["holders"] == [{"workspace": "a", "places": 1}]
    running.cancel()
    with pytest.raises(asyncio.CancelledError):
        await running
    assert pool._held == {}
    assert pool.snapshot()["workspaces"] == []


async def test_a_call_queued_for_payg_takes_the_subscription_when_its_rest_ends(
    quick_rests,
):
    providers = Providers(paid=20 * TICK)
    providers.fail("flat", StatusError(429))
    pool = pool_of(flat(limit=1), paid(limit=1))
    # The first call is refused by the subscription, which rests, and holds
    # the only pay-as-you-go place for a long time.
    holder = asyncio.create_task(pool.run(providers, workspace="a"))
    await asyncio.sleep(2 * TICK)
    # The second arrives during the rest and queues behind the first.
    queued = asyncio.create_task(pool.run(providers, workspace="b"))
    await asyncio.sleep(TICK)
    assert pool.snapshot()["waiting"] == 1
    # When the rest ends it takes the subscription instead of waiting on.
    result = await asyncio.wait_for(queued, 10 * TICK)
    assert result.member.name == "flat"
    assert (await holder).member.name == "paid"
