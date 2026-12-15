"""Replay recorded LLM calls through a two-provider pool simulator.

Measurement tool for the provider pool proposal (no production code uses it).
Input is a CSV export of the usage calls table with these columns:
end_ts (epoch seconds), purpose, source, host, prompt_tokens,
completion_tokens, cost, latency_ms, status.

The flat-rate provider has ``limit`` places; the paid provider is unlimited.
Arrivals are replayed at their recorded start time (open loop), so real queues
would be somewhat shorter: a pipeline slows its own arrivals while it waits.
"""

from __future__ import annotations

import argparse
import heapq
import math

import numpy as np
import pandas as pd


def load(path: str, start: str, end: str, flat_host: str, paid_host: str):
    df = pd.read_csv(path, low_memory=False)
    df = df[df.purpose.isin(["extract", "keyword"]) & (df.status != "error")]
    df = df[(df.prompt_tokens > 0) | (df.completion_tokens > 0)].copy()
    df["arrive"] = df.end_ts - df.latency_ms / 1000.0
    lo, hi = pd.Timestamp(start).timestamp(), pd.Timestamp(end).timestamp()
    paid = df[df.host.str.contains(paid_host, na=False) & df.cost.notna()]
    # Paid price per token, fitted on the paid provider's own records.
    x = np.c_[paid.prompt_tokens.values, paid.completion_tokens.values]
    price, *_ = np.linalg.lstsq(x, paid.cost.values, rcond=None)
    flat_ok = df[df.host.str.contains(flat_host, na=False)]
    df = df[(df.arrive >= lo) & (df.arrive < hi)].sort_values("arrive")
    return df, price, flat_ok, (hi - lo) / 86400.0


def simulate(
    arrive,
    service,
    cost,
    interactive,
    limit: int,
    budget: float,
    slow_places: int = 0,
    slow_factor: float = 4.0,
    slow_budget: float = math.inf,
):
    """Return (paid mask, slow mask, extra seconds) for one rule.

    budget 0 = overflow at once; inf = wait without limit. Interactive calls
    never wait and never use the slow tier. The optional slow tier is a second
    free member (``slow_places`` places, ``slow_factor`` times slower) tried
    before the paid provider. Extra seconds = queueing plus slower service.
    """
    free = [0.0] * limit
    heapq.heapify(free)
    slow = [0.0] * slow_places
    heapq.heapify(slow)
    paid = np.zeros(len(arrive), dtype=bool)
    on_slow = np.zeros(len(arrive), dtype=bool)
    extra = np.zeros(len(arrive))
    for i in range(len(arrive)):
        t = arrive[i]
        w = max(0.0, free[0] - t)
        allowed = 0.0 if interactive[i] else budget
        if w <= allowed:
            heapq.heapreplace(free, t + w + service[i])
            extra[i] = w
            continue
        if slow_places and not interactive[i]:
            ws = max(0.0, slow[0] - t)
            if ws <= slow_budget:
                heapq.heapreplace(slow, t + ws + service[i] * slow_factor)
                on_slow[i] = True
                extra[i] = ws + service[i] * (slow_factor - 1)
                continue
        paid[i] = True
    return paid, on_slow, extra


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("csv")
    ap.add_argument("--start", required=True)
    ap.add_argument("--end", required=True)
    ap.add_argument("--flat-host", default="synthetic")
    ap.add_argument("--paid-host", default="requesty")
    ap.add_argument(
        "--overhead", type=float, default=2.0, help="flat provider seconds per call"
    )
    ap.add_argument(
        "--speed",
        type=float,
        default=140.0,
        help="flat provider completion tokens/second",
    )
    ap.add_argument("--limits", default="1,2,4,8")
    ap.add_argument(
        "--budgets", default="0,60,300,1800,inf", help="seconds a bulk call may queue"
    )
    ap.add_argument(
        "--no-wait-operations",
        default="",
        help="comma-separated operations that never queue (calls made under a lock)",
    )
    ap.add_argument(
        "--slow-places",
        type=int,
        default=0,
        help="places on a second, slower free tier",
    )
    ap.add_argument(
        "--slow-factor",
        type=float,
        default=4.0,
        help="how many times slower that tier is",
    )
    ap.add_argument(
        "--slow-budget", default="inf", help="seconds a bulk call may queue for it"
    )
    args = ap.parse_args()

    df, price, _, days = load(
        args.csv, args.start, args.end, args.flat_host, args.paid_host
    )
    month = 30.0 / days
    arrive = df.arrive.values
    service = args.overhead + df.completion_tokens.values / args.speed
    cost = df.prompt_tokens.values * price[0] + df.completion_tokens.values * price[1]
    interactive = (df.purpose.values == "keyword") | (df.source.values == "rest_api")
    no_wait = [op for op in args.no_wait_operations.split(",") if op]
    if no_wait:
        interactive = interactive | df.operation.isin(no_wait).values
    print(
        f"window {args.start} .. {args.end} ({days:.0f} days), {len(df)} calls, "
        f"{interactive.sum()} interactive"
    )
    print(
        f"paid price fitted: ${price[0] * 1e6:.3f}/M prompt, ${price[1] * 1e6:.3f}/M completion"
    )
    print(f"all on the paid provider: ${cost.sum() * month:.2f}/month")
    print(
        f"flat provider work: {service.sum() / 3600:.1f} place-hours "
        f"= {service.sum() / (days * 86400):.2f} places busy on average\n"
    )
    slow_budget = math.inf if args.slow_budget == "inf" else float(args.slow_budget)
    if args.slow_places:
        print(
            f"slow free tier: {args.slow_places} places, {args.slow_factor:g}x slower\n"
        )
    print(
        f"{'limit':>5} {'bulk may wait':>13} {'slow tier':>9} {'paid calls':>10} {'paid $/mo':>10} "
        f"{'delayed':>7} {'extra p50':>9} {'extra p95':>9} {'extra max':>9}"
    )
    for limit in (int(v) for v in args.limits.split(",")):
        for b in args.budgets.split(","):
            budget = math.inf if b == "inf" else float(b)
            paid, on_slow, extra = simulate(
                arrive,
                service,
                cost,
                interactive,
                limit,
                budget,
                args.slow_places,
                args.slow_factor,
                slow_budget,
            )
            w = extra[~paid & (extra > 0)]

            def q(p):
                return f"{np.quantile(w, p):8.0f}s" if len(w) else "       0s"

            label = (
                "no"
                if budget == 0
                else ("any time" if math.isinf(budget) else f"{budget:.0f}s")
            )
            print(
                f"{limit:>5} {label:>13} {on_slow.mean() * 100:>8.1f}% {paid.mean() * 100:>9.1f}% "
                f"{cost[paid].sum() * month:>10.2f} {len(w) / len(arrive) * 100:>6.1f}% {q(0.5)} {q(0.95)} "
                f"{(w.max() if len(w) else 0):>8.0f}s"
            )
        print()


if __name__ == "__main__":
    main()
