"""Measure an OpenAI-compatible provider's concurrency limit and rejections.

Measurement tool for the provider pool proposal (no production code uses it).
Works for any OpenAI-compatible provider: pass its base URL and a model.

The key is read from an environment variable and never printed. Calls are sent
without any retry, so every rejection is seen. The probe shares the account's
limit with everything else using the same key: run it only while nothing else
(production included) is sending to that account, or it will fail real calls
and measure the wrong number.

Example:
    LLM_PROBE_API_KEY=... python scripts/llm_pool/probe.py \
        --base-url https://provider.example/openai/v1 --model some-model \
        --account-is-idle
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import sys
import time

import httpx

_WORDS = (
    "committee faculty budget procurement semester laboratory supervisor grant "
    "audit registrar library network server licence vendor invoice schedule "
    "workshop research student lecturer dean campus report policy meeting"
).split()
_NAMES = ("Aminah", "Rahman", "Chen", "Devi", "Farid", "Grace", "Hafiz", "Irene")
_ORGS = ("Finance Office", "ICT Centre", "Graduate School", "Research Unit")
_HEADER_HINTS = (
    "ratelimit",
    "rate-limit",
    "retry-after",
    "concurren",
    "quota",
    "x-request-id",
)


def build_prompt(target_tokens: int, seed: int) -> str:
    """Entity-rich filler of roughly ``target_tokens`` tokens, unique per call."""
    rng = random.Random(seed)
    sentences = []
    words = 0
    while words < target_tokens * 0.75:
        s = (
            f"{rng.choice(_NAMES)} from the {rng.choice(_ORGS)} asked "
            f"{rng.choice(_NAMES)} to review the {rng.choice(_WORDS)} "
            f"{rng.choice(_WORDS)} for {rng.choice(_WORDS)} {rng.randint(100, 999)} "
            f"before the {rng.choice(_WORDS)} {rng.choice(_WORDS)} on day {rng.randint(1, 28)}."
        )
        sentences.append(s)
        words += len(s.split())
    return (
        f"Probe {seed}. Extract every person, organisation and item from the text "
        "below. Reply with a JSON array; each element has the keys name, type, "
        "description (two sentences) and related (list of names). Include every "
        "sentence's entities, in order.\n\n" + " ".join(sentences)
    )


def _pick_headers(headers) -> dict:
    return {
        k: v for k, v in headers.items() if any(h in k.lower() for h in _HEADER_HINTS)
    }


async def one_call(client: httpx.AsyncClient, args, seed: int, level: int) -> dict:
    body = {
        "model": args.model,
        "messages": [
            {"role": "user", "content": build_prompt(args.prompt_tokens, seed)}
        ],
        "max_tokens": args.max_tokens,
        "temperature": 0,
    }
    started = time.perf_counter()
    row: dict = {"level": level, "seed": seed, "sent_at": time.time()}
    try:
        if args.stream:
            # Some modes only answer as a stream. Usage arrives in the last chunk.
            body["stream"] = True
            body["stream_options"] = {"include_usage": True}
            async with client.stream("POST", "/chat/completions", json=body) as r:
                row["status"] = r.status_code
                row["headers"] = _pick_headers(r.headers)
                if r.status_code != 200:
                    row["body"] = (await r.aread()).decode("utf-8", "replace")[:500]
                else:
                    async for line in r.aiter_lines():
                        if (
                            not line.startswith("data:")
                            or line.strip() == "data: [DONE]"
                        ):
                            continue
                        chunk = json.loads(line[5:])
                        if "first_token_seconds" not in row and chunk.get("choices"):
                            row["first_token_seconds"] = round(
                                time.perf_counter() - started, 2
                            )
                        usage = chunk.get("usage") or {}
                        if usage:
                            row["prompt_tokens"] = usage.get("prompt_tokens")
                            row["completion_tokens"] = usage.get("completion_tokens")
        else:
            r = await client.post("/chat/completions", json=body)
            row["status"] = r.status_code
            row["headers"] = _pick_headers(r.headers)
            if r.status_code == 200:
                usage = r.json().get("usage") or {}
                row["prompt_tokens"] = usage.get("prompt_tokens")
                row["completion_tokens"] = usage.get("completion_tokens")
            else:
                row["body"] = r.text[:500]
    except Exception as e:  # connection errors and timeouts are results too
        row["status"] = type(e).__name__
    row["seconds"] = round(time.perf_counter() - started, 2)
    if row.get("completion_tokens"):
        row["tokens_per_second"] = round(row["completion_tokens"] / row["seconds"], 1)
    return row


async def read_quota(args, key: str):
    if not args.quota_url:
        return None
    async with httpx.AsyncClient(timeout=30) as c:
        r = await c.get(args.quota_url, headers={"Authorization": f"Bearer {key}"})
        try:
            return r.json()
        except ValueError:
            return {"status": r.status_code, "body": r.text[:300]}


async def run(args, key: str) -> int:
    levels = [int(v) for v in args.levels.split(",")]
    before = await read_quota(args, key)
    if before is not None:
        print(f"quota before: {json.dumps(before)}")
    seed = int(time.time())
    highest_clean = 0
    with open(args.out, "a", encoding="utf-8") as out:
        async with httpx.AsyncClient(
            base_url=args.base_url.rstrip("/"),
            headers={"Authorization": f"Bearer {key}"},
            timeout=args.timeout,
            limits=httpx.Limits(max_connections=max(levels) + 2),
        ) as client:
            for level in levels:
                rows = []
                for _ in range(args.rounds):
                    batch = [
                        one_call(client, args, seed + i, level) for i in range(level)
                    ]
                    seed += level
                    rows += await asyncio.gather(*batch)
                for row in rows:
                    out.write(json.dumps(row) + "\n")
                ok = [r for r in rows if r["status"] == 200]
                bad = [r for r in rows if r["status"] != 200]
                speed = sorted(r.get("tokens_per_second", 0) for r in ok)
                print(
                    f"{level} at once: {len(ok)} ok, {len(bad)} rejected or failed"
                    + (f", median {speed[len(speed) // 2]} tokens/s" if speed else "")
                )
                for r in bad[:2]:
                    print(
                        f"   {r['status']} {r.get('body', '')[:160]} {r.get('headers', {})}"
                    )
                if bad:
                    if args.stop_on_reject:
                        print(
                            "stopping at the first rejection (pass --keep-going to continue)"
                        )
                        break
                else:
                    highest_clean = level
                await asyncio.sleep(args.pause)
    print(f"highest level with no rejection: {highest_clean}")
    after = await read_quota(args, key)
    if after is not None:
        print(f"quota after:  {json.dumps(after)}")
    print(f"every call is recorded in {args.out}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument(
        "--base-url", required=True, help="OpenAI-compatible base URL ending in /v1"
    )
    ap.add_argument("--model", required=True)
    ap.add_argument(
        "--key-env",
        default="LLM_PROBE_API_KEY",
        help="environment variable holding the key",
    )
    ap.add_argument(
        "--levels", default="1,2,3,4,6,8", help="concurrency levels to try, in order"
    )
    ap.add_argument("--rounds", type=int, default=2, help="batches per level")
    ap.add_argument("--prompt-tokens", type=int, default=4400)
    ap.add_argument("--max-tokens", type=int, default=2000)
    ap.add_argument("--timeout", type=float, default=300.0)
    ap.add_argument(
        "--stream",
        action="store_true",
        help="request a streamed answer (some modes require it)",
    )
    ap.add_argument("--pause", type=float, default=15.0, help="seconds between levels")
    ap.add_argument(
        "--quota-url", default="", help="optional quota endpoint read before and after"
    )
    ap.add_argument("--out", default="llm_probe_results.jsonl")
    ap.add_argument(
        "--keep-going",
        dest="stop_on_reject",
        action="store_false",
        help="continue to higher levels after a rejection",
    )
    ap.add_argument(
        "--account-is-idle",
        action="store_true",
        help="confirm nothing else is using this account right now",
    )
    args = ap.parse_args()
    key = os.environ.get(args.key_env, "")
    if not key:
        print(
            f"Set the key in the {args.key_env} environment variable.", file=sys.stderr
        )
        return 2
    if not args.account_is_idle:
        print(
            "This probe competes with anything else using the same account and will\n"
            "make its calls fail. Stop other use of the account first, then pass\n"
            "--account-is-idle.",
            file=sys.stderr,
        )
        return 2
    return asyncio.run(run(args, key))


if __name__ == "__main__":
    sys.exit(main())
