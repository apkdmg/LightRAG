# LLM provider pool: step 0 measurements

Taken 2026-12-15 from prod's own records. No call was sent to Synthetic or
Requesty: prod was ingesting through Synthetic at the time, and a probe would
have competed with it for the same limit.

Sources: `lightrag_usage_calls` (401,561 rows, 2026-11-01 to 2026-12-15),
`lightrag_doc_status`, two hours of the server's log, and Synthetic's API docs.
All database access was read-only.

## Result

**The stop condition is not met.** An earlier version of this report said it
was, because it priced Synthetic's work as `gpt-oss-120b` on Requesty. That is
a cheaper model than the one Synthetic runs for prod. Like for like, the
subscription is worth more than its price (section 3), and each call moved to
Synthetic costs nothing extra.

**Infinite mode changes the design.** It is a free, slower tier on the same
subscription that does not use the weekly limit. As a middle member of the
pool it takes most of what would otherwise overflow to Requesty (section 5).

## 1. What prod is doing now

Extraction has run on Synthetic since 2026-11-30 (model alias `syn:large:text`).

| | |
|---|---|
| Extraction calls to Synthetic since 30 Nov | 109,134 |
| Ended as rate limited | 70,824 (65%) |
| Succeeded | 37,713 |
| Rejections in the last 2 hours of log | 17,766, against 417 successes |
| Documents marked failed right now | 738, of which 713 (97%) from rate limiting |
| Documents processed in the last 24 hours | 98 |
| Median time for a successful call | 35 s on Synthetic under load; 3 s on Requesty |

## 2. Synthetic's limit and rejections

- **Rejection shape, confirmed from the log:** HTTP 429, body
  `{'error': 'Too many concurrent requests'}`. It is a concurrency limit.
- **Headers:** not captured; the log does not keep them. Synthetic's docs name
  no rate-limit or `Retry-After` header.
- **The limit itself is not pinned.** The records point to one or two calls at
  a time for this account:
  - The best hour on record did 877 successful calls, which is 1.7 calls'
    worth of continuous work at Synthetic's unloaded speed.
  - At the instant of each rejection, 62% of the time no successful call was in
    service and 26% of the time one was (assuming unloaded speed; 41% and 33%
    at half speed).
  - This is an estimate. The records hold a call's total time including
    retries, not when its last attempt began.
- **Weekly quota:** no quota rejection is on record. Synthetic carried 16,600
  and 19,000 successful calls in its two full weeks (about 55 million tokens a
  week) without one.
- **Speed with no contention** (27 to 29 Nov, 181 calls): median 4.2 s a call,
  86 completion tokens a second. Requesty: 3.0 s, 233 tokens a second.
- **The model is not the one Requesty ran.** Synthetic's docs map
  `syn:large:text` to `hf:deepseek-ai/DeepSeek-V4.1-Flash-1017`, and say the
  alias moves to whatever they currently recommend. Requesty ran
  `gpt-oss-120b`, which Synthetic also offers as `hf:openai/gpt-oss-120b`.
- **Docs give no numbers:** "Rate limits vary by subscription tier", nothing
  per plan. The quota endpoint returns `limit`, `requests` and `renewsAt` only.

## 3. What Synthetic's work is worth

One week, Tuesday 8 December 08:00 to Tuesday 15 December 08:00 Malaysia time.
LightRAG's records show 16,325 successful calls to Synthetic (30.7 million
prompt tokens, 16.3 million completion tokens) and 51,753 rejected or failed.

| Priced as | For the week | Per month | Basis |
|---|---|---|---|
| Synthetic's dashboard, "API Value" | $104.98 | $450 | Owner's screenshot, whole account |
| DeepSeek V4.1 Flash at Synthetic's listed API price | $38 | $163 | $0.60 in, $1.20 out per million; LightRAG's calls only |
| DeepSeek V4.1 Flash on Requesty | $19.75 | $85 | Fitted on Requesty's vision calls: $0.087 in, $1.052 out |
| `gpt-oss-120b` on Requesty | $16.21 | $69 | Fitted on 73,842 calls: $0.158 in, $0.699 out |

- **The plan is $90 a month.** Only the last row is below it, and that row is
  a different model.
- **The dashboard's $105 is not reconciled with LightRAG's records.** At
  Synthetic's listed price LightRAG's successful calls come to $38. The gap
  may be how fast mode is valued, other use of the same key, or a price table
  read wrongly (the page shows two unlabelled values per cell). Unknown.
- **Cheapest alternative, for reference:** `gpt-oss-120b` on Requesty, which
  prod ran until 29 November, at about $70 a month.

Other jobs on Requesty in the last 30 days: vision $1.94, keyword $0.14,
query $2.74. Vision is too small to be worth pooling.

## 4. Replay

48,720 successful extraction and keyword calls, 20 Nov to 14 Dec, replayed at
their recorded start times. Synthetic modelled at its unloaded speed (2 s plus
140 completion tokens a second); Requesty unlimited and priced as
`gpt-oss-120b`, the cheaper of the two models. All on Requesty: $70.37 a month.

| Synthetic limit | Bulk calls may wait | Paid share of calls | Requesty $ a month | Median wait | 95th percentile wait |
|---|---|---|---|---|---|
| 1 | no | 78% | 51.62 | 0 | 0 |
| 1 | 5 min | 31% | 19.28 | 158 s | 297 s |
| 1 | any time | 1% | 0.18 | 538 s | 90 min |
| 2 | no | 62% | 39.23 | 0 | 0 |
| 2 | 5 min | 9% | 6.71 | 70 s | 279 s |
| 2 | any time | 1% | 0.11 | 88 s | 15 min |
| 4 | no | 42% | 25.69 | 0 | 0 |
| 4 | 5 min | 3% | 2.14 | 22 s | 234 s |
| 8 | no | 23% | 14.53 | 0 | 0 |
| 8 | 5 min | 0.2% | 0.19 | 12 s | 151 s |

At half of Synthetic's unloaded speed, limit 2 with a 5 minute wait leaves
$18.91 a month on Requesty; limit 1 leaves $37.36.

Limits of the replay:

- Arrivals are open loop. A real pipeline slows its own arrivals while it
  waits, so real queues would be shorter.
- Work lost to failures since 30 Nov is missing from the demand.
- Synthetic's speed with several calls in flight is unknown.

## 5. Infinite mode and fast mode

From Synthetic's pricing and models pages, read 2026-12-15:

- **Infinite mode** is chosen with an `infinite:` model name (the docs list
  `infinite:small:vision`, which is DeepSeek V4.1 Flash). It "doesn't count
  towards your rate limits" and is "much slower than regular inference". No
  speed figure is given.
- **Constraints:** DeepSeek V4.1 Flash only; the call must be streamed; it
  cannot be combined with fast mode.
- **Concurrency:** the pricing page lists "5x concurrent infinite mode" on
  every plan, but the owner confirms the Big plan has basic Infinite mode
  only. Its limit is unknown; the plan assumes 1 until measured.
- **Fast mode** makes each request use twice as much of the weekly limit. The
  screenshot shows it switched on for the whole account. The docs do not say
  whether it changes the concurrency limit.

Replay with Infinite mode as a second free member, tried before Requesty.
Bulk calls may queue 10 minutes for it; Infinite's speed is an assumption.
This first table assumes five places, which the Big plan does not have; the
one-place figures are in section 9.9 of the plan:

| Regular limit | Wait for a regular place | Infinite 4x slower: on Requesty | Infinite 10x slower: on Requesty |
|---|---|---|---|
| 1 | no | $5.82 a month (8% of calls) | $18.69 (32%) |
| 1 | 5 min | $3.67 (5%) | $8.55 (14%) |
| 2 | no | $4.77 (6%) | $13.14 (21%) |
| 2 | 5 min | $2.21 (3%) | $3.99 (5%) |

Without Infinite mode the same rows leave $51.62, $19.28, $39.23 and $6.71.

## 5a. What the numbers say

- **Synthetic can carry nearly all of it.** Average demand keeps 0.24 of one
  regular place busy. The problem is bursts, not volume.
- **Something has to absorb the bursts.** Sending overflow straight to
  Requesty leaves 62% to 78% of calls there at a regular limit of 1 or 2.
  A short wait, Infinite mode, or both bring that under 10%.
- **Infinite mode fits bulk ingestion.** Email sync and scans are 99% of calls
  and tolerate delay. Query-time calls should never use it.
- **The binding can stream.** `openai_complete_if_cache` already accepts
  `stream`; extraction calls do not use it today, so an Infinite member has to
  ask for a stream and join the pieces.

## 6. Still unknown

- Synthetic's exact limit, and whether it is per account or per model. The
  probe (`scripts/llm_pool/probe.py`) measures it, but only while nothing else
  uses the account. With prod on Synthetic it would fail real calls.
- What one call costs in weekly quota.
- Whether anything else uses the same Synthetic key. That would explain an
  effective limit near one, and part of the dashboard's $105.
- Infinite mode's real speed and concurrency, and how an `infinite:` call
  behaves while fast mode is on for the whole account.
- Whether Infinite mode's concurrency is separate from the regular limit.

## Tools

- `scripts/llm_pool/replay.py`: the simulator. Reads a CSV export of the usage
  table. `--slow-places` adds a second, slower free member.
- `scripts/llm_pool/probe.py`: steps concurrency against any OpenAI-compatible
  provider with no retries and records every rejection. `--stream` asks for a
  streamed answer, which Infinite mode requires. Reads the key from an
  environment variable. Tested against a local stand-in only.
