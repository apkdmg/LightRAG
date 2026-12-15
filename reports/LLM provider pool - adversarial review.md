# Adversarial review of the LLM provider pool plan

Review date: 2026-12-14. Reviewed document:
`reports/LLM provider pool - design and plan.md` (sections 1 to 8).

## Verdict

**The plan should not be built as written.** The goal is still right, but three
things are wrong:

1. The plan never estimated the money at stake, and the estimate is small.
2. The pool was attached to the existing queue in a place where it breaks:
   waiting calls get killed, and a workspace blocks itself.
3. The retry design keeps its state in a place that is optional and can go
   stale, and it mishandles the cases that matter most on prod (cancelled
   batches, rejected keys, email re-sync).

The revised plan is section 9 of the plan document.

## How the review was done

Three independent reviewers read the plan and the code, each told to break the
plan, not to approve it. None saw the reasoning behind the plan.

| Reviewer | Scope |
|---|---|
| 1 | Pool and call queue (sections 4, 7.2, 8) against the LLM queue code |
| 2 | Retries (section 7.3) against the pipeline and its concurrency contract |
| 3 | Scope, cost and alternatives, including LiteLLM's current behaviour |

Each finding below is marked:

- **Checked**: I read the cited code or figures myself and the finding holds.
- **Reported**: from the reviewer's reading, not re-checked by me.

Nothing was run against prod or against Synthetic.

## A. Cost and scope

| # | Finding | Status |
|---|---|---|
| A1 | **The saving is small at today's volume.** Our own report puts extraction spend at about $5 a day (about $160 a month) since the re-sync fix (`reports/Local LLM for LightRAG extraction.md:91`). Synthetic Big costs $90 a month. The most the pool can save on extraction is about $70 a month net. Vision spend is not known. | Checked |
| A2 | **Sending overflow at once does not use the subscription.** A workspace bursts at 8 calls. If Synthetic allows 1 or 2, it carries 12 to 25% of a burst and the rest is paid. | Reported (arithmetic follows from A1's data) |
| A3 | **Waiting is what uses the subscription.** After the fix, average demand is about 0.23 calls in flight. One Synthetic place is about four times that. If ingestion calls queue for Synthetic, nearly all of today's volume fits. | Reported |
| A4 | **The 30-minute rule does not help under steady overload.** Synthetic is full either way, so the paid share is the same; the rule only adds 30 minutes to every bulk document. | Reported; I had reached the same conclusion for a per-call wait and did not carry it into the plan |
| A5 | **Sections 4 and 7 contradict each other.** Section 4.2 says a call never waits for Synthetic while Requesty is free. Section 7.2 says bulk calls do exactly that. | Checked |
| A6 | **Upstream LightRAG has built its own global limit in the same function** the plan modifies (`concurrency_group` in `priority_limit_async_func_call`). This fork last merged upstream on 2026-05-21. The "10-line change" would collide at the next merge. | Checked (fork history; upstream file as fetched by the reviewer) |
| A7 | **LiteLLM can do overflow today.** A deployment at its parallel limit returns a local 429 and the router moves to the next deployment in `order`. The plan's reason for dismissing it ("not confirmed") no longer holds. It cannot make a call wait for the free provider, and A3 says waiting is the part that pays. | Reported, from LiteLLM docs and source |
| A8 | **The 1-token probe would measure the wrong thing.** Calls that short finish before they overlap, so the probe may find a rate limit and not the concurrency limit. | Reported |
| A9 | **Much of the plan is speculative until measured:** limit discovery, the quota plug-in, requests-per-minute limits, the circuit breaker, stream leases (no pooled job streams), the Gunicorn split, the spend guard, the systemic hold. | Reported; I agree |

## B. Pool and call queue

| # | Finding | Status |
|---|---|---|
| B1 | **Waiting calls would be failed after about 6 minutes.** The queue's stuck-task check counts from when a worker picks a call up (`lightrag/utils.py:1001`), and fails it after twice the LLM timeout plus 15 seconds (`lightrag/utils.py:1085`). The plan moved only the other timer. The abandoned worker would still make the provider call later, and the result would be thrown away. | Checked |
| B2 | **A workspace would block itself.** Each workspace has 8 workers per job. Eight bulk calls waiting for Synthetic hold all eight, so a user's upload in the same workspace cannot reach the pool. Summary calls also wait while holding an entity lock (`lightrag/operate.py:3002`), blocking other documents that touch that entity. All workspaces' email images share one vision queue, so one sync would block the rest. | Checked (workers, lock); email-image queue reported |
| B3 | **The call's class and age are not available where the plan reads them.** Queue workers do not see the usage scope (`lightrag/llm_roles.py:262`). The scope has no timestamp and no retry marker. The source label comes from the track-id prefix, which calls a WebUI text insert the same as an API batch (`lightrag/usage.py:54`). | Checked |
| B4 | **"A 429 while idle means quota" misfires.** The OpenAI SDK retries twice by itself before the pool sees an error (default `max_retries = 2`, never overridden in `lightrag/llm/openai.py`). By then nothing else is in flight. At a limit of 1, "nothing else in flight" is always true, so every concurrency rejection would pause Synthetic for minutes. | Checked (SDK default); sequences reported |
| B5 | **Moving to the next provider happens inside the timed part** of the call, so a wait for a Requesty place is timed after all, and a hanging provider can use the whole timeout before any failover. | Reported; follows from B1's code |
| B6 | **Installing a pool would empty the LLM cache.** The cache key includes provider type, model and host (`lightrag/lightrag.py:808`). The plan does not define a pooled job's identity. Every cached extraction and image description would miss once. | Checked |
| B7 | **Cancellation does not reach a waiting worker.** A cancelled caller only cancels its future; the worker keeps waiting, then makes a call nobody reads. | Reported |
| B8 | **Saving a pool would cancel waiting calls** after about 6 minutes, because the old queue is shut down with a bounded drain. | Reported |
| B9 | **The limit can collapse and not recover.** One overload event with 32 rejections takes a limit from 32 to 1. The plan does not say what happens when every member is paused. | Reported |
| B10 | **Keyword calls would go to Synthetic first.** They share the extraction slot, so a user's query would wait on the slower, limited provider. | Checked (slot mapping) |
| B11 | **Gunicorn:** a limit of 1 or 2 cannot be divided between workers. | Checked (arithmetic) |
| B12 | **Today's 429 handling was understated.** It is up to 9 HTTP requests per call (3 by the SDK inside each of 3 by the binding), not 3. | Checked |

One structural change removes B1, B2, B3, B5, B7 and most of B8: for a pooled
job, the pool **replaces** the per-workspace queue and runs in the caller's own
task. It holds all waiting calls itself and enforces the per-workspace cap.
`lightrag/utils.py` is then not changed at all, which also answers A6.

## C. Retries

| # | Finding | Status |
|---|---|---|
| C1 | **Retry state would sit on an optional, lossy hook.** `metadata.failure` is written only by the Operations console's run tracking. When that returns nothing, the old value is carried forward unchanged (`lightrag/pipeline.py:2503`, `lightrag/api/ops/runs.py:900`). A document with a past retry time would then be retried on every timer tick, forever. That is worse than today. | Checked |
| C2 | **Cancelled batches would be dropped silently.** Documents caught by a cancel are stored as failed and are retried on the next run today; the console's text says so (`lightrag/api/ops/actions.py:353`, `440`). The plan marks them "no retry, not shown". | Checked |
| C3 | **A document that trips a key or budget rejection is failed, not set aside** (`lightrag/pipeline.py:2258`). With the gate it would never be picked up, so the probe that lifts the pause would never run. | Checked |
| C4 | **Email re-sync bypasses the whole policy.** A failed email component is deleted and re-added as a new document on every sync (`lightrag/api/routers/email_routes.py:314`, `352`), which resets its attempt count. Email is most of prod's load. | Checked |
| C5 | **"A retry re-sends only the calls that failed" is false.** A retried document is parsed, analysed and embedded again, and if it had reached extraction, its chunks and graph entries are purged and rebuilt (`lightrag/pipeline.py:2429`). I told you the opposite earlier; that was wrong. | Checked |
| C6 | **The decision table misroutes real causes.** Vision errors of every kind are classed `multimodal`; parser and GPU outages are classed `unknown`; permanent database errors are classed `storage` and would get five retries. `provider_4xx` is missing. | Reported (the reviewer ran the classifier) |
| C7 | **A manual retry cannot skip the gate** with today's entry point, and the WebUI's only retry control is the Scan button, which the plan does not mention. | Reported |
| C8 | **A document that crashes the server never reaches "failed"**, so the attempt limit never applies to it. | Reported |
| C9 | **The retry timer** would hold a workspace "busy" for runs nobody asked for (blocking delete, clear and scan), would erase the run history that explains the failure, and the lease it planned to reuse is a throttle, not a lease. | Reported |
| C10 | **There is no evidence yet that the retry work is needed.** The workload note records every one of 24,874 documents as processed. | Reported |

## D. Corrections to what I told you earlier

- "The workspace manager keeps up to 100 workspaces loaded." The server sets
  the limit to 10,000 (`lightrag/api/config.py:876`). 100 is only the class's
  own default.
- "A retry doesn't pay for everything again." Wrong; see C5.
- "Retries 3 times, 4 to 10 seconds apart." It is up to 9 requests; see B12.
- "About 10 lines in the LLM queue." The change is the wrong one; see B1, B2
  and A6.

## E. What survives

- The goal: use the subscription first, pay only for what it cannot carry, and
  never fail a document because a provider is busy.
- Provider independence (section 8.1, 8.2, 8.4): members described by general
  properties, no provider names in code.
- Recording the provider that actually answered, with zero cost for flat rate.
- Per-workspace cap and fair turns between workspaces, now inside the pool.
- The decisions already made: Big plan, extraction and vision pooled, Requesty
  capped at 32, base on `main`, overage off.

## F. What changes

See section 9 of the plan. In short:

1. Measure before building, with a stated point at which to stop.
2. One design that is wait-first for ingestion, with no contradiction.
3. The pool replaces the per-workspace queue for pooled jobs; `utils.py` is not
   touched.
4. A much smaller first release.
5. Retries become a separate proposal with its own corrected design, started
   only if prod's failed documents justify it.
