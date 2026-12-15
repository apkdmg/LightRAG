# LLM provider pool: design and build plan

Written 2026-12-14. Status: proposal, nothing built.

> **Reviewed 2026-12-14 and found not buildable as written.** See
> `reports/LLM provider pool - adversarial review.md`. **Section 9 is the
> current plan.** Where sections 4, 5, 7 and 8 disagree with section 9,
> section 9 wins. They are kept for the record.

## 1. Goal

Use the Synthetic subscription (flat monthly fee, limited concurrency) as fully as
possible, and send only the overflow to Requesty (pay as you go), without
documents failing when Synthetic is busy.

The same mechanism also gives the server its first limit on LLM calls across all
workspaces, which it needs before the 3000-workspace release.

## 2. What happens today

- Each workspace has its own LLM queue per job (extract, keyword, query, vlm),
  built in `_wrap_llm_role_func` (`lightrag/llm_roles.py:232`) with
  `MAX_ASYNC` workers (8 on prod). Nothing limits the total across workspaces.
- A job has exactly one provider: one URL, one key, one model
  (`ProviderSlot`, `lightrag/api/workspace_providers.py:88`).
- When a provider answers 429, `openai_complete_if_cache` retries 3 times,
  4 to 10 seconds apart (`lightrag/llm/openai.py:213`), then raises. Under steady
  overload the retries run out and the document is marked failed.
- 401, 402, 403 and 412 pause the whole workspace's ingestion
  (`_pause_for_provider_rejection`, `lightrag/pipeline.py:2640`). 429 does not.
- Prod runs one server process (`python -m lightrag.api.lightrag_server`), so a
  limit held in memory covers all traffic.

## 3. What Synthetic's docs say (read 2026-12-14)

| Fact | Value | Confidence |
|---|---|---|
| OpenAI-compatible URL | `https://api.synthetic.new/openai/v1` | documented |
| Plans | Go $9, Standard $30, Big $90, Bigger $300 per month | documented |
| Quota | Weekly credits only. 2% of the weekly limit comes back every 202 minutes. No 5-hour or monthly window | documented |
| Cheaper models | Use less of the weekly limit per request | documented |
| Extra usage | "Allows extra usage at API pricing" | documented, but not whether it is automatic |
| `gpt-oss-120b` | Offered, always on, id `hf:openai/gpt-oss-120b` | documented |
| DeepSeek V4.1 Flash 10/17 | Offered, id `hf:deepseek-ai/DeepSeek-V4.1-Flash-1017` | documented |
| Quota endpoint | `GET /v2/quotas`, free to call. The documented response (`limit`, `requests`, `renewsAt`) looks older than the weekly-credit model | needs checking |
| Concurrency limit | Not documented. Third-party pages about the old plan say 1 or 2 at a time per model | unknown |
| Error when over the concurrency limit | Not documented | unknown |
| Error when the weekly quota is used up | Not documented. One third-party page says HTTP 402 | unknown |

Two of these matter for the design:

1. **Prod already uses the same models.** Extraction runs `gpt-oss-120b` and
   vision runs DeepSeek V4.1 Flash on Requesty. Synthetic offers both, so the
   pool can send the same model to either provider and extraction quality does
   not depend on which one answered. The query model (`gpt-6-luna`) is not on
   Synthetic, so the query job stays on Requesty.
2. **The limits must be measured.** Step 0 of the plan is a small probe script.

## 4. Design

### 4.1 Overview

```
caller
  └─ usage recording                       (unchanged)
      └─ per-workspace queue, MAX_ASYNC     (unchanged, now the fairness cap)
          └─ worker
               1. wait for a lease from the pool     ← new, not timed
               2. call the leased provider           (timed as today)
               3. on 429 / outage: move to the next provider
               4. release the lease

pool for the extraction job (one per server process, shared by all workspaces):
   1. Synthetic  hf:openai/gpt-oss-120b   limit N   flat rate
   2. Requesty   policy/gpt-oss-120b      limit M   pay as you go
```

A pool is an ordered list of providers for one job slot (extraction, query,
vision). Each call takes the first provider in the list that has a free place.
If every provider is full, the call waits.

### 4.2 Pool core: `lightrag/llm_pool.py` (new)

- **Gate.** One per provider account and model (`base_url`, key, model). It
  holds the current limit, the number of calls in flight and a pause time. Gates
  are shared between pools, so if extraction and vision both use Synthetic they
  share its limit. An optional account-wide ceiling covers the case where
  Synthetic counts all models together.
- **Lease.** `await pool.acquire(priority)` returns a lease on one provider.
  Waiting calls are served by priority, then arrival order. Query-time calls
  already carry a higher priority than ingestion, so they go first.
- **Fairness.** The per-workspace queue stays. A workspace can have at most
  `MAX_ASYNC` calls waiting or running per job, so a workspace with 5,000
  documents cannot crowd out one with a single document.
- **Overflow.** `acquire` never waits for Synthetic while Requesty has a free
  place. It waits only when all providers are full.
- **Adapting to Synthetic's real limit.**
  - A 429 for concurrency lowers that gate's limit by one (never below 1) and
    the call moves to the next provider at once.
  - After a run of successes while the gate is full, the limit goes up by one,
    up to the configured maximum. This is the standard
    additive-increase/decrease pattern, so the pool converges on the true limit
    even if the configured number is wrong or Synthetic changes it.
- **Quota.** When Synthetic reports the weekly quota is used up, its gate is
  paused. If the quota endpoint works for the account, the pool polls it (it is
  free) and resumes when credit has come back. Otherwise it probes with one call
  at growing intervals (5, 10, 20 ... 60 minutes). Since credit returns every
  202 minutes, Synthetic is then used at exactly the rate it refills, which is
  the most the subscription can give.
- **Outage.** Connection errors and timeouts on a provider count toward a
  circuit breaker (for example 5 in a row opens it for 60 seconds). The call
  moves to the next provider, so the pool also gives failover.
- **Key or budget rejection (401/402/403/412).** Pauses that provider only and
  raises an admin alert. The workspace-wide ingestion pause still happens, but
  only when every provider in the pool has rejected the call.
- **Retries.** A provider that has a successor in the list is called without
  the 3-attempt 429 retry (`openai_complete_if_cache.retry_with(...)`), because
  moving on is faster. The last provider keeps today's retries.
- **Streaming.** A streamed answer keeps its lease until the stream ends or is
  closed. Today the queue place is freed as soon as the stream starts, which
  would break a strict limit.
- **Cancellation.** A cancelled or timed-out call always releases its lease.

### 4.3 One change to the existing queue

`priority_limit_async_func_call` (`lightrag/utils.py:910`) gets an optional
`admission` argument: an async context manager the worker enters before it
starts the execution timer (around `lightrag/utils.py:1018`).

Without this, time spent waiting for a lease would count against the call's
timeout (twice the LLM timeout), and calls would time out during a backlog. With
it, waiting is free and the timeout covers only the provider call, as today.

The argument defaults to `None`, so every other user of the queue (embedding,
rerank, workspaces with their own provider) behaves exactly as before. It is
about 10 lines in a file that also exists upstream, so it will need care in
future upstream merges.

### 4.4 Configuration

- The server default record (`.workspace_providers/.system.json`) gains, per
  slot, an optional ordered list of pool members. A member is a `ProviderSlot`
  plus:
  - `max_concurrency` (the starting and maximum limit),
  - `flat_rate` (subscription, so marginal cost is zero),
  - `quota_adapter` (optional, by name; see section 8),
  - `enabled`.
- A slot with no list behaves as today. A list with one member and a limit is a
  plain global cap, useful even with a single provider.
- Keys are encrypted with the existing `WORKSPACE_PROVIDER_SECRET`.
- `reconcile_system_provider` already swaps a role's function in place without
  stopping a running pipeline. It will install the pooled function the same way,
  so saving a pool in the WebUI takes effect without a restart. Calls in flight
  finish on the provider they started with.
- Workspaces with their own provider (BYO) are not pooled and keep their own
  queue. Email images use the server's default instance, so they go through the
  vision pool and stay on system billing.

### 4.5 Billing and Token Insights

- The pool writes the provider that actually answered (model, host) into the
  call's `UsageCapture`, and `_usage_record` uses it instead of the role's
  static metadata.
- A `flat_rate` member records `cost = 0.0`, so Insights shows it as free
  instead of pricing it from the admin price table.
- Later: show "saved by subscription", priced at the overflow provider's rate.

### 4.6 What admins see

- **Providers page** (`ServerProviderPanel.tsx`): each slot gets an ordered
  provider list with "Add overflow provider", "Max concurrent requests" and a
  "Flat-rate subscription" switch.
- **Operations console**: a pool card per slot showing, for each provider, calls
  in flight, current limit, calls waiting, 429 count, overflow count and any
  pause with its resume time. `ops/heartbeat.py` already collects queue status
  and will include this.
- An admin alert when a pooled provider is paused for a rejected key or an
  exhausted quota.

### 4.7 Limits of the design

- **Gunicorn.** Pool state is per process. With several workers, the first
  version divides each limit by the worker count. Sharing the counters between
  processes is a later step, needed only if prod moves to Gunicorn.
- **If Synthetic allows only 1 or 2 calls at a time per model,** it will carry a
  small share of a busy period, however good the pool is. The share can be
  raised by adding a second Synthetic model to the extraction pool (each model
  may have its own limit), at the cost of mixed extraction quality. Step 0 will
  show whether this matters.
- **Overage.** Automatic extra usage is switched off on the Synthetic account
  (confirmed 2026-12-14). When the weekly credits run out, Synthetic rejects
  calls instead of billing them, so the pool can use Synthetic until it is
  rejected, then pause it and send everything to Requesty until credit returns.
  No safety margin before zero is needed. If that setting is ever switched on,
  the pool would silently start spending at API prices.

## 5. Build plan

| Step | What | Notes |
|---|---|---|
| 0 | Probe script for any OpenAI-compatible provider (first run: Synthetic) | Raises concurrency one step at a time with 1-token requests. Records where 429 starts, the status and body for over-limit calls, the response headers and the real `/v2/quotas` response. Reads the key from an environment variable. |
| 1 | Pool core and the `admission` hook | `lightrag/llm_pool.py`, the change in `lightrag/utils.py`, wiring in `_wrap_llm_role_func`. No behaviour change when no pool is configured. |
| 2 | Configuration | Store model, save and read API in `provider_routes.py`, `reconcile_system_provider`, per-process split under Gunicorn. |
| 3 | Billing and alerts | Actual provider in usage records, `cost = 0.0` for flat rate, member-level rejection alert, workspace pause only when all members reject. |
| 4 | WebUI and ops card | Providers page list editor, pool status card, i18n strings. |
| 5 | Prod rollout | Deploy with no pool configured, then add the extraction pool `[Synthetic N, Requesty M]`, watch the pool card and Insights for a day, then add vision. |

Steps 1 to 4 are one pull request each, stacked. Section 7 adds the queue and retry work and gives the
combined order.

### Tests

- A fake provider that enforces a concurrency limit and answers 429 above it.
  Checks: the pool never exceeds the limit once settled, overflow goes to the
  second provider, and no call fails while any provider has room.
- Limit discovery: configured limit higher than the real one converges down;
  a raised real limit is found again.
- Quota pause and resume, with and without the quota endpoint.
- Priority: a query-time call passes waiting ingestion calls.
- Fairness: two workspaces with very different backlogs get similar throughput.
- Streams hold their lease until closed; cancelled calls release theirs.
- Config change while calls are in flight.
- 3000 simulated workspaces, to check memory and scheduling cost.
- With no pool configured, the existing test suite passes unchanged.

## 6. Decisions (2026-12-14)

1. **Synthetic plan:** Big ($90 per month).
2. **Jobs to pool:** extraction (with keyword) and vision. Query stays on
   Requesty because its model is not on Synthetic.
3. **Requesty limit M:** start at 32 calls at a time.
4. **Base code:** the code running on prod. Checked on 2026-12-14:
   - Prod's checkout is commit `1a9e1116`; its only uncommitted content change
     is `docker-compose-full.yml`.
   - All 181 Python files under `lightrag/` in the running container have the
     same SHA-256 as `1a9e1116` and as `main` (`cb41f59a`).
   - `main` differs from `1a9e1116` only in compose files, the setup wizard,
     docs and tests. `lightrag/`, `lightrag_webui/`, `Dockerfile`,
     `pyproject.toml` and `uv.lock` are identical.
   - So the pool branches from `main` at `cb41f59a`.

5. **Overage:** automatic extra usage is disabled on the Synthetic account, so
   an exhausted quota is a rejection, not a charge.

No decisions are open. What remains unknown is measured in step 0: Synthetic's
concurrency limit, and the status and body it returns for over-limit and
out-of-credit calls.

## 7. Smart queue and retry (added 2026-12-14)

The pool decides which provider answers one call. This section adds two things
on top: which call goes next when providers are full, and what happens to a
document after it fails.

### 7.1 What is weak today

- **Retries are tied to activity, not to time.** A failed document is retried
  whenever its workspace's pipeline runs (every fetch uses
  `_INFLIGHT_DOC_STATUSES`, which includes `FAILED`, `lightrag/pipeline.py:108`).
  In a busy workspace that is every upload. In a quiet one it is never.
  Start-up resume skips failed documents on purpose
  (`lightrag/api/startup_resume.py`).
- **Every failure is treated the same.** A timeout and a corrupt file are both
  retried on every run, with no delay and no maximum. The failure is already
  classified (`error_kind`, `stage`, `attempt` in `doc_status.metadata.failure`,
  from `lightrag/api/ops/classify.py`), but nothing acts on it.
- **Order is arrival order.** Inside a job's queue only query-time calls are
  ahead (priority 5 against 10). A user's single upload waits behind another
  workspace's 400-email sync.
- **Paid overflow is all or nothing.** With the pool as first designed, any call
  that finds Synthetic full goes to Requesty at once, even bulk work that could
  have waited for a free Synthetic place.

### 7.2 The call queue inside the pool

**Classes.** Each call gets a class from context that already travels with it
(the usage scope: `purpose`, `source`, `doc_id`, `lightrag/usage.py:65`).

| Class | What | Uses the paid provider |
|---|---|---|
| A. Interactive | Query and keyword calls | At once |
| B. User upload | Documents a person uploaded | At once |
| C. Bulk | Email sync, folder scans, API batches | After the document has waited longer than the bulk delay |
| D. Retry | Documents on a scheduled retry | After the retry delay, which is longer |

- **Order.** A before B before C before D. A waiting call moves up one class
  after a set time, so nothing waits forever.
- **Fair share between workspaces.** Within a class, the next free place goes to
  the workspace that has been served least recently, not to whichever call
  arrived first. A workspace with a 5,000-document backlog and one with a single
  document take turns.
- **Places kept for queries.** A small number of places on the paid provider are
  never given to ingestion, so a keyword call does not wait for a long
  extraction call to finish.
- **Delay budget.** This is what turns the subscription into savings. Bulk and
  retry calls wait for a Synthetic place for as long as their document is
  younger than the class's delay. Once the document is older, its calls may use
  Requesty too.
  - Light load: everything bulk runs on Synthetic, at no extra cost.
  - Heavy load: documents age past the delay and overflow, so the delay is also
    the longest a bulk document waits before paid capacity is used for it.
  - Requesty then carries only what Synthetic could not finish in time. No
    throughput estimate is needed; the rule regulates itself.
  - The document's age comes from when it last became pending, so a retried
    document does not count as old from its first upload.
- **Spend guard (optional).** A daily cap on Requesty overflow. Past the cap,
  classes C and D use Synthetic only; A and B are not affected.

### 7.3 Retry policy for documents

A failed document gets a decision from its `error_kind`:

| Failure | Decision |
|---|---|
| `rate_limited`, `timeout`, `connection`, `provider_5xx`, `storage` | Retry automatically, with growing delays |
| `llm_output`, `multimodal`, `unknown` | Retry twice, then needs attention |
| `provider_auth`, `provider_budget` | Not the document's fault. Wait for the provider; no attempt is counted (today's pause, kept) |
| `context_length`, `content_missing`, `internal` | No retry. Needs attention |
| `duplicate`, `cancelled` | No retry. Not shown as a problem |

- **Delays.** Proposed: 2 minutes, 10 minutes, 1 hour, 6 hours, 24 hours, each
  with random spread so documents that failed together do not all come back
  together. After the last attempt the document needs attention.
- **Where it is stored.** `next_retry_at`, the attempt count and a final flag go
  into `doc_status.metadata.failure`, which already survives status changes
  (`_DOC_STATUS_METADATA_CARRY_OVER_KEYS`, `lightrag/utils_pipeline.py:204`).
  The stored status stays `FAILED`. No new status value, so no storage backend
  or upstream code has to change.
- **Gate in the pipeline.** When the loop collects work, a failed document is
  taken only if its retry time has come. New uploads no longer drag every
  failed document along. A manual retry ("Run now", `/documents/reprocess_failed`)
  skips the gate.
- **Retry timer.** One background task per server. Every 30 to 60 seconds it
  runs one query across all workspaces for documents whose retry time has
  come, then starts the pipeline for those workspaces only, a few at a time.
  Idle workspaces cost nothing, which is what the 3000-workspace target needs.
  - On Postgres the query uses a partial index on failed rows.
  - Other backends return "cannot list" (the same pattern as
    `list_workspaces_with_statuses`, `lightrag/base.py:870`); there the gate
    still works and retries happen on the workspace's next run.
  - Under Gunicorn a lease makes sure only one worker runs the timer (the
    Insights scheduler already does this).
- **Systemic hold.** If the same kind of failure hits many documents in several
  workspaces within a few minutes, the cause is the system, not the documents.
  Retries for that kind are held, admins are alerted, and one document is sent
  as a probe. When it succeeds the rest are released. Held documents do not use
  up attempts. This extends the existing key and budget pause to outages.
- **Cost of a retry.** Extraction results are cached per chunk, so a retry
  re-sends only the calls that failed.

### 7.4 What admins and users see

- Document list: "Retrying at 14:05 (attempt 2 of 5)" or "Needs attention:
  input too long for the model", in place of a bare "Failed".
- Operations console: waiting calls by class, oldest waiting document, share
  served by each provider, retries scheduled, documents needing attention by
  kind, and any systemic hold. Actions: retry now, retry all of one kind, give
  up.
- Alerts: a systemic hold, a backlog older than a set age, documents needing
  attention above a set count.

### 7.5 Not in this design

- **A limit on documents in progress across workspaces.** It would change the
  pipeline's busy/pending contract, which is delicate. Call-level fairness
  covers most of the need. Revisit after measuring.
- **A new document status** for "retry scheduled". The API reports a retry state
  next to `FAILED`.
- **An external broker** (Redis, Celery). Postgres already holds the queue.
- **Pool state that survives a restart.** After a restart the pool learns the
  limits and pauses again within a few calls.

### 7.6 Combined build order

| Step | What |
|---|---|
| 0 | Provider probe script (first run: Synthetic) |
| 1 | Pool core and the `admission` hook |
| 2 | Pool configuration |
| 3 | Retry policy, pipeline gate and retry timer (7.3) |
| 4 | Queue classes, fair share, places kept for queries, delay budget (7.2) |
| 5 | Billing, alerts and systemic hold |
| 6 | WebUI and Operations console |
| 7 | Prod rollout, one flag at a time |

Step 3 does not depend on the pool. It could ship first, because it fixes
behaviour that is wrong today.

Extra tests for this section:

- Each failure kind gets the right decision, delay and final state.
- A new upload does not retry a failed document that is not yet due.
- The timer starts only workspaces with due documents, with 3000 workspaces
  present.
- A simulated outage across many workspaces triggers one hold, one alert and
  one probe, and uses no attempts.
- A single upload in one workspace is served promptly while another workspace
  has a large bulk backlog.
- Bulk calls stay on the free provider under light load and overflow only for
  documents older than the delay.
- A waiting call is promoted after the set time.

### 7.7 Decisions (2026-12-14)

1. **Bulk delay:** 30 minutes before email sync and scans may use Requesty.
2. **Retry delay:** 2 hours for scheduled retries.
3. **Attempts:** 5, at 2 minutes, 10 minutes, 1 hour, 6 hours and 24 hours.
4. **Daily cap on Requesty overflow:** none to start.
5. **Order:** as in the table in 7.6, pool first.

All of these are settings, so they can be changed after rollout without a
code change.

## 8. Provider independence (added 2026-12-14)

Requirement: nothing in the code may be written for Synthetic or Requesty.
Adding, removing or swapping a provider is configuration only.

Synthetic and Requesty are the examples in this document and the first two
entries in prod's configuration. They are not names in the code.

### 8.1 What a pool member is

A member is described only by general properties:

| Property | Meaning |
|---|---|
| Provider type | Any type LightRAG already supports: OpenAI-compatible, Azure OpenAI, Bedrock, Gemini, Ollama, LoLLMs |
| URL, key, model, options | As for a single provider today |
| Position | Order in the list |
| Billing | Flat rate or pay as you go |
| Max concurrent calls | Optional. Blank means no limit |
| Max requests per minute | Optional. Some providers limit by rate, not by concurrency |
| Quota adapter | Optional, by name |
| Enabled | On or off |

- A pool can have any number of members, with several flat-rate or several
  paid ones.
- The member's call function is built by the existing factory
  (`create_role_llm_func(role, override_meta)`,
  `lightrag/api/lightrag_server.py:1045`), which already accepts a provider
  type, model, URL and key. The pool never imports a provider SDK.
- The `.env` provider can be a member, so a deployment using Bedrock or Gemini
  through `.env` can put it in a pool.

### 8.2 Rules use properties, not names

- **Order:** the admin's list order.
- **Delay budget (7.2):** "free" means every flat-rate member, "paid" means
  every pay-as-you-go member. With no flat-rate member the rule does nothing.
  With no paid member there is no overflow and calls wait.
- **Cost:** a flat-rate member records `cost = 0.0`. Others record what the
  provider reports, or are priced from the admin price table as today.

### 8.3 Reading a provider's answers without knowing the provider

The pool reacts to standard signals only:

| Signal | Reaction |
|---|---|
| HTTP 429 while the pool has other calls in flight on that member | Too many at once. Lower the limit by one, move the call on |
| HTTP 429 or 402 while nothing else is in flight on that member | Not a concurrency problem, so quota or budget. Pause the member, probe at growing intervals |
| `Retry-After` header | Wait that long before using the member again |
| `x-ratelimit-remaining-*` headers, when present | Slow down before the limit is hit |
| 401, 403 | Key rejected. Pause the member, alert admins |
| Connection error, timeout, 5xx | Count toward the circuit breaker, move the call on |
| Input too long for the model | Try the next member, which may accept longer input |

No rule parses a provider's error text. The second row is what replaces
"is this Synthetic's quota message": a rejection that arrives when the member is
idle cannot be about concurrency.

### 8.4 Where provider-specific knowledge may live

Two places, both optional and both outside the pool's logic:

1. **Presets (data).** The WebUI already has a preset list
   (`lightrag_webui/src/features/providerPresets.ts`) that pre-fills a URL and
   suggests models. A preset may also suggest starting limits and billing type.
   Removing a preset breaks nothing.
2. **Quota adapters (small plug-ins).** An adapter answers one question: how
   much quota is left and when does it return? The first one would read
   Synthetic's `/v2/quotas`. A member without an adapter uses the generic
   pause-and-probe rule from 8.3, which is slower to notice that quota is back
   but needs no knowledge of the provider.

### 8.5 Limits

- **Retry behaviour differs by provider type.** For OpenAI-compatible members
  the pool can switch off the built-in 3-attempt retry and move on at once. The
  Gemini and Ollama bindings have their own retries
  (`lightrag/llm/gemini.py:269`, `lightrag/llm/ollama.py:83`), so a call moves
  on only after those finish. Correct, but slower, until those bindings get the
  same switch.
- **WebUI form.** The first version of the list editor covers OpenAI-compatible
  members, which is what the Providers page handles today. Other types work in
  the backend and through `.env`, and get a form later.
- **Tokens per minute.** Not in the first version. Concurrency and requests per
  minute are.
- **Different models behind one job.** The pool allows it, but output quality
  then depends on which member answered. That is a configuration choice the
  page should warn about, not something the code prevents.

### 8.6 How this is kept true

- A test that fails if the strings `synthetic` or `requesty` appear anywhere in
  `lightrag/` outside the adapter module and the preset list.
- The pool's test suite uses only fake providers with invented names and three
  or more members.
- The probe script takes a URL and a model, and works for any OpenAI-compatible
  provider.

## 9. Revised plan after review (2026-12-14)

### 9.1 What changed and why

| Before | Now | Reason (review finding) |
|---|---|---|
| Build first, measure limits on the way | Measure first, with a point at which to stop | A1, A8 |
| Overflow to the paid provider at once | Ingestion calls queue for the free provider when the queue is short enough | A2, A3, A5 |
| 30-minute delay by document age | A wait budget per call, checked against the estimated queue time | A4, B2 |
| Pool inside the per-workspace queue, with a change to `lightrag/utils.py` | Pool replaces the per-workspace queue for pooled jobs; `utils.py` untouched | B1, B2, B5, B7, A6 |
| Four call classes | Two: interactive and ingestion | B3 |
| Limit found by reacting to 429, quota guessed from an idle 429 | Fixed limit from measurement, one back-off rule, no guessing | B4, B9 |
| Eight build steps including retries | Small first release; retries are a separate proposal | A9, C1 to C10 |

### 9.2 Step 0: measure, then decide

No production code. Four measurements:

1. **Synthetic's real limit**, with calls shaped like real extraction (about
   4,400 prompt tokens, 2,000 completion tokens, JSON output), stepping
   concurrency 1, 2, 3, 4, 6, 8. Record the status, body and headers of every
   rejection, and tokens per second.
2. **What one real call costs in weekly credits**, from the account's usage
   page before and after the run.
3. **Current paid spend** on extraction and vision, from Token Insights.
4. **A replay of prod's recorded calls** (`lightrag_usage_calls`, kept 90 days)
   through a small simulator, comparing three rules at limits of 1, 2, 4 and 8:
   overflow at once, wait with a budget, and wait without limit. Output: the
   paid share and the added delay for each.

**Stop or shrink if any of these is true:**

- Synthetic allows 8 or more at a time. Then a fixed cap and plain fallback are
  enough, and a LiteLLM proxy becomes the simpler choice.
- The weekly credits cover less than the subscription's price in paid calls.
- Paid spend that the pool could move is under the subscription's price.
- The replay shows the wait rule saving only a few dollars a month over plain
  overflow.

If none is true, build 9.3.

### 9.3 First release

One new fork-owned module, wired in at `_wrap_llm_role_func`
(`lightrag/llm_roles.py:232`). For a pooled job the pool wrapper is used in
place of `priority_limit_async_func_call`; unpooled jobs and workspaces with
their own provider are unchanged.

- **Runs in the caller's task.** No worker is parked. Cancellation reaches a
  waiting call directly, and the call's context (workspace, document) is
  visible.
- **Per-workspace cap inside the pool:** at most `MAX_ASYNC` leases per
  workspace per job, as today.
- **Turns between workspaces:** the next free place goes to the workspace
  served least recently.
- **Two classes.**
  - *Interactive* (query-time calls, and any call made while holding a lock):
    never waits for the free provider; uses the paid member first.
  - *Ingestion*: prefers the free member. It queues for it only when the
    estimated queue time (calls ahead, times the measured call time, divided by
    the limit) is inside the wait budget. Otherwise it goes to the paid member
    at once. The wait is skipped whenever the free member is paused.
- **The pool owns each attempt:** take a place (not timed), call with a
  per-attempt timeout, release, then the next member if needed. The SDK's
  hidden retries are switched off for pooled members (`max_retries = 0`).
- **One back-off rule for rejections.** A rejected member is rested, starting
  at a few seconds and doubling, with one probe call at the end of each rest.
  No rule tries to tell quota from concurrency. HTTP 402 rests the member
  quietly; it is expected once the weekly credits are used.
- **Fixed limit** per member from step 0. No automatic lowering or raising.
- **Fixed cache identity** for a pooled job, equal to today's, whichever member
  answers. Existing cache entries stay valid.
- **Every member rejects:** the call fails with an error that carries the
  underlying rejection, so today's workspace pause still works.
- **Usage records** carry the member that answered; a flat-rate member records
  zero cost. Time spent queueing is recorded apart from provider latency, so
  the Operations console's latency alerts are not triggered by deliberate
  waits.
- **Configuration:** pool members on the server default record, as in 4.4 and
  8.1. The slot's existing single-provider fields stay equal to the paid
  member, so an older image still works after a rollback.
- **One server process only.** A pool is refused under multiple Gunicorn
  workers until counters are shared.
- **Not included:** limit discovery, quota plug-ins, requests-per-minute
  limits, circuit breaker, stream leases, spend guard, the list editor in the
  WebUI (configured through the API first), the Operations console card.

### 9.4 After the first release

Run it for two weeks. Add a piece only when a number asks for it:

| Piece | Add it when |
|---|---|
| Automatic limit adjustment | Rejections continue at the fixed limit |
| Quota plug-in | The back-off rule is slow to notice returning credit, by a measured amount worth having |
| WebUI list editor and console card | The pool stays |
| Global limit for unpooled deployments | From upstream's `concurrency_group`, after an upstream sync; not a second mechanism |
| Retry policy | See 9.5 |

### 9.5 Retries: a separate proposal

Section 7.3 is withdrawn. A retry design has to start from these corrections:

1. Retry state is computed in core and stored under its own key
   (`metadata.retry`), written on every failed write, never inherited. A row
   without it is never started by the timer.
2. `cancelled` means "back to the queue": retried on the next run, no attempt
   counted, never hidden.
3. A document that trips a key or budget rejection is set aside as pending, not
   failed.
4. Email re-sync leaves a failed component alone when its content is unchanged.
5. A manual retry sets a `force_retry` flag in `pipeline_status`, added to the
   state table in `AGENTS.md`.
6. Attempts are counted when a document starts, so a document that crashes the
   server is also limited.
7. The decision table is keyed on stage and kind, after fixing the classifier
   for vision errors, parser outages and permanent database errors.
8. The timer never waits for runs, does not start workspaces that are paused,
   and does not erase run history.

Before any of it is designed in detail: count prod's failed documents by kind
and age. If nearly all are duplicates, as the notes from October say, the retry
work has no case yet.

### 9.6 Decisions that still stand

Synthetic Big plan; extraction and vision pooled, query on Requesty; Requesty
capped at 32; base on `main`; automatic extra usage off; no provider names in
code.

### 9.7 Decisions that are reopened

- **Bulk delay of 30 minutes** and **retry delay of 2 hours** (7.7) belonged to
  the document-age rule, which is withdrawn. The wait budget in 9.3 is a
  different quantity and is set from the replay in step 0.
- **Five attempts at 2 minutes to 24 hours** (7.7) waits for 9.5.
- **Build order** is now 9.2, then 9.3, then 9.4.

### 9.8 Step 0 results (2026-12-15, corrected the same day)

Measured from prod's records; details in `LLM provider pool - measurements.md`.

- **No stop condition is met.** A first reading said extraction was worth $70
  a month against a $90 plan. That priced the work as `gpt-oss-120b` on
  Requesty. Synthetic runs DeepSeek V4.1 Flash for prod: $85 a month on
  Requesty, $163 at Synthetic's listed price, and $450 by Synthetic's own
  dashboard. The owner keeps the subscription, so each call moved to it is
  free.
- **Synthetic rejects with** HTTP 429 `Too many concurrent requests`. The limit
  is not pinned; the records point to one or two calls at a time.
- **Prod has run extraction on Synthetic since 2026-11-30**, with 65% of calls
  rejected.
- **Replay:** at a regular limit of 2, a 5 minute wait leaves about $7 a month
  on Requesty; overflow at once leaves $39.

**Change to 9.3: three members, not two.** Synthetic's Infinite mode is free,
slower, and outside the weekly limit. The member order for extraction becomes
regular Synthetic, then Infinite mode, then Requesty. This needs nothing
provider-specific: a member already has its own model name and limit. It adds
two generic member properties:

- `stream`: ask for a streamed answer and join the pieces (Infinite requires it).
- `bulk_only`: never used for query-time calls.

Each member also needs its own timeout, since a slow member's calls run long.
In the replay, five Infinite places leave $2 to $9 a month on Requesty,
depending on how slow Infinite really is.

Vision stays out of the pool: it costs under $2 a month.

### 9.9 Owner's rule and admin control (2026-12-15)

**The rule, in the owner's words:** a monthly subscription takes precedence
over a pay-as-you-go provider, and an admin can always activate, deactivate or
reconfigure it.

**Precedence.** Each member has a billing kind: `subscription` (flat rate, a
call costs nothing extra) or `payg`. The pool tries every enabled subscription
member before any pay-as-you-go member. An admin sets the order inside each
kind. This replaces two lines of 9.3:

- *Ingestion* queues for subscription capacity, up to the wait budget, before
  any pay-as-you-go member is used.
- *Interactive* calls take a subscription place when one is free at that
  moment, and otherwise go to pay-as-you-go at once. They never queue and
  never use a bulk-only member.

**Admin control is part of the first release**, not a later addition:

- Switch the whole pool on or off for a job. Off means the job behaves exactly
  as it does today, on its single provider.
- Per member: enabled or disabled, order, limit, model, wait budget, timeout.
- A change applies to the running server with no restart. Calls already in
  flight finish on the member they hold.
- The Providers page gets these controls. The API comes first, the page in the
  same stack of pull requests.

**Infinite mode on the Big plan is the basic one**, not the "5x concurrent"
the pricing page lists. Its limit is unknown and starts at 1. Replay with one
Infinite place and a 10 minute queue for it:

| Regular limit | Wait for a regular place | Left on Requesty, Infinite 4x slower | Infinite 10x slower |
|---|---|---|---|
| 1 | no | $31.51 a month | $41.85 |
| 1 | 5 min | $12.96 | $16.28 |
| 2 | no | $22.24 | $30.73 |
| 2 | 5 min | $5.27 | $6.02 |

With one slow place, the wait for a regular place does most of the work.

### 9.10 Build state (2026-12-15)

On local branch `feat/llm-pool-1-core`, from `main` `cb41f59a`. Nothing is
committed, pushed or deployed.

**Built and tested**

| Piece | Where |
|---|---|
| Pool core: precedence, wait budget, rests, fair turns, live reconfiguration | `lightrag/llm_pool.py` |
| A role sends its calls through a pool; usage names the member that answered | `lightrag/llm_roles.py`, `lightrag/usage.py` |
| Pool members on the server default record, keys encrypted | `lightrag/api/workspace_providers.py` |
| Running pools built from that record, one attempt per member call | `lightrag/api/llm_pools.py` |
| Admin API under `/admin/system-provider/pools` | `lightrag/api/routers/system_provider_routes.py` |

Admin API: `GET /pools`, `PUT /pools/{slot}` (replace), `PATCH /pools/{slot}`
(on or off), `PATCH /pools/{slot}/members/{name}` (activate, deactivate,
retune), `DELETE /pools/{slot}`. Signed-in admins only; every change is
audited, logged and emailed, without keys.

**How it meets 9.3 and 9.9**

- The pool is attached beside a role's settings, not in place of them. The
  role's own provider stays as it was, so the cache identity is unchanged and
  switching the pool off returns the role to that provider.
- A workspace with its own provider for a slot is never pooled.
- Pools are refused when the server runs more than one worker.
- "Return to .env" on the server default keeps the pools.

**Differences from 9.3, on purpose**

- A member that fails three times in a row with timeouts or connection errors
  is rested by the same rule as a rejection. 9.3 left this out.
- A pooled call always returns whole text, even if the caller asked for a
  stream.

**Not built yet**

- Queue time is not stored. The recorded latency is the provider's call time
  only, so waits do not trigger latency alerts, but they are not visible in
  Token Insights either.
- The Operations console card.
- The handing out of places scans the queue: 9,000 queued calls across 3,000
  workspaces cost 6.9 s in total. Needs an index before that scale.

### 9.11 A call that holds a lock never waits (owner's decision, 2026-12-15)

The first build let summary calls made during entity merging queue for the
subscription, although 9.3 said a call holding a lock must not wait. The owner
ruled that 9.3 takes precedence. Built that way now:

- The keyed lock (entity, relation and namespace locks) records that the
  current task holds it (`holding_storage_lock()` in
  `lightrag/kg/shared_storage.py`).
- A pooled call made while a lock is held is treated like a query-time call:
  it takes a subscription place only if one is free at that moment, otherwise
  it goes to pay-as-you-go at once, and it never uses a bulk-only member.
- Checked in a real pipeline run: summaries during merging held a lock and
  never queued; extraction calls held none and queued for the subscription.

**What it costs.** Summaries are 67% of extraction calls and 35% of their
value. Replay of the same 24 days, Requesty priced as `gpt-oss-120b`, bulk
calls may wait 5 minutes:

| Regular limit | Left on Requesty before | Left on Requesty now | Now, with one Infinite place |
|---|---|---|---|
| 1 | $19.28 a month | $30.24 | $28.03 |
| 2 | $6.71 | $21.03 | $19.97 |
| 4 | $2.14 | $11.73 | $11.46 |

All on Requesty is $70.37. Infinite mode adds little here, because the calls
that now overflow are the ones that may not use it.

### 9.12 Providers page controls (2026-12-15)

Built in `lightrag_webui/src/features/ServerPoolPanel.tsx`, shown under the
three server default cards on Providers > Server default.

- One card with a job selector. For the chosen job it lists the pool's
  providers in the order they are tried, with kind, limit, wait, live state
  (in use, full, resting and why, switched off) and counts.
- Switch the pool on or off; activate or deactivate a provider with one click;
  add, edit, reorder inside a kind, remove a provider; remove the pool.
- A new pool is created switched off, so nothing is sent until it is switched
  on.
- Live figures refresh every 5 seconds while a pool is on.
- English copy only, like the rest of this fork's admin pages.
- A Synthetic preset was added to the shared preset list (base URL and
  suggested model names). It is data only.

Checked on a local server with file storage and three local stand-in
providers: added a provider through the dialog, switched the pool on, watched
calls from real document ingestion fill the subscriptions, saw an over-set
limit get refused and rested, deactivated a provider, removed the pool.

Not run: the WebUI's own `bun test`, because Bun is not installed on this Mac.
The page's logic tests were run under Node with a stand-in for Bun's test API.

### 9.13 Providers page redesign (2026-12-15)

The owner found the first page confusing: four open forms, two places to enter
a provider, and no sign that everything was optional. Section 9.12's separate
pool card is replaced.

**The idea:** each job is a route. A short vertical line with one stop per
provider, in the order calls try them. Nothing can be typed until the admin
asks to add or change something.

- **One section per job** (Extraction, Query, Vision), stacked. No forms on
  the page.
- **A job left alone** shows one stop: the provider in use, where it comes
  from, and Change.
- **A job with providers added** shows them as numbered stops: filled for a
  subscription, hollow for pay as you go, with a note where the route crosses
  from one kind to the other. Each stop has its live state, an on/off switch
  and Edit. The default provider sits last and says it is not in use.
- **Adding the first subscription** offers to keep the job's current provider
  behind it for overflow, so the usual setup is one dialog.
- **The dialog** asks how the provider is paid for, then for the provider, how
  many calls it takes at a time, and how long ingestion may wait, as choices.
  Less common settings are under "More options". Reordering and removing are
  in the edit dialog.
- **"Pause all"** returns a job to its default provider without losing the
  list.
- The word "pool" is not used on the page.

Files: `ServerProviderPanel.tsx`, `ServerJobSection.tsx`,
`PoolMemberDialog.tsx`, `DefaultProviderDialog.tsx`, `serverPools.ts`,
`components/ui/Switch.tsx`. `ServerPoolPanel.tsx` is removed. The server and
the admin API are unchanged.

### 9.14 Provider places in the Operations console (2026-12-15)

Asked for after the first deploy: the Operations console could not show the
places a provider's limit gives out, and its chart of running and queued LLM
calls had stopped counting calls that go through a shared route.

- **Pool:** records which workspace holds each place. Its snapshot lists, per
  provider, the workspaces holding places, and per job the workspaces with
  places held and calls waiting, cut to the ten busiest.
- **Endpoint:** `GET /admin/ops/processing/providers`, admin only. Read from
  the process's memory, so it answers without the ops store. It returns host
  names and models, never keys or full base URLs.
- **Page:** Processing gets a "Providers" view, refreshed every 5 s. Per job:
  places in use out of the total, calls waiting, and a row per provider with
  its places, state, who holds them and its counts since start. A job on one
  provider says so.
- **Heartbeat:** adds each running pool's in-flight and waiting calls to the
  running and queued counts, by purpose and by workspace, so the Performance
  chart is complete again.
- **Providers page:** a job shows how many calls are waiting for a place.
- **Pool rule, found while checking the page:** a call queued while a
  subscription was resting now takes that subscription when its rest ends.
  Before, it kept waiting for pay as you go only.

Counts are since the server started; they reset on a restart.

### 9.15 Own-provider changes no longer rebuild the workspace (2026-12-15)

**What happened on prod.** At 14:00 a workspace's own extraction provider was
cleared while that workspace was 90 documents into a 127-document run. The
route rebuilt the workspace's instance, which closes its storages. The run
logged its last line 48 seconds later and the workspace stayed marked busy, so
new work queued behind a run that no longer existed. Only a restart cleared it.

**The fix.** Saving or clearing a workspace's own provider now switches the
roles on the live instance, the way a server default change already does:

- Slots without an own provider go to the server default or its shared route;
  slots with one go to it. A role already on the right provider is left alone.
- Nothing waits: the old call queue drains in the background, so the request
  returns at once and a run in progress carries on.
- A workspace that is not loaded needs nothing; it is built with the new
  settings when next used.
- If the switch itself fails, the old rebuild is used only when the workspace
  is not processing or deleting.
- Clearing an own provider that was identical to the server default used to
  leave the calls labelled as the owner's. They are labelled as the server's
  again.

**Checked.** A real pipeline run that crosses a save and a clear finishes all
its documents and ends not busy. The routes never rebuild a loaded instance.

**Not reproduced.** The hang itself could not be reproduced locally: file
storage keeps working after it is closed, unlike prod's Postgres, Milvus and
Neo4j. The cause is read from prod's log, where the rebuild is logged 48
seconds before the run's last line.

**Still able to close a busy instance:** the workspace manager's
least-recently-used eviction, which runs only when more workspaces are loaded
than `MAX_WORKSPACE_INSTANCES` (10,000 on prod).
