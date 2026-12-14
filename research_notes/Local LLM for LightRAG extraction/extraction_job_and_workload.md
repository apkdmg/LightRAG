# LightRAG "extraction" LLM job: what it demands, and the production workload it sends to the cloud model

Scope: the WebUI "extraction" provider slot (roles `extract` + `keyword`) in lightrag-enterprise `origin/main` (04957122), and measured production load on the prod server from Insights usage recording (2026-11-01 10:52 UTC to 2026-11-02 07:30 UTC, about 20.6 h). Everything below was read-only. Source notation: `origin/main:<path>#L<n>` is repo code; `prod:<what>` is a read-only query or log count run on the server on 2026-11-02, about 07:20-07:30 UTC. No secrets, document text, or workspace names were printed.

## 1. Which LLM calls the extraction slot makes, and what each one requires

### Takeaway
A replacement for the extraction slot serves the `extract` and `keyword` roles. On prod that means five call types: (a) per-chunk entity/relation extraction, (b) one "gleaning" follow-up per chunk, (c) entity/relation description summaries at merge time, (d) the same summaries run again to "rebuild" the graph when a document is deleted, and (e) query-time keyword extraction. Table/equation analysis also uses the extract role, but nothing on prod uses it today. On prod, (a), (b) and (e) run in JSON mode (`response_format={"type":"json_object"}`) and (c)/(d) return plain text. Bad JSON is repaired where possible, and a response that cannot be parsed is dropped without failing the document: the chunk just gets 0 entities and a warning is logged.

### Cited Findings

**Slot to role mapping**
- The `extraction` slot is applied to the `extract` and `keyword` roles. The module docstring calls it "ingestion + query-keyword extraction; a fast, non-thinking model is ideal". `query` and `vision` are separate slots — [workspace_providers.py](origin/main:lightrag/api/workspace_providers.py#L5-L16), `EXTRACTION_ROLES = ("extract", "keyword")` [#L58](origin/main:lightrag/api/workspace_providers.py#L58).
- Roles registered: `extract`, `keyword`, `query`, `vlm`. `query` and `keyword` are treated as query-time roles — [llm_roles.py](origin/main:lightrag/llm_roles.py#L46-L78).
- Each role's function is wrapped in its own priority queue, `priority_limit_async_func_call(max_async, llm_timeout=timeout)`. The wrapper is built per `LightRAG` instance, which means per workspace — [llm_roles.py](origin/main:lightrag/llm_roles.py#L232-L254).

**(a) Initial entity/relation extraction: one call per chunk** (`operation="extraction"`, cache_type `extract`)
- Code: `extract_entities` → `_process_single_content` → `use_llm_func_with_cache(user_prompt, system_prompt=..., response_format={"type":"json_object"} if use_json_extraction else None)` — [operate.py](origin/main:lightrag/operate.py#L3300-L3447).
- Templates on prod (JSON mode): `entity_extraction_json_system_prompt`, `entity_extraction_json_user_prompt` and 3 `entity_extraction_json_examples` — [prompt.py](origin/main:lightrag/prompt.py#L238-L324). The delimiter text-mode templates are `entity_extraction_system_prompt` / `entity_extraction_user_prompt` — [prompt.py](origin/main:lightrag/prompt.py#L34-L131).
- Prompt size, measured with tiktoken `o200k_base` on the origin/main templates, default entity-type guidance, language=English, record caps 100/40:
  - JSON system prompt: 3,480 tokens. Of that, the 3 few-shot examples are 2,455 and the entity-type guidance is 173.
  - JSON user prompt without the chunk: 356 tokens.
  - JSON continue (gleaning) prompt: 309 tokens.
  - Text-mode system prompt: 3,685 tokens; text-mode user prompt without the chunk: 254.
  - Summary template: 447 tokens; keyword template with examples: 704.
  - Source: computed locally from [prompt.py](origin/main:lightrag/prompt.py).
- So each initial call is about 3,840 fixed tokens plus the chunk. The fixed system prompt is identical on every call, so a prefix cache can reuse it.
- Output format in JSON mode: "Return one valid JSON object with `entities` and `relationships` arrays only". Entity fields are `name/type/description`; relation fields are `source/target/keywords/description`. The model may output at most `{max_total_records}`=100 records and `{max_entity_records}`=40 entities. "The entire output ... must be written in `{language}`" — [prompt.py](origin/main:lightrag/prompt.py#L238-L306); defaults `DEFAULT_MAX_EXTRACTION_RECORDS=100`, `DEFAULT_MAX_EXTRACTION_ENTITIES=40` — [constants.py](origin/main:lightrag/constants.py#L21-L22).
- Output format in text mode (not used on prod), for reference:
  - Field delimiter `<|#|>`, completion marker `<|COMPLETE|>`.
  - Rows look like `entity<|#|>name<|#|>type<|#|>description` (4 fields) and `relation<|#|>src<|#|>tgt<|#|>keywords<|#|>description` (5 fields).
  - The prompt says the delimiter "must not be filled with content".
  - Source: [prompt.py](origin/main:lightrag/prompt.py#L12-L13), [#L54-L88](origin/main:lightrag/prompt.py#L54-L88).
- Entity types (default guidance, 11 types plus `Other`): Person, Creature, Organization, Location, Event, Concept, Method, Content, Data, Artifact, NaturalObject — [prompt.py](origin/main:lightrag/prompt.py#L18-L32). Prod sets no `ENTITY_TYPE_PROMPT_FILE` (the key is absent from .env), so this default profile is in effect — prod: anchored grep of .env.

**(b) Gleaning: one more call per chunk** (`operation="gleaning"`)
- Runs when `entity_extract_max_gleaning > 0`. The default `DEFAULT_MAX_GLEANING = 1`, and prod does not set `MAX_GLEANING` — [constants.py](origin/main:lightrag/constants.py#L17); prod .env grep.
- Input: the same system prompt, the previous user/assistant turn replayed as `history_messages`, and the continue prompt ("identify and extract any missed or incorrectly ... described entities"). Gleaning is skipped if that combined input exceeds `MAX_EXTRACT_INPUT_TOKENS` (default 20,480) — [operate.py](origin/main:lightrag/operate.py#L3471-L3518), [constants.py](origin/main:lightrag/constants.py#L33).
- Gleaning results are merged into the first-pass results. Where both have the same entity or edge, the one with the longer description wins — [operate.py](origin/main:lightrag/operate.py#L3538-L3575).
- Net effect: each new chunk costs 2 extraction-role calls. The second call's prompt is larger because it carries the first answer.

**(c) Description summary on merge** (`operation="summary"`, cache_type `summary`, plain-text output)
- `_handle_entity_relation_summary` uses map-reduce:
  - No LLM call if there are fewer than `FORCE_LLM_SUMMARY_ON_MERGE` (default 8) descriptions and they total under `SUMMARY_MAX_TOKENS` (default 1,200) tokens.
  - Otherwise descriptions are grouped up to `SUMMARY_CONTEXT_SIZE` (default 12,000) tokens, each group is summarised, and the loop repeats.
  - Source: [operate.py](origin/main:lightrag/operate.py#L237-L371), [constants.py](origin/main:lightrag/constants.py#L25-L31).
- The prompt `summarize_entity_descriptions` takes a JSONL list of descriptions and asks for "plain text, presented in multiple paragraphs" within `{summary_length}` (default 600) tokens, in `{language}` — [prompt.py](origin/main:lightrag/prompt.py#L439-L472). It runs at priority 8 on the extract role — [operate.py](origin/main:lightrag/operate.py#L392-L445).
- No strict format is required. If a summary is longer than the embedding limit, only a warning is logged — [operate.py](origin/main:lightrag/operate.py#L447-L459).

**(d) Rebuild after delete** (`operation="rebuild"`, `purpose="extract"`)
- Deleting a document calls `rebuild_knowledge_from_chunks`. That rebuilds the descriptions of every entity and relation the deleted doc shared with remaining chunks: it re-parses the cached extraction results of the remaining chunks (no extraction call), then re-summarises with `_handle_entity_relation_summary`, which does call the LLM — [lightrag.py](origin/main:lightrag/lightrag.py#L2700-L2722), [operate.py](origin/main:lightrag/operate.py#L873-L905), [#L1586/#L1659/#L1819](origin/main:lightrag/operate.py#L1586).
- Rebuild runs up to `llm_model_max_async*2` tasks in parallel, which is 16 on prod. The LLM calls still pass through the role queue (max 8) — [operate.py](origin/main:lightrag/operate.py#L1019-L1020).
- The email route deletes all earlier docs of a bundle on every re-sync: `rag.adelete_by_doc_id(did, delete_llm_cache=False)`, "so a re-sync overwrites cleanly". Because the LLM cache is kept, the re-added chunks hit the extraction cache, but the rebuild summaries are real calls — [email_routes.py](origin/main:lightrag/api/routers/email_routes.py#L865-L960).

**(e) Query-time keyword extraction** (`keyword` role)
- `extract_keywords_only` uses the `keywords_extraction` prompt (704 tokens with examples, plus the user query) and calls `use_model_func(kw_prompt, response_format={"type": "json_object"})` — [operate.py](origin/main:lightrag/operate.py#L4107-L4175).
- Required shape: exactly `high_level_keywords` and `low_level_keywords` string arrays, and "The first character of your response must be `{` ..." — [prompt.py](origin/main:lightrag/prompt.py#L628-L655). The parser accepts code fences — [operate.py](origin/main:lightrag/operate.py#L4033-L4106).
- This call is in the user's query path, so its latency adds directly to query latency.

**Other extract-role consumers**
- Table and equation multimodal analysis (`{kind}_analysis` prompts) calls `use_extract_func(prompt, response_format={"type":"json_object"})`. A missing `name`/`description` raises `MultimodalAnalysisError` — [pipeline.py](origin/main:lightrag/pipeline.py#L4178-L4330). Image analysis uses the `vlm` role — [pipeline.py](origin/main:lightrag/pipeline.py#L4044-L4111).
- Prod recorded 0 `table_analysis`/`equation_analysis` calls — prod: usage_calls group-by. The corpus is 24,753 emails, 9 PDFs, 2 DOCX, 1 XLSX — prod: doc_status.
- Email image description (`email_inline`, `email_attachment`) is billed to `VISION_PURPOSE`, so the vision slot carries it, not extraction — [email_routes.py](origin/main:lightrag/api/routers/email_routes.py#L1034-L1045), [#L1226-L1233](origin/main:lightrag/api/routers/email_routes.py#L1226-L1233).

**Generation parameters, reasoning, timeouts, retries**
- Prod logs `extract: openai/policy/gpt-oss-120b, host=https://router.requesty.ai/v1, max_async=8, timeout=180`, the same for `keyword`, and `Role LLM Option: - extract: OpenAI {}` — prod: lightrag container startup log.
  - Empty options mean no temperature, `max_tokens`, `reasoning_effort` or `extra_body` is sent, so the provider defaults apply.
  - The prod .env grep found no `OPENAI_LLM_TEMPERATURE`, `OPENAI_LLM_REASONING_EFFORT`, `OPENAI_LLM_MAX_TOKENS`, `OPENAI_LLM_MAX_COMPLETION_TOKENS`, `LLM_TIMEOUT`, `EXTRACT_*` or `KEYWORD_*` keys, and 0 `OPENAI_LLM_EXTRA_BODY` lines.
- Reasoning is happening anyway: 45.6% of extract-purpose completion tokens are reasoning tokens (8.99M of 19.71M). By call type, average reasoning per call is 1,151 tokens for extraction, 1,504 for gleaning, 253 for rebuild and 169 for summary — prod: lightrag_usage_calls. In OpenAI usage accounting, completion tokens include reasoning tokens (vlm rows show the same: 24,536 completion / 16,173 reasoning).
- Every truncated call stopped at exactly 3,072 completion tokens (144 calls: 59 extraction, 63 gleaning, 22 rebuild). Their reasoning tokens ranged 905–3,060, so on some calls reasoning used up almost all of the budget — prod: `status='truncated'` min/max. No 3,072 cap exists in the LightRAG Python code (git grep), so it is a provider/Requesty-side default. That is an inference, not confirmed with Requesty.
- Truncation rate: 59 of 749 initial extraction calls (7.9%) and 63 of 714 gleaning calls (8.8%) — prod.
- `ProviderSlot.reasoning_effort` accepts none/low/medium/high, and a slot override puts it into `provider_options["reasoning_effort"]` — [workspace_providers.py](origin/main:lightrag/api/workspace_providers.py#L72-L95), [#L354-L373](origin/main:lightrag/api/workspace_providers.py#L354-L373).
- Defaults: `DEFAULT_TEMPERATURE = 1.0`, `DEFAULT_LLM_TIMEOUT = 180`, `DEFAULT_MAX_ASYNC = 4`, `DEFAULT_MAX_PARALLEL_INSERT = 2` — [constants.py](origin/main:lightrag/constants.py#L77-L81), [#L318](origin/main:lightrag/constants.py#L318).
- The OpenAI binding retries 3 times with exponential backoff (4–10 s) on RateLimitError, APIConnectionError, APITimeoutError and InvalidResponseError — [openai.py](origin/main:lightrag/llm/openai.py#L213-L221).
- `<think>` tags are stripped from responses (`remove_think_tags`). DeepSeek-style `reasoning_content` is only used when `content` is empty — [utils.py](origin/main:lightrag/utils.py#L2628-L2632), [openai.py](origin/main:lightrag/llm/openai.py#L263-L270).

**Parse-failure handling: how much data can be lost silently**
- JSON mode, `_process_json_extraction_result`: runs `json_repair.loads` on fence-stripped text. If that throws, or the result is not a dict, it logs a warning and returns empty nodes/edges. The document still completes. That chunk's entities are lost silently (the warning is the only trace) — [operate.py](origin/main:lightrag/operate.py#L675-L709).
- Text mode, `_process_extraction_result`: a missing `<|COMPLETE|>` is only a warning. The parser repairs common delimiter corruption and relation rows mis-prefixed as `entity`. Rows with the wrong field count are dropped one by one with a warning — [operate.py](origin/main:lightrag/operate.py#L1250-L1393), [#L463-L480](origin/main:lightrag/operate.py#L463-L480), [#L637-L656](origin/main:lightrag/operate.py#L637-L656).
- Entity names that look like URLs or blobs are rejected, and so is any relation that touches one — [operate.py](origin/main:lightrag/operate.py#L1345-L1375).
- Exceptions behave differently. An exception from the LLM call (timeout, HTTP error) fails the whole document: `asyncio.wait(..., FIRST_EXCEPTION)` cancels the remaining chunks and re-raises — [operate.py](origin/main:lightrag/operate.py#L3693-L3728).
- Truncated responses are written to the LLM cache, a known TODO ("LengthFinishReasonError should not persist into LLM cache") — [openai.py](origin/main:lightrag/llm/openai.py#L212), [#L255-L261](origin/main:lightrag/llm/openai.py#L255-L261). Prod has 967 of 90,240 cached extract responses (1.07%) that are not valid JSON — prod: lightrag_llm_cache.
- The cache key includes model identity `{role, binding, model, host}`, so switching the extract model starts a new cache partition — [lightrag.py](origin/main:lightrag/lightrag.py#L806-L819), [utils.py](origin/main:lightrag/utils.py#L2575-L2590).

**Observed output shape on prod (89,270 parseable cached extract responses)**
- Per response: on average 7.5 entities (p95 17, max 56) and 6.6 relations (p95 13, max 97).
- 5,234 responses (5.9%) were empty. 426 hit the 40-entity cap and 16 hit the 100-record cap.
- Average response is 3,077 characters (p95 6,446). 0 responses were wrapped in code fences.
- Source: prod: lightrag_llm_cache `cache_type='extract'`.
- Of 667,263 extracted entity names, 26,611 (4.0%) look like URLs and 20,449 (3.1%) look like email addresses — prod: same table, regex counts.
- Since the 2026-11-01 14:17 UTC restart, logs show 130,833 "Entity name rejected as URL" and 158,296 "Relation entity rejected as URL" warnings. These are also emitted when rebuild re-parses cached results, so they are not counts of fresh LLM output — prod: log template counts.

### Inferences
- The model has to: follow a roughly 3.5k-token instruction prompt with few-shot examples; produce valid JSON objects (or delimiter tuples in text mode) of 1–3k tokens; keep entity names consistent; respect record caps; write English descriptions from Malay or English input; and produce faithful multi-paragraph summaries of up to about 10k tokens of input. JSON mode on a local server can use constrained decoding (vLLM/SGLang `json_object`), which would remove most parse failures.
- Malformed output never stops ingestion. A weaker model loses data quietly (empty chunks, dropped rows) and does not raise visible errors. An evaluation therefore has to measure entity/relation yield, not just error rate.
- Reasoning is optional for this job. The code strips it, and the slot's own docstring recommends a non-thinking model. Today's provider-default reasoning costs about 46% of completion tokens, and it appears to cause most truncations at the 3,072 cap.
- A replacement extraction-slot model would serve `extract` (ingestion extraction, gleaning, merge summaries, rebuild summaries, and table/equation analysis if those are ever used) and `keyword` (query-time keywords). It would not serve `query` (answers, separate slot: `policy/gpt-6-luna`) or `vlm` (email images, separate slot: `policy/deepseek-v4.1-flash-1017`).

### Gaps
- Requesty's `policy/gpt-oss-120b` routing (which upstream providers, what default reasoning effort, where the 3,072 max-token default comes from) is not visible from the server. Only the effects were observed.
- Where the provider counts tokens differently from local tiktoken (harmony chat format overhead), the observed averages are used in place of the template counts.

## 2. Settings in effect on prod

### Takeaway
Prod runs JSON-mode extraction with 1 gleaning pass, English output, default chunking (1,200 tokens), default summary thresholds, `MAX_ASYNC=8` per workspace and `MAX_PARALLEL_INSERT=10`. The extract and keyword roles both go to `policy/gpt-oss-120b` on Requesty, with no generation options set. No server-wide default provider is saved from the WebUI. One workspace overrides the extraction slot.

### Cited Findings
- **Set in prod .env** (anchored grep of exact keys; values shown are the only ones printed): `ENABLE_LLM_CACHE_FOR_EXTRACT=true`, `SUMMARY_LANGUAGE=English`, `ENTITY_EXTRACTION_USE_JSON=true`, `LIGHTRAG_PARSER=pdf:docling,docx:native,pptx:docling,xlsx:docling`, `VLM_PROCESS_ENABLE=true`, `MAX_ASYNC=8`, `MAX_PARALLEL_INSERT=10`, `LLM_BINDING=openai`, `LLM_MODEL=policy/gpt-oss-120b`, `QUERY_LLM_MODEL=policy/gpt-6-luna`, `VLM_LLM_MODEL=policy/deepseek-v4.1-flash-1017`, `EMBEDDING_BINDING=openai`, `EMBEDDING_MODEL=BAAI/bge-m3`. LLM host origin: `https://router.requesty.ai` — prod: .env grep.
- **Not set, so code defaults apply:** `CHUNK_SIZE` (1200), `CHUNK_OVERLAP_SIZE` (100), `MAX_GLEANING` (1), `SUMMARY_MAX_TOKENS` (1200), `SUMMARY_LENGTH_RECOMMENDED` (600), `SUMMARY_CONTEXT_SIZE` (12000), `FORCE_LLM_SUMMARY_ON_MERGE` (8), `MAX_EXTRACT_INPUT_TOKENS` (20480), `MAX_EXTRACTION_RECORDS` (100), `MAX_EXTRACTION_ENTITIES` (40), `LLM_TIMEOUT` (180), all `EXTRACT_*`/`KEYWORD_*` role overrides, and all `OPENAI_LLM_*` options — prod: .env grep; [constants.py](origin/main:lightrag/constants.py); [env.example](origin/main:env.example#L410-L460).
- Effective role config, from the startup log: extract and keyword both use `max_async=8, timeout=180` and options `{}`. `WorkspaceManager initialized with max_instances=10000, ttl_minutes=60` — prod: container log.
- Storage: `PGKVStorage`, `PGDocStatusStorage`, `Neo4JStorage`, `MilvusVectorDBStorage` — prod: .env grep. Running compose file: `/opt/lightrag-enterprise/docker-compose-full.yml` (compose label) — prod: docker inspect label only.
- **Server default provider:** `/app/data/rag_storage/.workspace_providers/.system.json` does not exist, so .env is the system default — prod: `test -f`.
- **Per-workspace overrides:** 2 workspace provider files exist.
  - 1 has an active extraction slot (Requesty host, model `groq/openai/gpt-oss-120b`, reasoning_effort `none`, API key present).
  - The other has only an active query slot.
  - Usage shows 217 real extract calls billed `byo` (0.7% of extract calls) — prod: container file summary (no names or keys printed); usage_calls.
- **Chunk sizes:** 37,944 chunks, average 727 tokens, p50 655, p95 1,200, max 1,202 — prod: lightrag_doc_chunks.
- **GPU host:** NVIDIA A30 with 24,576 MiB, 7,326 MiB in use. GPU processes: a Python process (likely docling) using 2,094 MiB, two vLLM EngineCore processes (embed, rerank) using 1,952 and 1,976 MiB, and Milvus using 1,250 MiB. 0% utilisation at sample time. 16 CPU cores and 125 GB RAM — prod: nvidia-smi, nproc, free.

### Inferences
- About 17 GB of A30 VRAM is free for a local LLM unless the existing GPU services are moved or shrunk. The KV cache has to fit in that too. At the observed peak of about 9 concurrent calls with roughly 6–10k-token contexts (gleaning and rebuild), that is about 9 × 10k = 90k tokens of KV.

### Gaps
- `docker-compose-full.yml` had no matching environment overrides for these keys (grep returned nothing). The process environment was not printed, by rule, so a compose-level override cannot be fully ruled out. The startup log values above confirm the effective role settings.

## 3. Production load on the extraction slot since usage recording began

### Takeaway
Over about 20.6 h, the extraction slot made 29,706 real provider calls (plus 13,856 cache hits): 97.8M prompt tokens (29.9M of them provider-cached), 19.7M completion tokens (9.0M of those reasoning), costing $29.44, or about $34/day. 87% of calls and 89% of prompt tokens were rebuild summaries triggered by email re-sync deletions, not new-document extraction. Keyword-role load is negligible: 11 real calls.

### Cited Findings
All figures are prod: `lightrag_usage_calls`, `not cache_hit`, `purpose in ('extract','keyword')`, first record 2026-11-01 10:52:37 UTC, last 2026-11-02 07:30:06 UTC, unless noted.

**Totals by operation (real calls, all statuses)**

| operation | calls | prompt tok | completion tok | reasoning tok | cost USD |
|---|---|---|---|---|---|
| extraction | 749 | 3,182,593 | 1,445,170 | 882,236 | 1.558 |
| gleaning | 714 | 3,952,397 | 1,485,686 | 1,140,882 | 1.697 |
| summary (merge) | 2,413 | 2,330,823 | 1,121,029 | 406,748 | 1.190 |
| rebuild (summary after delete) | 25,573 | 87,506,635 | 15,514,821 | 6,501,639 | 24.762 |
| keyword (hybrid query) | 11 | 9,198 | 4,253 | 3,690 | 0.005 |
| **total extraction slot** | **29,706** | **97,779,411** | **19,709,662** | **8,994,071** | **29.436** |

- Provider-cached prompt tokens: 29,897,632 (30.6% of prompt).
- Cache hits (no provider call): 2,927 extraction, 2,927 gleaning, 717 summary, 7,285 rebuild, and 1,484 keyword (keyword hits are 99% of keyword calls).
- Statuses:
  - 37 errors, all on 2026-11-01 between 10:00 and 11:59 UTC. They coincide with 6 `provider_rejection` events for extract (a spend-limit/key rejection) and `ingestion_resumed` at 11:50 — prod: lightrag_usage_events.
  - 144 truncated. No 429, timeout or `context_length` patterns appear in the logs since the 14:17 restart — prod: log counts.
- Billing: 29,478 `system` calls ($29.206) and 217 `byo` ($0.226). Blended cost works out to about $0.30 per 1M prompt tokens (output cost folded in).

**Per-call distributions (status ok)**

| operation | n | prompt avg / p50 / p95 / max | completion avg / p50 / p95 / max | reasoning avg / p95 | latency ms avg / p50 / p95 / max |
|---|---|---|---|---|---|
| extraction | 655 | 4,432 / 4,412 / 4,985 / 5,169 | 1,930 / 1,919 / 2,838 / 5,814 | 1,151 / 1,861 | 5,494 / 5,296 / 8,362 / 22,494 |
| gleaning | 651 | 5,520 / 5,429 / 6,412 / 8,087 | 1,985 / 2,022 / 2,943 / 5,298 | 1,504 / 2,371 | 5,968 / 5,636 / 9,622 / 22,175 |
| rebuild | 25,562 | 3,423 / 2,381 / 9,103 / 10,203 | 605 / 536 / 1,187 / 3,017 | 253 / 556 | 2,993 / 2,517 / 6,531 / 24,327 |
| summary | 2,411 | 967 / 947 / 1,355 / 3,288 | 465 / 414 / 910 / 2,019 | 169 / 376 | 2,330 / 1,891 / 5,062 / 18,873 |
| keyword | 11 | 836 / 834 / 859 / 871 | 387 / 411 / 579 / 585 | 335 / 536 | 1,892 / 1,679 / 3,217 / 3,786 |

- Latency is measured around the per-workspace role queue (`started = time.perf_counter()` in `_record_usage`), so it includes time spent waiting in LightRAG's own queue — [llm_roles.py](origin/main:lightrag/llm_roles.py#L256-L341). For comparison, query-role calls (separate slot): 32 calls, 27,808 average prompt tokens, p50 latency 9.3 s.

**Hourly distribution (UTC; Malaysia is UTC+8)**

| hour (UTC) | calls | of which rebuild | prompt tok | completion tok | prompt tok/s | completion tok/s | avg in-flight* |
|---|---|---|---|---|---|---|---|
| 11-01 10:00 | 27 | 0 | 33,676 | 6,263 | 9 | 2 | 0.01 |
| 11-01 11:00 | 851 | 0 | 2,475,217 | 1,102,101 | 688 | 306 | 1.03 |
| 11-01 13:00 | 7 | 0 | 21,200 | 2,373 | 6 | 1 | 0.00 |
| 11-01 15:00 | 1,548 | 1,371 | 5,138,169 | 1,110,640 | 1,427 | 309 | 1.73 |
| 11-01 16:00 | 2,717 | 2,317 | 8,763,886 | 1,955,954 | 2,434 | 543 | 2.59 |
| 11-01 17:00 | 2,899 | 2,542 | 9,043,100 | 2,018,665 | 2,512 | 561 | 2.29 |
| 11-01 18:00 | 927 | 819 | 3,019,902 | 680,554 | 839 | 189 | 0.73 |
| 11-01 19:00 | 7 | 0 | 34,585 | 5,007 | 10 | 1 | 0.00 |
| 11-01 21:00 | 5 | 0 | 13,422 | 5,980 | 4 | 2 | 0.00 |
| 11-01 23:00 | 2,771 | 2,577 | 8,657,012 | 1,638,626 | 2,405 | 455 | 1.63 |
| 11-02 00:00 | 3,089 | 2,773 | 9,850,202 | 1,873,419 | 2,736 | 520 | 1.87 |
| 11-02 01:00 | 2,936 | 2,744 | 9,494,446 | 1,744,892 | 2,637 | 485 | 1.83 |
| 11-02 02:00 | 3,007 | 2,532 | 9,582,265 | 1,912,168 | 2,662 | 531 | 2.15 |
| 11-02 03:00 | 2,348 | 2,037 | 8,777,427 | 1,620,405 | 2,438 | 450 | 1.81 |
| 11-02 04:00 | 2,111 | 1,949 | 7,910,781 | 1,343,112 | 2,197 | 373 | 1.78 |
| 11-02 05:00 | 1,991 | 1,850 | 6,991,789 | 1,218,489 | 1,942 | 338 | 2.47 |
| 11-02 06:00 | 1,556 | 1,430 | 5,159,692 | 955,283 | 1,433 | 265 | 2.24 |
| 11-02 07:00 (partial) | 674 | 643 | 2,059,302 | 383,657 | 593 | 110 | 1.07 |

\*Average in-flight = sum(latency_ms) / 3,600,000 for the hour, including queue wait. Hours 12, 14, 20 and 22 UTC had no calls. Up to 6 distinct workspaces were active in one hour.

- **Peak hour by prompt:** 2026-11-02 00:00 UTC (08:00 MYT): 3,089 calls, 2,736 prompt tok/s, 520 completion tok/s. **Peak hour by completion:** 2026-11-01 17:00 UTC: 561 completion tok/s, 2,512 prompt tok/s.
- **Per-minute figures** (690 active minutes):
  - Maxima (the four maxima may come from different minutes): 124 calls/min, 396,788 prompt tokens/min (6,613 tok/s), 254,388 uncached prompt tokens/min, 162,463 completion tokens/min (2,708 tok/s), average in-flight 9.0.
  - p95 minute: 71.6 calls, 230,808 prompt (3,847 tok/s), 48,180 completion (803 tok/s), average in-flight 3.9.
  - At most 6 workspaces made extract calls in the same minute (average 1.09).
- **Sustained average over the 20.6 h window (74,249 s):** 1,317 prompt tok/s (914 tok/s uncached) and 265 completion tok/s, of which 144 tok/s are visible non-reasoning output. 0.40 calls/s.

**Ingestion and email re-sync volume**
- Corpus: 13 workspaces have docs; 24,874 docs, all `processed`; 37,948 chunks; average 1.53 chunks per doc (p95 3, max 630); average content 2,996 characters. 24,753 docs are email bundles — prod: lightrag_doc_status.
- Docs by `created_at` day (rows that still exist): 11,846 docs / 16,396 chunks in October 2026. That is about 382 docs (529 chunks) per day; the busiest day was 2026-10-07 with 1,044 docs (1,272 chunks); weekends had 33–109 docs. 2026-11-01: 78 docs; 2026-11-02 so far: 460 — prod: doc_status.
- Docs whose `updated_at` became processed since 2026-11-01: 648 in total, busiest hour 198 docs / 241 chunks (11-02 06:00) — prod: doc_status.
- Container start: 2026-11-01T14:17:16Z, so the "last 24 h" log counts below actually cover about 17.1 h — prod: docker State.StartedAt.
- `POST /documents/email` since start: 3,834, all HTTP 200, about 224/h — prod: log count.
- `Successfully deleted N chunks` since start: 2,611 lines, 3,320 chunks deleted. That is 68% of email posts deleting an existing bundle — prod: log count.
- `Starting parallel rebuild of` since start: 2,612. Each rebuilt an average of 14.7 entities and 7.2 relations (38,416 entities and 18,803 relations in total) — prod: log aggregate.
- That works out to about 9.9 rebuild LLM calls per re-synced email (25,813 rebuild provider calls / 2,611 deletes).
- Re-added chunks are mostly served from the LLM cache (2,927 extraction and 2,927 gleaning cache hits against 749/714 real calls), because the email route keeps the cache on delete — [email_routes.py](origin/main:lightrag/api/routers/email_routes.py#L959).

**Concurrency limits**
- Each workspace's `LightRAG` instance has its own extract and keyword queues with `max_async=8` — [llm_roles.py](origin/main:lightrag/llm_roles.py#L232-L254); prod: startup log. Workspace instances are created on demand (startup log: "extract LLM func: N new workers initialized" appears once per instance).
- Inside a workspace:
  - Up to `MAX_PARALLEL_INSERT=10` documents are processed at once.
  - Each document's chunks are bounded by a semaphore of `llm_model_max_async` (8) — [operate.py](origin/main:lightrag/operate.py#L3663-L3665).
  - Rebuild uses a 16-task semaphore — [operate.py](origin/main:lightrag/operate.py#L1019).
  - All of these feed the same 8-slot role queue.
- So the theoretical in-flight maximum is 8 × (number of busy workspaces). The observed maximum minute-average was 9.0, against an hourly average of 0.7–2.6.

### Inferences
- **Sizing for a local server**, from observed load: the steady load is about 1.3k prompt tok/s plus about 265 completion tok/s. Hourly peaks reach about 2.7k prompt tok/s plus about 560 completion tok/s. Busy minutes (p95) reach about 3.8k prompt tok/s plus about 800 completion tok/s, at 4–9 concurrent requests. A model run without reasoning would need roughly 45% fewer decode tokens: about 144 tok/s sustained and about 300 tok/s in the peak hour, if the visible output stays the same.
- **The cloud model is fast per request:** a median extraction call returns 1,919 completion tokens in 5.3 s (queue time included), so at least about 360 tok/s per stream. A local model at tens of tok/s per stream would take far longer per call but would still fit under `LLM_TIMEOUT=180` s for 3,072 tokens at 17 tok/s or more. Backlog drains depend on aggregate batch throughput, not per-stream speed.
- **The workload is set by email re-sync, not new documents.** New-document extraction (extraction + gleaning + merge summary) was about 13.5% of prompt tokens. If re-sync deletion is reduced (for example, skipping unchanged bundles), the needed throughput drops by about 85–90%. This is an observation about the current workload, not a recommendation.
- **Switching the extraction model gives a cache miss wave.** The cache identity changes (binding/model/host), so every re-synced bundle that now hits the cache would trigger fresh extraction + gleaning calls (about 2,900 of each per 20 h at the current rate) until the new partition fills.
- **Full re-index:** re-extracting the whole corpus (37,944 chunks × about 2 calls, using observed averages of about 9.95k prompt and 3.9k completion tokens per chunk) would be about 378M prompt and 149M completion tokens (reasoning included), plus merge summaries. This is extrapolated from the averages, not measured.
- **Daily cost:** about $29.4 over 20.6 h means about $34/day, or roughly $1,000 per 30 days if the re-sync pattern continues. Only one day of data is available.

### Gaps
- Only about 20.6 h of usage data exists (recording began 2026-11-01). Weekday/weekend patterns and month-level peaks such as the October ingest days of about 1,000 docs/day are not covered by token data.
- Pure provider latency (without LightRAG queue wait) and time-to-first-token are not recorded separately.
- Email post counts per hour were not broken out, because the access log lines carry no timestamps in the counted output. Only the total since start is known.
- The doc_status timestamps are naive (no time zone). Only 648 docs show `processed` updates since 11-01, against about 2,600 re-sync deletes, so re-added docs may keep or reuse earlier timestamps. Docs-per-hour from doc_status therefore under-counts re-processing. This was not resolved.

## 4. Language mix (Malay vs English)

### Takeaway
About 20% of classifiable chunks are mostly Malay and about 77% mostly English, with about 3% mixed (29% of chunks had too few function words to classify). The extracted knowledge graph is about 99.8% English, because `SUMMARY_LANGUAGE=English` makes the model write English descriptions even from Malay input, while proper nouns stay in their original language.

### Cited Findings
- Method: counts only, no text printed. Per chunk, two regex counts:
  - Malay function words: dan, yang, untuk, dengan, kepada, ini, itu, tidak, adalah, akan, bagi, dari, pada, telah, oleh, serta, mohon, tuan, puan, sila.
  - English function words: the, and, of, to, is, for, with, this, that, are, be, will, please, from, on, have, we, you.
  - A chunk is "dominant" in one language when that count is at least twice the other, among chunks with 10 or more markers — prod: lightrag_doc_chunks.
- Result over 37,941 chunks:
  - 5,350 Malay-dominant: 14.1% of all chunks, 19.9% of classifiable.
  - 20,796 English-dominant: 54.8% of all, 77.2% of classifiable.
  - 782 mixed (2.9% of classifiable).
  - 11,013 had fewer than 10 markers (29.0%; short or non-prose chunks).
  - Total markers: 180,108 Malay vs 989,382 English.
- Extracted entity descriptions in cached extraction outputs: 667,263 descriptions; 665,954 English-majority, 63 Malay-majority, 1,246 ties — prod: lightrag_llm_cache.
- The prompts require all output to be in `{language}` while keeping proper nouns in their original language — [prompt.py](origin/main:lightrag/prompt.py#L272-L276), [#L298-L299](origin/main:lightrag/prompt.py#L298-L299).

### Inferences
- A candidate model must read Malay well (formal Bahasa Melayu email and administrative register), translate into English descriptions, and keep Malay organisation and person names verbatim. Monolingual English benchmarks will overstate fitness. A Malay test subset (about 1 in 5 real chunks) is needed.
- Cross-lingual extraction output may tokenize differently per language; chunk size is token-based (1,200), so Malay chunks hold fewer words per chunk.

### Gaps
- Marker-word classification is a heuristic. Short, code-switched or table-like chunks are under-classified. No language-ID model was run.
- Entity names were not language-classified; they are mostly proper nouns.

## 5. Existing local-LLM support and how a self-hosted model would plug in

### Takeaway
No code changes are needed to point the extraction slot at a self-hosted OpenAI-compatible server (vLLM/SGLang/llama.cpp server) or at Ollama. It can be set per role through `EXTRACT_*`/`KEYWORD_*` env vars, or through the WebUI's "Custom (OpenAI-compatible)" preset as the server default or per workspace. The setup wizard and compose templates do not ship a GPU LLM-serving container yet (only vLLM embed and rerank), so that service would be new compose work.

### Cited Findings
- LLM bindings on origin/main: `openai` (any OpenAI-compatible endpoint, including vLLM/SGLang; env.example documents `OPENAI_LLM_EXTRA_BODY='{"chat_template_kwargs": {"enable_thinking": false}}'` for "Qwen3 ... deploy by vLLM"), `ollama`, `lmdeploy`, `hf`, `lollms`, `llama_index_impl`, plus cloud bindings — [lightrag/llm/](origin/main:lightrag/llm/), [env.example](origin/main:env.example#L492-L524).
- Ollama binding needs `OLLAMA_LLM_NUM_CTX` (env.example sets 32768) and supports `OLLAMA_LLM_NUM_PREDICT` — [env.example](origin/main:env.example#L569-L579).
- Per-role env overrides:
  - `{ROLE}_LLM_BINDING`, `{ROLE}_LLM_MODEL`, `{ROLE}_LLM_BINDING_HOST`, `{ROLE}_LLM_BINDING_API_KEY`, `{ROLE}_MAX_ASYNC_LLM`, `{ROLE}_LLM_TIMEOUT`, for ROLE in EXTRACT, KEYWORD, QUERY, VLM.
  - Provider options per role use `{ROLE}_{PROVIDER}_LLM_*` (for example `EXTRACT_OLLAMA_LLM_NUM_PREDICT`).
  - Same-binding roles inherit base host, key and options; cross-binding roles start with empty options.
  - Source: [env.example](origin/main:env.example#L610-L640), [docs/RoleSpecificLLMConfiguration.md](origin/main:docs/RoleSpecificLLMConfiguration.md#L98-L153).
- WebUI path:
  - Slot overrides always use `OVERRIDE_BINDING = "openai"`. A slot is active only when it has `base_url`, `api_key` and `model`, so a local vLLM needs `--api-key` set — [workspace_providers.py](origin/main:lightrag/api/workspace_providers.py#L70), [#L91-L101](origin/main:lightrag/api/workspace_providers.py#L91-L101).
  - Base URL validation only checks for an http(s) scheme, so `http://<service>:<port>/v1` is accepted — [provider_routes.py](origin/main:lightrag/api/routers/provider_routes.py#L137-L143).
  - A "Custom (OpenAI-compatible)" preset with an editable base URL exists — [providerPresets.ts](origin/main:lightrag_webui/src/features/providerPresets.ts#L71-L78).
  - Admins can save a server default through `system_provider_routes.py` (stored as `.system.json`) — [system_provider_routes.py](origin/main:lightrag/api/routers/system_provider_routes.py#L39-L102).
  - The slot's `reasoning_effort` is the only generation knob the WebUI exposes — [workspace_providers.py](origin/main:lightrag/api/workspace_providers.py#L94-L95).
- Compose templates in `scripts/setup/templates/`: `vllm-embed(-gpu).yml`, `vllm-rerank(-gpu).yml`, Milvus/Qdrant GPU variants and databases. There is no LLM-serving template. `setup.sh` offers `ollama` / `openai-ollama` as host-endpoint choices only — [templates](origin/main:scripts/setup/templates/), [setup.sh](origin/main:scripts/setup/setup.sh#L1826-L1910).
- Prod already runs `vllm/vllm-openai:latest` containers for embed (`BAAI/bge-m3`) and rerank (`BAAI/bge-reranker-v2-m3`), each using about 2 GB of A30 VRAM — prod: docker ps, nvidia-smi.

### Inferences
- **Lowest-friction wiring:** add a vLLM LLM service to the compose layer (next to the existing embed/rerank pattern), then either:
  - set `EXTRACT_LLM_BINDING_HOST`/`EXTRACT_LLM_MODEL`/`EXTRACT_LLM_BINDING_API_KEY` and the `KEYWORD_*` equivalents, or
  - save the server default extraction slot in the WebUI with the Custom preset.
- Disabling thinking (for example `EXTRACT_OPENAI_LLM_EXTRA_BODY` with `chat_template_kwargs`) and capping `max_tokens` can only be done through env provider options. The WebUI slot exposes only `reasoning_effort`.
- The one workspace with its own extraction override (`groq/openai/gpt-oss-120b`) would keep using the cloud unless that override is cleared.

### Gaps
- Not checked: whether `{ROLE}_OPENAI_LLM_EXTRA_BODY` is parsed per role for the openai binding exactly as `OPENAI_LLM_EXTRA_BODY` is. The docs describe the `{ROLE}_{PROVIDER}_LLM_*` pattern generically.
