# Evidence on local/smaller open-weight LLMs for KG entity and relation extraction (LightRAG and similar graph-RAG systems)

Scope note: this covers how well models fit the task, not serving speed or the full model catalog. Research date 2026-11-02. "Fork" means this repo (`lightrag-enterprise`, origin/main @ 04957122), read via `git show origin/main:<path>`. Labels used below: **[systematic]** = a paper or benchmark with controlled comparison; **[maintainer]** = guidance from the LightRAG project; **[anecdotal]** = a single user report or issue thread.

Important correction to the brief: the fork's `env.example` sets `ENTITY_EXTRACTION_USE_JSON=true`. In that mode, extraction calls are sent with `response_format={"type": "json_object"}` (`lightrag/operate.py` ~L3441 and ~L3512). The fork's default extraction path is therefore JSON, not the delimiter-tuple text format. That matters for which local models and which serving features (guided decoding) apply.

## 1. What LightRAG's own docs and maintainers say about minimum model size, context and reasoning models

### Takeaway
LightRAG still recommends at least 32B parameters and at least 32K context (64K recommended), with non-thinking models for indexing. Newer (2025-2026) upstream guidance names **Qwen3-30B-A3B-Instruct as the "practical minimum"** for local extraction. The reasoning given: weaker models produce fragmented, noisy, shallow noun-phrase entities, and prompt tuning cannot fix that.

### Cited Findings
- **[maintainer]** The fork's README (inherited from upstream) says LightRAG's demands on the LLM are "significantly higher than those of traditional RAG" because of entity-relation extraction. It recommends "an LLM with at least 32 billion parameters", context "at least 32KB, with 64KB being recommended", and says "It is not recommended to choose reasoning models during the document indexing stage". It also advises using a stronger model at query time than at indexing time — fork `origin/main:README.md` L248-256 (same text upstream: [HKUDS/LightRAG README](https://github.com/HKUDS/LightRAG))
- **[maintainer]** The current upstream README names "Qwen3-30B-A3B-Instruct" as "a reasonable minimum" for local extraction. It says "a non-thinking model (reasoning/thinking mode disabled) is strongly recommended to avoid slow, expensive extraction", and that the keyword step "must use a non-thinking model to keep query latency low". A thinking-capable model is acceptable for the query/answer step — [HKUDS/LightRAG README](https://github.com/HKUDS/LightRAG)
- **[maintainer]** The upstream changelog (Sept 2025) claims improved KG extraction accuracy "for Open-Sourced LLMs such as Qwen3-30B-A3B". This is the project's own claim, not independently verified — [LightRAG README raw](https://raw.githubusercontent.com/hkuds/LightRAG/HEAD/README.md)
- **[maintainer]** Issue #3562 (Aug 2026, collaborator danielaskdd; the comment footer says it was drafted with Claude Code):
  - "Qwen3-30B-A3B-Instruct is the practical minimum" for local deployment, and "general guidance is ≥32B parameters with ≥32K context (64K recommended)".
  - Entity noise is "almost always a model-capability problem rather than a prompt or configuration problem". Weak models fall back to shallow noun-phrase spotting, and tweaking prompts or entity types on a weak model "moves the noise around instead of removing it".
  - "a heavily quantized small model on limited VRAM behaves very differently".
  - Use a non-thinking model for extraction, because thinking makes indexing slower and costlier without improving entity quality.
  - Shows a per-role `EXTRACT` config pointing at a local Qwen3-30B-A3B-Instruct.
  - [Issue #3562](https://github.com/HKUDS/LightRAG/issues/3562)
- **[maintainer]** On JSON mode, the upstream README says "Using JSON format typically yields more stable results, but it consumes more tokens and can be slightly slower" — [HKUDS/LightRAG README](https://github.com/HKUDS/LightRAG)
- **[maintainer]** Known failure modes, also from the upstream README:
  - "Some models (locally deployed Qwen models in particular) occasionally fall into an endless-output loop on certain text." The suggested fix is to re-process the document.
  - Reference or bibliography chunks "can make the model emit an enormous number of records". Mitigations: cap with `OPENAI_LLM_MAX_TOKENS` / `OPENAI_LLM_MAX_COMPLETION_TOKENS`, or set `CHUNK_P_DROP_REFERENCES=true`.
  - [HKUDS/LightRAG README](https://github.com/HKUDS/LightRAG)
- **[maintainer, fork]** The fork's `env.example` exposes several related settings:
  - Output caps `MAX_EXTRACTION_RECORDS` (default 100) and `MAX_EXTRACTION_ENTITIES` (default 40).
  - `ENTITY_EXTRACTION_USE_JSON=true`.
  - `ENTITY_TYPE_PROMPT_FILE` for custom entity-type guidance and examples.
  - Ways to turn off thinking: `OPENAI_LLM_REASONING_EFFORT=minimal` for OpenAI, `OPENAI_LLM_EXTRA_BODY='{"chat_template_kwargs": {"enable_thinking": false}}'` for Qwen3 on vLLM, and `'{"reasoning": {"enabled": false}}'` for OpenRouter.
  - `DEFAULT_MAX_GLEANING = 1` in `lightrag/constants.py`.
  - Source: fork `origin/main:env.example` L213-216, L440-456, L505-514

### Inferences
- The 32B rule dates from the dense-model era. Upstream now treats a 30B-total / 3B-active MoE (Qwen3-30B-A3B-Instruct-2507) as adequate. "Adequate" here is a floor, not parity with gpt-oss-120b.
- The current production model, gpt-oss-120b, is a reasoning model. Upstream advice is to run it at the lowest reasoning effort for extraction. Check what effort the Requesty route currently uses before treating it as the quality baseline. If it already runs at "low", the baseline is cheaper to match than it looks.

### Gaps
- No upstream guidance quantifies how much quality drops below 32B. The rule is stated without published numbers.
- No upstream guidance on quantization levels (Q4 vs Q8 vs FP8) for extraction beyond the "heavily quantized behaves differently" warning.

## 2. Real-world reports with specific local models (LightRAG and GraphRAG issues and practitioners)

### Takeaway
Reports are mostly anecdotal and many date from 2024 (Llama 3 / Qwen2.5 era). Sub-8B models through Ollama regularly produced zero entities, crashes, stalls or loops. 7-8B models complete indexing but give noisy graphs. Qwen3-30B-A3B is the most-cited workable local option in 2025-2026. **I found no published, systematic LightRAG extraction-quality results for gpt-oss-20b, Gemma 3, Mistral Small 3.x, GLM or Phi-4 (14B).**

### Cited Findings
- **[anecdotal, 2024]** Issue #30: no entities or relationships extracted with Ollama `llama3.1:70b` and `llama3.2:3b`. A maintainer pointed to a tiktoken / model-name mapping issue, i.e. a configuration cause rather than model capability — [Issue #30](https://github.com/HKUDS/LightRAG/issues/30)
- **[anecdotal, 2024]** Issue #498: Ollama internal server errors midway through entity extraction across several small models, including Qwen2.5 0.5B. Qwen "worked only some of the time". Closed as not planned — [Issue #498](https://github.com/HKUDS/LightRAG/issues/498)
- **[anecdotal, 2024]** Issue #298: a Qwen2.5 GGUF imported through an Ollama Modelfile stalls at the final step — [Issue #298](https://github.com/HKUDS/LightRAG/issues/298)
- **[anecdotal]** Issue #749: extracted entities and relations were fewer than expected even though the full input was stored. Model not named — [Issue #749](https://github.com/HKUDS/LightRAG/issues/749)
- **[maintainer, 2026]** Issue #3562: noisy entities, duplicate names and ever-growing descriptions are attributed to model capability. Qwen3-30B-A3B-Instruct is named the minimum (see section 1) — [Issue #3562](https://github.com/HKUDS/LightRAG/issues/3562)
- **[anecdotal]** A public repo PR puts LightRAG's query-time keyword extraction on gpt-oss-20b while graph extraction stays on a separate Qwen model. One call returned valid keyword JSON. The PR notes gpt-oss only accepts low/medium/high reasoning effort (no "minimal"/off). No quality metrics — [stem-rag-lab-assistant PR #13](https://github.com/AsserMahmoud-DS/stem-rag-lab-assistant/pull/13)
- **[systematic, 2026]** The RAGU paper ran **LightRAG and HippoRAG 2 with gpt-oss-20b as the graph-construction LLM** under vLLM on GraphRAG-Bench (Medical). This is evidence that gpt-oss-20b runs end-to-end in LightRAG's extraction format. In that setup LightRAG was "weakest at every level" versus RAGU and HippoRAG 2, which the authors attribute to single-pass free-form extraction rather than the model — [RAGU, arXiv 2607.11683](https://arxiv.org/pdf/2607.11683)
- **[systematic-ish, 2026]** "GraphRAG on Consumer Hardware" ran the Microsoft GraphRAG pipeline on an 8 GB GPU with Ollama Q4_K_M models, on 8 documents / 141 text units:

  | Model | Entities | Relations | Communities | Indexing time | Result |
  |---|---|---|---|---|---|
  | Llama 3.1 8B | 1,172 | 696 | 113 | 211.5 min | completed |
  | Mistral 7B | 649 | 926 | 123 | 204 min | completed |
  | Qwen2.5 7B | 330 | 333 | 30 | 88 min | completed, best answers |
  | Phi-4-mini 3.8B | 16 | 5 | 1 | ~12 min | failed with `FailedToGenerateValidJsonError` |

  - Answer quality on a manual 1-5 scale: Qwen2.5 3.0 global / 3.3 local; Llama 3.1 2.3 / 2.7; Mistral 2.0 / 1.0.
  - Mistral looped for 1,293 s at query time. The authors partly blame Ollama's lack of a default repetition penalty.
  - All three completing models hallucinated table names in global search.
  - The highest entity count did not give the best answers: indexing volume and answer quality were decoupled.
  - The paper is internally inconsistent about the minimum size (7B in one place, 3.8B in another), and the minimum rests on one sub-7B data point.
  - Source: [arXiv 2605.20815](https://arxiv.org/html/2605.20815v1)

### Inferences
- The failures cluster into four kinds: (a) serving or config problems (Ollama context truncation, tokenizer mapping, timeouts), (b) format breakage in models of roughly 4B and below, (c) degenerate repetition loops, especially Qwen and Mistral without a repetition penalty or output cap, and (d) noisy or fragmented entities in 7-14B models. Gemma 3 27B and Qwen2.5-32B do appear in a systematic IE comparison (section 3) but not in LightRAG field reports.
- "More entities" is not a quality signal. The consumer-hardware study shows the model with the most entities gave worse answers.

### Gaps
- No reliable field reports found for LightRAG with Gemma 3 27B, Mistral Small 3.x 24B, GLM-4.x, Phi-4 14B, DeepSeek-R1 distills, or Qwen3-32B dense. An r/LocalLLaMA search returned nothing usable for LightRAG plus Qwen3-30B-A3B.
- No reports compare gpt-oss-20b against gpt-oss-120b on LightRAG extraction.

## 3. Published comparisons of LLMs for KG construction and relation extraction, and the downstream effect on answers

### Takeaway
Systematic evidence shows clear gains from model size on **standalone** extraction metrics, with relation extraction the most size-sensitive. **Downstream graph-RAG answer quality is much less sensitive**: in one 2026 study, swapping 3B to 14B extractors moved answer correctness by at most about 1.5 pp. Another study finds GraphRAG more sensitive to model capacity than vanilla RAG. The two are reconcilable: the downstream effect depends on the pipeline (consolidation) and on the query type.

### Cited Findings
- **[systematic, 2026, Russian-language IE benchmark]** RAGU Table 3. NER = entity F1, RE = relation F1, Def / RDef = entity / relation definition chrF++, HM = harmonic mean of the four.

  | Model | NER | Def | RE | RDef | HM |
  |---|---|---|---|---|---|
  | Qwen2.5-32B | 0.536 | 0.528 | 0.239 | 0.599 | 0.416 |
  | gemma-3-27b | 0.544 | 0.482 | 0.224 | 0.583 | 0.396 |
  | Qwen2.5-14B | 0.510 | 0.518 | 0.222 | 0.583 | 0.396 |
  | Qwen2.5-7B | 0.477 | 0.479 | 0.192 | 0.541 | 0.356 |
  | Meno-Lite-0.1 (7B fine-tune) | 0.504 | 0.527 | 0.347 | 0.558 | 0.468 |

  - Relation-extraction F1 rises from 0.192 (7B) to 0.239 (32B), while NER F1 moves only 0.48 to 0.54.
  - Source: [RAGU, arXiv 2607.11683](https://arxiv.org/pdf/2607.11683)
- **[systematic, 2026]** Same paper, end to end on GraphRAG-Bench (Medical), with answers fixed to gpt-4o-mini:
  - "model size (3B–14B) shifts AC by ≤1.5 pp", e.g. Qwen2.5-3B / 7B / 14B AC on the four levels: 53.1/53.1/63.8/58.2 vs 54.3/53.4/64.1/58.2 vs 53.9/54.2/65.6/59.1.
  - The fine-tuned extractor's large standalone edge "compresses to ≤1 pp on end-to-end GraphRAG-Bench QA — and does so in every pipeline we tested (HippoRAG, LightRAG, and our own)".
  - Source: [RAGU, arXiv 2607.11683](https://arxiv.org/pdf/2607.11683)
- **[systematic, 2025]** "When to use Graphs in RAG" (GraphRAG-Bench authors) tested Qwen2.5 3B/7B/14B and reports that GraphRAG (HippoRAG2) "exhibits a higher sensitivity to model capacity than Standard RAG". Detail taken from the search snippet only; not fully read — [arXiv 2506.05690](https://arxiv.org/html/2506.05690v3)
- **[systematic, 2025]** A VLDB 2025 workshop paper on prompt optimization for KG extraction uses Llama-3.3-70B and reports triple-extraction F1 of about 0.6 to 0.73 depending on prompt (DSPy optimization) — [VLDB LLM+Graph workshop paper](https://www.vldb.org/2025/Workshops/VLDB-Workshops-2025/LLM+Graph/LLMGraph-7.pdf)
- **[systematic, 2024 — possibly superseded]** Ontology-guided KG construction: Llama-3-70B-Instruct reaches 0.77 F1 vs about 0.62-0.65 for Llama-3-8B — [KaLLM 2024](https://aclanthology.org/2024.kallm-1.8.pdf)
- **[systematic, 2025]** "Towards Practical GraphRAG": a cheaper dependency-parsing KG construction keeps 94% of the GPT-4o variant's context precision. This suggests much of the graph's value survives weaker extraction — [arXiv 2507.03226](https://arxiv.org/pdf/2507.03226)
- **[systematic, 2025]** OpenNER 1.0 (EMNLP 2025), a standardized multilingual NER benchmark, finds LLM performance "substantially worse" than the other (fine-tuned / encoder) methods it evaluates — [OpenNER 1.0](https://aclanthology.org/2025.emnlp-main.1708.pdf)

### Inferences
- In LightRAG, two things blunt extractor weakness at answer time: mix-mode retrieval (which also uses raw chunk vectors) and description merging. This is consistent with the RAGU finding that LightRAG's QA moved ≤1 pp across extractors. Expect the real costs of a weaker extractor to appear first in graph hygiene (duplicate or fragmented entities, missing relations, noisy KG visualisation, worse entity-centric "local"/"global" retrieval) rather than in headline RAGAS scores. Evaluation therefore needs both levels (section 7).
- Relation extraction is where small models lose most. LightRAG's relationship rows (source, target, keywords, description) are the part to inspect most closely.

### Gaps
- No systematic study found that compares gpt-oss-120b (or gpt-4o-mini) against Qwen3-30B-A3B / Qwen3-32B / gpt-oss-20b on LightRAG-format extraction. The RAGU IE numbers are on Russian text with Qwen2.5-era models.
- No Text2KGBench results with Qwen3 or gpt-oss were found in this pass.

## 4. Specialized and fine-tuned extraction models (Triplex, NuExtract, GLiNER/GLiREL, Relik, Meno-Lite, LightRAG finetunes)

### Takeaway
None of the specialized models is a drop-in replacement for LightRAG's extraction format:
- Triplex (Phi-3 3.8B) outputs bare triples and has a non-commercial-style license.
- NuExtract 2.0 is template-driven JSON extraction and needs a fixed schema.
- GLiNER and GLiREL are encoders that emit spans and labels, with no free-text descriptions.
- Meno-Lite-0.1 is a Russian/English 7B fine-tune.

None has documented Malay support. They could pre-filter or validate, but replacing the LLM would mean changing the pipeline.

### Cited Findings
- **[vendor claim]** SciPhi Triplex:
  - Phi-3 (~3.8B) fine-tune for KG triples. Claims a "98% cost reduction" and "outperforming GPT-4 at 1/60th the cost". A separate post says it beats gpt-4o at under a tenth of the cost.
  - The comparison is against few-shot GPT-4, and the benchmark numbers are only in images.
  - License: CC BY-NC-SA 4.0, waived for organisations under $5M revenue.
  - Sources: [Triplex model card](https://huggingface.co/SciPhi/Triplex); [Triplex write-up](https://owencolegrove.substack.com/p/triplex-a-sota-llm-for-knowledge)
- **[vendor]** NuExtract 2.0:
  - Sizes 2B (Qwen2-VL base), 4B and 8B (Qwen2.5-VL base). Multimodal and "multilingual". Recommended temperature at or near 0.
  - The 2B is offered as the commercially usable option because of the 4B's base-model license.
  - Extraction is driven by a user-supplied JSON template. The card does not give a full language list (examples are English and French).
  - Sources: [NuExtract-2.0-8B](https://huggingface.co/numind/NuExtract-2.0-8B); [NuExtract-2.0-2B](https://huggingface.co/numind/NuExtract-2.0-2B)
- **[vendor]** GLiNER: a BERT-like bidirectional encoder for zero-shot NER of arbitrary entity types. Multilingual variants are `urchade/gliner_multi` (CC BY-NC 4.0) and `gliner_multi-v2.1` (Apache 2.0). A multi-task GLiNER variant also supports relation extraction — [gliner on PyPI](https://pypi.org/project/gliner); [gliner_multi](https://huggingface.co/urchade/gliner_multi/commit/c0166f524e4f0aad183a80cb8ccf74bf0f57c81c)
- **[systematic, 2026]** Meno-Lite-0.1 (7B; RuadaptQwen2.5-7B continued pretraining on 1.3B tokens of Russian and English, then SFT):
  - Beats Qwen2.5-32B on the authors' Russian IE benchmark (HM 0.468 vs 0.416, RE F1 0.347 vs 0.239). The authors call it "32B-class extraction at 7 B cost".
  - The end-to-end QA gain is ≤1 pp.
  - Source: [RAGU, arXiv 2607.11683](https://arxiv.org/pdf/2607.11683)

### Inferences
- A domain fine-tune of a 7B can match or beat a 32B general model on relation extraction (RAGU). The most production-grade "small model" route would be distilling gpt-oss-120b's existing LightRAG outputs into a local model. The training data already exists: the LLM response cache (`kv_store_llm_response_cache` / extraction cache) holds prompt and completion pairs from the current model, in this exact format, for English and Malay chunks. This is an inference, not an established practice found in sources, and it needs a training effort.
- GLiNER/GLiREL could add a cheap deterministic recall check (spans the LLM missed) but cannot produce LightRAG's entity or relation descriptions or the keywords field.
- Triplex's license and its pre-2025 base (Phi-3) make it a weak candidate in 2026.

### Gaps
- I did not verify any Malay or Indonesian coverage claim for GLiNER-multi, NuExtract 2.0, Relik or GLiREL. Their cards do not list Malay.
- No LightRAG-specific public fine-tunes were found on Hugging Face in this pass (not searched exhaustively).
- Relik was not researched in depth.

## 5. Thinking/reasoning models for extraction: help or hurt?

### Takeaway
LightRAG maintainers consistently say to disable thinking for extraction and keyword generation: much slower and costlier, no better entities. Independent studies are mixed. Thinking can raise recall on enumeration-style extraction but lowers precision or F1 on span-precise extraction through over-explaining and hallucination. **I found no controlled study of gpt-oss low/medium/high or Qwen3 thinking vs non-thinking on KG extraction.**

### Cited Findings
- **[maintainer]**
  - Upstream README: "non-thinking model ... strongly recommended to avoid slow, expensive extraction"; the keyword step "must use a non-thinking model". [HKUDS/LightRAG README](https://github.com/HKUDS/LightRAG)
  - Fork README: "not recommended to choose reasoning models during the document indexing stage" (`origin/main:README.md` L255).
  - Issue #3562: thinking makes indexing slower and costlier without improving entity quality. [Issue #3562](https://github.com/HKUDS/LightRAG/issues/3562)
- **[systematic, 2025]** ContractEval: Qwen3 4B/8B/14B in thinking mode raised Jaccard overlap but lowered F1 on clause extraction. The authors tie this to over-explaining or including irrelevant clauses on straightforward extraction — [ContractEval, arXiv 2508.03080](https://arxiv.org/pdf/2508.03080)
- **[systematic, 2025]** A small-multimodal-model study reports a smaller benefit from thinking on information extraction, and degraded performance from "overthinking-induced hallucinations". Taken from the search summary only — [arXiv 2511.17487](https://arxiv.org/pdf/2511.17487)
- **[systematic, 2026]** IndustryBench-MIPU (Qwen 3.5 Plus, attribute extraction): thinking improved single-image precision and recall (+9.2 recall points) but gave little gain in the multi-image setting — [arXiv 2606.14383](https://arxiv.org/pdf/2606.14383)
- **[anecdotal]** gpt-oss only accepts low/medium/high reasoning effort, so it cannot be fully switched off — [stem-rag-lab-assistant PR #13](https://github.com/AsserMahmoud-DS/stem-rag-lab-assistant/pull/13)
- **[fork config]** Thinking off-switches: `OPENAI_LLM_REASONING_EFFORT=minimal` (OpenAI) and `OPENAI_LLM_EXTRA_BODY='{"chat_template_kwargs": {"enable_thinking": false}}'` (Qwen3 on vLLM) — fork `origin/main:env.example` L505-514

### Inferences
- With gpt-oss-20b/120b locally, set `reasoning_effort=low` for EXTRACT and KEYWORD. Reasoning tokens consume the output budget and can trip `MAX_EXTRACTION_RECORDS`, output caps or timeouts on long, entity-dense chunks such as email threads with long signatures or reply chains.
- For Qwen3, the "Instruct-2507" non-thinking checkpoints avoid relying on chat-template flags. Hybrid checkpoints with thinking left on risk long `<think>` output, which is the "over-long thinking" failure mode.

### Gaps
- No direct measurements of extraction F1 or entity counts vs reasoning effort for gpt-oss. The team would need to measure this on its own corpus.

## 6. Multilingual extraction quality, especially Malay / Indonesian

### Takeaway
**No published evaluation of open LLMs on Malay entity or relation extraction for graph-RAG was found.** The nearest evidence is Indonesian entity-linking work and SEA-language benchmarks, both of which predate Qwen3 / Gemma 3 / gpt-oss. LightRAG's `SUMMARY_LANGUAGE` setting, which defaults to English, directly creates translation and language-mixing risk for Malay documents.

### Cited Findings
- **[systematic, 2025]** ELEVATE-ID evaluates LLMs on end-to-end Indonesian entity linking (zero-shot and fine-tuned, multilingual and Indonesian monolingual models, Wikidata target). The Indonesian-trained Merak outperforms multilingual LLaMA-3 there — [ELEVATE-ID (DKE 2025)](https://www.sciencedirect.com/science/article/pii/S0169023X25000990); [preprint PDF](https://papers.dice-research.org/2025/DKE_ELEVATE-ID/public.pdf)
- **[systematic, 2022 — encoder-era]** Malay NER dataset and the MTBR framework (BERT encoder): F1 93.36% on English CoNLL-2003 and 91.13% on Indonesian IDNER. It is the main open Malay NER resource, not an LLM evaluation — [Towards Malay NER (Connection Science 2022)](https://www.tandfonline.com/doi/full/10.1080/09540091.2022.2159014)
- **[systematic, 2025]** SEA-LION v3 paper: Llama-SEA-LION-v3-8B-IT and Gemma-SEA-LION-v3-9B-IT outperform other SEA-focused LLMs (Sailor2-8B, SeaLLMs-v3-7B) on SEA-HELM. Qwen3, Gemma 3 and gpt-oss are not in those tables, and I could not extract a Malay-specific score — [SEA-LION, arXiv 2504.05747](https://arxiv.org/pdf/2504.05747)
- **[systematic, 2024]** MalayMMLU exists as a Malay knowledge benchmark (general QA, not extraction) — [MalayMMLU, Findings EMNLP 2024](https://aclanthology.org/2024.findings-emnlp.36.pdf)
- **[systematic, 2025]** OpenNER 1.0 finds LLMs substantially behind fine-tuned methods on multilingual NER in general — [OpenNER 1.0](https://aclanthology.org/2025.emnlp-main.1708.pdf)
- **[systematic, 2026]** The RAGU authors needed Russian continued pretraining to get strong Russian relation extraction from a 7B model. Vanilla Qwen2.5 tokenizes and handles Russian less well. This is an analogy for a non-English language, not Malay evidence — [RAGU, arXiv 2607.11683](https://arxiv.org/pdf/2607.11683)
- **[fork config]** `SUMMARY_LANGUAGE=English` is the document-processing output language — fork `origin/main:env.example` L215-216

### Inferences
- Likely Malay-specific failure modes for a weaker model, to test explicitly rather than assume:
  - Translating names: "Jabatan Pendaftar" becomes "Registrar's Department", or "Fakulti Sains Komputer" becomes "Faculty of Computer Science".
  - Creating duplicate nodes for the English and Malay forms of the same entity.
  - Mixing languages inside descriptions.
  - Mis-typing Malay honorifics or titles (Dato', Prof. Madya, Ts., Dr.) as separate entities.
  - Missing relations in code-switched (Manglish / rojak) emails.
- gpt-oss-120b's current behaviour on these is the baseline to compare against. The comparison should include a Malay-only stratum.

### Gaps
- No Malay KG-extraction benchmark exists that I could find. Any claim that model X handles Malay well for this task would need in-house measurement.
- The live SEA-HELM leaderboard (which may include Qwen3 / Gemma 3) was not fetched.

## 7. How to evaluate a replacement extraction model before switching, and the re-indexing pitfall

### Takeaway
Use a two-level A/B:
1. **Extraction-level**: on a fixed stratified chunk sample, compare format-failure rate, entity and relation counts, duplicate / fragmentation rate, precision against gpt-oss-120b output or human review, and language fidelity.
2. **Downstream**: index the same document subset into two separate workspaces and run LightRAG's bundled RAGAS script on a custom question set.

Switching models on an existing graph mixes two extraction styles. The cache will not mask the change (the cache key includes the LLM identity), but old entities are not re-extracted. A clean comparison or switch means re-indexing the affected workspace.

### Cited Findings
- **[fork code]** The LLM cache key covers the prompt, the response format and the LLM identity. `compute_args_hash(_prompt, "<response_format>", response_format_key, "<llm_identity>", llm_identity_key)` in `lightrag/utils.py` ~L2588-2595 (fork origin/main). With `ENABLE_LLM_CACHE_FOR_EXTRACT=true` (`env.example` L213), a new model will not silently reuse the old model's cached extractions; it re-calls the LLM.
- **[fork tooling]** `lightrag/evaluation/eval_rag_quality.py` runs RAGAS against a running LightRAG API:
  - Metrics: Faithfulness, Answer Relevance, Context Recall and Context Precision (README table target > 0.80).
  - Options: `--dataset/-d` (custom JSON question set) and `--ragendpoint/-r` (server URL).
  - Requires `pip install -e ".[evaluation]"` (ragas, datasets, langfuse).
  - Also provided: `lightrag/evaluation/offline_retrieval_check.py --strict`, a deterministic lexical sanity check with no model calls.
  - Source: fork `origin/main:lightrag/evaluation/README_EVALUASTION_RAGAS.md`
- **[maintainer]** Upstream lists "Integrated RAGAS for Evaluation and Langfuse for Tracing", and the API returns retrieved contexts to support context-precision metrics — [HKUDS/LightRAG README](https://github.com/HKUDS/LightRAG)
- **[systematic]** Evaluation design used in published work:
  - RAGU holds the answer model fixed (gpt-4o-mini) and the embeddings fixed (bge-large) and varies only the graph-construction LLM. It reports Answer Correctness, Coverage, Faithfulness and Evidence Recall with an LLM judge from a different family (gemini-3-flash) to avoid evaluator-generator overlap. [RAGU](https://arxiv.org/pdf/2607.11683)
  - IE-level metrics are NER F1, RE F1 and description chrF++ against references. [RAGU](https://arxiv.org/pdf/2607.11683)
- **[systematic]** Indexing volume and answer quality were decoupled in the consumer-hardware study, so entity counts alone are not a quality signal — [arXiv 2605.20815](https://arxiv.org/html/2605.20815v1)

### Inferences (proposed protocol, assembled from the above)
1. **Sample.** Draw a fixed sample of about 200-400 chunks, stratified by language (EN / MS / mixed), by source (email body, signature-heavy email, PDF, tables, reference lists) and by length. Include known hard cases (bibliographies, long reply chains).
2. **Extraction metrics.** Run baseline gpt-oss-120b and each candidate with identical prompt, `ENTITY_EXTRACTION_USE_JSON`, gleaning and caps. Record:
   - JSON-parse or format failure rate, and retry rate.
   - Truncation or runaway-loop rate (hit `MAX_EXTRACTION_RECORDS` or max tokens).
   - Entities and relations per chunk.
   - Share of entities that are generic noun phrases.
   - Duplicate-name rate after normalisation.
   - Name language fidelity (Malay names kept verbatim vs translated).
   - Relation precision on a human-reviewed subset of about 50 chunks.
   - Recall vs the union of baseline and candidate.
   - Latency and output tokens per chunk.
3. **Downstream.** Index the same 500-2,000 documents into two fresh workspaces (baseline vs candidate) with the same embedding model and the same QUERY-role model. Run `eval_rag_quality.py -d <university question set>` in each. Include Malay questions, entity-centric questions ("who approved X") and multi-hop questions.
4. **Pass/fail criteria.** Decide these before switching, e.g. format failures ≤ baseline + 1 pp, RAGAS within 2-3 pp, no systematic name translation.
5. **Cutover.** Re-index existing workspaces rather than mixing models. The cache identity key means a re-index really calls the new model. Merged descriptions on existing nodes would otherwise blend two styles, and new chunks would produce entity names that do not match old nodes.

### Gaps
- No LightRAG doc found that states "re-index after changing the LLM" (it does say this for embedding models). The mixing risk above is inferred from how merging works, not from documentation.
- Neither the fork nor upstream has an extraction-level (IE) evaluation script; only RAGAS (answer-level) and the offline lexical check exist.

## 8. Hybrid strategies (local for bulk, cloud for hard cases, summarization or keywords)

### Takeaway
The fork supports per-role LLM routing (`EXTRACT`, `KEYWORD`, `QUERY`, `VLM`). Two limits: **`EXTRACT` covers both extraction and description summarization**, so the two cannot be split by configuration alone, and there is no built-in per-document routing to a cloud model for "hard" documents. The best-supported hybrids are a local EXTRACT model with cloud QUERY, and a local KEYWORD model.

### Cited Findings
- **[fork docs]** `docs/RoleSpecificLLMConfiguration.md`:
  - Role table: `EXTRACT` = "Entity/relation extraction and entity/relation description summarization"; `KEYWORD` = query keyword extraction; `QUERY`; `VLM`.
  - Roles fall back to the base `LLM_*` config, and `{ROLE}_MAX_ASYNC_LLM` inherits `MAX_ASYNC`.
  - The doc includes an example with `KEYWORD` on a locally deployed Qwen3.5-35B-A3B via vLLM while EXTRACT uses gpt-5-mini.
  - Source: fork `origin/main:docs/RoleSpecificLLMConfiguration.md` L3-12, L234-259; `origin/main:env.example` L611-622
- **[maintainer]** The upstream README recommends a stronger model at query time than at indexing time, and a non-thinking model for keywords — [HKUDS/LightRAG README](https://github.com/HKUDS/LightRAG); fork `origin/main:README.md` L256
- **[anecdotal]** In the field, gpt-oss-20b has been run for query-time keyword extraction while extraction stayed on Qwen — [stem-rag-lab-assistant PR #13](https://github.com/AsserMahmoud-DS/stem-rag-lab-assistant/pull/13)
- **[maintainer]** Issue #3562 shows a sample EXTRACT role pointed at a local Qwen3-30B-A3B-Instruct — [Issue #3562](https://github.com/HKUDS/LightRAG/issues/3562)
- **[systematic]** RAGU: a fine-tuned local 7B is close to a GPT extractor end to end (1-2 pp gap). Indexing cost at 100k documents is about $10,000 with MS-GraphRAG on gpt-4o vs about $100 for local vLLM-served extraction (LightRAG with gpt-oss-20b is in the same GPU-cost class) — [RAGU, arXiv 2607.11683](https://arxiv.org/pdf/2607.11683)

### Inferences
- **Lowest-risk first step:** move only `KEYWORD` to a local non-thinking model. It is short, JSON-only and query-time, and errors are recoverable on every query, with no re-indexing.
- **Second step:** move `EXTRACT` to local only after the section 7 A/B. Description summarization then also goes local. That is the more forgiving task, since it merges existing text rather than extracting structure.
- **"Cloud for hard documents"** (e.g. route by language, length or a failed-parse retry to gpt-oss-120b) would need fork code changes. Within one workspace it would also reintroduce the mixed-style problem.
- **A fallback on format failure** (retry the chunk on the cloud model after N local parse failures) is a narrower variant that keeps most volume local. It would also need code.

### Gaps
- No published evaluation of hybrid local/cloud extraction routing for LightRAG was found.
