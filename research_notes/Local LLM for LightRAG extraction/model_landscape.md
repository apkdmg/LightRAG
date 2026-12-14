# Open-weight LLM landscape (Nov 2026) for replacing cloud gpt-oss-120b in LightRAG KG extraction

Research date: 2026-11-02. About 34 searches and fetches. Index versions matter: Artificial Analysis (AA) moved to Intelligence Index v5 in autumn 2026 and rebased the scores, so v4.x numbers (April 2026 articles) and v5 numbers (live page) cannot be compared. Each figure below is labelled **[vendor]** (self-reported model card or blog) or **[indep]** (AA, SEA-HELM, LMArena and similar).

## Q1. Candidate list and the strongest models per hardware tier (instruction following, structured output, extraction)

### Takeaway
The strongest self-hostable families for this workload in Nov 2026 are **Qwen3.5/3.6 (Apache-2.0)** and **Gemma 4 (Apache-2.0)**. Tier 1 (A30) favours the 27B dense and 26-35B "A3B/A4B" MoE models. Tier 2 (CPU expert offload) favours Qwen3.5-122B-A10B, Nemotron 3 Super 120B-A12B, Mistral Small 4 (119B-A6B) and **gpt-oss-120b itself**, since its 117B/5.1B-active MoE fits in 125 GiB of RAM. On the vendor's own table, Qwen3.5-27B and 35B-A3B match or beat gpt-oss-120b on IFEval, IFBench and MultiChallenge. Tier 3 (datacenter-class) models such as DeepSeek V4.x Flash, GLM-5.x, MiniMax M3.1 Flash and Qwen3.5-397B are far stronger but need about 160 GB or more of GPU memory.

### Cited Findings

**Qwen (Alibaba, China)**
- Qwen3.5 open weights came out in three waves: 397B-A17B on 2026-02-16; 122B-A10B, 35B-A3B and 27B dense on 2026-02-24; 9B, 4B, 2B and 0.8B on 2026-03-02. Every open member is Apache-2.0, and some FP8 and GPTQ-Int4 variants are on HF. — [the-decoder / HF collection summary](https://the-decoder.com/alibabas-free-qwen3-5-signals-that-chinas-open-weight-ai-race-is-far-from-slowing-down/); [HF Qwen3.5 collection](https://huggingface.co/collections/Qwen/qwen35)
- Qwen3.5-35B-A3B: 35B total / 3B active, MoE with Gated DeltaNet hybrid attention (256 experts, 8 routed + 1 shared), 262,144 native context (YaRN to ~1M), Apache-2.0. The HF card lists no official quantized repo; there are 314 community quants. — [HF Qwen3.5-35B-A3B](https://huggingface.co/Qwen/Qwen3.5-35B-A3B)
- **[vendor]** language table from the Qwen3.5-35B-A3B card, in the order GPT-5-mini / gpt-oss-120b / Qwen3-235B-A22B / Qwen3.5-122B-A10B / Qwen3.5-27B / Qwen3.5-35B-A3B:
  - IFEval: 93.9 / 88.9 / 87.8 / 93.4 / **95.0** / 91.9
  - IFBench: 75.4 / 69.0 / 51.7 / 76.1 / **76.5** / 70.2
  - MultiChallenge: 59.0 / 45.3 / 50.2 / **61.5** / 60.8 / 60.0
  - MMMLU: 86.2 / 78.2 / 83.4 / 86.7 / 85.9 / 85.2
  - MMLU-ProX: 78.5 / 74.5 / 77.9 / 82.2 / 82.2 / 81.0
  - INCLUDE: 81.8 / 74.0 / 81.0 / 82.8 / 81.6 / 79.7
  - WMT24++: 80.7 / 74.4 / 75.8 / 78.3 / 77.6 / 76.3
  - MAXIFE: 85.3 / 83.7 / 83.2 / 87.9 / 88.0 / 86.6
  - [HF Qwen3.5-35B-A3B](https://huggingface.co/Qwen/Qwen3.5-35B-A3B)
- Qwen3.6-35B-A3B came out in April 2026 (collection updated Apr 22) with the same 35B/3B MoE architecture, 262K context and Apache-2.0. **[vendor]** It is about level with 3.5 on knowledge (MMLU-Pro 85.2 vs 85.3; GPQA 86.0 vs 84.2) and much better at agentic coding (SWE-bench Verified 73.4 vs 70.0). The card does not report IFEval or IFBench, and lists no official quantized repo. — [HF Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B)
- Qwen3.6-27B came out in April 2026: dense 27B (HF metadata says 28B), 262K context, Apache-2.0. **[vendor]** MMLU-Pro 86.2 vs Qwen3.5-27B 86.1 vs Gemma4-31B 85.2; GPQA Diamond 87.8 / 85.5 / 84.3; C-Eval 91.4 / 90.5 / 82.6. No IFEval/IFBench on the card, and no official quant listed. — [HF Qwen3.6-27B](https://huggingface.co/Qwen/Qwen3.6-27B)
- Qwen 3.7 (2026-05-20) was **closed only** (Qwen3.7-Max, API). Qwen 3.8 (August 2026) released **Qwen3.8-27B** on 2026-08-14: Apache-2.0, dense, vision-language, 262K context, `reasoning_effort` control. Reportedly it "overthinks by default" and uses about 2x the tokens of 3.6. It also released **Qwen3.8-2.4T-A95B** under a custom "Qwen3.8-Max License" with revenue-gated carve-outs. These details come from a secondary guide, not the official card. — [codersera guide](https://codersera.com/blog/qwen-3-5-complete-guide-2026/); there is also a [QwenLM/Qwen3.8 GitHub repo](https://github.com/QwenLM/Qwen3.8)
- **[indep]** AA v5 scores Qwen3.8 27B (Xhigh) at 20, with 256K context. — [AA open-source models page](https://artificialanalysis.ai/models/open-source)
- Older Qwen generations (Qwen3 Apr 2025, Qwen3-2507, Qwen3-Next-80B-A3B, Qwen3-30B-A3B, Qwen3-32B, Qwen3-14B) are **superseded** by 3.5 and 3.6. **[indep]** AA scored Qwen3 235B-A22B (Reasoning, 2507) at 30 and the original Qwen3-235B at 20 on v4.x, against 42 for Qwen3.5-27B. — [AA sub-32B article, 2026-04-13](https://artificialanalysis.ai/articles/sub-32b-open-weights)

**Google Gemma 4 (USA)**
- Gemma 4 was released around 2026-04-02 (some sources say 2026-03-31) under **Apache-2.0**. Gemma 3 and earlier used the restrictive Gemma Terms of Use. — [ghacks](https://www.ghacks.net/2026/04/06/google-releases-gemma-4-in-four-model-sizes-under-apache-2-0-license/); [Google blog](https://blog.google/innovation-and-ai/technology/developers-tools/gemma-4/)
- Sizes:
  - E2B (2.3B effective, 128K context)
  - E4B (4.5B effective, 128K context)
  - 12B "Unified" dense (11.95B, 256K context), added later; one guide says June 2026, which is unconfirmed
  - **26B A4B** MoE (25.2B total / 3.8B active, 128 experts with 8 active + 1 shared, 256K context)
  - **31B** dense (30.7B, 256K context)
  - [Gemma 4 model card](https://ai.google.dev/gemma/docs/core/model_card_4)
- **[vendor]** scores, in the order 31B / 26B-A4B / 12B:
  - MMLU-Pro: 85.2 / 82.6 / 77.2
  - MMMLU: 88.4 / 86.3 / 83.4
  - GPQA Diamond: 84.3 / 82.3 / 78.8
  - Tau2: 76.9 / 68.2 / 69.0
  - The card reports no IFEval. Google says it pre-trained on 140+ languages, with 35+ supported out of the box.
  - [Gemma 4 model card](https://ai.google.dev/gemma/docs/core/model_card_4)
- **[indep]** At launch, Gemma 4 31B was the #3 open model on the Arena (LMArena) text leaderboard. — [ghacks](https://www.ghacks.net/2026/04/06/google-releases-gemma-4-in-four-model-sizes-under-apache-2-0-license/)
- The model card lists no official quantized variants. — [Gemma 4 model card](https://ai.google.dev/gemma/docs/core/model_card_4)

**OpenAI gpt-oss (USA), the baseline**
- gpt-oss-120b (~117B total / 5.1B active MoE) and gpt-oss-20b (21B / 3.6B active) were released 2025-08-05 under Apache-2.0. — [OpenAI](https://openai.com/index/introducing-gpt-oss/); [digitaltoday on 20b size](https://www.digitaltoday.co.kr/en/view/1630/z-ai-unveils-glm-4-7-flash-claims-better-performance-than-openai-gpt-oss-20b)
- No successor gpt-oss model was found as of Nov 2026. Several 2026-dated pages merely republish the 2025 launch. — [search result summary, e.g. Manifold market](https://manifold.markets/Bayesian/when-will-openai-release-their-next)
- The SEA-HELM leaderboard lists gpt-oss-120b as "MoE, mxfp4". MXFP4 is its native release format. — [SEA-HELM detailed](https://leaderboard.sea-lion.ai/detailed/SEA)

**NVIDIA Nemotron (USA)**
- Nemotron 3 Nano 30B-A3B was released in December 2025. It is a hybrid Mamba-2/Transformer MoE with base and post-trained checkpoints on HF, and reasoning ON/OFF via `enable_thinking`. — [HF blog](https://huggingface.co/blog/nvidia/nemotron-3-nano-efficient-open-intelligent-models); [arXiv 2512.20856](https://arxiv.org/html/2512.20856v1)
- Nemotron 3 Super 120B-A12B was released 2026-03-11 under the **NVIDIA Nemotron Open Model License**, with an official **NVFP4** variant and a BF16 base. — [HF Nemotron-3-Super NVFP4](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4)
- **[vendor]** The Nemotron 3 Super paper reports IFBench (prompt) of 72.56 for Super, 73.77 for Qwen3.5-122B-A10B and 68.32 for gpt-oss-120b. — [arXiv 2604.12374](https://arxiv.org/pdf/2604.12374)
- Later entries:
  - Nemotron 3.5 Lightning 30B-A3.5B, listed on SEA-HELM — [SEA-HELM detailed](https://leaderboard.sea-lion.ai/detailed/SEA)
  - Nemotron 3.5 Super VL 120B/12B, which scores 14 on AA v5 — [AA open-source](https://artificialanalysis.ai/models/open-source)
  - Nemotron Cascade 2 30B-A3B, which scored 28 on AA v4.x — [AA sub-32B](https://artificialanalysis.ai/articles/sub-32b-open-weights)

**Mistral (France)**
- Mistral Small 4 was released 2026-03-16 under **Apache-2.0**. It is a 119B-total / ~6B-active MoE with 256K context. It unifies reasoning (Magistral), vision (Pixtral) and coding (Devstral) in one model. The native FP8 weights are about 119 GB. **[indep]** It scored about 27 on the AA Intelligence Index (v4.x), based on a single secondary report. — [testingcatalog](https://www.testingcatalog.com/mistral-releases-mistral-small-4-model-under-apache-2-0-licence); [digitalapplied](https://www.digitalapplied.com/blog/mistral-small-4-119b-moe-reasoning-vision-coding-guide)
- Conflicting reports describe Small 4 as a 22B or 24B model; the majority say 119B. — [mindstudio](https://www.mindstudio.ai/blog/what-is-mistral-small-4)
- Mistral Medium 3.5 (128B) is on SEA-HELM. — [SEA-HELM detailed](https://leaderboard.sea-lion.ai/detailed/SEA)
- Mistral Large 4 (1.1T / 52B) scores 26 on AA v5. — [AA open-source](https://artificialanalysis.ai/models/open-source)

**Zhipu / Z.ai GLM (China)**
- GLM-4.7-Flash came out around January 2026: 30B total / 3B active MoE, **MIT**. The BF16 weights need more than 45 GB. **[vendor]** It beats gpt-oss-20b and Qwen3-30B-A3B-Thinking-2507. — [Gigazine](https://gigazine.net/gsc_news/en/20260120-zai-glm-4-7-flash)
- **[indep]** AA scores GLM-4.7-Flash (Reasoning) at 30 on v4.x. — [AA sub-32B](https://artificialanalysis.ai/articles/sub-32b-open-weights)
- GLM-5 (2026-02-11, MIT, ~745B / 44B active) is open weights, followed by GLM-5.1, 5.2 (around 2026-06-13) and 5.3. **[indep]** GLM-5.1 (Reasoning) scored 51 on AA v4.x, and GLM-5.3 (Max), at 753B / 40B, scores 32 on AA v5. — [AA sub-32B](https://artificialanalysis.ai/articles/sub-32b-open-weights); [AA open-source](https://artificialanalysis.ai/models/open-source); [modelcompare](https://modelcompare.dev/ja/providers/zai)
- A "GLM-5-Air" is mentioned only by one unreliable source and is **unconfirmed**. — [localaimaster](https://localaimaster.com/models/glm-5)

**DeepSeek (China)**
- DeepSeek V4 series: V4 Pro is 1.6T / 49B active. V4-Flash-0731 (2026-07-31) is about 284B total (one source says 304B) / ~13B active, **MIT**, about 160-167 GB in native FP4/FP8 mixed format. — [kucoin news](https://www.kucoin.com/news/flash/deepseek-v4-series-released-with-1-6-trillion-parameters-and-mit-license); [datanorth](https://datanorth.ai/news/deepseek-releases-deepseek-v4-flash-0731); [yottalabs](https://www.yottalabs.ai/post/deepseek-v4-flash-hardware-requirements-gpu-memory-2026)
- V4.1 Flash (~2026-09-10, MIT) has conflicting specs: 763B total / 8-16B active according to one source, 552B / 16B according to AA. **[indep]** V4.1 Flash 1017 (Max) is the joint top open-weights model on AA v5 at 32. — [AA open-source](https://artificialanalysis.ai/models/open-source); [neura.market](https://www.neura.market/news/deepseek-v4-1-flash-1m-context-mit-license-763b-parameters)
- **[indep]** DeepSeek V4 Pro had AA-Omniscience -10 and "hallucinates more than its open weights peers". — [AA recent launches](https://artificialanalysis.ai/articles/recent-open-weights-model-launches)

**Other Chinese families in Tier 3 (from AA listings)**
- Kimi K2.6 (Moonshot) is 1T / 32B, 256K context, and scored 54 on AA v4.x. Kimi K3.1 Pro scores 45 on v5, but its **weights are not yet released**. — [AA recent launches](https://artificialanalysis.ai/articles/recent-open-weights-model-launches); [AA v5 announcement](https://artificialanalysis.ai/articles/artificial-analysis-intelligence-index-v5)
- Xiaomi MiMo V2.5 Pro (1T / 42B) scored 54 on v4.x. MiMo-V2.6-Pro scores 30 on v5. — [AA recent launches](https://artificialanalysis.ai/articles/recent-open-weights-model-launches); [AA open-source](https://artificialanalysis.ai/models/open-source)
- Scores on AA v5:
  - MiniMax-M3.1-Flash (428B / 23B): 29
  - InclusionAI (Ant) Ling 3.1 Flash 1019 (560B / 25B): 29
  - StepFun Step 5 Preview (600B / 27B): 29
  - Meta "Muse Spark Open" (816B / 42B): 25
  - [AA open-source](https://artificialanalysis.ai/models/open-source)

**Korean, IBM and others**
- LG EXAONE 4.5 (2026-04-09) is LG's first open-weight vision-language model, built on EXAONE 4.0, with a 33B variant and 256K context. The arXiv listing shows a **CC BY-NC-ND 4.0** licence for the paper. The model licence was not verified, but EXAONE has historically been non-commercial. — [fnnews](https://en.fnnews.com/news/202603021801433167); [arXiv 2604.08644](https://arxiv.org/html/2604.08644v1); [AA EXAONE 4.5 33B](https://artificialanalysis.ai/zh/models/releases/exaone-4-5-33b)
- IBM Granite 4.1 (April 2026, Apache-2.0) comes as 3B, 8B and 30B dense models, with base variants up to 512K context. — [llmreference](https://www.llmreference.com/model-family/granite-4.1)
- Other entries:
  - AI2 Olmo 3.1 32B, listed on SEA-HELM — [SEA-HELM detailed](https://leaderboard.sea-lion.ai/detailed/SEA)
  - Swiss Apertus 1.5 70B, listed on SEA-HELM — [SEA-HELM detailed](https://leaderboard.sea-lion.ai/detailed/SEA)
  - MBZUAI "K2 Horizon 375B A23B", which scores 18 on AA v5 — [AA open-source](https://artificialanalysis.ai/models/open-source)

**Southeast-Asian and Malaysian models**
- **Qwen-SEA-LION-v4.5-27B-IT** (AI Singapore, card updated 2026-05-19) is built on Qwen3.6-27B. It has 262K context, the **MIT** licence, `enable_thinking` toggle, and was distilled from Qwen3.5-397B and Gemma-4-31B. A paired DFlash speculative-decoding drafter gives **[vendor]** about 2.56x on Malay (66 to 170 tok/s). — [HF card](https://huggingface.co/aisingapore/Qwen-SEA-LION-v4.5-27B-IT); [SEA-LION v4.5 blog, 2026-05-20](https://sea-lion.ai/blog/introducing-the-sea-lion-v4-5-suite-agentic-power-and-speed/)
- **[vendor]** On Claw-Eval (agentic) with thinking off, SEA-LION 27B scores 40% against 30% for Qwen3.6-27B and 21% for Gemma-4-31B. — [SEA-LION v4.5 blog](https://sea-lion.ai/blog/introducing-the-sea-lion-v4-5-suite-agentic-power-and-speed/)
- **Nemotron-SEA-LION-v4.8** (2026-09-18) comes in 30B-A3B and 120B-A12B versions built on Nemotron 3 Nano and Super. **[indep, SEA-HELM]** It raises the overall score from 46.89 to 51.57 (30B) and from 49.30 to 63.44 (120B). — [SEA-LION v4.8 blog](https://sea-lion.ai/blog/uplifting-ai-in-southeast-asia-sea-announcing-nemotron-sea-lion-v4-8-in-collaboration-with-nvidia/)
- Earlier SEA-LION releases:
  - Qwen-SEA-LION-v4-32B-IT (2025-10-17, on Qwen3-32B, 32K context) has official GPTQ 8-bit and 4-bit variants (**[vendor]** 4-bit costs 0.3%). — [SEA-LION blog](https://sea-lion.ai/blog/qwen-sea-lion-v4-advanced-reasoning/)
  - Gemma-SEA-LION v4 (Aug 2025, on Gemma 3 27B) is **superseded**. — [MarkTechPost](https://www.marktechpost.com/2025/08/25/sea-lion-v4-multimodal-language-modeling-for-southeast-asia/)
- **YTL ILMU-Nemo-30B** (Malaysia, 2026-03-17) is a Nemotron-based model fine-tuned on Malaysian data. **[vendor]** It claims +23% on MalayMMLU, without absolute scores. It is hosted on YTL AI Cloud, and **no evidence of downloadable weights** was found. — [The Star](https://www.thestar.com.my/business/business-news/2026/03/17/ytl-ai-labs-partners-nvidia-to-boost-malaysias-ai-capabilities-with-ilmu-nemo-30b-model); [Malay Mail](https://www.malaymail.com/amp/news/money/2026/03/17/ytl-ai-labs-teams-up-with-nvidia-to-launch-ilmunemo30b-finetuned-for-malaysian-datasets-and-local-needs/212958)
- **Mesolitica** Malaysian finetunes are all on Qwen2.5 (1.5B to 72B, plus SFT/GRPO "Malaysian Reasoning" sets). The latest activity found was November 2025, so they are **stale**. **[vendor]** Malaysian-Qwen2.5-7B-Instruct scores 69.26 on MalayMMLU against 66.52 for base Qwen2.5-7B. — [HF mesolitica collection](https://huggingface.co/collections/mesolitica/malaysian-reasoning); [featherless mirror](https://featherless.ai/models/mesolitica/Malaysian-Qwen2.5-7B-Instruct)

**Real-world LightRAG reports**
- In Harbor's LightRAG integration with Qwen3.5-4B, thinking had to be turned off. With it on, the model "burns thousands of reasoning tokens per JSON-mode extraction call" and hits LightRAG's per-call timeout. Ollama's one-request-per-runner queueing also tripped the 360 s worker timeout. — [Harbor wiki](https://github.com/av/harbor/wiki/2.3.93-Satellite-LightRAG)

### Tier grouping (inference from the sizes above; serving details are out of scope)

| Tier | Candidate | Dev / country | Released | Params (total / active) | Context | Licence | Thinking switch | Official quants found |
|---|---|---|---|---|---|---|---|---|
| 1 (12-16 GB) | Gemma 4 12B | Google / US | ~Jun 2026 (unconfirmed) | 12B dense | 256K | Apache-2.0 | `<\|think\|>` in system prompt | none on card |
| 1 (12-16 GB) | Qwen3.5-9B | Alibaba / CN | 2026-03-02 | ~9B dense | 256K | Apache-2.0 | `enable_thinking` | some FP8/GPTQ in collection |
| 1 (~14-16 GB) | Gemma 4 26B-A4B | Google / US | 2026-04 | 25.2B / 3.8B MoE | 256K | Apache-2.0 | yes | none on card |
| 1 (~22 GB, tight at 12-16) | Qwen3.6-27B / Qwen3.5-27B | Alibaba / CN | 2026-04 / 2026-02-24 | 27B dense | 262K | Apache-2.0 | `enable_thinking` | community only (Q4 ~15-17 GB) |
| 1 (~22 GB) | Qwen-SEA-LION-v4.5-27B-IT | AI Singapore / SG | 2026-05 | 27B dense | 262K | MIT | `enable_thinking` | 3 linked quants, formats unnamed |
| 1 (~22 GB) | Gemma 4 31B | Google / US | 2026-04 | 30.7B dense | 256K | Apache-2.0 | yes | none on card |
| 1 (~22 GB, or partial offload) | Qwen3.6-35B-A3B / Qwen3.5-35B-A3B | Alibaba / CN | 2026-04 / 2026-02-24 | 35B / 3B MoE | 262K | Apache-2.0 | `enable_thinking` | community (Q4 ~22 GB) |
| 1-2 | GLM-4.7-Flash | Z.ai / CN | ~2026-01 | 30B / 3B MoE | n/a | MIT | reasoning model | community |
| 1-2 | Nemotron 3 Nano / SEA-LION v4.8 30B / Nemotron 3.5 Lightning | NVIDIA, AISG / US, SG | 2025-12 to 2026-09 | 30B / 3-3.5B MoE | n/a | NVIDIA Open Model Lic. | `enable_thinking` | NVFP4 on family |
| 2 (expert offload) | **gpt-oss-120b** | OpenAI / US | 2025-08-05 | 117B / 5.1B MoE | 128K (background) | Apache-2.0 | effort low/med/high; no full off (background) | native MXFP4 |
| 2 | Qwen3.5-122B-A10B | Alibaba / CN | 2026-02-24 | 122B / 10B MoE | 262K | Apache-2.0 | `enable_thinking` | FP8 (~123 GB); Q4 ~70 GB |
| 2 | Nemotron 3 Super / SEA-LION v4.8 120B | NVIDIA, AISG | 2026-03-11 / 2026-09-18 | 120B / 12B MoE | n/a | NVIDIA Open Model Lic. | `enable_thinking` (+ low-effort, community report) | official NVFP4 |
| 2 | Mistral Small 4 | Mistral / FR | 2026-03-16 | 119B / ~6B MoE | 256K | Apache-2.0 | unified reasoning model | native FP8 |
| 3 (≥2x80 GB or 1x 141-192 GB) | DeepSeek V4-Flash-0731 / V4.1 Flash | DeepSeek / CN | 2026-07-31 / ~09-10 | ~284B / 13B; V4.1 552-763B / 16B | 1M | MIT | n/a | native FP4/FP8 mix |
| 3 | Qwen3.5-397B-A17B | Alibaba / CN | 2026-02-16 | 397B / 17B | 256K | Apache-2.0 | yes | FP8 ~397 GB |
| 3 | GLM-5.x, MiniMax M3.1 Flash, Ling 3.1 Flash, Step 5, Kimi K2.6, MiMo V2.6 | CN | 2026 | 428B to 1T total, 23-42B active | 256K-1M | mostly permissive (per AA) | reasoning | varies |
| 3 (single 80-96 GB GPU) | gpt-oss-120b fully on GPU, Qwen3.5-122B-A10B at 4-bit | | | | | | | |

### Inferences
- For Tier 1, the best quality/Malay/licence combination is **Qwen3.6-27B** (or Qwen3.5-27B, which has the best published IFEval of 95.0 and IFBench of 76.5) and **Gemma 4 31B**. Both need about 16-20 GB at 4-bit plus KV cache, so in practice they want the ~22 GB scenario, not 12-16 GB. **Gemma 4 26B-A4B** is the best fit at 12-16 GB and is much more token-efficient than Qwen. The 35B-A3B Qwen MoEs give higher throughput per token but their weights are bigger, about 20-22 GB at Q4.
- gpt-oss-120b's MXFP4 weights (~60-65 GB) should fit in the server's 125 GiB of RAM with experts offloaded, so self-hosting it is plausibly Tier 2, not only Tier 3. Its 5.1B active parameters keep CPU-expert decode affordable. This is an inference; another researcher covers serving.
- On the vendor's own IF numbers, Qwen3.5-27B and 35B-A3B (Tier 1) already match or beat gpt-oss-120b. The Tier 2 alternatives (Qwen3.5-122B-A10B, Nemotron 3 Super) are only a few IFBench points better than gpt-oss-120b.
- Older or superseded models: the Qwen3 / 2507 / Next family, Gemma 3, Llama 3.x and 4, Mistral Small 3.x and Magistral (folded into Small 4), Granite 4.0, the EXAONE 4.0 32B base, and Mesolitica's Qwen2.5 models.

### Gaps
- No official HF cards were fetched for: Tencent Hunyuan (A13B or later), Baidu ERNIE 4.5/5 (incl. 21B-A3B), InternLM / Intern-S1, ByteDance Seed-OSS-36B, Meituan LongCat, Ant Ling mini/flash small sizes, Xiaomi MiMo small models, Kimi Linear, MiniMax M2.x sizes, Microsoft Phi-4/5, Meta Llama 4 or later (only "Muse Spark Open" 816B was seen), Cohere Command A/R, Falcon H1/H2, Jais, Naver HyperCLOVA X SEED, Upstage Solar, Sailor2, SeaLLMs, MaLLaM, and LLM-jp/Sarashina. *Background knowledge to mid-2025, not verified this session:*
  - Seed-OSS-36B (Aug 2025, Apache-2.0, "thinking budget" control)
  - ERNIE-4.5-21B-A3B (Jun 2025, Apache-2.0)
  - Hunyuan-A13B (80B / 13B, Tencent licence excluding EU/UK/KR)
  - GLM-4.5-Air (106B / 12B, MIT, Jul 2025): a Tier 2 option that GLM-4.7-Flash and GLM-5 have likely superseded
  - Llama 4 Scout/Maverick (Apr 2025, Llama 4 Community Licence with 700M-MAU clause)
  - Cohere Command A (CC-BY-NC, **non-commercial**)
  - Falcon-H1 (Falcon LLM licence)
  - Sailor2 1B/8B/20B (Dec 2024, on Qwen2.5)
  - These should be checked before inclusion.
- The official quantized repos (AWQ/GPTQ/FP8) for Qwen3.6 and Gemma 4 could not be confirmed from the cards. Only community quants are linked. Qwen3.5 has "some FP8 and GPTQ-Int4" per the collection summary.
- No published benchmark specific to KG/triple extraction or delimiter-format adherence was found for any of these models.
- AA's IFBench and output-token counts for gpt-oss-120b vs Qwen3.6, Gemma 4 26B and Nemotron 3 Nano on the same index version were not retrieved.

## Q2. Malay and Indonesian quality (SEA-HELM, MalayMMLU), and which families are weak

### Takeaway
On SEA-HELM (independent, AI Singapore; leaderboard updated 2026-09-18), **Gemma 4 31B, Qwen3.5-122B-A10B, Qwen3.6-27B and Qwen-SEA-LION-v4.5-27B all score about 75-76 on Malay**, well ahead of **gpt-oss-120b (69.68)**, Nemotron 3 Super (68.66), GLM-4.7-Flash (65.50), the small Nemotron variants (58-62) and Olmo 3.1 32B (58.14). For this deployment, a move to Qwen 27B or Gemma 4 31B would likely *improve* Malay quality over the current model.

### Cited Findings
- **[indep]** SEA-HELM detailed scores, as SEA average / Indonesian / **Malay**:

  | Model | SEA avg | Indonesian | **Malay** |
  |---|---|---|---|
  | Gemma 4 31B | 76.17 | 79.75 | **76.27** |
  | Qwen 3.5 122B-A10B | 74.66 | 77.93 | **76.31** |
  | Qwen 3.6 27B | 74.64 | 77.96 | **76.26** |
  | SEA-LION v4.5 (Qwen) 27B | 73.24 | 76.51 | **75.23** |
  | Muse Glimmer 30B | 72.13 | 75.61 | 74.14 |
  | **gpt-oss-120b (mxfp4)** | 66.14 | 72.28 | **69.68** |
  | Mistral Medium 3.5 128B | 64.71 | 70.09 | 68.93 |
  | SEA-LION v4.8 (Nemotron) 120B-A12B | 63.44 | 73.10 | 73.25 |
  | Gemma 4 E2B | 58.82 | 64.13 | 61.46 |
  | Apertus 1.5 70B | 55.20 | 64.69 | 65.54 |
  | GLM-4.7-Flash 30B-A3B | 53.76 | 67.89 | 65.50 |
  | SEA-LION v4.8 30B-A3B | 51.57 | 65.87 | 62.09 |
  | Nemotron 3 Super 120B-A12B | 49.30 | 70.78 | 68.66 |
  | Nemotron 3.5 Lightning 30B-A3.5B | 46.06 | 64.34 | 58.76 |
  | MERaLiON 2 10B | 44.14 | 58.01 | 55.29 |
  | Olmo 3.1 32B | 40.88 | 55.89 | 58.14 |

  [SEA-HELM leaderboard (detailed SEA)](https://leaderboard.sea-lion.ai/detailed/SEA); last-updated date from [SEA-HELM home](https://leaderboard.sea-lion.ai/)
- The leaderboard covers 91 models (75 open, 16 closed). The detailed view returned the subset above. Qwen3.5/3.6-35B-A3B, Gemma 4 26B-A4B, Qwen3.8, DeepSeek, Kimi and MiniMax rows were not returned. — [SEA-HELM home](https://leaderboard.sea-lion.ai/)
- **[vendor]** AI Singapore says the v4.5 suite improves multilingual and multicultural capability over its base models. On the snapshot above, though, SEA-LION v4.5 27B scores slightly *below* its Qwen3.6-27B base on Malay (75.23 vs 76.26). Its documented edge is agentic performance with thinking off. — [SEA-LION v4.5 blog](https://sea-lion.ai/blog/introducing-the-sea-lion-v4-5-suite-agentic-power-and-speed/)
- **[vendor]** Nemotron-SEA-LION-v4.8 improves all seven SEA languages over Nemotron 3, including Malay, which the table shows: 120B rises from 68.66 to 73.25, 30B scores 62.09. — [SEA-LION v4.8 blog](https://sea-lion.ai/blog/uplifting-ai-in-southeast-asia-sea-announcing-nemotron-sea-lion-v4-8-in-collaboration-with-nvidia/)
- MalayMMLU was built by YTL AI Labs and Universiti Malaya and accepted at EMNLP 2024. — [YTL press release](https://www.ytlaicloud.com/press-releases/ytl-ai-labs-releases-the-first-malaymmlu); [paper](https://aclanthology.org/2024.findings-emnlp.36.pdf)
- **[vendor]** ILMU-Nemo-30B claims +23% on MalayMMLU over its base. — [Malay Mail](https://www.malaymail.com/amp/news/money/2026/03/17/ytl-ai-labs-teams-up-with-nvidia-to-launch-ilmunemo30b-finetuned-for-malaysian-datasets-and-local-needs/212958)
- **[vendor]** Qwen3.5 claims 201 languages. — [codersera](https://codersera.com/blog/qwen-3-5-complete-guide-2026/)
- **[vendor]** On broad multilingual benchmarks, Qwen3.5-35B-A3B beats gpt-oss-120b: MMMLU 85.2 vs 78.2, INCLUDE 79.7 vs 74.0, WMT24++ 76.3 vs 74.4. — [HF Qwen3.5-35B-A3B](https://huggingface.co/Qwen/Qwen3.5-35B-A3B)
- Older data: Gemma-SEA-LION v4 (Gemma 3 27B) scored 71.31 on Malay vs 71.20 for Gemma 3-27B on the Aug 2025 SEA-HELM. — [MarkTechPost](https://www.marktechpost.com/2025/08/25/sea-lion-v4-multimodal-language-modeling-for-southeast-asia/)

### Inferences
- The weak families for Malay are NVIDIA Nemotron bases (especially the 30B-A3B class), AI2 Olmo, GLM-4.7-Flash and, to a lesser degree, gpt-oss and Mistral Medium. Qwen 3.5/3.6 and Gemma 4 are the strongest open families for Malay at every size tested.
- Regional finetunes no longer give a clear Malay advantage over the strongest base models at 27-31B. They remain useful mainly where the base is weak (Nemotron) or for thinking-off agentic behaviour.
- Most input is email, which mixes English, Malay and code-switched Manglish. SEA-HELM's Malay track is a reasonable proxy but does not measure code-switching. That would need a local evaluation.

### Gaps
- No recent MalayMMLU table covering Qwen3.5/3.6, Gemma 4 or gpt-oss was found. The MalayMMLU paper itself (2024) covers only older models.
- SEA-HELM Malay rows for Qwen3.5/3.6-35B-A3B, Gemma 4 26B-A4B, Gemma 4 12B, Qwen3.5-9B, Mistral Small 4, DeepSeek V4 Flash and Qwen3.8-27B were not retrieved.
- The SEA-HELM per-language instruction-following (SEA-IFEval) column was not exposed in the fetched view.
- No r/LocalLLaMA reports on Malay quality were found.

## Q3. Thinking modes: can they be turned off or limited, and how verbose are they by default?

### Takeaway
Every leading candidate has a reasoning switch, but **defaults lean to "on"**. Qwen 3.5/3.6 think by default and are the most verbose. Gemma 4 is much more token-efficient. gpt-oss only offers effort levels. For extraction, run with thinking off or low. AA measured that turning thinking off cuts tokens by 4-5.5x for a moderate loss on its intelligence index.

### Cited Findings
- **Qwen3.5 and Qwen3.6**
  - Thinking is **on by default**. Disable it with `chat_template_kwargs: {"enable_thinking": False}` (vLLM/SGLang).
  - The Qwen3 `/think` and `/nothink` soft switches are **not officially supported**.
  - Qwen3.6 adds `preserve_thinking`.
  - [HF Qwen3.5-35B-A3B](https://huggingface.co/Qwen/Qwen3.5-35B-A3B); [HF Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B); [HF Qwen3.6-27B](https://huggingface.co/Qwen/Qwen3.6-27B)
- **Qwen3.8-27B**
  - Uses a `reasoning_effort` setting, with low or medium recommended.
  - It "overthinks by default", at about 2x the tokens of 3.6. This is from a secondary source.
  - [codersera](https://codersera.com/blog/qwen-3-5-complete-guide-2026/)
- **Gemma 4**
  - Thinking is enabled by putting `<|think|>` at the start of the system prompt and disabled by removing it.
  - With thinking disabled, the 12B, 26B and 31B models still emit an empty thought block (`<|channel>thought\n<channel|>`) before the answer.
  - [Gemma 4 model card](https://ai.google.dev/gemma/docs/core/model_card_4)
- **[indep]** AA token use on v4.x (April 2026):

  | Model | Mode | Index | Output tokens |
  |---|---|---|---|
  | Qwen3.5 27B | Reasoning | 42 | 98M |
  | Qwen3.5 27B | Non-reasoning | 37 | 25M |
  | Gemma 4 31B | Reasoning | 39 | 39M |
  | Gemma 4 31B | Non-reasoning | 32 | 7.1M |
  | Qwen3.5 35B-A3B | Reasoning | 37 | 100M |
  | Gemma 4 26B-A4B | Reasoning | 31 | 73M |

  AA presents the non-reasoning modes as suited to "latency-sensitive, high-throughput deployments". — [AA sub-32B article](https://artificialanalysis.ai/articles/sub-32b-open-weights)
- **[indep]** AA lists gpt-oss-120b (high) at about 73M reasoning tokens plus about 4.3M answer tokens. — [AA Nemotron 3 Nano vs gpt-oss-120b](https://artificialanalysis.ai/models/comparisons/nvidia-nemotron-3-nano-30b-a3b-reasoning-vs-gpt-oss-120b)
- **Nemotron 3 Nano and Super**
  - Nano uses `enable_thinking` on/off. — [HF blog](https://huggingface.co/blog/nvidia/nemotron-3-nano-efficient-open-intelligent-models)
  - Super reportedly also has `low_effort`. This is a community report. — [reddit snapshot](https://reddit.sentinel-team.org/posts/1rqy3cx/snapshots/2026-03-13T23%3A00%3A09.503181Z)
- **SEA-LION v4.5 27B**
  - Uses `enable_thinking=False`. — [HF card](https://huggingface.co/aisingapore/Qwen-SEA-LION-v4.5-27B-IT)
  - **[vendor]** Its thinking-off agentic score barely drops (43 vs 48 on Claw-Eval), while Qwen3.6-27B falls from 47 to 32. — [SEA-LION v4.5 blog](https://sea-lion.ai/blog/introducing-the-sea-lion-v4-5-suite-agentic-power-and-speed/)
- **Real-world LightRAG report**
  - With thinking on, Qwen3.5-4B "burns thousands of reasoning tokens per JSON-mode extraction call" and times out in LightRAG. — [Harbor wiki](https://github.com/av/harbor/wiki/2.3.93-Satellite-LightRAG)

### Inferences
- For LightRAG extraction, run Qwen 3.5/3.6 and SEA-LION with `enable_thinking=False`. Gemma 4 runs without `<|think|>`, and LightRAG's parser must tolerate or strip Gemma's empty `<|channel>thought<channel|>` prefix.
- gpt-oss cannot be fully un-thought; `reasoning_effort=low` is the floor. Background knowledge says the same; it was not verified this session.
- SEA-LION v4.5 27B was tuned so thinking-off quality holds up, which suits high-volume extraction. Its Malay score is about level with its base.

### Gaps
- No measured tokens-per-chunk for LightRAG's actual extraction prompt exists for any model. This needs a local A/B test.
- Whether Mistral Small 4, GLM-4.7-Flash and DeepSeek V4 Flash have a hard thinking-off switch was not confirmed.

## Q4. Licensing

### Takeaway
The main Tier 1 and Tier 2 candidates are nearly all permissively licensed. **Apache-2.0** covers Qwen3.5/3.6/3.8-27B, Gemma 4, Mistral Small 4, Granite 4.1 and gpt-oss. **MIT** covers GLM-4.7-Flash, GLM-5.x, DeepSeek V4.x and SEA-LION v4.5 27B. The exceptions are NVIDIA's Nemotron Open Model Licence, the custom Qwen3.8-2.4T licence, EXAONE (likely non-commercial) and, by background knowledge, Llama and Cohere.

### Cited Findings
- **Qwen**
  - Qwen3.5 open models: Apache-2.0 — [HF collection summary](https://huggingface.co/collections/Qwen/qwen35)
  - Qwen3.6-35B-A3B and 27B: Apache-2.0 — [HF Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B); [HF Qwen3.6-27B](https://huggingface.co/Qwen/Qwen3.6-27B)
  - Qwen3.8-27B: Apache-2.0. Qwen3.8-2.4T-A95B uses the custom "Qwen3.8-Max License" with revenue-gated carve-outs. — [codersera](https://codersera.com/blog/qwen-3-5-complete-guide-2026/)
- **Gemma 4:** Apache-2.0, which replaces the Gemma Terms of Use used up to Gemma 3. — [ghacks](https://www.ghacks.net/2026/04/06/google-releases-gemma-4-in-four-model-sizes-under-apache-2-0-license/)
- **Mistral Small 4:** Apache-2.0. — [testingcatalog](https://www.testingcatalog.com/mistral-releases-mistral-small-4-model-under-apache-2-0-licence)
- **GLM-4.7-Flash:** MIT. — [Gigazine](https://gigazine.net/gsc_news/en/20260120-zai-glm-4-7-flash)
- **DeepSeek V4:** MIT, a move away from DeepSeek's earlier bespoke licence. — [kucoin](https://www.kucoin.com/news/flash/deepseek-v4-open-source-model-launches-with-1-6t-parameters-and-mit-license)
- **Nemotron 3 Super:** NVIDIA Nemotron Open Model License. — [HF](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4)
- **Qwen-SEA-LION-v4.5-27B-IT:** MIT. — [HF card](https://huggingface.co/aisingapore/Qwen-SEA-LION-v4.5-27B-IT)
- **Granite 4.1:** Apache-2.0. — [llmreference](https://www.llmreference.com/model-family/granite-4.1)
- **gpt-oss:** Apache-2.0. — [OpenAI](https://openai.com/index/introducing-gpt-oss/)
- **EXAONE 4.5:** the arXiv paper is CC BY-NC-ND 4.0; the model licence was not confirmed. — [arXiv](https://arxiv.org/html/2604.08644v1)

### Inferences
- A university deployment can use any of the Apache-2.0 or MIT candidates without user-count or field-of-use limits. Nemotron's licence and the SEA-LION v4.8 licence, which was not stated on its blog, need a read before production use.

### Gaps
- The licence text of the Nemotron Open Model License, the SEA-LION v4.8 licence, the ILMU licence (or whether weights are available at all), Llama 4 or later, Cohere Command A, Falcon, Jais, HyperCLOVA X SEED, Solar and Hunyuan were not verified this session.

## Q5. How the best Tier 1 and Tier 2 candidates compare to gpt-oss-120b on published benchmarks

### Takeaway
On vendor numbers, Qwen3.5-27B, 35B-A3B and 122B-A10B beat gpt-oss-120b on IFEval, IFBench, MultiChallenge and every multilingual benchmark reported. On independent AA v4.x, Qwen3.5-27B (42), Qwen3.5-35B-A3B (37) and Gemma 4 31B (39) all score above gpt-oss-120b (high, about 33). On SEA-HELM Malay, the Qwen 27B and Gemma 31B models lead gpt-oss-120b by about 6.5 points. The main caveat is hallucination and knowledge recall: AA-Omniscience is poor for the sub-32B models (-42 to -45).

### Cited Findings
- **[vendor]** On the Qwen3.5 card, gpt-oss-120b scores IFEval 88.9, IFBench 69.0, MultiChallenge 45.3 and MMMLU 78.2. Qwen3.5-27B scores 95.0 / 76.5 / 60.8 / 85.9 on the same benchmarks, Qwen3.5-35B-A3B scores 91.9 / 70.2 / 60.0 / 85.2, and Qwen3.5-122B-A10B scores 93.4 / 76.1 / 61.5 / 86.7. — [HF Qwen3.5-35B-A3B](https://huggingface.co/Qwen/Qwen3.5-35B-A3B)
- **[vendor, NVIDIA]** IFBench: Nemotron 3 Super 72.56, Qwen3.5-122B-A10B 73.77, gpt-oss-120b 68.32. — [arXiv 2604.12374](https://arxiv.org/pdf/2604.12374)
- **[indep]** AA v4.x Intelligence Index (April 2026):
  - Qwen3.5 27B (Reasoning): 42, IFBench 76%
  - Gemma 4 31B (Reasoning): 39
  - Qwen3.5 35B-A3B (Reasoning): 37
  - Gemma 4 26B-A4B (Reasoning): 31
  - GLM-4.7-Flash: 30
  - Nemotron Cascade 2: 28
  - gpt-oss-20b (high): about 24
  - Nemotron 3 Nano (Reasoning): about 24
  - [AA sub-32B](https://artificialanalysis.ai/articles/sub-32b-open-weights)
- **[indep]** AA comparison pages give gpt-oss-120b (high) about 33.3. These pages may be on a different index version. — [AA comparison](https://artificialanalysis.ai/models/comparisons/nvidia-nemotron-3-nano-30b-a3b-vs-gpt-oss-120b)
- **[indep]** AA-Omniscience (knowledge/hallucination; higher is better): Gemma 4 31B -45, Qwen3.5 27B -42, Qwen3.5 397B -30, GPT-5 -10. AA says "Knowledge recall benefits from larger parameter counts". — [AA sub-32B](https://artificialanalysis.ai/articles/sub-32b-open-weights)
- **[indep]** AA v5 (current) tops out among released open weights at DeepSeek V4.1 Flash and GLM-5.3 (32), with Qwen3.8 27B at 20. The v5 open-weights ranking omits gpt-oss-120b, Gemma 4 and Qwen3.5/3.6 35B, so v5 gives no direct comparison with gpt-oss-120b. — [AA open-source](https://artificialanalysis.ai/models/open-source); [AA v5 announcement](https://artificialanalysis.ai/articles/artificial-analysis-intelligence-index-v5)
- **[indep]** SEA-HELM Malay: gpt-oss-120b 69.68 vs Qwen3.6-27B 76.26, Gemma 4 31B 76.27 and Qwen3.5-122B-A10B 76.31. — [SEA-HELM detailed](https://leaderboard.sea-lion.ai/detailed/SEA)
- **[indep]** Gemma 4 31B was #3 among open models on the Arena text leaderboard at launch. — [ghacks](https://www.ghacks.net/2026/04/06/google-releases-gemma-4-in-four-model-sizes-under-apache-2-0-license/)

### Inferences
- A Tier 1 Qwen3.6-27B, Qwen3.5-27B or Gemma 4 31B running thinking-off is plausibly at least as good as gpt-oss-120b for LightRAG's format-following and Malay text. The Omniscience result applies to knowledge recall, not to faithful extraction from given text, but it is a reason to test grounding (no invented entities) explicitly.
- If Tier 2 is used, Qwen3.5-122B-A10B is the only candidate that beats gpt-oss-120b on both IFBench (vendor) and SEA-HELM Malay (independent). Nemotron 3 Super is close on IFBench but weak on Malay unless the SEA-LION v4.8 120B finetune is used (73.25 Malay).

### Gaps
- No independent IFBench numbers on the same index version for gpt-oss-120b, Gemma 4 and Qwen3.6 were retrieved.
- No LMArena Elo for the Tier 1 candidates was obtained.
- No public benchmark measures LightRAG-style delimiter output or KG-extraction faithfulness. Ranking on that needs a local evaluation on UNIMAS emails.
