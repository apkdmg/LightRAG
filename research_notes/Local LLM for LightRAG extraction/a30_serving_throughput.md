# Serving a local LLM for LightRAG extraction on a shared NVIDIA A30 24 GB: engines, quantization, memory, sharing, offload, throughput

Researched 2026-11-02. Version numbers come from each project's GitHub releases API, read that day. Search-tool summaries that I could not open in full are marked "(search snippet)". Treat them as weaker than fetched pages.

Reference facts used throughout:
- **A30 specs:** 24 GB HBM2, 933 GB/s, 165 TFLOPS dense BF16/FP16 tensor (330 sparse), 330 TOPS dense INT8 (661 sparse), 661 TOPS INT4, 165 W max TDP, PCIe Gen4 64 GB/s, NVLink bridge 200 GB/s for up to two GPUs, dual-slot FHFL. MIG: 4×6 GB, 2×12 GB or 1×24 GB. — [NVIDIA A30 product page](https://www.nvidia.com/en-us/data-center/products/a30-gpu/)
- **Comparison GPUs (vendor specs I know, not re-fetched this session; verify before quoting):** A100-40GB has 1,555 GB/s and 312 TFLOPS. A100-80GB SXM has ~2,039 GB/s. RTX 3090 has 936 GB/s, about the same as the A30, but only ~71 TFLOPS dense FP16 tensor with FP32 accumulate. A10 has 600 GB/s and 125 TFLOPS. **The RTX 3090 is the closest bandwidth twin of the A30, so single-stream decode numbers from a 3090 carry over almost 1:1. Prefill (compute-bound) should be up to ~2× faster on the A30 in principle, but its 165 W cap limits clocks.**

---

## 1. Serving engines on Ampere (late 2026): status, batch throughput, prefix caching, structured output, OpenAI API

### Takeaway
**vLLM (v0.32.0, 2026-10-18) is the default choice for 8–32 concurrent requests on an A30.** It has the best published sm_80 results, it is the only engine with a documented, by-default Ampere path for gpt-oss (Marlin MXFP4 + Triton attention), and it gives automatic prefix caching, structured outputs and an OpenAI API in one image.

The alternatives:
- **SGLang (v0.5.22)** is competitive on dense AWQ/GPTQ models, but its sub-Hopper gpt-oss path was badly slow until a fix in v0.5.21 (2026-10-02).
- **llama.cpp** is the tool for CPU+GPU MoE offload, not for multi-user batch throughput.
- **TensorRT-LLM** is a poor fit: gpt-oss W4 MoE is unsupported on SM80, and A30 builds failed in an independent test.
- **LMDeploy/TurboMind, ExLlamaV3/TabbyAPI and ktransformers** are viable niches, not first choices.

### Cited Findings

**Versions (GitHub releases API, 2026-11-02):**
- vLLM v0.32.0 (2026-10-18), v0.31.0 (2026-10-05). — [vLLM releases](https://github.com/vllm-project/vllm/releases)
- SGLang v0.5.22 (2026-10-19). — [SGLang releases](https://github.com/sgl-project/sglang/releases)
- llama.cpp b12032 (2026-11-01). — [llama.cpp releases](https://github.com/ggml-org/llama.cpp/releases)
- LMDeploy v0.18.0 (2026-09-28). — [LMDeploy releases](https://github.com/InternLM/lmdeploy/releases)
- ktransformers v0.7.2 (2026-10-15). — [ktransformers releases](https://github.com/kvcache-ai/ktransformers/releases)
- ExLlamaV3 v1.6.6 (2026-10-31). — [ExLlamaV3 releases](https://github.com/turboderp-org/exllamav3/releases)
- TensorRT-LLM v1.4.0rc2 (2026-10-28). — [TensorRT-LLM releases](https://github.com/NVIDIA/TensorRT-LLM/releases)
- **The server's vLLM 0.21.0 is 11 minor releases behind.**

**vLLM on Ampere is still actively maintained. Recent release notes carry sm_80 fixes and features:**
- "CUTLASS FP8 linear on A100 (#55884)" — v0.31.0. — [vLLM v0.31.0](https://github.com/vllm-project/vllm/releases/tag/v0.31.0)
- "an A100 PCIe fused-MoE config for Qwen3.5-122B TP2 (#55511)" — v0.30.0. — [vLLM v0.30.0](https://github.com/vllm-project/vllm/releases/tag/v0.30.0)
- "ModelOpt FP8 emulation on SM80 (#50019)" — v0.27.0. — [vLLM v0.27.0](https://github.com/vllm-project/vllm/releases/tag/v0.27.0)
- "NVFP4 KV cache now runs on SM8x" — v0.32.0. — [vLLM v0.32.0](https://github.com/vllm-project/vllm/releases/tag/v0.32.0)

**gpt-oss on Ampere in vLLM:** the official recipe says the model runs on A100 by default. The default attention backend there is `TRITON_ATTN` and the MoE kernel is Marlin MXFP4, with no special flags. The recipe's intro still says the team is "actively working on ensuring this model can work on Ampere, Ada Lovelace, and RTX 5090". Function calling needs `--tool-call-parser openai --enable-auto-tool-choice`. Structured output works in both Chat Completions and Responses. — [vLLM GPT-OSS recipe](https://docs.vllm.ai/projects/recipes/en/latest/OpenAI/GPT-OSS.html)

**vLLM gpt-oss improvements since mid-2026:**
- strict tool calling and constrained decoding for the Harmony format (v0.27.0, #45560) — [vLLM v0.27.0](https://github.com/vllm-project/vllm/releases/tag/v0.27.0)
- GPT-OSS Harmony strict grammar fix (v0.29.0, #52222) — [vLLM v0.29.0](https://github.com/vllm-project/vllm/releases/tag/v0.29.0)
- bounded peak memory when repacking FP4 MoE weights for Marlin (v0.26.0, #47851) — [vLLM v0.26.0](https://github.com/vllm-project/vllm/releases/tag/v0.26.0)

**Independent engine comparison on Ampere (A100 SXM 80GB, gpt-oss-20b, ShareGPT 1,000 prompts submitted at once; older versions vLLM v0.11.0 / SGLang v0.5.4.post2 / TRT-LLM v1.2.0rc1):**
- vLLM: 9,743 total tok/s (4,620 output tok/s), TPOT 48.6 ms
- SGLang: 559 total tok/s, TPOT 6,244 ms
- TensorRT-LLM failed with `NotImplementedError: WFP4A16 MoE is unsupported on SM80`
- vLLM `--async-scheduling` added +12% on ShareGPT (10,920 total tok/s, TPOT 43 ms).

— [GPUStack performance lab, gpt-oss-20b on A100](https://docs.gpustack.ai/latest/performance-lab/gpt-oss-20b/a100)

**The SGLang gap was a kernel-launch problem that was later fixed.** SGLang v0.5.21 (2026-10-02): "Pin triton_kernels num_warps for MXFP4 MoE below Hopper (6x gpt-oss decode on RTX 4090)". SGLang v0.5.20 deleted the non-Marlin GPTQ and AWQ AOT kernels, so GPTQ now runs through Marlin. — [SGLang v0.5.21](https://github.com/sgl-project/sglang/releases/tag/v0.5.21); [SGLang v0.5.20](https://github.com/sgl-project/sglang/releases/tag/v0.5.20)

**Direct A30 engine test (4× A30 PCIe; vLLM `latest` image pulled 2026-03-07; TGI; TRT-LLM 1.3.0rc6):**
- vLLM led TRT-LLM by 8–16% and TGI by 25–41%.
- Triton + TRT-LLM "failed on A30 (engine/backend version mismatch)".
- TRT-LLM engine builds OOM'd for 14B and larger models.

— [E2E Networks A30 vs V100 benchmark](https://www.e2enetworks.com/blog/NVIDIA-a30-vs-v100-for-llM-inference-vllm-tgi-tensorrt-llm-benchmark-7B-70B-Models)

**TensorRT-LLM's 2026 work is centred on Hopper/Blackwell.** Recent RCs add "SM103 Modeling V2 defaults for GPT-OSS-120B", Marlin NVFP4 MoE tuning and similar items. Open known issues include a KV-cache transceiver failure "observed on A100". — [TensorRT-LLM releases](https://github.com/NVIDIA/TensorRT-LLM/releases)

**LMDeploy:**
- v0.14.0: "enable FA3 for SM80+ GPUs" and "Fix Structured Output for GPT-OSS Models".
- v0.18.0: "combine xgrammar structural_tag grammar with Harmony parser" for gpt-oss.

— [LMDeploy v0.14.0](https://github.com/InternLM/lmdeploy/releases/tag/v0.14.0); [LMDeploy v0.18.0](https://github.com/InternLM/lmdeploy/releases/tag/v0.18.0)

**ktransformers v0.6.4 added Ampere paths:** "BF16 attention fallbacks and an FP8 MoE Marlin path expand DeepSeek V4 Flash support to GPUs without native FP8 Tensor Cores", via its bundled `sglang-kt`. — [ktransformers v0.6.4](https://github.com/kvcache-ai/ktransformers/releases/tag/v0.6.4)

**llama.cpp server parallel decoding scales weakly** (gpt-oss-20b, `llama-batched-bench`, Apple M2 Ultra): text generation of 110 tok/s at 1 slot, 150 at 2 slots, 193 at 4 slots. The guide notes that multiple slots "currently requires extra memory". No NVIDIA parallel numbers were published there. — [llama.cpp gpt-oss guide, discussion #15396](https://github.com/ggml-org/llama.cpp/discussions/15396)

**Prefix caching, the key lever for a long shared system prompt.** On one RTX 3090 with a dense 27B model and a patched vLLM:

| Case | Total tok/s | Average TTFT |
|---|---|---|
| 8 independent 16K-token prompts | 15.8 | 71.7 s |
| 16K shared prefix + prefix cache, 2 streams | 128.4 | 1.3 s |
| 16K shared prefix + prefix cache, 4 streams | 147.8 | 2.6 s |

— [Syntalith, "One RTX 3090 for a team"](https://syntalith.ai/en/blog/one-rtx-3090-for-a-team-throughput) (updated 2026-10-22)

### Inferences
- **Recommended engine: vLLM ≥0.30.** Prefix caching is on by default in the vLLM V1 engine. Structured outputs (xgrammar/guidance backends), an OpenAI-compatible API, and priority scheduling within an instance (`--scheduling-policy priority`) are all built in. That vLLM V1 has these features is my general knowledge, not verified this session.
  - LightRAG's delimiter text format does not need guided decoding. Regex/grammar-guided output is an optional robustness layer and costs some throughput.
- **The prompt layout drives cache hits.** Put the system prompt and few-shot examples first and the chunk last. Then ~3K of the ~4–5K input tokens are cache hits and only ~1.2–2K tokens per call need prefill. Check whether LightRAG's extraction prompt template puts variable content (entity types, language) before the examples. If it does, the cache-hit prefix shrinks.
- **SGLang** is a reasonable alternative for dense AWQ/GPTQ models (RadixAttention prefix cache, xgrammar). For gpt-oss on sm_80, any benchmark from before v0.5.21 is obsolete. No post-fix Ampere numbers exist yet, so re-benchmark before choosing it.
- **ExLlamaV3/TabbyAPI** is aimed at single-user or low-batch EXL3 inference. I found no batch-throughput data for 8–32 concurrent requests on Ampere, so it is not recommended here.
- **TensorRT-LLM:** avoid it on an A30. There is no gpt-oss W4 support on SM80, builds have failed, and the engine is only marginally faster than vLLM where it does work.

### Gaps
- No post-fix (v0.5.21+) SGLang gpt-oss numbers on Ampere.
- No ExLlamaV3 or LMDeploy batch numbers on A30/A100 for 2026 models.
- I did not verify per-engine prefix-cache details: llama.cpp `--cache-reuse` semantics per slot, and TabbyAPI prompt caching across requests.

---

## 2. Quantization on sm_80 (no FP8/FP4 tensor cores): what is fast and what falls back

### Takeaway
On sm_80 every low-bit format runs as **weight-only (W4A16 / W8A16) dequantize-in-kernel**, mostly through **Marlin**. That is ideal for bandwidth-bound decode at 8–32 concurrency.

| Format | Status on sm_80 |
|---|---|
| AWQ / GPTQ 4-bit (Marlin) | Fast |
| MXFP4 for gpt-oss (Marlin MXFP4 MoE, vLLM default) | Fast |
| FP8 checkpoints as weight-only (Marlin) | Works; 8-bit memory cost |
| GGUF K-quants in llama.cpp | Fine |
| GGUF in vLLM | Not recommended (my inference) |
| INT8 W8A8 | Uses the A30's INT8 tensor cores, which helps prefill more than decode |
| NVFP4 W4A4 | Not native; would run weight-only via Marlin |
| FP8 W8A8 | Not native; would run weight-only via Marlin |

**One regression to note:** vLLM ≥0.30 dropped GPTQ act-order (`g_idx`), so desc_act GPTQ checkpoints are no longer handled correctly.

### Cited Findings

**MXFP4 on Ampere:**
- vLLM uses the Marlin MXFP4 MoE kernel on Ampere by default. — [vLLM GPT-OSS recipe](https://docs.vllm.ai/projects/recipes/en/latest/OpenAI/GPT-OSS.html)
- A secondary guide says native MXFP4 tensor-core support starts with Blackwell, and Marlin is the fallback for non-Hopper GPUs (search snippet). — [Spheron gpt-oss guide](https://www.spheron.network/blog/deploy-gpt-oss-gpu-cloud)
- In llama.cpp, MXFP4 gpt-oss runs on Ampere CUDA (RTX 3060/3090 results below). The guide advises using the original MXFP4 files because the models are "natively trained in MXFP4" and keep full quality. — [llama.cpp discussion #15396](https://github.com/ggml-org/llama.cpp/discussions/15396)

**TensorRT-LLM:** "WFP4A16 MoE is unsupported on SM80". — [GPUStack A100 page](https://docs.gpustack.ai/latest/performance-lab/gpt-oss-20b/a100)

**FP8 on Ampere goes through Marlin or emulation in vLLM and SGLang:**
- vLLM: "compressed-tensors block FP8 with Marlin (#52966)" (v0.29.0); "ModelOpt FP8 emulation on SM80" (v0.27.0); "CUTLASS FP8 linear on A100" fix (v0.31.0). — [vLLM releases](https://github.com/vllm-project/vllm/releases)
- SGLang: "Fix FP8 Triton dtype selection on A100" (v0.5.17); "Correct dense FP8 Marlin bias ordering" (v0.5.18). — [SGLang releases](https://github.com/sgl-project/sglang/releases)
- ktransformers: "FP8 MoE Marlin path ... GPUs without native FP8 Tensor Cores". — [ktransformers v0.6.4](https://github.com/kvcache-ai/ktransformers/releases/tag/v0.6.4)

**NVFP4:** vLLM's NVFP4 work targets SM100/SM120 (for example "W4A4 NVFP4 preferred on SM120/121"; "FlashInfer CuTeDSL NVFP4 W4A16 default over Marlin on SM100/103"). NVFP4 weight-only checkpoints route through W4A16 (v0.29.0). The only sm_8x NVFP4 item is the **KV cache** (v0.32.0). — [vLLM v0.30.0](https://github.com/vllm-project/vllm/releases/tag/v0.30.0); [vLLM v0.32.0](https://github.com/vllm-project/vllm/releases/tag/v0.32.0)

**Breaking change in vLLM v0.30.0:** "GPTQ group/dynamic activation ordering removed: `g_idx` is ignored and the related Marlin, GPTQ, CPU and RDNA3 kernels are gone (#54809)". — [vLLM v0.30.0](https://github.com/vllm-project/vllm/releases/tag/v0.30.0)

**INT8:**
- vLLM has a Quark w8a8-int8 kernel abstraction (v0.27.0) and fixed "int8 grouped WNA16 MoE" (v0.29.0). — [vLLM releases](https://github.com/vllm-project/vllm/releases)
- The A30 has 330 dense INT8 TOPS, twice its 165 BF16 TFLOPS. — [NVIDIA A30](https://www.nvidia.com/en-us/data-center/products/a30-gpu/)

**Quality caution:** one community AWQ checkpoint says Qwen3-30B-A3B "suffers from significant loss under 4-bit quantization, please use with caution" (search snippet). — [QuantTrio Qwen3-Coder-30B-A3B-Instruct-AWQ](https://huggingface.co/QuantTrio/Qwen3-Coder-30B-A3B-Instruct-AWQ)

### Inferences
- **Decode speed scales with bytes per weight.** At 8–32 concurrency, decode is still largely HBM-bandwidth-bound for 8–24B dense models (see section 4). So 4-bit (Marlin) decodes ~1.7–1.9× faster than 8-bit weight-only, and ~3.5× faster than BF16, per stream.
- **INT8 W8A8** cuts prefill compute time (INT8 tensor cores at 2× BF16 FLOPS) but reads the same bytes as FP8 weight-only during decode. It only pays off if prefill dominates. With prefix caching, prefill is a minority of GPU time here.
- **4-bit format choice:** AWQ or GPTQ **without act-order** (desc_act=False), loaded through Marlin. An "official" GPTQ-Int4 checkpoint built with act-order may degrade silently on vLLM ≥0.30. Check `quantize_config.json`.
- **gpt-oss** needs no quantization decision: it ships as MXFP4. This also avoids any 4-bit quality penalty.
- **GGUF** belongs in llama.cpp. vLLM's GGUF loader is historically slow and experimental (my knowledge, not verified for v0.32).

### Gaps
- No 2026 measured comparison on sm_80 of W8A8-INT8 vs W4A16-Marlin prefill and decode throughput.
- No sourced extraction-task quality deltas for 4-bit vs 8-bit. That belongs to the model-quality researcher.
- Not verified: whether vLLM's FP8 KV cache (`--kv-cache-dtype fp8`) is supported with the Triton/FlashAttention backends on sm_80 in v0.32. The release notes only confirm NVFP4 KV on SM8x.

---

## 3. Memory math: weights + KV cache at 8–16K context and 8–32 concurrency vs ~12–16 GB free

### Takeaway
In ~14–15 GB of usable space (16.8 GB free minus 1.5–2.5 GB headroom for the other services' activation spikes):

| Model | Fits? |
|---|---|
| ~8B dense AWQ | Comfortable, at concurrency 16 |
| ~14B dense AWQ | Fits at concurrency 8–16 only with prefix sharing |
| gpt-oss-20b | Fits only just, because its KV is tiny (24 KiB/token) |
| ~24B dense 4-bit | Fits only at concurrency ≤8 |
| Qwen3-32B AWQ (19.3 GB) | Does not fit unless the other services move |
| Qwen3-30B-A3B 4-bit (16.9 GB) | Does not fit unless the other services move |
| gpt-oss-120b (65 GB) | Does not fit unless the other services move |

### Cited Findings

**Model architectures (HF `config.json`, fetched 2026-11-02):**

| Model | Layers | KV heads | Head dim | Other |
|---|---|---|---|---|
| Qwen3-8B | 36 | 8 | 128 | — |
| Qwen3-14B | 40 | 8 | 128 | — |
| Qwen3-32B | 64 | 8 | 128 | — |
| Qwen3-30B-A3B | 48 | 4 | 128 | 128 experts, top-8 |
| Mistral-Small-3.2-24B | 40 | 8 | 128 | — |
| gpt-oss-20b | 24 (12 full + 12 sliding, window 128) | 8 | 64 | 32 experts, top-4 |
| gpt-oss-120b | 36 (18 full + 18 sliding) | 8 | 64 | 128 experts, top-4 |
| GLM-4.5-Air | 46 | 8 | 128 | 128 experts, top-8 |
| Qwen3-Next-80B-A3B | 48 | 2 | 256 | Full attention every 4th layer, 512 experts, top-10 |

Sources: [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B/blob/main/config.json), [Qwen3-14B](https://huggingface.co/Qwen/Qwen3-14B/blob/main/config.json), [Qwen3-32B](https://huggingface.co/Qwen/Qwen3-32B/blob/main/config.json), [Qwen3-30B-A3B](https://huggingface.co/Qwen/Qwen3-30B-A3B/blob/main/config.json), [gpt-oss-20b](https://huggingface.co/openai/gpt-oss-20b/blob/main/config.json), [gpt-oss-120b](https://huggingface.co/openai/gpt-oss-120b/blob/main/config.json), [Mistral-Small-3.2](https://huggingface.co/mistralai/Mistral-Small-3.2-24B-Instruct-2506/blob/main/config.json), [GLM-4.5-Air](https://huggingface.co/zai-org/GLM-4.5-Air/blob/main/config.json), [Qwen3-Next-80B-A3B](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct/blob/main/config.json)

**Checkpoint sizes (HF API, root safetensors summed):**
- Qwen3-8B-AWQ 6.10 GB; Qwen3-8B-FP8 9.44 GB
- Qwen3-14B-AWQ 9.98 GB
- Qwen3-32B-AWQ 19.33 GB
- Qwen3-30B-A3B-GPTQ-Int4 16.93 GB; Qwen3-30B-A3B-FP8 32.45 GB
- gpt-oss-20b 13.76 GB; gpt-oss-120b 65.25 GB
- Qwen3-Next-80B-A3B-Instruct-FP8 82.05 GB
- GLM-4.5-Air-FP8 112.56 GB

— [HF Qwen3-8B-AWQ](https://huggingface.co/Qwen/Qwen3-8B-AWQ), [HF Qwen3-14B-AWQ](https://huggingface.co/Qwen/Qwen3-14B-AWQ), [HF Qwen3-32B-AWQ](https://huggingface.co/Qwen/Qwen3-32B-AWQ), [HF Qwen3-30B-A3B-GPTQ-Int4](https://huggingface.co/Qwen/Qwen3-30B-A3B-GPTQ-Int4), [HF gpt-oss-20b](https://huggingface.co/openai/gpt-oss-20b), [HF gpt-oss-120b](https://huggingface.co/openai/gpt-oss-120b)

**GGUF sizes:**
- gpt-oss-120b-MXFP4: 63.4 GB — [ggml-org/gpt-oss-120b-GGUF](https://huggingface.co/ggml-org/gpt-oss-120b-GGUF)
- GLM-4.5-Air: UD-Q2_K_XL 47.4 GB, Q3_K_M 57.2, IQ4_XS 60.5, UD-Q4_K_XL 67.7, Q4_K_M 73.0, Q8_0 117.5 — [unsloth/GLM-4.5-Air-GGUF](https://huggingface.co/unsloth/GLM-4.5-Air-GGUF)
- Qwen3-30B-A3B-2507: UD-Q2_K_XL 11.8 GB, Q3_K_M 14.7, IQ4_XS 16.4, UD-Q4_K_XL 17.7, Q4_K_M 18.6, Q8_0 32.5 — [unsloth/Qwen3-30B-A3B-Instruct-2507-GGUF](https://huggingface.co/unsloth/Qwen3-30B-A3B-Instruct-2507-GGUF)
- Qwen3-235B-A22B-2507: UD-Q2_K_XL 88.8 GB, Q3_K_M 112.4, IQ4_XS 125.5, UD-Q4_K_XL 134.3, Q4_K_M 142.2 — [unsloth/Qwen3-235B-A22B-Instruct-2507-GGUF](https://huggingface.co/unsloth/Qwen3-235B-A22B-Instruct-2507-GGUF)

**Real vLLM footprints on 24 GB cards exceed the weight sizes:**
- A Qwen3.6-35B-A3B AWQ-INT4 on one 3090 used 21.56 GB under vLLM, leaving "~0.7 GB for activations + KV" (search snippet). — [tfriedel/qwen3.6-rtx3090-lab](https://github.com/tfriedel/qwen3.6-rtx3090-lab)
- A chat server set to `--gpu-memory-utilization 0.70` actually used 17,710 MiB on a 3090, so leave headroom. — [vLLM issue #60599](https://github.com/vllm-project/vllm/issues/60599)

**vLLM's memory flags behave as follows** — [vLLM issue #60599](https://github.com/vllm-project/vllm/issues/60599)
- `--gpu-memory-utilization` is a fraction of *total* GPU memory, and that much must be *free* when the instance starts.
- `--kv-cache-memory-bytes` skips profiling and fixes the KV size, but it "does not respect the gpu_memory_utilization config".
- `--enforce-eager` reclaims CUDA-graph memory at a latency cost.
- Lowering `--max-num-batched-tokens` reduces peak activation memory.

### Inferences (arithmetic shown)

**KV bytes per token (BF16)** = 2 (K and V) × layers × KV heads × head_dim × 2 bytes:

| Model | KV per token |
|---|---|
| Qwen3-8B | 2×36×8×128×2 = 144 KiB |
| Qwen3-14B | 160 KiB |
| Mistral-24B | 160 KiB |
| Qwen3-32B | 256 KiB |
| Qwen3-30B-A3B | 2×48×4×128×2 = 96 KiB |
| gpt-oss-20b | full layers only, 2×12×8×64×2 = 24 KiB, plus a fixed ~3 MB per sequence for the 128-token sliding layers (48 KiB if the engine allocates sliding layers at full length) |
| gpt-oss-120b | 36 KiB |
| GLM-4.5-Air | 184 KiB |
| Qwen3-Next-80B | 24 KiB, plus a fixed linear-attention state per sequence |

**Per-sequence budget:** ~4.5K input + up to 1.5K output ≈ 6K tokens, so `--max-model-len 8192` is enough. 16K is only needed for outlier chunks.

**KV GiB needed** (A = no sharing, 6K tokens per sequence; B = 3K prefix shared once + 3K unique per sequence):

| Model | c8 A / B | c16 A / B | c32 A / B |
|---|---|---|---|
| Qwen3-8B | 6.8 / 3.8 | 13.5 / 7.2 | 27.0 / 13.9 |
| Qwen3-14B, 24B | 7.5 / 4.2 | 15.0 / 8.0 | 30.0 / 15.5 |
| Qwen3-32B | 12.0 / 6.8 | 24.0 / 12.8 | 48.0 / 24.8 |
| Qwen3-30B-A3B | 4.5 / 2.5 | 9.0 / 4.8 | 18.0 / 9.3 |
| gpt-oss-20b | 1.1 / 0.6 | 2.2 / 1.2 | 4.5 / 2.3 |

Note: vLLM allocates KV for the full output only as tokens are generated, so actual occupancy is usually below scenario A.

**Fit check against a ~14.5 GB LLM budget.** Non-KV overhead is weights + ~1–1.5 GB for activations and CUDA graphs. Rough numbers, not measured.

| Model | Weights + overhead | KV room | Verdict |
|---|---|---|---|
| Qwen3-8B AWQ | 6.1 + 1.5 ≈ 7.6 GB | ~7 GB | c16 with sharing; c8 worst case |
| Qwen3-14B AWQ | 10.0 + 1.5 ≈ 11.5 GB | ~3 GB | c8 only with prefix sharing; tight |
| 24B dense 4-bit (~13–14 GB) | ≥14.5 GB | ~0 | **Does not fit alongside the current services** |
| gpt-oss-20b | 13.76 + ~1.2 ≈ 15 GB | ~1.5 GB = ~65K tokens | Enough for c8–c16, but total ≈ 16.5 GB is essentially all of the 16.8 GB free; very tight, likely needs `--enforce-eager` or a smaller `--max-num-batched-tokens` |
| Qwen3-30B-A3B GPTQ-Int4 | 16.9 GB weights alone | — | **No**, unless the other services move or a ~3-bit GGUF (14.7 GB) runs in llama.cpp, which again leaves no KV room |
| Qwen3-32B AWQ | 19.3 GB | — | **No**, without the whole GPU |
| gpt-oss-120b | 65 GB | — | **No**, without the whole GPU |

**If the LLM had the whole A30** (other services moved elsewhere): ~22 GB is usable. Qwen3-30B-A3B 4-bit (16.9 + 1.5 + ~4 GB KV) fits at c16 with sharing. Qwen3-32B AWQ (19.3 + 1.5) leaves ~1 GB of KV, which is not practical for batch use.

**Startup interplay:** the existing bge-m3 and reranker instances report `--gpu-memory-utilization 0.25` but use only ~2 GB each. Encoder/pooling models have no KV cache. A new LLM instance's startup check needs its own fraction × 24 GB to be free, so a value of ~0.60–0.62 (14.4–14.9 GB) is the realistic ceiling. Start instances sequentially, waiting for `/health` before launching the next (#60599 guidance).

### Gaps
- No measured A30 vLLM memory breakdown (weights + activation + CUDA graph) for gpt-oss-20b. Whether it fits in 16.8 GB at c8 with the 8K context needs a real test.
- I did not verify that vLLM v0.32's hybrid KV allocator applies to gpt-oss sliding-window layers on the Triton attention backend. If it does not, KV is ~48 KiB/token, which is still small.
- docling-serve's peak GPU memory during bursts is unknown. It sets how much headroom the LLM must leave.

---

## 4. Throughput: prefill and decode tok/s at concurrency 1/8/16/32

### Takeaway
**No published benchmark covers this exact workload on an A30, so these figures are estimates.** I scaled from measured RTX 3090 (same bandwidth), A10, A100 and 4× A30 results, using a bandwidth roofline calibrated to an A30 measurement.

**Aggregate decode on a dedicated A30 at ~4.5K average context:**

| Model | c1 | c8 | c16 | c32 |
|---|---|---|---|---|
| ~8B AWQ | ~95 | ~430 | ~590 | ~700 |
| ~14B AWQ | ~60 | ~310 | ~450 | KV doesn't fit |
| gpt-oss-20b | ~150–160 | ~475 | ~720 | ~1,100 (KV fits easily) |
| 24B 4-bit | ~45 | ~250 | — | — |

**Prefill:** ~3.5K tok/s for 8B, ~2K tok/s for 14B, and ~5–8K tok/s for gpt-oss-20b.

**What this means for capacity:** one A30 has room for tens of thousands of extraction calls/day in principle. Sharing with the reranker and power limits roughly halve that. Thousands/day at c8 is within reach for 8B, 14B and gpt-oss-20b.

### Cited Findings

**Measured on A30.** E2E Networks, 1× A30, vLLM FP16, 4 concurrent clients, 128 in / 256 out:

| Model | Aggregate tok/s | p50 latency | TTFT | Notes |
|---|---|---|---|---|
| Llama-2-7B | 215.9 | 4,747 ms | 54 ms | — |
| Mistral-7B | 199.4 | — | — | — |
| Llama-2-7B on 4× A30 | 526.4 | — | — | — |
| 8B and above, 1× A30 | OOM | — | — | vLLM pre-allocated 22.6–24.1 GB per GPU |

GPU utilization was 98–99%. Power efficiency was 1.32 tok/s/W for 7B on one GPU. — [E2E Networks A30 benchmark](https://www.e2enetworks.com/blog/NVIDIA-a30-vs-v100-for-llM-inference-vllm-tgi-tensorrt-llm-benchmark-7B-70B-Models)

**Measured on RTX 3090 (≈A30 bandwidth), llama.cpp, gpt-oss-20b MXFP4, single stream** (`-fa 1 -b 4096 -ub 2048`):

| pp2048 | pp8192 | pp16384 | tg128 |
|---|---|---|---|
| 5,171 tok/s | 4,772 tok/s | 4,289 tok/s | 161.8 tok/s |

For comparison, the RTX 4090 reaches pp2048 8,022 tok/s and tg 222 tok/s. — [llama.cpp discussion #15396](https://github.com/ggml-org/llama.cpp/discussions/15396)

**Measured on A100 SXM 80GB, vLLM v0.11 + `--async-scheduling`, gpt-oss-20b, all requests submitted at once (very high concurrency):**

| Workload | Total tok/s | Output tok/s | TPOT |
|---|---|---|---|
| Long (4,000 in / 200 out) | 16,551 | 426 | 119 ms |
| Medium (2,000 / 100) | 18,920 | — | — |
| ShareGPT | 10,920 | 5,180 | 43 ms |

— [GPUStack A100 gpt-oss-20b](https://docs.gpustack.ai/latest/performance-lab/gpt-oss-20b/a100)

**Measured on A10 24 GB (600 GB/s), vLLM FP16, ~180 in / 130–150 out:**

| Model | c4 | c16 | c64 |
|---|---|---|---|
| Llama-3.1-8B | 102 | 349 | 947 |
| Qwen3-8B | 100 | 348 | 851 |

Qwen3-8B TTFT p50 was 388 ms at c16 and 524 ms at c64. — [TrueFoundry vLLM benchmark on A10](https://www.truefoundry.com/blog/vllm-benchmark) (updated 2026-10-15)

**Measured on one RTX 3090, dense 27B, patched vLLM with MTP speculative decoding, 4K input / 256 output** (quantization not stated):

| Streams | Total tok/s | Per stream |
|---|---|---|
| 1 | 124 | 126 |
| 2 | 212 | — |
| 4 | 280 | — |
| 8 | 383 | 23 |

— [Syntalith](https://syntalith.ai/en/blog/one-rtx-3090-for-a-team-throughput)

**MoE on 24 GB Ampere (search snippets, single stream):**
- Qwen3-Coder-30B-A3B AWQ on one 3090: ~168 tok/s with 32K context. — [club-3090 / search](https://github.com/noonghunna/club-3090)
- Qwen3-VL-30B-A3B-FP8 on A100 PCIe (vLLM): ~681–689 output tok/s at unstated concurrency. — [vLLM forum](https://discuss.vllm.ai/t/unexpected-performance-gap-when-reproducing-pr-25337-benchmark-results-on-a100-pcie-using-qwen3-vl-30b-a3b-fp8/1727)

### Inferences (arithmetic shown)

**Calibration.**
- *A30 anchor:* Llama-2-7B FP16 at c4 → 4 / 215.9 = 18.5 ms per decode step. That step reads ~13.5 GB of weights + ~0.5 GB of KV, so 14 GB / 18.5 ms ≈ 757 GB/s, about 81% of 933.
- *3090 anchor:* gpt-oss-20b at 162 tok/s with ~3.7 GB active bytes per token (1.27 GB of active MXFP4 experts + ~2.4 GB BF16 non-expert) → ~600 GB/s.
- *Model used:* 650 GB/s effective bandwidth, 60 TFLOPS effective compute (36% of 165, allowing for the 165 W cap), 10% overhead.

**Decode step time** = max(bytes / 650 GB/s, 2 × active params × batch / 60 TF) × 1.1.
- Bytes per step = weights read + batch × 4.5K × KV per token.
- For MoE, weights read = non-expert + (1 − (1 − k/E)^batch) × expert bytes. For gpt-oss-20b at batch 8, 1 − (28/32)^8 = 66% of experts are touched; 88% at batch 16; 99% at batch 32.

**Estimated A30 aggregate decode, tok/s (per-stream in parentheses):**

| Model | c1 | c8 | c16 | c32 |
|---|---|---|---|---|
| Qwen3-8B AWQ (5.5 GB weights) | 96 | 437 (55) | 587 (37) | 707 (22) |
| Qwen3-14B AWQ | 59 | 313 (39) | 450 (28) | 577 (18); KV doesn't fit |
| 24B dense 4-bit | 43 | 250 (31) | 381 (24) | 517; doesn't fit |
| Qwen3-30B-A3B 4-bit | ~170–246 | 440 (55) | 525 (33) | 661; needs the whole GPU |
| gpt-oss-20b | 155 | 475 (59) | 721 (45) | 1,186 (37) |

- **KV reads, not weights, dominate dense-model steps at c16–32.** 8B at c16: 5.5 GB of weights + 10.6 GB of KV per step. This is why gpt-oss-20b, with 24 KiB/token, scales best.
- **Cross-checks:**
  - A10 8B FP16 at c16, measured 348 tok/s: 16 GB weights at ~420 GB/s effective predicts ~420, minus short-context overheads. Consistent.
  - 3090 dense 27B at c8, measured 383 tok/s with MTP: my 24B estimate of 250 tok/s without speculative decoding is consistent.

**Estimated A30 prefill:** tokens/s ≈ 60 TFLOPS / (2 × active params).
- 8B ≈ 3,700 tok/s; 14B ≈ 2,000; 24B ≈ 1,250; gpt-oss-20b (3.6B active) ≈ 8,300 roofline.
- Measured 3090 llama.cpp gpt-oss-20b pp2048 is 5,171 tok/s. The A100 measured ~16.5K total tok/s on 4K/200 workloads; × (165/312 TFLOPS) ≈ 8.7K.
- **Realistic gpt-oss-20b prefill on an A30 is therefore 5–8K tok/s.**

**Capacity per call** (assumed: 1.5K uncached prefill tokens with prefix caching, or 4.5K without; 800 output tokens average). GPU-seconds per call = prefill tokens / prefill rate + 800 / aggregate decode at c8.

| Model | GPU-s per call, cached | GPU-s per call, no cache | Calls/day at 100% GPU, cached | Calls/day at 50% duty, cached |
|---|---|---|---|---|
| 8B AWQ | 2.24 | 3.06 | ~38,500 | ~19,000 |
| 14B AWQ | 3.3 | 4.8 | ~26,000 | ~13,000 |
| 24B 4-bit | 4.4 | 6.8 | ~19,600 | ~9,800 |
| gpt-oss-20b | 1.86 | 2.22 | ~46,000 | ~23,000 |

This is conservative, because continuous batching overlaps prefill and decode. It is optimistic in that it ignores reranker contention and power-cap throttling.

**Example load:** 5,000 calls/day × 800 output tokens = 4M output tokens/day, i.e. 46 tok/s averaged over 24 h, or 139 tok/s over an 8 h window. All candidates above clear that at c8.

**gpt-oss caveat:** gpt-oss emits reasoning ("analysis") tokens before the answer. Real output per call can be 1.5–3× the visible extraction text unless `reasoning_effort: low` is used. Budget for it.

**Latency at c8:** per-stream ~40–60 tok/s means a 1,500-token extraction takes ~25–40 s wall-clock, which is fine for batch work.

### Gaps
- **No measured A30 numbers for any 2026 model at 4K-input/1K-output, c8–32.** Run `vllm bench serve --dataset-name random --random-input-len 4500 --random-output-len 800 --max-concurrency {8,16,32}` with a shared-prefix dataset (`--dataset-name prefix_repetition`, or similar) to confirm.
- Not verified: how much the A30's 165 W power cap lowers sustained tensor throughput under combined LLM + reranker load.
- No measured A30 or A100 numbers for Qwen3-30B-A3B 4-bit at fixed concurrency.

---

## 5. Sharing one A30 among several vLLM processes: memory stacking, MPS, MIG, interference, scheduling

### Takeaway
**The low-effort path is stacking memory fractions: no isolation, contention on SMs, bandwidth and the shared 165 W power budget.** The reranker already drives the GPU to 93–97% compute in query bursts. A co-located LLM will raise rerank latency during bursts, and the reranker will slow the LLM.

**MIG on the A30 gives hard isolation, but only as quarter or half slices:**
- 2× 2g.12gb gives the LLM 12 GB and half the SMs, and the reranker side also loses half its compute, so its burst latency roughly doubles.
- Changing MIG means stopping all GPU processes.

**Practical recommendation:** stack memory, then control contention at the application level. Throttle or pause extraction concurrency during query peaks, run bulk extraction off-peak, and keep LightRAG's extraction concurrency at ~4–8.

### Cited Findings
- **Stacking rules:** fractions are of total memory, must be free at startup, and should sum to less than 1. Start instances one at a time, after `/health` returns 200. Instances share SMs and memory bandwidth. — [vLLM issue #60599](https://github.com/vllm-project/vllm/issues/60599); [vLLM forum thread](https://discuss.vllm.ai/t/multiple-vllm-engine-deployment-problem-on-nvidias-sm-engines/1685) (search snippet)
- **Measured co-location penalty:** RTX 3090, vLLM 0.27.1, embedding server + chat server running at once: −8.6% embedding throughput and −11.8% chat throughput. — [vLLM issue #60599](https://github.com/vllm-project/vllm/issues/60599)
- **A30 MIG profiles:**

| Profile | Memory | SMs | Max instances |
|---|---|---|---|
| 1g.6gb | 1/4 | 1/4 | 4 |
| 2g.12gb | 1/2 | 1/2 | 2 |
| 4g.24gb | full | full | 1 |
| 1g.6gb+me, 2g.12gb+me | as above | as above | 1, with media engines |

No graphics profiles exist on the A30. The supported-profiles page does not list mixed layouts. — [NVIDIA MIG supported profiles](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/supported-mig-profiles.html); [NVIDIA A30](https://www.nvidia.com/en-us/data-center/products/a30-gpu/)
- **vLLM in MIG:** guides describe passing each MIG instance to its own container by MIG UUID for hard memory and compute isolation. MIG + MPS layering is mentioned. Time-slicing and MPS give no memory or fault isolation. (Secondary blog sources.) — [Spheron MIG/time-slicing/MPS guide](https://www.spheron.network/blog/run-multiple-llms-one-gpu-mig-time-slicing-guide/); [Particula MIG vs MPS vs time-slicing](https://particula.tech/blog/mig-vs-mps-vs-time-slicing-gpu-sharing); [Spheron fractional GPU/MPS](https://www.spheron.network/blog/fractional-gpu-inference-vgpu-mps-right-sizing/)

### Inferences
- **Interference mechanics without MPS:** separate CUDA processes are time-sliced by the GPU scheduler, so kernels from the LLM and the reranker do not run concurrently.
  - Long LLM prefill kernels (thousands of tokens) can delay reranker kernels by tens of milliseconds per slice.
  - With 40–50 queries/min, each reranking ~180 chunks, expect noticeably higher p95 rerank latency while extraction runs. The ~10% throughput hit measured on the 3090 is a lower bound, because that test did not saturate compute.
- **Mitigations:**
  - Cap LLM batch size: `--max-num-seqs 8`, `--max-num-batched-tokens 2048–4096` (smaller prefill chunks mean shorter kernels).
  - Schedule ingestion off-peak.
  - Add a LightRAG-side pause/throttle when rerank queue depth rises.
- **MPS** lets kernels from different processes run concurrently, with optional `CUDA_MPS_ACTIVE_THREAD_PERCENTAGE` caps. It can improve aggregate utilisation, and capping the LLM's thread percentage is a crude priority mechanism.
  - Under Docker, every GPU container must share the MPS pipe/IPC directory with a host or sidecar MPS daemon.
  - A fault in one client can affect the others.
  - These are not tested numbers. It needs validation.
- **MIG on the A30 is coarse.** Each 2g.12gb slice gets half the SMs and (by the slice design) about half the memory bandwidth and L2.
  - The LLM's decode would drop to roughly half the section-4 estimates.
  - The reranker would lose half its compute permanently, not just during extraction.
  - Hard isolation would only be worth it if query latency SLOs are strict.
  - Enabling or changing MIG requires stopping every GPU process and resetting the GPU. MIG is also incompatible with stacking other services into the same slice beyond its memory.
- **Separate GPU for the LLM:** this gives the best isolation and the largest LLM budget. A second A30 is the cheapest same-family option (see section 7).

### Gaps
- No published measurement of reranker (cross-encoder) latency under a co-located LLM on the same GPU.
- No sourced test of vLLM under CUDA MPS inside Docker Compose.
- Mixed MIG layouts on the A30 (for example 2g.12gb + 2× 1g.6gb) are not confirmed in the profile page I read.
- Not confirmed from NVIDIA's MIG docs in this session: how much memory bandwidth a 2g.12gb slice gets.

---

## 6. CPU/RAM offload for big MoE (Tier 2): llama.cpp `--n-cpu-moe`, ktransformers, vLLM CPU offload

### Takeaway
With experts in RAM on a 16-vCPU Genoa VM, expect **single-stream decode of ~5–20 tok/s for gpt-oss-120b** and less for GLM-4.5-Air (12B active). The bottleneck is the VM's share of DDR5 bandwidth.

**Prefill is the real killer:** a few hundred tok/s, so every ~4K-token call costs ~10–20 s of prefill, and llama.cpp's batching gives little aggregate gain.

**Verdict:** good for light or interactive use, **not for thousands of extraction calls/day.** Qwen3-235B-A22B at 4-bit (134–142 GB) does not fit in ~103 GiB of RAM + GPU at all; only ~2–3-bit quants do.

### Cited Findings
- **Hybrid llama.cpp, gpt-oss-120b** (search snippet; page not fully fetched):
  - EPYC 7343 + DDR4-3200 + RTX 3090, 27 MoE layers in RAM: text generation 1.4–1.8 tok/s; prompt processing ~48 tok/s at 85 tokens and ~246 tok/s at 5,500 tokens.
  - Same host with an RTX 5090, `--n-cpu-moe 21`: tg 8.1–9.6 tok/s; pp ~448 tok/s at 5,650 tokens.
  - The source stresses that expert layers are read from system RAM, so RAM bandwidth sets tg speed.

  — [Hardware Corner, gpt-oss offloading MoE layers](https://www.hardware-corner.net/guides/gpt-oss-offloading-moe-layers/)
- **Other reports:**
  - A forum quote of RTX 3090 + 64 GB DDR4-3200 with `--n-cpu-moe 24`: ~50 tok/s pp and 15 tok/s tg. This conflicts with the 1.4–1.8 tok/s figure above, so treat both cautiously. — [Hardware Corner](https://www.hardware-corner.net/gpt-oss-offloading-moe-layers/)
  - CPU-only gpt-oss-120b on **2-socket EPYC 9654 with 24-channel DDR5-4800, 24 cores used: 16.15 tok/s** generation (no prefill figure). — [Level1Techs forum](https://forum.level1techs.com/t/open-ai-gpt-oss-models-120-20b/234692) (search snippet)
- **llama.cpp offload guidance:**
  - Recommended flags: `-ub 2048 -b 2048 --n-cpu-moe N`. Put everything on the GPU first, then raise N.
  - Example for 120b on an 8 GB GPU: `--n-cpu-moe 35` at 32K context.
  - For gpt-oss-20b on a 20 GB card: all experts on the CPU ran at ~20 tok/s vs ~94 tok/s fully on the GPU (with ~10 GB VRAM used).

  — [llama.cpp discussion #15396](https://github.com/ggml-org/llama.cpp/discussions/15396)
- **Large-batch prefill behaviour:** llama.cpp only offloads large prompt-batch matmuls to the GPU above a batch threshold (default 32 tokens). The ik_llama.cpp fork reports ~1.9× faster MoE inference via fused MoE ops (search snippet). — [llama.cpp Genoa/Turin discussion #11733](https://github.com/ggml-org/llama.cpp/discussions/11733); [gist](https://gist.github.com/DocShotgun/a02a4c0c0a57e43ff4f038b46ca66ae0)
- **Genoa bandwidth:**
  - EPYC 9354: 12-channel DDR5-4800, 460.8 GB/s theoretical per socket. — [WikiChip EPYC 9354](https://en.wikichip.org/wiki/amd/epyc/9354)
  - Each CCD reaches the I/O die through its own GMI link; a forum figure is ~64 GB/s per CCD (unverified). — [Level1Techs EPYC bandwidth thread](https://forum.level1techs.com/t/amd-epyc-memory-bandwidth-issues/240389); [Lenovo xGMI doc](https://lenovopress.lenovo.com/lp1852-configuring-amd-xgmi-links-on-thinksystem-sr665-v3)
  - For comparison, Zen 5 9355P wide-GMI: 99.8 GB/s per CCD (a different generation). — [Chips and Cheese 9355P](https://chipsandcheese.com/p/amds-epyc-9355p-inside-a-32-core)
  - "Turin clearly wins over Genoa in terms of the ability to use available memory bandwidth" (search snippet). — [llama.cpp discussion #11733](https://github.com/ggml-org/llama.cpp/discussions/11733)
  - A single 12-channel EPYC 9654 ran DeepSeek 671B Q8 at 6.2 tok/s. — [llama.cpp discussion #11765](https://github.com/ggml-org/llama.cpp/discussions/11765) (search snippet)
- **ktransformers** v0.6.4–v0.7.2 adds Ampere support (BF16 attention fallback, FP8 MoE Marlin) through `sglang-kt`. — [ktransformers v0.6.4](https://github.com/kvcache-ai/ktransformers/releases/tag/v0.6.4)

### Inferences (arithmetic shown)
- **The VM's memory bandwidth is the unknown.** The EPYC 9354 has 32 cores in 8 CCDs (256 MB L3 = 8 × 32 MB).
  - A 16-vCPU VM probably spans ~4 CCDs, if pinned. At ~64 GB/s per CCD that is ≤~256 GB/s even if all 12 channels serve the VM, and other VMs share them.
  - Realistic llama.cpp attainable bandwidth is ~50–70% of that, i.e. ~100–180 GB/s.
  - **Measure it with STREAM or `mlc` inside the VM before deciding.** (Correction to one search snippet: it treated the 9354 as having 4 CCDs. The 256 MB L3 implies 8.)
- **gpt-oss-120b decode roofline** with experts in RAM:
  - Active expert bytes per token ≈ 36 layers × 4 experts × (3 × 2880 × 2880 ≈ 24.9M params) × 4.25 bits / 8 ≈ 1.9 GB.
  - At 100–180 GB/s that is 50–95 tok/s theoretical. Measured systems reach far less (16 tok/s on a 2-socket 9654 CPU-only; 8–15 tok/s hybrid on consumer hosts), due to compute and NUMA overheads.
  - **Expect ~8–20 tok/s single-stream** on this VM. 16 vCPUs of AVX-512 (no AMX) also limits CPU expert compute.
- **GLM-4.5-Air** (12B active, of which the GPU holds attention/shared weights): routed-expert bytes per token are roughly 2–3× gpt-oss-120b's. **Expect ~4–10 tok/s.**
  - Q4 GGUF is 67.7–73 GB, which fits in RAM.
- **Qwen3-Next-80B-A3B** (3B active, 512 experts): bytes per token are similar to or lower than gpt-oss-120b, but llama.cpp support for its hybrid linear attention and its speed are unverified here.
- **Qwen3-235B-A22B** at UD-Q2_K_XL (88.8 GB) only fits with nothing else in RAM. 22B active → roughly ~2–5 tok/s. Not viable.
- **Throughput feasibility** (gpt-oss-120b hybrid, 5,000 calls/day):
  - Prefill: 5,000 × ~2K uncached tokens (with llama.cpp slot prompt reuse) / ~300 tok/s ≈ 9.3 h/day. Without reuse, 4.5K tokens each ≈ 21 h/day.
  - Decode: 5,000 × 800 / ~15 tok/s (little batching gain) ≈ 74 h/day.
  - **About 10× short. The hybrid path supports roughly a few hundred calls/day.**
  - The hybrid path would also take most of the A30's free VRAM and add PCIe traffic during prefill.
- **vLLM `--cpu-offload-gb`** streams offloaded weights over PCIe on every forward pass. PCIe Gen4 x16 gives ~25 GB/s practical, so 40–50 GB offloaded costs ~2 s per step. **Unusable for this workload** (mechanism-based inference, not measured here).
- **ktransformers** is the most promising engine for higher batched CPU-MoE throughput, but its big published speedups rely on Intel AMX, which this AMD VM lacks (my knowledge, not verified this session).

### Gaps
- No measured llama.cpp, ik_llama.cpp or ktransformers numbers on a 16-vCPU Genoa VM slice.
- No measured gpt-oss-120b, GLM-4.5-Air or Qwen3-Next hybrid numbers with an A30 or any Ampere datacenter GPU.
- No llama.cpp `-np` aggregate decode numbers for hybrid MoE.
- The VM's real memory bandwidth and NUMA layout are unknown.

---

## 7. Tier 3 hardware for gpt-oss-120b / ~100B MoE (brief)

### Takeaway
gpt-oss-120b's MXFP4 weights are 65 GB. It needs **one ≥80 GB GPU** (A100/H100 80GB, RTX PRO 6000 Blackwell 96GB). A second A30 (2 × 24 = 48 GB) or an L40S (48 GB) cannot hold it.

**The RTX PRO 6000 (96 GB) is the measured standout:** gpt-oss-120b decodes at ~196 tok/s single-stream with ~5.5K tok/s prefill in llama.cpp, and it has native FP4.

### Cited Findings
- **gpt-oss-120b on RTX PRO 6000, llama.cpp:**

| Card | pp2048 | pp32768 | tg128 |
|---|---|---|---|
| RTX PRO 6000 (96 GB) | 5,518 tok/s | 4,503 tok/s | 196 tok/s |
| RTX PRO 6000 Max-Q | 4,494 tok/s | — | 171 tok/s |

— [llama.cpp discussion #15396](https://github.com/ggml-org/llama.cpp/discussions/15396)
- **A100 80GB:** gpt-oss-120b "will fit on a single A100 (80GB)". — [vLLM GPT-OSS recipe](https://docs.vllm.ai/projects/recipes/en/latest/OpenAI/GPT-OSS.html)
- **Checkpoint sizes:** gpt-oss-120b 65.25 GB; GLM-4.5-Air-FP8 112.6 GB, GGUF Q4 67.7–73 GB. — [HF gpt-oss-120b](https://huggingface.co/openai/gpt-oss-120b); [HF GLM-4.5-Air-GGUF](https://huggingface.co/unsloth/GLM-4.5-Air-GGUF)
- **A30 physical:** dual-slot FHFL, 165 W; an NVLink bridge joins two A30s. — [NVIDIA A30](https://www.nvidia.com/en-us/data-center/products/a30-gpu/)

### Inferences
- **A second A30** (48 GB total with TP2, or a dedicated 24 GB LLM card) cannot host gpt-oss-120b. It *would* fully isolate an 8–32B LLM from the reranker and double the budget for gpt-oss-20b, Qwen3-30B-A3B or 32B AWQ. It is the lowest-friction upgrade: same driver stack, 165 W, dual-slot.
- **L40S 48 GB** (Ada, native FP8) fits ~30B-class models at FP8 with ample KV, but not gpt-oss-120b.
- **For GLM-4.5-Air,** a 96 GB card is needed at 4-bit.

### Gaps
- I collected no prices, server power/slot compatibility details, or vLLM batch-throughput numbers for RTX PRO 6000, L40S or H100 in this session. A cost table needs another source.

---

## 8. Operational notes: Docker images, CUDA 13 / driver 595, download sizes, startup

### Takeaway
**vLLM's default images are now CUDA 13.0,** with `-cu129` variants. Driver 595 (CUDA 13.2) runs them natively.

**Upgrading from the server's vLLM 0.21.0 to ≥0.30 crosses several breaking changes**, notably:
- GPTQ act-order removal
- deprecation of `python -m vllm.entrypoints.openai.api_server`
- torch bumps

Downloads run from 6 GB (8B AWQ) to 14 GB (gpt-oss-20b) and 65 GB (gpt-oss-120b). Startup is minutes, dominated by weight load, Marlin repacking and CUDA-graph capture.

### Cited Findings
- **vLLM v0.32.0 images:** `vllm/vllm-openai:v0.32.0` is "CUDA 13.0 (Default)". Other images: `v0.32.0-cu129`, `v0.32.0-ubuntu2404` and `v0.32.0-cu129-ubuntu2404`. The PyPI wheel is also CUDA 13.0. — [vLLM v0.32.0 release](https://github.com/vllm-project/vllm/releases/tag/v0.32.0)
- **CUDA 13 history:** the CUDA 13 default began with v0.20.0, which also moved to torch 2.11, described as a breaking change (secondary source). ROCm builds were on torch 2.13 / Triton 3.8 by v0.31.0. — [search: vLLM 0.20 notes mirror](https://site-one-liart-13.vercel.app/en/2026-04-27/vllm-0-20-deepseek-v4); [vLLM v0.31.0](https://github.com/vllm-project/vllm/releases/tag/v0.31.0)
- **vLLM v0.29.0 changes:** `python -m vllm.entrypoints.openai.api_server` is deprecated in favour of `vllm serve`; `VLLM_TEST_FORCE_FP8_MARLIN` was removed in favour of `--linear-backend` / `--moe-backend`. — [vLLM v0.29.0](https://github.com/vllm-project/vllm/releases/tag/v0.29.0)
- **vLLM v0.30.0:** GPTQ `g_idx` support was removed. — [vLLM v0.30.0](https://github.com/vllm-project/vllm/releases/tag/v0.30.0)
- **Startup aids:**
  - vLLM v0.26.0 added "opt-in persistence and reuse of the memory-profiling result across boots" and lower memory for capturing large CUDA graphs. — [vLLM v0.26.0](https://github.com/vllm-project/vllm/releases/tag/v0.26.0)
  - SGLang v0.5.17: an opt-in weight-view copy cut GPT-OSS-20B BF16 load from 545 s to 70 s. — [SGLang v0.5.17](https://github.com/sgl-project/sglang/releases/tag/v0.5.17)
- **Older-image warning:** the E2E A30 test used driver ~550 / CUDA 12.x. Triton/TRT-LLM failed on A30 with a version mismatch. — [E2E Networks](https://www.e2enetworks.com/blog/NVIDIA-a30-vs-v100-for-llM-inference-vllm-tgi-tensorrt-llm-benchmark-7B-70B-Models)
- **Download sizes:** see section 3 (HF API). — [HF gpt-oss-20b](https://huggingface.co/openai/gpt-oss-20b)

### Inferences
- **Pin `vllm/vllm-openai:v0.32.0`.** CUDA 13.0 user-space on a 13.2-capable driver is supported by CUDA's forward compatibility within a major version.
- **Upgrade the existing embedding and reranker containers separately.** They can stay on 0.21.0. Running two vLLM versions side by side is fine because each container brings its own CUDA runtime.
- **For llama.cpp,** use the official `ghcr.io/ggml-org/llama.cpp:server-cuda` image. I did not verify its CUDA version, but CUDA 12.x or 13.x images both run on driver 595.
- **Expected cold start for vLLM gpt-oss-20b on an A30:**
  - ~14 GB read from local NVMe: tens of seconds
  - Marlin MXFP4 repack + torch.compile + CUDA graph capture: ~1–3 min on first boot; faster with the compile cache volume-mounted (`~/.cache/vllm`)
  - These figures are estimates, not measured.
- **Mount the HF cache** as a volume shared with the existing services.

### Gaps
- No measured vLLM v0.32 startup time on an A30.
- I did not verify the llama.cpp CUDA image tag or its CUDA version.
- I did not check whether vLLM v0.32 drops any Python/torch compatibility that matters for the host. Everything runs in Docker, so this is low risk.
