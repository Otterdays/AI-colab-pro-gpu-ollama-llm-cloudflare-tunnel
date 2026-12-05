# Prospective Models Catalog — Colab Pro Local LLM

**Last Updated:** 2026-12-04  
**Budget Baseline:** **200 Colab Pro Compute Units** (included with Google AI Pro)

This catalog tracks our top open-weight models (~9B–40B) for coding, agentic workflows, and long context (up to 256K–1M), with release dates, benchmarks, quantization sizes, and expected fit/speeds across **every accelerator available on our Colab Pro account**.

---

## 1. Colab Pro Accelerators Reference (200 Compute Units)

| Accelerator | Memory | Bandwidth | Peak BF16 | Est. Burn Rate | Est. Total Time (200 units) | Best Runtime Stack |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **NVIDIA T4** *(verified live)* | **15,360 MiB** VRAM (+ ~51 GB RAM) | 320 GB/s | ~65 TFLOPs | **~2.17 / hr** | **~92 hrs** | Ollama / `llama.cpp` |
| **NVIDIA L4** *(verified live)* | **22.5 GB VRAM** (+ 53 GB RAM, 235.7 GB Disk) | 300 GB/s | ~121 TFLOPs | **~2.73 / hr** | **~73 hrs** | Ollama / `llama.cpp` |
| **NVIDIA A100** | 40 GB or 80 GB HBM2e (+ 84 GB RAM) | 1,555 – 2,039 GB/s | ~312 TFLOPs | ~10.5 – 15.0 / hr | **~13 – 19 hrs** | Ollama / `llama.cpp` / `vLLM` |
| **NVIDIA G4** (RTX PRO 6000 Blackwell) | High-VRAM (~96 GB class) | ~1,800 GB/s | Native FP4/FP8 | Higher tier* | **~12 – 25 hrs** *(est.)* | `vLLM` / `SGLang` (native FP4/FP8) / `llama.cpp` |
| **TPU v5e-1** | 16 GB HBM | 819 GB/s | 197 TFLOPs | ~2.92 / hr | **~68 hrs** | `vllm-tpu` / JAX *(no Ollama/GGUF)* |
| **TPU v6e-1** (Trillium) | **32 GB HBM** | **1,638 GB/s** | **918 TFLOPs** | ~4.08 / hr | **~49 hrs** | `vllm-tpu` / JAX *(no Ollama/GGUF)* |

*\*Exact burn rates fluctuate dynamically; check **Runtime → View resources** upon connect. `H100 GPU` is locked on Colab Pro (requires Google AI Ultra).*

---

## 2. Model Overview Matrix

| Model | Release Date | License | Params (Total / Active) | Architecture & KV Cache | Native Context | Sizes (BF16 / FP8-FP4 / 4-bit GGUF) | Key Metrics / Benchmarks |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| [**`caveman-so/caveling-2-mini`**](https://huggingface.co/caveman-so/caveling-2-mini) *(Current main — verified)* | Late Nov 2026 | Apache-2.0 | **26.4B / 3.4B** (5.4B eff. across 3× loop) | Attention-only fine-tune of Inkling-2-Mini (4 global + 20 1K sliding → **~7 KB/tok @ q8_0**; ~40% fewer reasoning tokens) | **1M** (1,048,576) | `20.2 GB` safetensors · `18.4 GB` `Q4_K_M` · `18.2 GB` `NVFP4` · `11.6 GB` `IQ3_S` | Matches Inkling-2-Mini accuracy with ~40% fewer thinking tokens; **110K needle pass** on T4 (`122,880` ctx 100% GPU); LoopCD coding boost in safetensors |
| [**`thinkingmachines/Inkling-2-Mini`**](https://huggingface.co/thinkingmachines/Inkling-2-Mini) *(Deployed & verified)* | Nov 20, 2026 | Apache-2.0 | **26.4B / 3.4B** (5.4B eff. across 3× loop) | Multimodal Looped MoE (middle 12 layers ×3; sliding-window 1024 + global) | **1M** (1,048,576) | ~20.2 GB native NVFP4+MXFP8 · `19.0 GB` Ollama `IQ4_NL` · `17.6 GB` Unsloth `UD-Q4_K_XL` · `13–15 GB` 3-bit | **79.2% SWE-bench Verified**, **77.9% SWE-bench Pro v2**, **71.6% Terminal-Bench 2.1**, **77.9% Vibe Code Bench**, **84.5% ARC-AGI v1** |
| [**`RecursiveSI/flint-v1.1`**](https://huggingface.co/RecursiveSI/flint-v1.1) | **Dec 2, 2026** | Apache-2.0 | **39.8B / ~2.5B** | Hybrid MoE (35 sliding-window 513 + 14 full-attn layers; 256 experts) | **256K** (262,144) | `79.6 GB` BF16 · `22.9 GB` NVFP4 · `~18–20 GB` 4-bit GGUF | **91.5% SWE-bench Pro v2**, **76.6% SWE-bench Verified**, **64.5% Terminal-Bench 2.1**, **96.2% IFEval**, ≤0.4% tool-call errors (4-bit retains 90.8%) |
| [**`KRAFTON/Raon-1-mini`**](https://huggingface.co/KRAFTON/Raon-1-mini) | Nov 24–25, 2026 | Apache-2.0 | **28.8B / 4.3B** | Hybrid MoE (18 Delta linear + **7 Gated MLA** layers → **~2.0 GB KV @ 256K!**) | **256K** (262,144) | `32.7 GB` MXFP8 · `17.6 GB` NVFP4 · Official GGUF: `16.2 GB` `IQ4_XS` / `19.7 GB` `Q4_K_M` / `22.2 GB` `Q5_K_M` / `30.7 GB` `Q8_0` | **96.7 AIME 2026**, **86.0 GPQA Diamond**, 6 `reasoning_effort` levels, agentic tool calling + 733 MB DFlash2 draft model |
| [**`Qwen/Qwen4-35B-A3B`**](https://huggingface.co/Qwen) | Late 2026 | Apache-2.0 | **35B / ~3.8B** (+ 20.5B Engram table) | Multimodal Hybrid MoE (Gated DeltaNet linear + Sparse Attn + Engram n-gram table) | **1M** (1,048,576) | `~111 GB` BF16 · `~55–60 GB` FP8 · `~21–22 GB` Q4 GGUF (with `--lazy-mode auto` Engram offload) | Native text/image/video, MTP speculative decoding (+22% tok/s), long-context specialist |
| [**`soketlabs/EKA-1`**](https://huggingface.co/soketlabs/EKA-1) | **Dec 1, 2026** | Apache-2.0 | **26.3B / 3.6B** | RASLNet Hybrid MoE (23 Mamba-2 + 23 Latent MoE + **6 MLA** layers + 1 MTP) | **64K** (65,536) | `52.6 GB` BF16 · `~26–28 GB` INT8 · `~14–16 GB` 4-bit GGUF | **95.1% HumanEval**, **89.6% HumanEval+**, **89.9% MBPP**, **92.0% GSM8K**, **92.2% MATH500** |
| [**`Gemma 4 26B-A4B`**](https://huggingface.co/google) | 2026 | Gemma License | **26B / 4B** | Hybrid MoE (sliding-window + unified-KV global attention, p-RoPE) | **256K** (262,144) | `~52 GB` BF16 · `~26 GB` FP8 · `~14–16 GB` 4-bit | Officially validated by Google on **TPU `v6e-1`** (`vllm-tpu` / TorchTPU); tiny 256K KV cache |
| [**`Qwen/Qwen3.5-9B`**](https://huggingface.co/Qwen) | 2026 | Apache-2.0 | **9B / 9B** (Dense) | Hybrid (24 Gated DeltaNet linear + **8 full-attn** layers) | **256K** (262,144) | `~18 GB` BF16 · `~9.5 GB` FP8 · `~5.5 GB` Q4 GGUF | Ultra-low KV cache at 256K; strong compact coding/reasoning baseline |
| [**`IFM/K2-Horizon-32B`**](https://huggingface.co/IFM/K2-Horizon-32B) | Nov 22, 2026 | Apache-2.0 | **32B / 32B** (Dense) | Standard Dense Decoder Transformer (fully open training data & code) | **512K** (524,288) | `69.6 GB` BF16 · `~35 GB` FP8 · `~18–19 GB` 4-bit GGUF | **62.6% Terminal-Bench 2.1**, **82.8% GPQA Diamond**, **68.0% AA-LCR**, **37.9% SciCode** |
| [**`openbmb/MiniCPM5-15B-A2.5B`**](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B) | Late Nov / Early Dec 2026 | Apache-2.0 / OpenBMB | **15B / ~2.5B–2.8B** | Sparse MoE built for on-device coding agents (Claude Code / Codex harnesses) | **512K** (524,288) | `~30 GB` BF16 · `~15 GB` FP8 · `~8–9 GB` 4-bit GGUF | Punches above 30B-class MoEs on local agent planning, coding, tool use & long context |
| [**`IFM/K2-Horizon-MoVA-36B-A4B`**](https://huggingface.co/IFM/K2-Horizon-MoVA-36B-A4B) | Late Nov 2026 | Apache-2.0 | **36B / 4B** | Sparse MoE with **Mixture-of-Values Attention (MoVA)** | **512K** (524,288) | `~72 GB` BF16 · `~36 GB` FP8 · `~19–21 GB` 4-bit GGUF | **58.6% Terminal-Bench 2.1**, **38.9% SciCode**, **80.8% GPQA Diamond**, **26.8 tau3-Banking** |
| **Sber `GigaChat 4 37B-A4B`** | Nov 26, 2026 | Non-commercial (individual) | **37B / 4.3B** | Hybrid MoE (compact sibling of GigaChat 4 708B-A41B) | **1M** (1,048,576) | `~74 GB` BF16 · `~37 GB` FP8 · `~19–21 GB` 4-bit GGUF | Native 1M context hybrid MoE for personal/non-commercial dev |
| **Mistral `Ministral-3-14B` (2512 rev.)** | Nov 24, 2026 *(refreshed)* | Apache-2.0 | **14B / 14B** (13.5B LM + 0.4B vision) | Dense multimodal Transformer (Instruct / Reasoning variants) | **256K** (262,144) | `~28 GB` BF16 · `~14 GB` FP8 · `~8–9 GB` 4-bit GGUF | Native Mistral architecture = **first-class `vllm-tpu` support**; strong compact 256K reasoning + vision |
| [**`inclusionAI/Ling-3.2-air`**](https://huggingface.co/inclusionAI/Ling-3.2-air) | Late Nov 2026 | Open-weight | **124B / 5.5B** | Hybrid-Linear MoE | **262K** (1M YaRN) | `~248 GB` BF16 · `~124 GB` FP8 · `~62–68 GB` 4-bit | High-VRAM stretch pick for **G4 (96 GB)** / **A100 80 GB** — 5.5B active = super fast decode w/ 250K+ ctx |

---

## 3. Expected Decode Speeds & Fit Across All Colab Pro Accelerators

*Numbers below are single-user decode speeds (`tok/s`) at short-to-moderate context using best-fit quantization for each chip. Bold entries marked **(verified)** were measured directly on our Colab Pro account.*

| Model | T4 (16 GB) | L4 (22.5 GB) | A100 (40 / 80 GB) | G4 (Blackwell ~96 GB) | TPU `v5e-1` (16 GB) | TPU `v6e-1` (32 GB) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`caveling-2-mini`** (26.4B / 5.4B eff.) | **31 tok/s short / 15 tok/s @ 110K (verified)** *(`IQ3_S` 11.6 GB, 122K ctx 100% GPU; prompt eval ~175 tok/s)* | **~42–55 tok/s** *(`Q4_K_M` 18.4 GB or `IQ3_S` w/ 256K+ ctx)* | **~150–240 tok/s** *(Q4/Q8 or safetensors + LoopCD)* | **~200–300+ tok/s** *(native `NVFP4` 18.2 GB or safetensors + LoopCD)* | Tight / poor TPU support | Needs re-quant; ~150–250 tok/s if ported |
| **`Inkling-2-Mini`** (26.4B / 5.4B eff.) | **~30–40 tok/s** *(3-bit all-VRAM; or Q4 w/ RAM spill)* | **42.24 tok/s (verified)** *(Ollama `IQ4_NL`, 19.4 GB, 100% GPU)* | **~150–240 tok/s** *(8-bit / lossless)* | **~200–300+ tok/s** *(native NVFP4+MXFP8 via vLLM)* | Tight / poor TPU support | Needs re-quant from NVFP4; ~150–250 tok/s if ported |
| **`flint-v1.1`** (39.8B / 2.5B active) | Too tight (~20 GB Q4 spills to RAM → ~15–35 tok/s) | **~80–130 tok/s** *(4-bit GGUF ~18–20 GB, tight KV)* | **~220–350+ tok/s** *(4-bit / FP8 on 80 GB)* | **~250–400+ tok/s** *(official `flint-v1.1-nvfp4` 22.9 GB!)* | Does not fit (16 GB) | **Not supported** *(2026-12-05: vLLM Flint code requires CUDA FlashInfer; needs a TPU port)* |
| **`Raon-1-mini`** (28.8B / 4.3B active) | **~45–75 tok/s** *(`IQ4_XS` 16.2 GB w/ tiny RAM spill)* | **~60–95 tok/s** *(`Q4_K_M` 19.7 GB or `IQ4_XS` 16.2 GB + **full 256K KV in 2 GB!**)* | **~180–280 tok/s** *(MXFP8 32.7 GB or `Q8_0` 30.7 GB)* | **~220–350+ tok/s** *(MXFP8 / NVFP4 + DFlash2)* | Tight (16 GB) | **~160–260 tok/s** *(4-bit/INT8 in 32 GB HBM)* |
| **`Qwen4-35B-A3B`** (35B / 3.8B active) | **~35–75 tok/s** *(High-RAM + Q4 + lazy Engram)* | **~75–120 tok/s** *(Q4 + `--lazy-mode auto` + MTP)* | **~150–250+ tok/s** *(Q6/Q8 or FP8 on 80 GB)* | **~180–300+ tok/s** *(official FP8 via `vLLM`/`SGLang`)* | Does not fit | Engram table complicates TPU single-chip fit |
| **`EKA-1`** (26.3B / 3.6B active) | **~50–85 tok/s** *(4-bit ~14–16 GB, full 64K)* | **~70–110 tok/s** *(4-bit ~14–16 GB, full 64K)* | **~180–280 tok/s** *(INT8 / BF16 on 80 GB)* | **~200–320+ tok/s** *(BF16/FP8)* | Tight (16 GB) | **~170–260 tok/s** *(INT4/INT8)* |
| **`Gemma 4 26B-A4B`** (26B / 4B active) | **~45–75 tok/s** *(4-bit ~15 GB)* | **~65–100 tok/s** *(4-bit ~15 GB, 256K)* | **~180–280 tok/s** *(FP8 ~26 GB, 256K)* | **~220–340+ tok/s** *(FP8, 256K)* | Tight (16 GB) | **~180–300+ tok/s** *(Best official `vllm-tpu` 256K pick!)* |
| **`Qwen3.5-9B`** (9B dense hybrid) | **~40–60 tok/s** *(Q4 ~5.5 GB, huge ctx)* | **~45–65 tok/s** *(Q4/Q8, full 256K)* | **~120–160 tok/s** *(BF16/FP8, full 256K)* | **~150–200 tok/s** *(FP8, full 256K)* | **~60–90 tok/s** *(FP8 ~9.5 GB)* | **~100–130 tok/s** *(FP8 ~9.5 GB; **70–100 tok/s @ 200K!**)* |
| **`K2-Horizon-32B`** (32B dense) | Does not fit cleanly | **~12–18 tok/s** *(4-bit ~18 GB, short ctx only)* | **~45–65 tok/s** *(4-bit/FP8)* | **~55–80 tok/s** *(FP8)* | Does not fit | **~45–65 tok/s** *(4-bit, slower KV scaling)* |
| **`MiniCPM5-15B-A2.5B`** (15B / 2.5B MoE) | **~75–115 tok/s** *(4-bit ~9 GB, huge ctx)* | **~85–130 tok/s** *(4-bit ~9 GB / Q8 ~16 GB, 250K+)* | **~220–350+ tok/s** *(BF16/FP8)* | **~250–400+ tok/s** *(BF16/FP8)* | **~120–180 tok/s** *(4-bit/FP8 tight)* | **~220–340+ tok/s** *(FP8 ~15 GB → massive 250K+ headroom!)* |
| **`K2-Horizon-MoVA-36B-A4B`** (36B / 4B MoE) | Too tight (~20 GB Q4 spills) | **~55–90 tok/s** *(4-bit ~19–20 GB, moderate ctx)* | **~180–280 tok/s** *(FP8 on 80 GB / 4-bit on 40 GB)* | **~220–340+ tok/s** *(FP8 ~36 GB, full 512K!)* | Does not fit | **~160–260 tok/s** *(4-bit ~20 GB if MoVA supported)* |
| **`GigaChat 4 37B-A4B`** (37B / 4.3B MoE) | Too tight (~20 GB Q4 spills) | **~55–85 tok/s** *(4-bit ~19–21 GB)* | **~170–260 tok/s** *(FP8 on 80 GB / 4-bit on 40 GB)* | **~200–320+ tok/s** *(FP8 ~37 GB, huge ctx)* | Does not fit | **~150–250 tok/s** *(4-bit if arch supported)* |
| **`Ministral-3-14B`** (14B dense, 2512) | **~28–40 tok/s** *(4-bit ~8.5 GB)* | **~30–45 tok/s** *(4-bit ~8.5 GB / Q8 ~15 GB)* | **~95–130 tok/s** *(BF16/FP8)* | **~110–150 tok/s** *(FP8)* | **~45–65 tok/s** *(4-bit)* | **~80–115 tok/s** *(FP8 ~14 GB — native `vllm-tpu`, test 150K–250K KV)* |
| **`Ling-3.2-air`** (124B / 5.5B Hybrid MoE) | Does not fit | Does not fit | **~140–220 tok/s** *(A100 80 GB only, 4-bit ~65 GB)* | **~160–250+ tok/s** *(G4 96 GB, 4-bit ~65 GB + 250K ctx!)* | Does not fit | Does not fit (1 chip) |

---

## 4. Google TPU (`v6e-1` / `v5e-1`) Playbook — Maximum Performance per Credit

For long-context coding (200K–256K tokens), **TPU `v6e-1` (Trillium)** is arguably the smartest way to spend 200 Colab Pro Compute Units:
* **Why `v6e-1` beats GPUs on value:** At **~4.08 units/hr (~49 hrs)**, you get **32 GB HBM**, **1,638 GB/s bandwidth** (~5.5× L4, matching A100 40 GB at ~1/3 the credit cost), and **918 TFLOPs BF16 / 1,836 TOPs INT8** (~7.5× L4, ~14× T4).
* **The Game-Changer — Prefill Speed:** On a T4, reading a fresh 100K-token repo takes **~10 minutes** (~175 tok/s). On a `v6e-1`, ingesting a **200K-token codebase takes seconds**!
* **Serving Stack Requirement:** Ollama, `llama.cpp`, GGUFs, and NVIDIA-only NVFP4 checkpoints **do not run on TPUs**. Use **`vllm-tpu`** (vLLM TorchTPU / JAX backend) or **JetStream** with standard Hugging Face **BF16 / FP8 / INT8** safetensors. Expect a one-time **1–3 min XLA graph compilation warmup** on startup; after that, inference is instant.

### Models That Specifically Excel on `v6e-1` (32 GB HBM)

| Model | Best TPU Format | Weight Footprint | 200K–256K KV Fit in 32 GB HBM | Est. Speed on `v6e-1` (Short / 200K Ctx) | Why It Excels on TPU |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`Gemma 4 26B-A4B`** *(MoE, 4B active)* | FP8 / INT4 (`vllm-tpu`) | ~14–26 GB | **Excellent** (sliding-window + unified-KV global attn) | **~180–300+ / ~100–180 tok/s** | Officially tested & optimized by Google on `v6e-1` TorchTPU; 256K native context, 4B active = blazing decode |
| **`Gemma 4 12B`** *(Dense)* | FP8 (`vllm-tpu`) | ~12 GB | **Excellent** (~19 GB free for KV cache) | **~80–110 / ~60–85 tok/s** | First-class Google `v6e-1` support; clean single-chip FP8 fit with huge 256K headroom |
| **`Qwen/Qwen3.5-9B`** *(Hybrid Dense)* | FP8 or BF16 (`vllm-tpu`) | ~9.5 GB (FP8) / ~18 GB (BF16) | **Excellent** (24 Gated DeltaNet linear + only 8 full-attn layers) | **~100–130 / ~70–100 tok/s** (FP8) | 75% linear-state layers mean 256K context barely touches HBM; strong compact coding/reasoning |
| **`KRAFTON/Raon-1-mini`** *(28.8B / 4.3B MoE)* | INT4 / INT8 (`vllm-tpu` if arch supported) | ~16–26 GB | **Excellent** (only 7 MLA layers → ~2 GB KV @ 256K) | **~160–260 tok/s** *(est.)* | Tiny 2 GB 256K KV cache + SparseCores on `v6e-1` help MoE routing (verify `vllm-tpu` arch support first) |
| **`Qwen3-Coder-30B-A3B`** *(30B / 3B MoE)* | INT4 / W4A16 only | ~16–18 GB | **Tight** (FP8 ~30 GB is too big for 256K KV on 1 chip) | **~180–280 tok/s** *(if 4-bit supported)* | Strong pure-coding 256K MoE, but 4-bit MoE kernels on `vllm-tpu` are more finicky than Gemma 4 / Qwen3.5 |

*Note on **`v5e-1` (16 GB HBM, ~2.92 units/hr)**: Only realistic for smaller FP8/INT4 models like **`Qwen3.5-9B` (FP8 ~9.5 GB)** or **Gemma 4 E4B**; for anything ~12B–26B with 200K+ context, pay the small extra ~1.16 units/hr for **`v6e-1`** (2× HBM, 2× bandwidth, 4.7× compute).*

---

## 5. Testable Shortlist — 150K–300K Context (250K Sweet Spot)

Exact Hugging Face repo IDs ready to benchmark in order of reliability for **~250K context**:

### Track A: TPU `v6e-1` (32 GB HBM, ~4.08 units/hr, `vllm-tpu`)
*Note: BF16 26B–31B models exceed 32 GB HBM on a single `v6e-1` chip — use **FP8** (or smaller hybrid models) so 250K KV cache fits cleanly.*

| Priority | Exact Hugging Face Repo ID | Format / Size | Target Ctx on `v6e-1` | Why Test This First |
| :--- | :--- | :--- | :--- | :--- |
| **1** | `Hyper-AI/Qwen3.5-9B-fp8` *(or `Qwen/Qwen3.5-9B` BF16)* | FP8 ~9.5 GB *(BF16 ~18 GB)* | **250K–262K** | **Safest 250K fit on 1× `v6e-1`** — 24 Gated DeltaNet linear + only 8 full-attn layers, ~100–130 tok/s short / ~70–100 tok/s @ 200K+ |
| **2** | `google/gemma-4-12B` *(FP8)* | FP8 ~12 GB | **250K–256K** | First-class Google `v6e-1` TorchTPU support; ~19 GB free HBM for sliding-window + unified-KV cache |
| **3** | `RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic` *(base: `google/gemma-4-26B-A4B-it`)* | FP8 ~26 GB | **150K–250K** *(test w/ FP8 KV)* | Highest quality officially validated on `vllm-tpu` (4B active MoE → ~180–300 tok/s); tight ~5 GB KV budget on 1 chip, so probe max ctx |
| **4** | `openbmb/MiniCPM5-15B-A2.5B` *(FP8 / BF16)* | FP8 ~15 GB *(BF16 ~30 GB)* | **250K–512K** *(FP8)* | **Nov/Dec 2026** 2.5B-active coding-agent MoE; ~15 GB FP8 leaves ~16 GB HBM for 250K+ KV at ~220–340+ tok/s |
| **5** | `mistralai/Ministral-3-14B-Instruct-2512` *(FP8)* | FP8 ~14 GB | **150K–250K** *(w/ FP8 KV)* | **Nov 24, 2026** refresh; native Mistral arch = rock-solid `vllm-tpu` support |

### Track B: NVIDIA GPUs (`L4` @ 2.73/hr, `A100`, `G4` Blackwell — Ollama / `llama.cpp` / `vLLM`)

| Priority | Exact Hugging Face Repo ID | Format / Size | Target Ctx & Best GPU | Why Test This |
| :--- | :--- | :--- | :--- | :--- |
| **1** | `KRAFTON/Raon-1-mini-gguf` (`IQ4_XS` / `Q4_K_M`) | 16.2 GB / 19.7 GB | **250K–256K on L4** *(or `MXFP8` 32.7 GB on A100/G4)* | Only **~2.0 GB KV cache for a full 256K context** (7 MLA + 18 Delta linear layers); Apache-2.0, 4.3B active |
| **2** | `caveman-so/caveling-2-mini-GGUF` (`Q4_K_M` / `NVFP4` / `IQ3_S`) | 18.4 / 18.2 / 11.6 GB | **250K on L4 (`IQ3_S`) or G4/A100 (`NVFP4`/`Q4_K_M`)** | Already proven in this repo (~7 KB/tok @ `q8_0` KV ≈ **1.75 GB for 250K!**); ~40% fewer thinking tokens than Inkling-2-Mini |
| **3** | `RecursiveSI/flint-v1.1-nvfp4` *(or 4-bit GGUF from `RecursiveSI/flint-v1.1`)* | 22.9 GB NVFP4 / ~18–20 GB GGUF | **250K–256K on G4 / A100** *(~150K–200K on L4 GGUF)* | **Dec 2, 2026** coding-agent leader (**91.5% SWE-bench Pro v2**), 2.5B active, 35/49 sliding-window layers |
| **4** | `Qwen/Qwen4-35B-A3B` | Q4 GGUF ~21 GB / FP8 ~55 GB | **250K+ on A100-80 / G4** *(L4 via `--lazy-mode auto`)* | 1M native context, 3.8B active, multimodal + MTP speculative decoding |
| **5** | `IFM/K2-Horizon-MoVA-36B-A4B` *(or `GigaChat 4 37B-A4B`)* | 4-bit ~19–21 GB / FP8 ~36 GB | **250K+ on G4 / A100-80** *(moderate ctx on L4 4-bit)* | **Late Nov 2026** 512K–1M MoEs (~4B active); `MoVA` scores **58.6 Terminal-Bench 2.1 / 80.8 GPQA Diamond** |
| **6** | `inclusionAI/Ling-3.2-air` *(G4 96 GB / A100-80 stretch)* | 4-bit ~65 GB | **250K–1M on G4 (96 GB)** | **Late Nov 2026** 124B / 5.5B active Hybrid-Linear MoE — huge brain, tiny active compute |

---

## 6. Recently Updated Models Sweep (Nov 4 – Dec 4, 2026)

8 additional **Apache-2.0** models verified directly on Hugging Face (`sort=modified` + Inference/App filters) that were updated/refreshed in the last 30 days and natively target **256K–512K context**:

| Model | Last Updated | Params (Total / Active) | Architecture & KV Cache | Native Context | Formats / Sizes | Key Benchmarks | Best Colab Pro Fit & Est. Speed |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| [**`RadixArk/DaisyRose-27B`**](https://huggingface.co/RadixArk/DaisyRose-27B) | **Nov 19, 2026** | **27B** dense (28B w/ vision) | Pure-RL on Qwen3.8-27B (48 DeltaNet + **16 GQA-4** layers) | **256K** | `52 GB` BF16 · `29 GB` FP8 · `23 GB` NVFP4 · GGUF + DSpark drafter | **94.7% SWE-bench Pro v2**, **75.5% Terminal-Bench 2.1**, **90.7% GPQA Diamond**, **82.4% IFBench** | **G4 / A100-80** (BF16 ~55–80 tok/s) · **A100-40 / `v6e-1`** (FP8/4-bit ~60–110 tok/s) · **L4** (4-bit ~15–22 tok/s @ 150K–200K) |
| [**`Qwen/Qwen3.8-27B`**](https://huggingface.co/Qwen/Qwen3.8-27B) | **Nov 6, 2026** *(NVFP4 Nov 19)* | **27B** dense (28B w/ vision) | 3:1 hybrid (48 Gated DeltaNet + **16 GQA-4** layers) | **256K** (1M ext) | `56 GB` BF16 · `29 GB` FP8 (`-FP8`) · NVFP4 (`nvidia/...-QAD`) · GGUF | **73.0% Terminal-Bench 2.1**, **90.3% LiveCodeBench v6**, **84.3% OSWorld**, **89.2% GPQA** | **G4 / A100-80** (BF16 ~55–80 tok/s) · **A100-40 / `v6e-1`** (FP8/4-bit ~60–110 tok/s) · **L4** (4-bit ~15–22 tok/s) |
| [**`Qwen/Qwen3.6-35B-A3B`**](https://huggingface.co/Qwen/Qwen3.6-35B-A3B) | **Nov 6, 2026** | **35B / 3B** MoE | 30 Gated DeltaNet + **only 10 GQA-2** layers (tiny 250K KV!) | **256K** (1M ext) | `70 GB` BF16 · `36 GB` FP8 (`-FP8`) · `~19–21 GB` 4-bit GGUF | **73.4% SWE-bench Verified**, **80.4% LiveCodeBench v6**, **92.7% AIME26**, **86.0% GPQA** | **A100-40** (FP8 ~180–260 tok/s) · **`v6e-1`** (4-bit ~180–280 tok/s @ 250K+) · **L4** (4-bit ~70–110 tok/s @ 150K–200K) · **G4** (BF16) |
| [**`XingChen-AGI/Xing4.0-29B-A4B`**](https://huggingface.co/XingChen-AGI/Xing4.0-29B-A4B) | **Nov 24, 2026** | **29B / 4B** MoE | `mHC + MLA + MTP` (**MLA** `kv_lora_rank: 512` compressed KV) | **256K** (512K YaRN) | `58 GB` BF16 · `30 GB` FP8 · `17–18 GB` Q4 GGUF (SGLang/vLLM/`llama.cpp`) | **75.0% SWE-bench Verified**, **57.5% Terminal-Bench 2.1**, **90.0% AIME26**, **76.6% Claw-Eval** | **L4** (Q4 ~60–95 tok/s @ 150K–250K) · **`v6e-1` / A100-40** (FP8/4-bit ~160–260 tok/s) · **G4 / A100-80** (BF16 @ 256K–512K) |
| [**`maxwell-model/Maxwell-V1-Flash`**](https://huggingface.co/maxwell-model/Maxwell-V1-Flash) | **Nov 23, 2026** | **35B / 3B** MoE | **Maxwell Block Sparse Attn (MBSA)** — 6.7× faster @ 256K | **256K** (512K cfg) | `74 GB` BF16 (`custom_code` PyTorch/CUDA) · ~20 GB at 4-bit | **95.81% RULER 256K**, **85.66% LiveCodeBench v6**, **95.0% AIME26**, **65.4% SWE-bench Verified** | **G4 (96 GB)** (BF16 ~180–280 tok/s @ 256K) · **L4 / A100-40** (4-bit; CUDA preferred over `vllm-tpu` due to custom kernels) |
| [**`Aleph-Alpha/Bienenelfe-1.1`**](https://huggingface.co/Aleph-Alpha/Bienenelfe-1.1) | **Dec 3, 2026** | **75.1B / 3.44B** MoE | 4:1 sliding-window (`513`) + indexed sparse + cross-layer KV sharing | **256K** (1M ext) | `77.6 GB` BF16 · `~40 GB` FP8 · official GGUF (`-GGUF`) & vLLM plugin | **95.8% AIME26**, **87.1% GPQA Diamond**, **82.7% IFBench**, **70.4% SWE-bench Verified** | **G4 (96 GB)** (BF16 ~160–250 tok/s @ 256K) · **A100-80** (FP8/GGUF ~150–240 tok/s) · too large for L4 |
| [**`sensenova/SenseNova-Loop-9B`**](https://huggingface.co/sensenova/SenseNova-Loop-9B) | **Dec 2, 2026** | **9B** looped (~14.6B eff.) | 2× looped `[4,28)` + 3:1 linear / **only 8 GQA-4** layers + MTP | **512K** (256K + YaRN 2×) | `19 GB` BF16 · official **4-bit AWQ (~15 GiB total @ 256K!)** · GGUF | **59.55% Terminal-Bench 2.1**, **41.36% NL2Repo**, **69.9% GAIA**, **72.3% BIRD** | **L4** (Standout! AWQ 4-bit ~15 GiB @ 256K, ~35–55 tok/s) · **A100 / G4** (BF16 @ 512K; custom CUDA kernels) |
| [**`IFM/K2-Horizon-7B`**](https://huggingface.co/IFM/K2-Horizon-7B) | **Nov 21, 2026** | **7B-core** (~9B total) dense | Standard dense (36 layers, GQA-8) + official vLLM & SGLang recipes | **512K** native | `18 GB` BF16 · `~6–10 GB` FP8/INT4 | **72.4% SWE-bench Verified**, **90.2% AIME26**, **72.7% LiveCodeBench v6**, **68.0% LCR** | **`v6e-1` (32 GB)** (BF16 + `vllm-tpu` ~60–85 tok/s @ 150K–250K!) · **L4** (FP8/INT4 ~45–65 tok/s @ 250K+) · **A100-40/80** (BF16 @ 512K) |

---

## 7. Quick Recommendations by Goal

* **Best "Just Works" Coding + Multimodal on L4 (~73 hrs on 200 units):** **`Inkling-2-Mini`** (already verified at **42.24 tok/s** warm over Cloudflare tunnel!)
* **Best Full 256K Context on L4 (~73 hrs on 200 units):** **`KRAFTON/Raon-1-mini`** (`IQ4_XS` 16.2 GB or `Q4_K_M` 19.7 GB — only **~2.0 GB KV cache** at a full 256K context!)
* **Highest Autonomous Coding / SWE-bench Score:** **`RecursiveSI/flint-v1.1`** (91.5% SWE-bench Pro v2, 2.5B active — runs on L4 via 4-bit GGUF or flies on **G4** with official `flint-v1.1-nvfp4`)
* **Fastest 200K–256K Context on TPU `v6e-1` (~49 hrs on 200 units):** **`Gemma 4 26B-A4B`** or **`Qwen3.5-9B` (FP8)** via `vllm-tpu` (A100-class speed + 7.5× faster prefill than L4!)
