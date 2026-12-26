# Discovery Log — Google Colab Pro Local LLM Setup

**Date:** 2026-12-03  
**Notebook:** `https://colab.research.google.com/drive/1_XwA_Y4uUtK-J1hm_uwTjQOAJhdNQAp5`

---

## 1. Billing & Credits Discovery
- **Google AI Pro → Colab Pro:** Consumer Google AI Pro subscriptions automatically provision **Colab Pro** with **200 Compute Units** on the signed-in Google account (`colab.research.google.com`). No extra billing setup is required.
- **Google Cloud (GCP) Credits are separate:** Standard GCP credits cannot be applied to consumer Colab Pro; GCP credits require **Colab Enterprise** (Vertex AI) or a custom GCE VM.
- **Account Capabilities Observed:**
  - Selectable accelerators: `CPU`, `T4 GPU`, `L4 GPU`, `A100 GPU`, `G4 GPU`, `v5e-1 TPU`, `v6e-1 TPU`.
  - Locked: `H100 GPU` (requires Google AI Ultra).
  - **High-RAM** toggle: Unlocked.
  - **Colab Linux Terminal** (bottom-left sidebar): Unlocked (full Ubuntu Linux environment with root access).

---

## 2. Live NVIDIA L4 Runtime Verification
Connected to an **L4 GPU** runtime on Colab Pro and recorded live specs:
- **Hourly Burn Rate:** `~2.73 compute units/hr` → **~73 hours** on 200 units (significantly better than the typical 3.0–4.8 units/hr estimate!).
- **GPU:** `NVIDIA L4` (`23,034 MiB` / `22.5 GB` VRAM, 72W TDP, Driver `580.82.07`, CUDA `13.0`).
- **System RAM:** `53.0 GB` (`52 GiB` in `free -h`).
- **Local Disk:** `235.7 GB` (`236G` in `df -h /`).

---

## 3. Model Evaluations

### A. Inkling 2 Mini (`inkling-2-mini:latest`) — **Deployed & Verified**
- **Developer:** Thinking Machines Lab (released Nov 20, 2026).
- **Architecture:** `26.4B` total / `~3.4B–5.4B` active multimodal MoE with a looped transformer design (middle 12 layers run 3× per token). Supports text + vision and up to 1M context.
- **Deployment on Colab L4:**
  - Installed Ollama (`curl -fsSL https://ollama.com/install.sh | sh`) + `zstd` + `pciutils`.
  - Pulled `inkling-2-mini:latest` (`ID 7a228e6f7e55`, `19.0 GB` on disk; parent `inkling-2-mini:26b-a5b-iq4_NL`, `IQ4_NL` quantization, `26.1B` params, `1,048,576` context length, capabilities: `completion`, `vision`, `tools`, `thinking`).
  - Runner: `llamacpp` (`ollama ps` confirmed **`100% GPU`**).
  - Live VRAM usage (`nvidia-smi`): **`19,432 MiB / 23,034 MiB`** (~3.5 GB free VRAM headroom for KV cache).
- **Benchmarks (`/api/generate` & `/api/chat` over tunnel):**
  - **Cold start (first call):** `17.37 tok/s` decode (`611` tokens in `35.18s`), `1.56 tok/s` prompt eval (`41` tokens).
  - **Warm cache (via Cloudflare tunnel from local Linux desktop):** **`42.24 tok/s` decode** (`583` tokens, including thinking), **`79.34 tok/s` prompt eval** (`32` tokens).
  - **Verified Output:**
    > *"I’m Inkling, an AI assistant from Thinking Machines Lab. A fun local-run fact about an NVIDIA L4 is that its inference-focused design lets small or quantized models feel surprisingly responsive without needing a huge datacenter stack."*
- **Alternative Quants:** Unsloth provides `unsloth/Inkling-2-Mini-GGUF` (`UD-Q4_K_XL` ~17.6 GB; 3-bit ~13–15 GB which can fit 100% in T4 15 GB VRAM for ~100–130 hours).

### B. Qwen4-35B-A3B — **Researched (Viable Alternative)**
- **Architecture:** `35B` total / `~3.8B` active multimodal MoE + `20.5B` per-layer n-gram embedding table (*Engram*), native 1M context, Apache 2.0.
- **Memory Notes:** Full BF16 is ~111 GB; `llama.cpp` supports `--lazy-mode auto` so the 20.5B Engram table stays on RAM/SSD while active MoE layers fit on an **L4** (`Q4_K_M`) or **A100** (`Q6_K`/`Q8_0`), or official **FP8** on **A100 80 GB / G4** via `vLLM`/`SGLang`.

---

## 4. Gotchas & Lessons Learned
1. **Browser Automation & reCAPTCHA:** When allocating a fresh Colab runtime from an automated browser session, Google Colab may present a reCAPTCHA / bot-verification check. Have a human click **Connect** and solve any prompt directly, then automated cell execution works smoothly.
2. **Background Daemons in Colab Cells:** Never run `ollama serve` or `cloudflared` directly with `!command &` in a cell (it can hang the cell or die on subshell exit). Always launch them via Python `subprocess.Popen(..., stdout=open("/tmp/....log", "w"), stderr=subprocess.STDOUT)` and poll readiness.
3. **Cloudflare Quick Tunnel + Ollama:** Pass `--http-host-header 127.0.0.1:11434` to `cloudflared tunnel --url http://127.0.0.1:11434` so Ollama accepts the forwarded HTTP `Host` header without 403/origin errors.

---

## 5. 2026-12-04: Caveling-2-Mini on a T4, long context
The runtime came up as a **Tesla T4** (15,360 MiB, ~51 GB RAM, ~2.17 units/hr) because L4s were busy. At the user's request, **Caveling-2-Mini** (`caveman-so/caveling-2-mini`) became the main model, set up for maximum context (game dev).

- **Build:** the official T4-sized tier `hf.co/caveman-so/caveling-2-mini-GSQ-RCO-GGUF:IQ3_S` (11.6 GB). The full 4-bit builds (`caveling-2-mini-GGUF`: NVFP4 18.2 GB, Q4_K_M 18.4 GB) don't fit in 15 GB.
- **Ollama 0.40.21**, server env `OLLAMA_FLASH_ATTENTION=1 OLLAMA_KV_CACHE_TYPE=q8_0 OLLAMA_NUM_PARALLEL=1 OLLAMA_KEEP_ALIVE=-1`.
- **Context fit (`/api/ps`, size / VRAM):** 32K 11.33/11.33 GB · 64K 11.57 · 96K 11.80 · 104K 11.86 · 112K 11.92 · **120K (122,880) 11.98 = 100% GPU** · 128K 12.47 total, 95% GPU · 192K 93% GPU. The KV cache is small (only 4 full-attention layers), at roughly 7 KB per token.
- **Bug 1, empty replies:** the HF-imported model carries stop params (`<|message_system|>`, `<|content_text|>`, `<|end_message|>`, `<|message_model|>`, …). Inkling emits these inside a reply, so chat returned 1 token with `done_reason: stop`. Raw completion worked ("Paris"). The fix is an alias with `renderer: inkling2`, `parser: inkling2` (copied from the official `library/inkling-2-mini` config blob) and `stop: []`. This affected the unsloth Inkling HF GGUF too.
- **Bug 2, HTTP 524:** Cloudflare Quick Tunnels abort after ~100 s without a response. `chat.py` used `stream:false`, so long reasoning failed. Streaming fixed short prompts, but Ollama sends no bytes while reading a long prompt (a 110K-token prompt hit 524 at 125 s). The fix is `scripts/keepalive_proxy.py` in Colab (tunnel → :11435 → :11434), which sends headers immediately plus whitespace or SSE-comment keepalives.
- **Results over the tunnel:** a Godot 4 CharacterBody2D script came back correct at 31.1 tok/s (722 tokens, 23.7 s total). In the needle test (110,249 prompt tokens, 50,834 cached from the aborted try), it answered `MAGMA-7731` correctly, first byte after 1.3 s, 344 s total. Prompt eval of the uncached ~59K tokens took 337 s (~175 tok/s), and decode ran at 15.0 tok/s at that depth.

## 6. 2026-12-04: Trying to move to an L4
- **Runtime → Change runtime type → L4 → Save** while a T4 was connected kept the T4. `nvidia-smi -L` still showed a Tesla T4 with Ollama loaded.
- **Disconnect and delete runtime**, then **Reconnect (L4)**, showed the toast "The selected GPU type was not available. You are now connected to a T4." and allocated a new T4. **Colab falls back silently, so always verify the GPU.**
- Added `scripts/colab_bootstrap.py` (one-cell setup for any runtime) and `current-process.md` (live status). Work is on hold while the user decides on hardware (L4 retry, A100, G4, or a v6e TPU test, which would need a non-Ollama stack).

## 7. 2026-12-04: TPU `v6e-1` Credit-Efficiency Research & Hugging Face Model Sweeps
- **TPU `v6e-1` (Trillium) findings:** Single-chip `v6e-1` provides **32 GB HBM**, **1,638 GB/s** bandwidth (~5.5× L4), and **918 TFLOPs BF16** (~14× T4) at ~**4.08 compute units/hr** (~49 hrs on 200 units). Unlike T4 (where 100K prompt eval takes ~10 min), `v6e-1` prefill for a 200K-token repo takes seconds. Requires **`vllm-tpu` / JAX** + BF16/FP8/INT8 safetensors (Ollama/GGUF/NVFP4 do not run on TPU) and ~1–3 min XLA compile warmup.
- **Target context locked:** **150K–300K tokens (250K sweet spot)** — requires hybrid-attention (linear/sliding-window/MLA) models so KV cache fits cleanly inside 22.5–32 GB.
- **Hugging Face Sweeps Completed:** Audited both **Recently created** and **Most recently updated** (`sort=modified` + Inference/App filters) models from Nov–Dec 2026, verifying exact repo IDs, update dates, KV architectures, and benchmarks. Cataloged all 22 models + prioritized **Track A (`v6e-1`)** and **Track B (NVIDIA GPU)** test queues in `docs/MODELS.md`.

## 7. L4 Caveling (2026-12-05)
- L4 obtained after allocation hang: page reload + Connect.
- Q4_K_M (18.4 GB): probe 1M 47.2% / 786K 44.8% / 524K 86.9% / 393K 90.4% / 262K 93.5% / 196K 94.8% / 163K 93.7% / **131K 100%**. Decode 36.4 tok/s short, 30.6 @43K. Prefill 755 tok/s @42.8K.
- 100K benchmark hung >13 min; Colab UI showed "Runtime disconnected" at the same time, but /api/ps over the tunnel kept answering. Cause unclear (frontend drop vs tunnel stream). Killed.
- IQ3_S (11.6 GB), pulled/aliased over tunnel API: 524K 87.4% / **393K 100%**. Decode 49.5 tok/s short, 39.2 @43K. Prefill 754 tok/s @42.8K.
- `use_tunnel.py` bug: live ctx lookup matched alias name only; /api/ps reports HF source name → fixed to take first loaded model.
- **Relay orphan bug (fixed in repo, not yet on live runtime):** client hang-up left the relay's upstream connection open → Ollama kept prefilling the abandoned prompt, blocking the single slot (user's agent "hi" waited minutes; explains the "hung" 100K/200K runs). Fix: on client BrokenPipe/reset, shut down upstream socket so Ollama cancels. Verified locally with fake upstream (closed within ~20 s = next keepalive write).
- **num_ctx 200K vs 393K (IQ3_S, L4, same 42.8K prompt):** prefill 752 vs 756 tok/s, decode 39.0 vs 38.8. No speed difference while 100% on GPU; changing num_ctx costs an ~8 s reload. Repeat prompt hit cache: 1.2 s.
- Warm short reply: 0.9 s total, 50 tok/s.


## 2026-12-05 — Flint v1.1 on TPU v6e-1 (source check, nothing run)
- Sizes (HF): BF16 79.6 GB; `-nvfp4` 22.9 GB; `-int4` 25.1 GB (MLX format).
- vLLM `vllm/models/flint/model.py` imports FlashInfer and asserts `isinstance(impl, FlashInferImpl)`; ops are CUDA CuTe kernels. No Flint code in `vllm-torchtpu` or `tpu-inference` JAX models.
- `vllm-torchtpu` has NVFP4 quant and attention-sink kernels. Its v6e recipes (not CI-tested) list `v6e-1` for 1B–8B dense and put 30–35B MoE on `v6e-4`. Install docs assume Python 3.12 on a Cloud TPU VM; Colab untested.

## 2026-12-05 — v6e-1 model shortlist (HF metadata + configs, nothing run)
- `nvidia/Qwen3.6-35B-A3B-NVFP4`: 23.4 GB safetensors, Apache-2.0, 262K ctx, 30 linear + 10 full-attn layers; calculated fp8 KV 2.7 GB @262K. TorchTPU has NVFP4 MoE and Qwen3.5-family kernels (that arch), but this checkpoint on v6e-1 is untested; its recipes put 35B FP8 on v6e-4.
- `Qwen3.8-27B` NVFP4: ~22-26 GB, fp8 KV 8.6 GB @262K: too tight at full ctx. `Qwen4-35B-A3B` NVFP4: 47 GB, no fit.
- `Ternary-Bonsai-2.5-27B`: GGUF/MLX/ternary formats, no TPU kernel seen. `LFM2.5-24B-A2B`: 128K ctx, BF16 47.9 GB, arch not in TorchTPU validated list. Canary (nvidia): speech-to-text only.
- Bird-logo self-improving model = **Ornith** (`ornith-ai`). `ornith-ai/Ornith-1.5-35B-A3B-NVFP4`: 23.4 GB, MIT, 262K ctx, same layer layout as Qwen3.6-35B-A3B (HF metadata/config; nothing run).
- `ornith-ai/Ornith-1.5-9B-NVFP4`: 8.8 GB (BF16 19.3 GB), MIT, 262K ctx, 8 full-attn layers, calculated fp8 KV 4.3 GB @262K (HF metadata/config; nothing run). Suggested as first v6e-1 attempt, before the 35B (awaiting user OK).

## 8. Qwen4-35B-A3B 1-bit on T4 (2026-12-05)
- T4 High-RAM (L4 was requested). llama.cpp built with CUDA in a notebook cell (~21 min incl. downloads). `unsloth/Qwen4-35B-A3B-GGUF` UD-IQ1_M: 10.8 GB weights + 11.5 GB Engram shard.
- `llama-server -m <shard1> -a qwen4 -c 262144 -ngl 999 -np 1 -fa on -ctk q8_0 -ctv q8_0 --lazy-mode on --fit off --jinja --port 8081` loaded at 262,144 on the first try. GPU memory use not read.
- In Colab: decode 51.3 tok/s (short); 28.3K prompt prefill 710 tok/s, decode 35.1, needle correct.
- Over tunnel: first token 0.7 s, decode 46.1 tok/s; small Luau function correct (45.5). 108K needle test: first token 246 s (total 248.7 s), prefill 441 tok/s, decode 16.7 tok/s, both answers correct.
- Relay: `UPSTREAM_PORT=8081`; cloudflared `--http-host-header 127.0.0.1:8081`. First tunnel attempt hit Cloudflare 429; a retry worked.
- llama-server has no Ollama `/api/*` → `chat.py` got a `/v1` path.
- Hermes "empty stream": it sent `reasoning_effort: "medium"`; the Qwen4 template allows only low/high/xhigh (400, wrapped in a 200 by the relay). Fix: `agent.reasoning_overrides.qwen4: "low"` in `~/.hermes/config.yaml`.

## 9. G4 (RTX PRO 6000 Blackwell) — 2026-12-06
- 97,887 MiB VRAM, 176.9 GB RAM. Burn **12.35 units/hr** (Resources panel; 189.47 units left at start).
- Ollama 0.40.21, `caveling-2-mini-GGUF:NVFP4` (17.3 GiB): **num_ctx 1,048,576 @100% GPU** (25.65 GB loaded).
- `scripts/bench.py` over tunnel:

| Prompt tokens | Prefill tok/s | Decode tok/s | TTFT s | Needle |
| :-- | :-- | :-- | :-- | :-- |
| 4,907 | 4,771 | 116 | 5.8 | PASS |
| 54,338 | 3,591–3,607 | 109 | 15.6 | PASS |
| 127,619 | 2,328 | 96 | 55.6 | PASS |
| 256,190 | 1,434 | 80 | 179.8 | PASS |

- A first run's 200K step hit the local 590 s timeout while the Colab page lost its connection; rerun passed. Cause not established.
- Coding check (JS weighted pathfinding): 1,955 tok in 17 s at 121 tok/s; **500/500** random grids correct, 500x500 in 362 ms.
- Raw (un-aliased) source gave a MISS/empty reply and loads at 262,144 ctx by default: expected (rule 6).
- Q4_K_M not run on G4.

### Qwen4-35B-A3B on G4 (same session)
- `unsloth/Qwen4-35B-A3B-GGUF` **UD-Q8_K_XL** (2 shards, 62.3 GB), llama.cpp built on Colab, `-c 262144 -np 1 -ctk/-ctv q8_0 --fit off`. VRAM after load 41,663 / 97,887 MiB.

| Prompt tokens | Prefill tok/s | Decode tok/s | TTFT s | Needle |
| :-- | :-- | :-- | :-- | :-- |
| 6,767 | 6,348 | 135 | 1.3 | PASS |
| 75,369 | 8,347 | 113 | 9.4 | PASS |
| 176,722 | 7,602 | 90 | 23.8 | PASS |
| 247,847 | 7,139 | 79 | 35.2 | PASS |

- Same pathfinding task: 9,752 tok (mostly reasoning) at 141 tok/s, ~71 s; **500/500**, 500x500 in 54 ms (Caveling: ~17 s, 500/500, 362 ms). One task only: not a quality verdict.
- Max ctx above 262,144 not probed.
- Setup snags: the Q8 file is sharded; Colab UI stuck "Connecting" for ~10 min after a disconnect, fixed by Runtime → Interrupt execution (kills the tunnel).
- 2026-12-06 ~22:50: OpenCode failed with "stream ended without finish_reason". llama.log: HTTP 500 "image input is not supported" (server started without mmproj). Restarted llama-server with `--mmproj mmproj-F16.gguf` (same tunnel URL); VRAM 42,771 MiB.
- 2026-12-06 ~23:05: MTP draft enabled (`--spec-type draft-mtp`, n-max 3) with mmproj. Same two code prompts, temp 0, effort low, short context: 143.6/143.3 -> 219.7/201.4 tok/s; draft acceptance 547/843 and 418/750. VRAM 47,049 MiB. Image test still passes. Output lengths differed between runs; long-context speed not remeasured.

## 2026-12-10 — Qwen4-35B-A3B update check
- Qwen updated only the MTP module (2026-12-07; main weights unchanged per model card). unsloth GGUFs and `MTP/mtp-*` files updated the same day; unsloth benchmark (B200, UD-Q4_K_XL): separate Q8 MTP 1.34x -> 1.63x. unsloth added DFlash2 drafter GGUFs 2026-12-09 (not tried).
- Added a "ONE-CLICK QWEN4 (G4)" cell to the Colab notebook (writes relay, downloads, builds, serves with mmproj + MTP, tunnel). Not run yet.

## 10. A100-80GB, Qwen4 UD-Q8_K_XL + updated MTP (2026-12-19)
- Asked for G4, Colab fell back twice (T4 on 12-10, L4 first today), then gave an A100 80GB. 13.1 units/hr, 149.95 left. Setup (one notebook cell) ~17 min incl. 62 GB download + llama.cpp build.
- llama-server with `--mmproj` + `--spec-type draft-mtp -md mtp-...Q8_0.gguf --spec-draft-n-max 3`, 262,144 ctx. VRAM used 45.0 / 80 GB.
- Speed test (temp 0, effort low, 2 code prompts): 162 / 149 tok/s (draft acceptance 84% / 71%). G4 with the old MTP on the same prompts: 202-220.
- bench.py: 6,769 tok prefill 3,646 t/s, decode 109; 75K prefill 3,677, decode 115; 177K prefill 3,339, decode 90; 248K prefill 3,129 (82 s), decode 93. Needles PASS. G4 (old MTP): 248K prefill 7,139 t/s (35 s).
- A100 is ~2.2x slower at reading and ~25% slower at writing than G4, at about the same unit burn.

## 11. A100 tuning (2026-12-19)
- Added `-b 4096 -ub 2048` (same quality, only chunking). Prefill: 6.8K tok 3,646 -> 5,032 t/s; 75K 3,677 -> 5,241; 177K 3,339 -> 4,621; 248K 3,129 -> 4,265 (82 s -> 61 s). Decode unchanged (~112 short / 90 at 248K). Needles PASS.
- MTP `--spec-draft-n-max` 5 vs 3: no change (161.6/148.3 vs 160.3/148.0 tok/s). Decode is memory-bandwidth bound; no free win left.

## 12. Muse Glimmer 1.5 on A100 (2026-12-19/20)
- H100 checked: still locked on Pro. G4 requested, Colab gave an A100.
- Glimmer 1.5 (30B dense, released 2026-12-18) replaced Qwen4 as the main model. Final: 4-bit QAT, two llama-servers, ~118 tok/s solo, ~490 total at 16 agents.
- Full results: `docs/OPTIMIZATIONS.md`.

## 13. Faster engines for Glimmer 1.5 (2026-12-26, research only, nothing run)
- H100 still locked on Pro; notebook set to G4, not connected.
- llama.cpp merged the A100 prefill patch (PR 35247) and a Glimmer tool-call fix (PR 35283).
- Published results on Blackwell cards: LeanSonic 329 tok/s solo (temp 0, RTX PRO 5000), vLLM 179-198 solo at temp 1 (RTX 5090), our style of setup 172 on a Colab G4. Sources and caveats: `docs/OPTIMIZATIONS.md`.
