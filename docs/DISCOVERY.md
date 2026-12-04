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
