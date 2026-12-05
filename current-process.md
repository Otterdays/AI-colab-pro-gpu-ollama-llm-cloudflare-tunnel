# current-process.md

Live state. Update on every change. Facts/rules → `AGENTS.md`. History → `docs/DISCOVERY.md`.
**Updated:** 2026-12-05

## State
- **L4 RUNNING** (~2.73 units/hr). Caveling **IQ3_S** (alias `caveling-2-mini`), **ctx 393,216 @100% GPU** → 250K goal met. Tunnel live; `.env`, OpenCode, Hermes pointed via `scripts/use_tunnel.py`.
- L4 bench IQ3_S: decode 49.5 tok/s short / 39 at 43K; prefill 754 tok/s @43K. Q4_K_M: 131K ctx, 36 tok/s, 755 prefill (kept on disk, not aliased).
- 200K needle test: not done (runs blocked by relay orphan bug; relay fixed in repo, deploy on next runtime). 200K vs 393K num_ctx: same speed.
- Colab page stuck "Connecting" since ~00:04, runtime + tunnel fine. Live relay is the OLD version: abandoned long prompts keep running server-side.
- Colab UI showed "Runtime disconnected" ~00:04 but runtime/tunnel stayed up; swap to IQ3_S done over the tunnel API.
- Next: Qwen4-35B-A3B via llama.cpp `llama-server` (IQ4_XS, `--n-cpu-moe`, q4_0 KV, 262K) on same L4, head-to-head vs Caveling.
- **Delete the runtime when done.**
- `website/index.html`: static ELI-noob guide (all Colab options, Caveling specs, SVG charts). Numbers live in its `DATA` array.

## Why leaving T4
Prompt eval ~175 tok/s on long prompts → fresh 100K prompt ≈ 10 min. Too slow for game dev.

## Options
| Option | Units/hr | Blocker / note |
| :-- | :-- | :-- |
| L4 | ~2.73 | unavailable 2026-12-04; retry |
| A100 | ~10.5–15 | ~5× L4 cost; fits Caveling Q4_K_M + big ctx |
| G4 (96 GB) | unknown | read rate in Resources panel after connect; native NVFP4 |
| v6e-1 TPU | ~4.08 (est.) | **Top value play** (~49 hrs, 32 GB HBM, 1,638 GB/s, 918 TFLOPs → seconds-long 200K prefill); needs `vllm-tpu` / JAX + FP8/BF16 safetensors (no Ollama/GGUF). See `docs/MODELS.md` §4–§5 |
| T4 | ~2.17 | works now, slow |

## Next (once hardware is chosen)
- **If NVIDIA GPU (`L4` / `G4` / `A100`):**
  1. Set runtime type → Connect → `!nvidia-smi -L` (confirm no T4 fallback).
  2. Push `scripts/keepalive_proxy.py` + `scripts/colab_bootstrap.py` to `/content` (one-line base64 cell) → `!python3 -u /content/colab_bootstrap.py [--source …]`.
  3. URL → `.env` → `python3 scripts/chat.py --ping`.
  4. Benchmark candidate (`caveling-2-mini`, `Raon-1-mini`, `flint-v1.1`, `SenseNova-Loop-9B`, etc. — see `docs/MODELS.md` §5 Track B).
- **If TPU `v6e-1` (32 GB HBM):**
  1. Set runtime type → `v6e-1 TPU` → Connect.
  2. Build a `vllm-tpu` (TorchTPU) serving + Cloudflare tunnel setup (no Ollama/GGUF; allow ~1–3 min XLA compile warmup).
  3. Start with `docs/MODELS.md` §5 Track A: `Hyper-AI/Qwen3.5-9B-fp8`, `google/gemma-4-12B` (FP8), `RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic`, `openbmb/MiniCPM5-15B-A2.5B`, or `IFM/K2-Horizon-7B` (BF16).

## Open
- Accelerator choice.
- Build on bigger GPU: IQ3_S (max ctx) vs Q4_K_M/NVFP4 (quality, likely faster prompt eval).
- Keep Caveling or test another model.

## Log
- 2026-12-03: L4 + `inkling-2-mini`, 42 tok/s.
- 2026-12-04: T4 (L4 busy). Caveling main. Fixed empty replies, 4K ctx, 524s. 120K ctx verified. L4 retry failed (fallback to T4). All runtimes deleted. On hold.
- 2026-12-04 (later): Researched **TPU `v6e-1`** (`vllm-tpu`) as a top credit-efficiency path for **150K–300K (250K sweet spot)** coding context, and ran Hugging Face newly-created + recently-updated (`sort=modified` + App/Inference filters) sweeps. Built full 22-model catalog & TPU/GPU test queues in `docs/MODELS.md`.
- 2026-12-05: L4 obtained (reload + Connect). Caveling Q4_K_M → 131K ctx, 755 tok/s prefill @43K, ~36 tok/s decode. Wired OpenCode/T3 Code/Hermes (`use_tunnel.py`). Built `website/`.
- 2026-12-05: Swapped L4 to IQ3_S → 393K ctx @100% GPU, 49.5 tok/s decode.
