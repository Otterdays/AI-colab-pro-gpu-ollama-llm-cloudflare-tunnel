# current-process.md

Live state. Update on every change. Facts/rules → `AGENTS.md`. History → `docs/DISCOVERY.md`.
**Updated:** 2026-12-05

## State
- **PAUSED 2026-12-05 (user had to leave).** User approved Ornith 1.5 9B on `v6e-1`; runtime was still "Allocating", page reloaded, showed "Connect". Manage sessions checked afterwards: **no active sessions**. Notebook runtime type is now `v6e-1 TPU`. Nothing installed. Next: connect → confirm Python 3.12 + TPU → install `vllm-torchtpu` → serve `ornith-ai/Ornith-1.5-9B-NVFP4`, then 35B.
- **No runtime running** (checked Manage sessions 2026-12-05: none). Old tunnel dead; `.env`/OpenCode/Hermes still point at it.
- L4 re-connect on 2026-12-05 sat on "Allocating" for several minutes, then connected; deleted unused at user's request. After terminating, the open Colab tab auto-reconnects: reload it and check Manage sessions.
- User now wants **Flint v1.1 on TPU `v6e-1`**, high throughput. **Flint does not run on TPU as published** (source read, not run): vLLM `FlintForCausalLM` asserts FlashInfer attention (CUDA); no Flint in `vllm-torchtpu`. NVFP4 checkpoint (22.9 GB) would fit 32 GB and TorchTPU has NVFP4 + attention-sink kernels, so a port is conceivable but is development work. User then leaned to Qwen on `v6e-1` and asked for a more capable one. **Agreed order:** first `ornith-ai/Ornith-1.5-9B-NVFP4`, then `ornith-ai/Ornith-1.5-35B-A3B-NVFP4` (https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B-NVFP4), then `nvidia/Qwen3.6-35B-A3B-NVFP4`, fallback `RedHatAI/Qwen3.5-9B-FP8-dynamic`.
- Relay orphan-prompt fix still needs deploying on the next GPU runtime (notebook cell holds the OLD relay and runs Q4_K_M; don't rerun as is).
- Previous L4 bench (IQ3_S): 393K ctx @100% GPU, decode 49.5 tok/s short / 39 at 43K, prefill 754 tok/s @43K.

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
- 2026-12-05 (later): Flint-on-TPU check: not supported (see State). L4 attempt deleted unused.
