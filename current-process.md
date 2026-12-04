# current-process.md

Live state. Update on every change. Facts/rules → `AGENTS.md`. History → `docs/DISCOVERY.md`.
**Updated:** 2026-12-04

## State
- **Nothing running.** All runtimes deleted, 0 units burning. `.env` tunnel URL stale (marked).
- Notebook runtime type reset to **T4** by Colab's fallback. Set the accelerator before reconnecting.
- **On hold:** user choosing hardware / may test another model on v6e TPU.

## Why leaving T4
Prompt eval ~175 tok/s on long prompts → fresh 100K prompt ≈ 10 min. Too slow for game dev.

## Options
| Option | Units/hr | Blocker / note |
| :-- | :-- | :-- |
| L4 | ~2.73 | unavailable 2026-12-04; retry |
| A100 | ~10.5–15 | ~5× L4 cost; fits Caveling Q4_K_M + big ctx |
| G4 (96 GB) | unknown | read rate in Resources panel after connect; native NVFP4 |
| v6e-1 TPU | unknown | no Ollama/GGUF; needs JAX/vLLM-TPU stack |
| T4 | ~2.17 | works now, slow |

## Next (once hardware is chosen)
1. Set runtime type → Connect → `!nvidia-smi -L` (confirm no T4 fallback).
2. Push `scripts/keepalive_proxy.py` + `scripts/colab_bootstrap.py` to `/content` (one-line base64 cell) → `!python3 -u /content/colab_bootstrap.py [--source …]`.
3. URL → `.env` → `python3 scripts/chat.py --ping`.
4. Bigger GPU: benchmark IQ3_S vs `caveling-2-mini-GGUF:Q4_K_M` (prompt eval tok/s + max ctx), then pick one.

## Open
- Accelerator choice.
- Build on bigger GPU: IQ3_S (max ctx) vs Q4_K_M/NVFP4 (quality, likely faster prompt eval).
- Keep Caveling or test another model.

## Log
- 2026-12-03: L4 + `inkling-2-mini`, 42 tok/s.
- 2026-12-04: T4 (L4 busy). Caveling main. Fixed empty replies, 4K ctx, 524s. 120K ctx verified. L4 retry failed (fallback to T4). All runtimes deleted. On hold.
