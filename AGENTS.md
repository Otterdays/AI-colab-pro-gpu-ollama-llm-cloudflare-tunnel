# AGENTS.md

Agent runbook. Canonical facts live here; README is a human overview. **Read `current-process.md` first** (live status, open decisions). Update it + this file when state or facts change. Append history to `docs/DISCOVERY.md`.

## Working with the user (read first)
- User is a "viber", not a coder. **Do the work yourself.** Drive Colab (browser tools), run scripts, edit files, deploy, benchmark, record results. Don't hand back command lists or "now you click X, run Y". Don't end turns asking what's next when the next step is obvious: just do it.
- Only stop for what you truly can't do: reCAPTCHA Connect click (rule 1), sign-ins, or a real decision (spend, delete something unrecoverable). Ask once, short.
- **Caveman skill, ultra intensity, always on.** Fewest words. Answer first. Plain talk, no jargon, no hype, no recap of what they just said. Like a chill friend, not a manual. Switch off only on "stop caveman" / "normal mode".
- **G4 only.** User refuses anything but the best GPU the plan offers (2026-12-27). Got an A100, L4 or T4? Install nothing, delete the runtime, reselect G4, say so. Never suggest a weaker GPU as a fallback. H100 beats it but is locked (needs AI Ultra); recheck now and then.
- Value = time to a resolved result (speed + quality together), not units/hr alone. User prefers paying more units for a faster, denser, less frustrating setup.
- Keep `current-process.md` updated yourself; mention it in one line, not a walkthrough.

## Goal
Run an open-weight LLM on Colab Pro GPU/TPU → expose via Cloudflare Quick Tunnel → use from this Linux box (CLI + OpenAI-compatible API). Use case: game dev → **150K–300K context (250K sweet spot)** with fast prefill. User directs; agents do reading + work.

## Account
- Colab Pro (via Google AI Pro), ~200 compute units/mo. Notebook: `https://colab.research.google.com/drive/1_XwA_Y4uUtK-J1hm_uwTjQOAJhdNQAp5` (`Untitled0.ipynb`, cluttered; repo notebook is canonical).
- Accelerators: T4, L4, A100, G4 (RTX PRO 6000, 96 GB), v5e-1/v6e-1 TPU, CPU. H100 locked (needs AI Ultra).

| GPU | VRAM | RAM | Units/hr | Status |
| :-- | :-- | :-- | :-- | :-- |
| T4 | 15,360 MiB | ~51 GB | ~2.17 (measured) | works, slow prompt eval |
| L4 | 23,034 MiB | 53 GB | ~2.73 (measured) | **works** 2026-12-05 (got it via page reload + Connect); **Caveling IQ3_S 393K ctx** (Q4_K_M only 131K) |
| A100 | 80 GB (81,920 MiB) | ~167 GB | **13.1 (measured)** | **works** 2026-12-19 (Colab gave it when G4 was requested); Qwen4 Q8 262K ctx + vision + MTP |
| G4 | 97,887 MiB | ~177 GB | **12.35 (measured)** | **works** 2026-12-06; Caveling NVFP4 1M ctx; Qwen4 Q8 262K ctx |
| TPU v5e-1 | 16 GB HBM | — | ~2.92 (est) | untested; `vllm-tpu`/JAX only (no Ollama/GGUF) |
| TPU v6e-1 | 32 GB HBM (1,638 GB/s, 918 TFLOPs BF16) | — | ~4.08 (est) | **top value target** (~49 hrs, fast 200K prefill); `vllm-tpu`/JAX only |

## Main setup: Muse Glimmer 1.5 (since 2026-12-20)
- **Paste `notebooks/glimmer_cell.py` into a Colab cell and run it.** Prints `GLIMMER_URL`. Then `python3 scripts/use_tunnel.py <url> --model glimmer --ctx 262144`.
- 4-bit QAT by default; `QUANT=q8 bash /content/colab_glimmer.sh` for 8-bit. 262,144 ctx, vision, up to 16 agents.
- A100: ~118 tok/s solo, ~490 total with 16 agents, reads ~2,650 tok/s. Beats Qwen4 on Meta's coding scores (DeepSWE 74.1 vs 63.0).
- Two llama-servers (solo :8081 with drafting, swarm :8082 without) behind the relay, which routes by load.
- All tuning, failures and next ideas: **`docs/OPTIMIZATIONS.md`**. Add every new experiment there.
- **Next (researched 2026-12-26, not run):** on a G4, compare the current cell, LeanSonic and vLLM NVFP4. Others report 2-3x our solo speed.
- After editing `scripts/colab_glimmer.sh` or `scripts/keepalive_proxy.py`, run `python3 scripts/make_glimmer_cell.py`.
- Colab fallback resets the notebook's GPU setting to what it gave you: reselect G4/A100 before each Connect.

## Models
`.env`: `COLAB_MODEL=caveling-2-mini` = Ollama alias of the pulled source (`…GSQ-RCO-GGUF:IQ3_S` on T4 and L4). Runtime deletion wipes disk → every new runtime re-pulls. For the full 22-model prospective catalog (Nov–Dec 2026 releases/refreshes, benchmarks, sizes, and `v6e-1` + GPU test queues), see **`docs/MODELS.md`**.

**Run:**
| Ref | Size | HW | Result | Status |
| :-- | :-- | :-- | :-- | :-- |
| `caveling-2-mini` → `hf.co/caveman-so/caveling-2-mini-GSQ-RCO-GGUF:IQ3_S` | 11.6 GB | T4 | ctx 122,880 @100% GPU (131,072 spills). Decode 31 tok/s short / 15 at 110K. Prompt eval ~175 tok/s long (100K fresh ≈ 10 min). 110K needle pass | main (T4) |
| `caveling-2-mini` → `hf.co/caveman-so/caveling-2-mini-GSQ-RCO-GGUF:IQ3_S` | 11.6 GB | L4 | **ctx 393,216 @100% GPU** (524,288 = 87.4%). Decode 49.5 tok/s short / 39 at 43K. Prefill 754 tok/s @43K | **main (L4)** |
| `hf.co/caveman-so/caveling-2-mini-GGUF:Q4_K_M` | 18.4 GB (17.5 GiB) | L4 | ctx 131,072 @100% GPU (163,840 = 93.7%). Decode 36 tok/s short / 31 at 43K. Prefill 755 tok/s @43K (4.3× T4) | quality alt; ctx too small for goal |
| `inkling-2-mini:latest` (library, IQ4_NL) | 19 GB | L4 | 100% GPU, 42 tok/s decode, 4K ctx | previous; >T4 VRAM |
| `hf.co/unsloth/Inkling-2-Mini-GGUF:UD-Q3_K_XL` | 13.3 GB | T4 | empty chat replies (stop-token bug, pre-fix) | retired |

**Qwen4 1-bit on T4 (2026-12-05):** `unsloth/Qwen4-35B-A3B-GGUF` UD-IQ1_M in llama.cpp, 262,144 ctx. Decode 46 tok/s short / 17 at 108K; fresh 108K prompt 246 s (441 tok/s). Quality only spot-checked. Setup (Colab): build `llama-server` with `-DGGML_CUDA=ON`; run with `-a qwen4 -c 262144 -ngl 999 -np 1 -fa on -ctk q8_0 -ctv q8_0 --lazy-mode on --fit off --jinja --port 8081`; **add `--spec-type draft-mtp -md mtp-Qwen4-35B-A3B-Q8_0.gguf -ngld 999 --spec-draft-n-max 3`** (repo `MTP/`; G4 decode 143 → 202–220 tok/s) and **add `--mmproj mmproj-F16.gguf`** (same HF repo) or any image in a chat makes every request fail with "image input is not supported" (clients show "stream ended without finish_reason"); relay with `UPSTREAM_PORT=8081`; cloudflared `--http-host-header 127.0.0.1:8081`. No Ollama `/api/*`; pass `use_tunnel.py <url> --model qwen4 --ctx 262144`. Accepts `reasoning_effort` low/high/xhigh only (Hermes needs `agent.reasoning_overrides.qwen4`).

**G4 (2026-12-06, details `docs/DISCOVERY.md` §9):**
| Ref | Ctx | Prefill @~250K | Decode short / ~250K |
| :-- | :-- | :-- | :-- |
| `caveling-2-mini-GGUF:NVFP4` (Ollama) | 1,048,576 @100% GPU | 1,434 tok/s (180 s) | 116 / 80 tok/s |
| Qwen4-35B-A3B UD-Q8_K_XL (llama.cpp, 62.3 GB, 2 shards) | 262,144 | 7,139 tok/s (35 s) | 135 / 79 tok/s |

**Not run:**
| Ref | Size | Note |
| :-- | :-- | :-- |
| `…caveling-2-mini-GGUF:NVFP4` / `:NVFP4-attnQ8` | 18.2 / 17.6 GB | NVFP4 native on Blackwell (G4); attnQ8 = no-BF16 variant for pre-Ampere |
| `…caveling-2-mini-GSQ-RCO-GGUF:IQ3_XXS` / `Q2_K_XL` / `IQ2_S` | 10.9 / 10.1 / 9.3 GB | smaller, lower quality |
| `caveman-so/caveling-2-mini` safetensors | 20.2 GB | vLLM/Transformers; LoopCD (coding boost) only there |
| Qwen4-35B-A3B Q4 / FP8 | — | alt; Q4_K_M + `--lazy-mode auto` in llama.cpp, or FP8 vLLM on A100-80/G4 (1-bit run on T4: see below) |

Caveling = attention-only fine-tune of Inkling-2-Mini (26.4B/~3.4B active looped MoE, 1M native ctx, text+vision+tools); ~40% fewer reasoning tokens, same accuracy (model card). KV cache tiny (4 of 24 layers global attn, rest 1K sliding) ≈ 7 KB/token at q8_0.

## Architecture
```
chat.py / OpenAI client → https://<rand>.trycloudflare.com → cloudflared → keepalive_proxy :11435 → ollama :11434
```

## Rules
1. **reCAPTCHA on Connect:** never solve/bypass. Ask user to click Connect.
2. **Units:** idle runtimes burn units. Remind user to **Runtime → Disconnect and delete runtime** when done.
3. **Verify GPU after connect:** `!nvidia-smi -L`. Colab silently falls back to T4 (toast "selected GPU type was not available") and resets the notebook's runtime type to T4. Changing type while connected may keep old runtime: delete runtime, then reconnect.
4. **Tunnel URL changes every restart, no auth.** Update `.env` `COLAB_OLLAMA_URL`. Never commit `.env`. Never share URL.
5. **Always go through the relay.** Cloudflare 524s if no byte in ~100 s; Ollama sends nothing during prompt eval. Relay sends headers + whitespace/SSE-comment keepalives. Side effect: gen routes always HTTP 200; errors in `{"error":…}` body. Clients must stream.
6. **Never use HF Inkling/Caveling GGUF raw in Ollama.** Imported stop params (`<|content_text|>`, `<|end_message|>`, …) → 1-token empty replies. Create alias: `renderer: inkling2`, `parser: inkling2`, `parameters.stop: []` (+ `num_ctx`, `temperature 1.0`, `top_p 1.0`).
7. **Ollama env:** `OLLAMA_FLASH_ATTENTION=1 OLLAMA_KV_CACHE_TYPE=q8_0 OLLAMA_NUM_PARALLEL=1 OLLAMA_KEEP_ALIVE=-1 OLLAMA_MAX_LOADED_MODELS=1`. Default ctx is 4096 → always set `num_ctx`.
8. **Context sizing:** largest `num_ctx` with `/api/ps` `size_vram == size` (100% GPU). CPU spill = much slower. Lower num_ctx does NOT speed up (measured 200K vs 393K identical); speed depends on tokens actually sent. Changing num_ctx per request = reload (~8 s), so clients shouldn't send it.
8b. **One slot (`NUM_PARALLEL=1`):** a running long prompt blocks every client. Don't run benchmarks while the user is chatting.
9. **cloudflared:** `--http-host-header 127.0.0.1:11434`. Kill with `pkill -x cloudflared` (`pkill -f` inside a `bash -c` string containing "cloudflared" kills its own shell).
10. **TPU (v5e/v6e):** Ollama/llama.cpp/GGUF don't run. Needs JAX or `vllm-tpu` + safetensors (BF16/FP8/INT8). New serving stack, not a runtime swap—**high priority value play** (`v6e-1` = 32 GB HBM, 1,638 GB/s, 918 TFLOPs BF16 @ ~4.08 units/hr → seconds-long 200K prefill vs 10 min on T4). Flint v1.1 is CUDA-only in vLLM (no TPU path, checked 2026-12-05). TPU speed/fit figures in `docs/MODELS.md` are unverified estimates. See `docs/MODELS.md` §4 for top TPU-native models (`Gemma 4 26B-A4B`, `Gemma 4 12B`, `Qwen3.5-9B`).
11. **Colab UI disconnect ≠ runtime dead.** Toast "Runtime disconnected" / "Connecting" can happen while Ollama + tunnel stay up. Check `chat.py --ping`; drive Ollama over the tunnel (`/api/pull` stream, `/api/create`) instead of cells.
12. **Typing into Colab:** multi-line Python gets auto-indented. Push files as one-line zlib+base64 cell, then `get_ipython().system(...)`.

## Commands
Colab (files in `/content`):
```bash
python3 -u /content/colab_bootstrap.py                     # default: Caveling IQ3_S, auto ctx, relay, tunnel
python3 -u /content/colab_bootstrap.py --source hf.co/caveman-so/caveling-2-mini-GGUF:Q4_K_M --alias caveling-2-mini
# flags: --ctx N (skip probe), --restart (re-apply Ollama env), --no-tunnel
```
Local:
```bash
python3 scripts/use_tunnel.py <url>           # new tunnel → .env + OpenCode (colab/caveling-2-mini; T3 Code via OpenCode) + Hermes (alias caveling)
python3 scripts/chat.py --ping                 # tunnel, models, loaded ctx, %GPU (Ollama); also works with llama-server
python3 scripts/chat.py --prompt "…"           # one-shot, streamed
python3 scripts/chat.py --think --effort 0.99  # show reasoning; effort 0.0–0.99 (default 0.9)
```
OpenAI API: base `$COLAB_OLLAMA_URL/v1`, any key, model `caveling-2-mini` (ctx baked into alias).

## Files
- `docs/OPTIMIZATIONS.md`: every speed experiment, what won, what failed, what to try.
- `notebooks/glimmer_cell.py`: generated one-paste Colab cell (relay + setup). Do not edit by hand.
- `scripts/colab_glimmer.sh`: Glimmer setup and all server flags. `scripts/make_glimmer_cell.py` packs it.
- `scripts/colab_sweep.py`: runs on the VM, compares server configs. `scripts/swarm_bench.py`: solo/swarm speed through the tunnel. `scripts/bench.py`: prefill, decode, needle recall.
- `current-process.md`: live status, options, next steps.
- `scripts/colab_bootstrap.py`: one-shot Colab setup (install, Ollama env, pull, ctx probe, alias, relay, tunnel).
- `scripts/keepalive_proxy.py`: stdlib relay :11435 → :11434.
- `scripts/use_tunnel.py`: writes tunnel URL + live ctx into `.env`, `~/.config/opencode/opencode.json` (provider `colab`), Hermes `providers.colab` + `model_aliases.caveling`. `.bak` once.
- `website/index.html`: static human guide (Colab options, Caveling specs, SVG charts; numbers in JS `DATA`). Update when benchmarks change.
- `scripts/chat.py`: stdlib streaming client. Reads `.env` (`COLAB_OLLAMA_URL`, `COLAB_MODEL`, opt `COLAB_NUM_CTX`).
- `notebooks/colab_ollama_tunnel.ipynb`: same as bootstrap, cell by cell (relay embedded via `%%writefile`; regenerate if relay changes).
- `docs/MODELS.md`: prospective models catalog (release dates, benchmarks, sizes, and expected speeds across T4, L4, A100, G4, TPU v5e-1, TPU v6e-1).
- `docs/DISCOVERY.md`: dated investigation log + raw benchmarks.
- `README.md`: human overview.
