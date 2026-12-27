# current-process.md

Live state. Update on every change. Facts/rules → `AGENTS.md`. History → `docs/DISCOVERY.md`.
**Updated:** 2026-12-26

## State
- **Nothing running. G4 only** (user rule, 2026-12-27). G4 requests on 2026-12-26 (two) and 2026-12-27 (one) all came back as A100 (one checked: 40 GB); all deleted, no benchmarks finished. Notebook is set to G4. H100 still locked.
- `scripts/solo_race.py` is ready: races engines with one agent, then a temperature/effort grid.
- **Goal: max speed for ONE agent** (user, 2026-12-26). Swarm tuning is on hold.
- **Next session order (G4):** current cell as baseline → LeanSonic → vLLM NVFP4 → nvblink. On the winner, test temp 1.0 / 0.6 / 0.3 and effort high / medium / low. Table and links: "Research 2026-12-26" in `docs/OPTIMIZATIONS.md`.
- Last run: A100, deleted 2026-12-20 ~01:40 at user request; ~85 units left. Setup was Muse Glimmer 1.5 4-bit, two engines, 262K ctx, 16 agents max (user runs 1-4, up to 8).
- URL in `.env` is dead. Notebook cell 1 is one version behind: paste `notebooks/glimmer_cell.py` again before running.
- OpenCode (`colab/glimmer`), T3 Code (through OpenCode) and Hermes (`glimmer`) were wired to the old URL; rerun `use_tunnel.py` with the new one.
- User picked 4-bit for speed: Glimmer does volume and iteration, cloud models fix bugs and do the heavy work.
- Rebuild on any new runtime: `notebooks/glimmer_cell.py`. Numbers and next ideas: `docs/OPTIMIZATIONS.md`.
- If staying on llama.cpp: run `scripts/colab_tune_agents.py` to speed up 1-4 agents (see "To try next" in `docs/OPTIMIZATIONS.md`). Was ready on 2026-12-20, but the user was working.
- Not yet tested: this cell on a fresh VM, G4 or L4.
- Cell update due: newer llama.cpp (A100 patch and tool-call fix are merged), then drop the background patch build.

## Options
| Option | Units/hr | Blocker / note |
| :-- | :-- | :-- |
| L4 | ~2.73 | unavailable 2026-12-04; retry |
| A100 | ~10.5–15 | ~5× L4 cost; fits Caveling Q4_K_M + big ctx |
| G4 (96 GB) | unknown | read rate in Resources panel after connect; native NVFP4 |
| v6e-1 TPU | ~4.08 (est.) | **Top value play** (~49 hrs, 32 GB HBM, 1,638 GB/s, 918 TFLOPs → seconds-long 200K prefill); needs `vllm-tpu` / JAX + FP8/BF16 safetensors (no Ollama/GGUF). See `docs/MODELS.md` §4–§5 |
| T4 | ~2.17 | works now, slow |

## Option: G4 test (RTX PRO 6000 Blackwell, 96 GB) — run 2026-12-06 (results in State)
Goal: one short session that gives real G4 numbers (burn rate, max ctx, decode, prefill) and shows whether top-quality quants at 250K+ ctx are worth the units. Spec-sheet expectation only: prefill fastest of the GPUs (native FP8/FP4), decode ≈ A100 (~1.8 TB/s), 2–4× L4. Nothing measured.

**Before:** units budget (~200/mo; A100-class rates would give ~15–20 hrs). Connect, then `!nvidia-smi -L` (Colab silently falls back to T4, AGENTS.md rule 3). Read units/hr from the Resources panel and record it. User clicks Connect (reCAPTCHA). Delete runtime when done.

**Candidates, in order** (all fit 96 GB; Ollama unless noted):
| # | Model / ref | Size | Why on G4 |
| :-- | :-- | :-- | :-- |
| 1 | Caveling `…caveling-2-mini-GGUF:NVFP4` | 18.2 GB | Native NVFP4 on Blackwell; best-quality quant to compare vs L4 IQ3_S (49.5 tok/s, 755 tok/s prefill @43K, 393K ctx). Make the `inkling2` alias (AGENTS.md rule 6). |
| 2 | Caveling `…-GGUF:Q4_K_M` | 18.4 GB | Quality baseline. L4 capped at 131K ctx; expect far more room here, probe up to the 1M native ctx. |
| 3 | Caveling `caveman-so/caveling-2-mini` safetensors (vLLM) | 20.2 GB | Only form with LoopCD (coding boost). Needs vLLM, not Ollama; try if 1–2 look good. |
| 4 | Qwen4-35B-A3B Q4_K_M (llama.cpp, `--lazy-mode auto`) | not recorded | Re-run of the 1-bit T4 setup at real quality; 1-bit was only spot-checked. Use the AGENTS.md llama-server flags, `UPSTREAM_PORT=8081`. |
| 5 | Qwen4-35B-A3B FP8 (vLLM) | not recorded | Native FP8 on Blackwell; vLLM only, so needs relay/tunnel pointed at the vLLM port. |
| 6 | Inkling-2-Mini (`inkling-2-mini:latest` IQ4_NL, 19 GB; or `unsloth/Inkling-2-Mini-GGUF` quants) | 19 GB | Parent of Caveling; baseline to see what the fine-tune changes. Library tag worked (42 tok/s on L4, 4K ctx); the unsloth GGUF gave empty replies pre-fix, so use the alias. |

**Measure per model** (same prompts, nobody else on the slot, rule 8b): max `num_ctx` at 100% GPU via `/api/ps`; decode tok/s short and at ~43K; prefill tok/s @43K and fresh ~100K; one needle test at 100K+; units/hr. Record in `docs/DISCOVERY.md`; add G4 row to AGENTS.md table.

**How:** `python3 scripts/use_tunnel.py <url>` then `python3 scripts/bench.py --label g4-<quant> --sizes 4000,43000,100000,200000` (prints prefill/decode tok/s, TTFT, needle PASS/MISS, loaded ctx and %GPU). Paste output into `docs/DISCOVERY.md`.

**Framing (user, 2026-12-06):** judge by time-to-resolved-result, not units/hr. Low-bit quant + slow prefill on a small GPU means more retries, longer waits and more frustration; a faster, denser setup can be worth a somewhat higher burn. So compare quality (needle, real coding tasks) and wall-clock together, not speed alone.

**Decision after:** if G4 prefill/decode ≫ L4 and quality at NVFP4/Q4 is visibly better, use it for working sessions even at a higher burn; otherwise stay on L4 (Caveling IQ3_S) and keep TPU v6e-1 as the value play.

## Open
- Is 1-bit Qwen4 good enough for game-dev coding? Only tiny checks done.
- Retry Qwen4 on L4 with UD-IQ3_S (untested), or return to Caveling on L4.

## Log
- 2026-12-03: L4 + `inkling-2-mini`, 42 tok/s.
- 2026-12-04: T4 (L4 busy). Caveling main. Fixed empty replies, 4K ctx, 524s. 120K ctx verified. L4 retry failed (fallback to T4). All runtimes deleted. On hold.
- 2026-12-04 (later): Researched **TPU `v6e-1`** (`vllm-tpu`) as a top credit-efficiency path for **150K–300K (250K sweet spot)** coding context, and ran Hugging Face newly-created + recently-updated (`sort=modified` + App/Inference filters) sweeps. Built full 22-model catalog & TPU/GPU test queues in `docs/MODELS.md`.
- 2026-12-05: L4 obtained (reload + Connect). Caveling Q4_K_M → 131K ctx, 755 tok/s prefill @43K, ~36 tok/s decode. Wired OpenCode/T3 Code/Hermes (`use_tunnel.py`). Built `website/`.
- 2026-12-05: Swapped L4 to IQ3_S → 393K ctx @100% GPU, 49.5 tok/s decode.
- 2026-12-05 (later): Flint-on-TPU check: not supported (see State). L4 attempt deleted unused.
- 2026-12-05: Parked TPU (`v6e-1` never allocated).
- 2026-12-05: Qwen4 1-bit served on T4 (llama.cpp, 262K ctx); clients wired and tested.
- 2026-12-06: Compared all Colab accelerators; G4 judged most powerful available (spec-sheet only). Added G4 test plan (Caveling, Qwen4, Inkling-2-Mini candidates). Not run.
- 2026-12-06: G4 benchmarked Caveling NVFP4 and Qwen4 Q8.
