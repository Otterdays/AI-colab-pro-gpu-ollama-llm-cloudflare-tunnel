# Speed optimizations on Colab

Everything measured on **A100-SXM4-80GB High-RAM, 2026-12-19/20**, Muse Glimmer 1.5 30B, llama.cpp b13526, unless noted.
Run it: paste `notebooks/glimmer_cell.py` into a Colab cell. Settings live in `scripts/colab_glimmer.sh`.

## Final setup (4-bit), measured through the tunnel
Real settings = temp 1.0, `xhigh` thinking, 800-token answers.

| Load | Total tok/s | Each tok/s |
| :-- | :-- | :-- |
| 1 chat | 100 (incl. network) | 118 |
| 2 | 147 | 88 |
| 4 | 154-216 | 46 |
| 8 | 388 | 54 |
| 16 | **490** (594 with no solo traffic) | 36-42 |

- Reading: 2,655 tok/s at 51K, 1,841 tok/s at 230K (128 s to first token). Needle recall PASS at 4.7K / 51K / 230K.
- Returning to a 13K-token chat after 5 others: 5 tokens re-read, 0.2 s.
- 6 OpenCode agents at once wrote + tested 6 Python modules in 144 s; all tests pass. Image input works.
- VRAM 69 GB. Relaunch on a warm VM: 25-50 s.

## What worked
| # | Change | Before → after | Why |
| :-- | :-- | :-- | :-- |
| 1 | **A100 prefill patch** (llama.cpp [PR 35247](https://github.com/ggml-org/llama.cpp/pull/35247), 3 lines in `ggml-cuda/mmq.cu`) | reading 40K: 1,476 → 2,837 tok/s (8-bit) | stock picks a slow kernel for big batches on A100 only. Not merged upstream as of 2026-12-19; check before patching |
| 2 | **DFlash-2 draft model** (`--spec-type draft-dflash -md …`) | 42 → 145+ tok/s (8-bit, temp 0) | guesses several tokens, big model checks them |
| 3 | **Draft length 7 + `--spec-draft-sampling probabilistic`** | 8-bit, real settings: ~69 (15, p-min 0.3) → 90 tok/s | long drafts win only at temp 0; at temp 1 most guesses get rejected |
| 4 | **`ngram-mod` drafting on top** (match 24, min 24, max 64) | reprinting a file: 162 → 327 tok/s (temp 0) | copies text already in context; great for code edits |
| 5 | **`-bs` (sample on GPU)** | +5-15% at temp 0 (edit 327 → 376) | skips a CPU round trip |
| 6 | **4-bit QAT instead of 8-bit** | real settings: 90 → 126 tok/s | Meta trained it for 4-bit; ~2% average score loss (Meta's figure) |
| 7 | **Second server without drafting for crowds** | 16 at once: 217 → 490-594 tok/s | drafting wastes compute once the GPU is batching. llama-server ignores per-request `speculative.*` (compiled out), so it needs a second process |
| 8 | **Relay routing** (`keepalive_proxy.py`, `SWARM_PORT`) | automatic | ≤2 in flight → solo :8081; more → swarm :8082, locked for 20 s; chats over 20 KB stay where their cache is |
| 9 | **RAM + local-scratch prompt cache** (`--cache-ram` 25% of RAM each, `--cache-disk /mnt/local-scratch`) | 13K chat: 4.7 s → 0.2 s | the only real use of spare RAM/disk. They cannot raise tok/s |
| 10 | **Official prebuilt llama.cpp** (`…ubuntu-cuda-12.8-x64` + `cudart`) | setup: ~14 min compile → 10 s download | the patch then builds in the background (~12 min) and swaps in when idle |
| 11 | `-b 4096 -ub 2048` | Qwen4: 248K read 82 → 61 s | bigger read batches |

## What did not help
- `-ub 4096`: slower reading (2,684 vs 2,837) and +2 GB.
- Draft length 10/15 at real settings: slower (79 / 69-86 vs 90). Length 3: 1/3 slower at temp 0.
- `--spec-draft-p-min 0.3`: 69 tok/s.
- Drafting with 8 at once: 186 tok/s (length 7) and 250 (length 3) vs 397 with none.
- Compiling for one GPU architecture: still 14 min.
- Splitting 3-4 chats across both servers: 84-122 tok/s vs 154-177 on one. Two busy servers fight over the GPU.
- Benchmarks at temp 0 overstate speed and pick the wrong draft length. **Tune at temp 1.0 with `xhigh`.**

## Raw sweeps (tok/s)
Temp 0, low effort. short = new code, long = new code after 40K tokens, edit = reprint a file.

| Config | short | long | edit | read |
| :-- | :-- | :-- | :-- | :-- |
| 8-bit, no draft | 42 | 40 | 41 | 3,063 |
| 8-bit, draft 3 | 97 | 96 | 101 | 2,839 |
| 8-bit, draft 6, stock build | 145 | 152 | 162 | 1,476 |
| 8-bit, draft 6 | 145 | 148 | 163 | 2,837 |
| 8-bit, draft 15 | 173 | 163 | 202 | 2,845 |
| 8-bit, draft 15 + ngram | 173 | 165 | 327 | 2,850 |
| 8-bit, draft 15 + ngram + `-bs` | 182 | 178 | 376 | 2,834 |
| 8-bit, draft 7 prob + ngram + `-bs` | 159 | 173 | 375 | 2,840 |
| 4-bit, draft 6 | 213 | 190 | 213 | 2,746 |
| 4-bit, draft 15 | 265 | 222 | 268 | 2,745 |
| 4-bit, draft 15 + ngram | 260 | 226 | 380 | 2,744 |

Temp 1.0, `xhigh`, 8-bit: 7 prob+bs 90.3, 5 prob+bs 90.7, 4 prob+bs 86.9, 15 prob+bs 85.8, 7 bs 83.6, 5 bs 82.6, 7 prob 86.3, 10 prob 79.2, 15 p-min 68.7. 4-bit 7 prob+bs: 125.7 (114 on a second prompt set; 5 = 114.5, 10 = 99.8).

## Traps
- Stopping llama-server takes 25+ s: it saves chats to disk. Wait for exit before starting another or VRAM runs out.
- Keep `/usr/lib64-nvidia` in `LD_LIBRARY_PATH` or CUDA is not found.
- `pkill -f keepalive_proxy.py` inside a shell kills that shell. Anchor it: `pkill -f "^python3 keepalive_proxy.py"`.
- Colab page can show a cell as queued forever. Reload the page; the VM and tunnel survive.

## To try next
0. **First next session: fix the 3-4 agent dip** (user runs up to 4 agents, 8 at most). Now 154-216 total at 4 because agents split across two engines. Draft length 3 gave 250 total at 4 in one sweep, vs 166 with 7. Run `scripts/colab_tune_agents.py` on the VM (~10 min, Glimmer offline), then set `DRAFT` and `SOLO_MAX` defaults in `colab_glimmer.sh`.
1. **Not yet tested: a fresh VM boot, a G4, and an L4** with this cell (logic is there; L4 gets one server, 262K ctx shared).
2. G4: `NVFP4` GGUF (native on Blackwell). The A100 patch does not apply there.
3. Save the patched `libggml-cuda.so` somewhere permanent to skip the 12 min background build.
4. vLLM or SGLang for swarms (Meta's NVFP4/INT4 weights): built for batching, may beat 594.
5. Re-check llama.cpp: PR 35247 merge, PR 35154 (separate cache type for sliding layers), per-request speculative settings, issue 35260 (draft acceptance past 2K tokens).
