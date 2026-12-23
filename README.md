<div align="center">

<img src="./assets/hero-banner.png" alt="Colab Local LLM — workstation connected via luminous cyan-and-indigo tunnel arc to an amber-lit GPU compute block with dual-engine glass layers" width="100%" />

# Colab Local LLM

**Run open-weight, long-context LLMs on rented Google Colab GPUs and route them straight into your local terminal, OpenCode, T3 Code, and Hermes as if they were local.**

[![Context](https://img.shields.io/badge/Context-262K_Tokens-6366F1?style=for-the-badge&labelColor=0F172A)](#highlights)
[![Throughput](https://img.shields.io/badge/A100_Swarm-490_tok%2Fs-F59E0B?style=for-the-badge&labelColor=0F172A)](#measured-performance)
[![Python](https://img.shields.io/badge/Python-3.10+-22D3EE?style=for-the-badge&labelColor=0F172A&logo=python&logoColor=white)](#project-structure)
[![Inference](https://img.shields.io/badge/Engines-llama.cpp_%7C_Ollama-6366F1?style=for-the-badge&labelColor=0F172A)](#how-it-works)
[![Tunnel](https://img.shields.io/badge/Tunnel-Cloudflare-F59E0B?style=for-the-badge&labelColor=0F172A&logo=cloudflare&logoColor=white)](#how-it-works)
[![Stars](https://img.shields.io/github/stars/Otterdays/AI-colab-pro-gpu-ollama-llm-cloudflare-tunnel?style=for-the-badge&labelColor=0F172A&color=10B981&logo=github&logoColor=white)](https://github.com/Otterdays/AI-colab-pro-gpu-ollama-llm-cloudflare-tunnel/stargazers)
[![Last Commit](https://img.shields.io/github/last-commit/Otterdays/AI-colab-pro-gpu-ollama-llm-cloudflare-tunnel?style=for-the-badge&labelColor=0F172A&color=22D3EE)](https://github.com/Otterdays/AI-colab-pro-gpu-ollama-llm-cloudflare-tunnel/commits)

<p align="center">
  <a href="#highlights">Highlights</a> &nbsp;·&nbsp;
  <a href="#how-it-works">How It Works</a> &nbsp;·&nbsp;
  <a href="#measured-performance">Performance</a> &nbsp;·&nbsp;
  <a href="#quick-start">Quick Start</a> &nbsp;·&nbsp;
  <a href="#usage">Usage</a> &nbsp;·&nbsp;
  <a href="#project-structure">Structure</a> &nbsp;·&nbsp;
  <a href="#notes">Notes</a>
</p>

</div>

---

## Highlights

Built for long-context coding and multi-agent game-dev workflows without burning local VRAM or hitting Cloudflare Quick Tunnel timeouts.

| Capability | What It Gives You |
| :--- | :--- |
| **One-Paste Colab Setup** | [`notebooks/glimmer_cell.py`](./notebooks/glimmer_cell.py) deploys Muse Glimmer 1.5 (4-bit QAT) on any Colab GPU with 22+ GB VRAM (A100/G4 best). |
| **Dual-Engine Solo + Swarm Routing** | [`scripts/keepalive_proxy.py`](./scripts/keepalive_proxy.py) routes ≤2 concurrent requests to a DFlash-2 drafting solo engine and larger crowds to a non-drafting swarm engine. |
| **HTTP 524 Timeout Immunity** | Zero-dependency relay sends leading JSON spaces / SSE `: keepalive` heartbeats so 100K–230K token prefills never drop through Cloudflare Quick Tunnels. |
| **262K Context + RAM/Disk Cache** | Keeps hot prompts in RAM and `/mnt/local-scratch` — returning to a 13K-token chat after 5 other sessions re-reads only 5 tokens in ~0.2 s. |
| **Single-Command Local Wiring** | [`scripts/use_tunnel.py`](./scripts/use_tunnel.py) updates `.env`, OpenCode (used by T3 Code), and Hermes in one step with automatic `.bak` backups. |
| **Zero-Dependency Benchmarks** | Includes solo prefill/needle testing ([`scripts/bench.py`](./scripts/bench.py)) and concurrent load testing ([`scripts/swarm_bench.py`](./scripts/swarm_bench.py)). |

> [!TIP]
> Live session state and active accelerator decisions live in [`current-process.md`](./current-process.md). For an illustrated plain-English guide to Colab GPUs, open [`website/index.html`](./website/index.html).

---

## How It Works

Cloudflare Quick Tunnels drop any HTTP request that stays silent for ~100 s (`HTTP 524`). The local-friendly keep-alive relay sits in front of the inference engines, emits harmless heartbeats during long prefills, and splits solo vs. swarm traffic automatically.

```mermaid
flowchart LR
    A["chat.py / OpenCode / T3 Code / Hermes"] --> B["Cloudflare Quick Tunnel"]
    B --> C["keepalive_proxy.py (:11435)"]
    C -->|"<= 2 in flight"| D["Solo llama-server (:8081) + DFlash-2"]
    C -->|"swarm load"| E["Swarm llama-server (:8082) no draft"]
    D --> F["RAM & local-scratch prompt cache"]
    E --> F
```

---

## Measured Performance

Current setup (**Muse Glimmer 1.5 30B, 4-bit QAT, 262K ctx**) measured on **A100-SXM4-80GB High-RAM** through the Cloudflare tunnel at real settings (`temp 1.0`, `xhigh` thinking, 800-token answers):

| Concurrent Chats | Total Throughput | Per-Chat Throughput |
| :--- | :--- | :--- |
| 1 chat | 100 tok/s (incl. network) | 118 tok/s |
| 2 chats | 147 tok/s | 88 tok/s |
| 4 chats | 154–216 tok/s | 46 tok/s |
| 8 chats | 388 tok/s | 54 tok/s |
| 16 chats | **490 tok/s** (594 with no solo traffic) | 36–42 tok/s |

- **Long-context prefill:** 2,655 tok/s at 51K, 1,841 tok/s at 230K (128 s to first token).
- **Needle recall:** `PASS` at 4.7K, 51K, and 230K tokens.
- **Tuning details & raw sweeps:** [`docs/OPTIMIZATIONS.md`](./docs/OPTIMIZATIONS.md).

---

## Quick Start

### 1. Start the Colab Runtime (Muse Glimmer 1.5)

1. Open Google Colab, select **G4** or **A100** (**Runtime → Change runtime type**), and click **Connect**.
2. Paste [`notebooks/glimmer_cell.py`](./notebooks/glimmer_cell.py) into a notebook cell and run it.
3. Copy the `https://<id>.trycloudflare.com` URL printed at the end.

### 2. Point Your Local Machine at the Tunnel

```bash
python3 scripts/use_tunnel.py https://<id>.trycloudflare.com --model glimmer --ctx 262144
```

Then start chatting from your terminal:

```bash
python3 scripts/chat.py
```

<details>
<summary><strong>Legacy Caveling-2-Mini / Ollama Setup</strong></summary>

1. In Colab, select a GPU (T4 or L4) and run [`scripts/colab_bootstrap.py`](./scripts/colab_bootstrap.py) with `keepalive_proxy.py` in `/content`, or use [`notebooks/colab_ollama_tunnel.ipynb`](./notebooks/colab_ollama_tunnel.ipynb).
2. Wire your local tools to the printed tunnel URL:

```bash
python3 scripts/use_tunnel.py https://<id>.trycloudflare.com
python3 scripts/chat.py
```

On an L4, Caveling-2-Mini IQ3_S reaches 393K context at 100% GPU (~49.5 tok/s decode, 755 tok/s prefill at 43K).

</details>

> [!IMPORTANT]
> When you finish a session, run **Runtime → Disconnect and delete runtime** in Colab so the GPU stops consuming compute units.

---

## Usage

### Coding Agents & OpenAI-Compatible Clients

| Tool | Configuration |
| :--- | :--- |
| **OpenCode** | Select model `colab/glimmer` (or `colab/caveling-2-mini` on legacy setup) |
| **T3 Code** | Routes automatically through its OpenCode provider (`colab/glimmer`) |
| **Hermes** | `hermes chat --model glimmer` (or `--model caveling`) |
| **Any OpenAI-compatible app** | Base URL `<tunnel URL>/v1`, any non-empty API key, model `glimmer` |

### Local Environment File

Copy [`.env.example`](./.env.example) to `.env` if configuring manually (`.env` is gitignored):

| Variable | Default / Example | Purpose |
| :--- | :--- | :--- |
| `COLAB_OLLAMA_URL` | `https://your-tunnel-url.trycloudflare.com` | Active Cloudflare Quick Tunnel URL (changes every session) |
| `COLAB_MODEL` | `caveling-2-mini` | Default model alias for `scripts/chat.py` and `scripts/bench.py` |
| `COLAB_NUM_CTX` | *(unset — optional)* | Per-request context length override |

### Benchmarking & Tuning Commands

```bash
# Single-slot prefill, decode, TTFT, and needle recall benchmark
python3 scripts/bench.py --sizes 4000,43000,100000,200000 --label a100-4bit

# Concurrent solo + swarm throughput benchmark through the tunnel
python3 scripts/swarm_bench.py --par 1,4,8,16

# Rebuild notebooks/glimmer_cell.py after editing keepalive_proxy.py or colab_glimmer.sh
python3 scripts/make_glimmer_cell.py
```

---

## Project Structure

```text
colab-local-llm/
├── assets/
│   └── hero-banner.png           # README hero artwork
├── docs/
│   ├── DISCOVERY.md              # Dated log of experiments and findings
│   ├── MODELS.md                 # Candidate model catalog across GPUs & TPU v6e-1
│   └── OPTIMIZATIONS.md          # A100 tuning notes, raw sweeps, and next ideas
├── notebooks/
│   ├── colab_ollama_tunnel.ipynb # Legacy Ollama + tunnel notebook
│   └── glimmer_cell.py           # One-paste Colab cell for Muse Glimmer 1.5
├── scripts/
│   ├── bench.py                  # Prefill, decode, TTFT, and needle benchmark
│   ├── chat.py                   # Zero-dependency streaming CLI chat client
│   ├── colab_bootstrap.py        # One-shot Ollama + relay + tunnel setup (legacy)
│   ├── colab_glimmer.sh          # Server startup & dual-engine config for Colab VM
│   ├── colab_sweep.py            # Automated llama-server config sweep (run on VM)
│   ├── colab_tune_agents.py      # Draft length / SOLO_MAX tuner (run on VM)
│   ├── keepalive_proxy.py        # Stdlib HTTP 524 keep-alive + solo/swarm relay
│   ├── make_glimmer_cell.py      # Regenerates notebooks/glimmer_cell.py
│   ├── swarm_bench.py            # Concurrent throughput benchmark via tunnel
│   └── use_tunnel.py             # Wires .env, OpenCode, T3 Code, and Hermes
├── website/
│   └── index.html                # Visual guide to Colab accelerators and tradeoffs
├── .env.example                  # Template for local tunnel URL configuration
├── AGENTS.md                     # Technical reference, rules, and measured baselines
├── current-process.md            # Live runtime state and open decisions
└── README.md                     # Project documentation
```

---

## Notes

- **Silent GPU fallback:** Colab can assign a T4 even when requesting a faster GPU. Always confirm with `!nvidia-smi -L` before loading a large model.
- **Ephemeral, unauthenticated URLs:** Every Cloudflare Quick Tunnel URL changes on restart and carries no password — keep it private.
- **Compute unit burn rates (approx.):** T4 ~2.2 units/hr, L4 ~2.7 units/hr, TPU `v6e-1` ~4.1 units/hr, A100 ~10.5–15 units/hr.
- **Documentation & Status:** See [`AGENTS.md`](./AGENTS.md) for rules and full baselines, and [`current-process.md`](./current-process.md) for live status.
- **License:** No `LICENSE` file is currently included in this repository.

<div align="center">

<sub><a href="#colab-local-llm">Back to top ↑</a></sub>

</div>
