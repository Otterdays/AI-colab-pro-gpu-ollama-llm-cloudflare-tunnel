# Colab Local LLM

Run a strong open-weight LLM on a rented Colab GPU and use it from this computer as if it were local, with a long context for game-dev work.

**Status:** see [current-process.md](current-process.md). For a picture-book guide to the Colab machines, open [website/index.html](website/index.html).

## How it works
```
your terminal / editor  →  public tunnel URL  →  Colab GPU running Ollama + the model
```
- **Model:** [Caveling-2-Mini](https://huggingface.co/caveman-so/caveling-2-mini), a faster-thinking version of Inkling-2-Mini that handles code, images and tool calls.
- **Cost:** Colab Pro compute units (~200/mo). A T4 uses ~2.2 units/hr, an L4 ~2.7/hr, and a **TPU `v6e-1`** ~4.1/hr (32 GB HBM, A100-class speed — requires `vllm-tpu` instead of Ollama).
- **Target Context:** **150K–300K tokens (250K sweet spot)** for game-dev work (on a T4, Caveling hits ~120K at 100% GPU; see [docs/MODELS.md](docs/MODELS.md) for the full 250K-ready model list across GPUs and `v6e-1` TPU).

## Using it
1. **In Colab:** choose a GPU (**Runtime → Change runtime type**), click **Connect**, and run the setup. An agent can do this with `scripts/colab_bootstrap.py`. It prints a tunnel URL.
2. **On this computer:** point everything at that URL, then chat:
   ```bash
   python3 scripts/use_tunnel.py https://<rand>.trycloudflare.com
   python3 scripts/chat.py
   ```
3. **Coding agents:** OpenCode model `colab/caveling-2-mini`; T3 Code via its OpenCode agent; Hermes `hermes chat --model caveling`. **Other apps** (OpenAI-compatible): base URL `<tunnel URL>/v1`, any API key, model `caveling-2-mini`.
4. **When done:** in Colab, **Runtime → Disconnect and delete runtime**, or the GPU keeps using units.

## Good to know
- Colab sometimes gives you a T4 even when you ask for something better, and it doesn't make this obvious.
- The tunnel URL changes every session and has no password, so keep it private.
- Reading a fresh 100K-token prompt: ~10 min on a T4, much faster on an L4 (755 tok/s at 43K). Follow-up questions are fast.

## Where things are
| File | What |
| :-- | :-- |
| [current-process.md](current-process.md) | What's happening now and what's being decided |
| [AGENTS.md](AGENTS.md) | Full technical details: models tried, measurements, rules |
| [docs/MODELS.md](docs/MODELS.md) | Prospective models catalog: release dates, benchmarks, sizes & expected speeds across all Colab GPUs/TPUs |
| [docs/DISCOVERY.md](docs/DISCOVERY.md) | Dated log of everything tried |
| [website/index.html](website/index.html) | Plain-English guide with charts |
| `scripts/`, `notebooks/` | Setup, relay and chat tools |
