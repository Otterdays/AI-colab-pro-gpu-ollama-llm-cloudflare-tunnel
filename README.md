# Colab Local LLM

Run a strong open-weight LLM on a rented Colab GPU and use it from this computer as if it were local, with a long context for game-dev work.

**Status:** paused while choosing hardware. Nothing is running. See [current-process.md](current-process.md).

## How it works
```
your terminal / editor  →  public tunnel URL  →  Colab GPU running Ollama + the model
```
- **Model:** [Caveling-2-Mini](https://huggingface.co/caveman-so/caveling-2-mini), a faster-thinking version of Inkling-2-Mini that handles code, images and tool calls.
- **Cost:** Colab Pro compute units. A T4 uses ~2.2 units/hr, an L4 ~2.7/hr.
- **Context:** set to the most the GPU can hold. On a T4 that's ~120K tokens.

## Using it
1. **In Colab:** choose a GPU (**Runtime → Change runtime type**), click **Connect**, and run the setup. An agent can do this with `scripts/colab_bootstrap.py`. It prints a tunnel URL.
2. **On this computer:** put that URL in `.env` as `COLAB_OLLAMA_URL`, then:
   ```bash
   python3 scripts/chat.py
   ```
3. **Other apps** (editors, OpenAI-compatible tools): base URL `<tunnel URL>/v1`, any API key, model `caveling-2-mini`.
4. **When done:** in Colab, **Runtime → Disconnect and delete runtime**, or the GPU keeps using units.

## Good to know
- Colab sometimes gives you a T4 even when you ask for something better, and it doesn't make this obvious.
- The tunnel URL changes every session and has no password, so keep it private.
- A fresh 100K-token prompt takes ~10 min to read on a T4. Follow-up questions are fast.

## Where things are
| File | What |
| :-- | :-- |
| [current-process.md](current-process.md) | What's happening now and what's being decided |
| [AGENTS.md](AGENTS.md) | Full technical details: models tried, measurements, rules |
| [docs/MODELS.md](docs/MODELS.md) | Prospective models catalog: release dates, benchmarks, sizes & expected speeds across all Colab GPUs/TPUs |
| [docs/DISCOVERY.md](docs/DISCOVERY.md) | Dated log of everything tried |
| `scripts/`, `notebooks/` | Setup, relay and chat tools |
