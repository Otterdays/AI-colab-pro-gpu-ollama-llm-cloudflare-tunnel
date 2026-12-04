#!/usr/bin/env python3
"""One-shot Colab setup: Ollama (long-context env) + model alias + keep-alive relay + Cloudflare tunnel.

Run inside a Colab GPU runtime, with keepalive_proxy.py in the same folder:

    !python3 /content/colab_bootstrap.py                      # default model, auto-sized context, tunnel
    !python3 /content/colab_bootstrap.py --source hf.co/caveman-so/caveling-2-mini-GGUF:Q4_K_M --alias caveling-2-mini-q4 --no-tunnel

Steps are idempotent: tools already installed / servers already running are reused.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import time
import urllib.request
from pathlib import Path

API = "http://127.0.0.1:11434"
HERE = Path(__file__).resolve().parent
DEFAULT_SOURCE = "hf.co/caveman-so/caveling-2-mini-GSQ-RCO-GGUF:IQ3_S"
CTX_CANDIDATES = [1048576, 786432, 524288, 393216, 262144, 196608, 163840, 131072, 122880, 98304, 65536, 32768]
OLLAMA_ENV = {
    "OLLAMA_HOST": "0.0.0.0:11434",
    "OLLAMA_FLASH_ATTENTION": "1",   # required for a quantized KV cache
    "OLLAMA_KV_CACHE_TYPE": "q8_0",  # ~half the KV memory of f16, near-lossless
    "OLLAMA_KEEP_ALIVE": "-1",       # keep the model loaded between requests
    "OLLAMA_NUM_PARALLEL": "1",      # one slot: all KV memory goes to one long context
    "OLLAMA_MAX_LOADED_MODELS": "1",
}


def sh(cmd: str) -> None:
    print(f"$ {cmd}", flush=True)
    subprocess.run(cmd, shell=True, check=True, executable="/bin/bash")


def api(path: str, payload: dict | None = None, timeout: int = 900) -> dict:
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(API + path, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        lines = r.read().decode().strip().splitlines()
    last = json.loads(lines[-1]) if lines else {}
    if "error" in last:
        raise RuntimeError(last["error"])
    return last


def ollama_up() -> bool:
    try:
        api("/api/tags", timeout=2)
        return True
    except Exception:
        return False


def install() -> None:
    subprocess.run("nvidia-smi --query-gpu=name,memory.total --format=csv", shell=True)
    if not shutil.which("ollama"):
        sh("apt-get update -qq; apt-get install -y -qq zstd pciutils > /dev/null")
        sh("curl -fsSL https://ollama.com/install.sh | sh > /tmp/ollama-install.log 2>&1")
    if not shutil.which("cloudflared"):
        sh("curl -fsSL https://github.com/cloudflare/cloudflared/releases/latest/download/"
           "cloudflared-linux-amd64 -o /usr/local/bin/cloudflared && chmod +x /usr/local/bin/cloudflared")
    subprocess.run("ollama --version", shell=True)


def start_ollama(restart: bool) -> None:
    if ollama_up() and not restart:
        print("Ollama already running (pass --restart to re-apply env).")
        return
    subprocess.run(["pkill", "-x", "ollama"])
    time.sleep(2)
    env = {**os.environ, **OLLAMA_ENV}
    subprocess.Popen(["ollama", "serve"], stdout=open("/tmp/ollama.log", "w"), stderr=subprocess.STDOUT, env=env)
    for _ in range(60):
        if ollama_up():
            print("Ollama up with:", " ".join(f"{k}={v}" for k, v in OLLAMA_ENV.items()))
            return
        time.sleep(1)
    raise SystemExit("Ollama did not start; see /tmp/ollama.log")


def loaded_fit() -> tuple[float, int]:
    models = api("/api/ps")["models"]
    m = models[0]
    return 100 * m["size_vram"] / m["size"], m["size"]


def probe_ctx(source: str) -> int:
    """Largest candidate context that loads 100% on the GPU (CPU spill is far slower)."""
    for ctx in CTX_CANDIDATES:
        try:
            api("/api/generate", {"model": source, "prompt": "", "keep_alive": -1, "options": {"num_ctx": ctx}})
        except Exception as exc:
            print(f"  num_ctx={ctx:>8}: failed to load ({exc})", flush=True)
            continue
        pct, size = loaded_fit()
        print(f"  num_ctx={ctx:>8}: {pct:5.1f}% on GPU ({size / 1e9:.2f} GB)", flush=True)
        if pct >= 100:
            return ctx
    raise SystemExit("Even 32K context does not fit fully on the GPU")


def make_alias(alias: str, source: str, ctx: int) -> None:
    # HF imports of Inkling-family GGUFs carry stop tokens (<|content_text|>, <|end_message|>, ...) that the model
    # emits mid-reply, so every answer comes back empty. Clear them and use Ollama's built-in inkling2
    # renderer/parser, exactly like the official library/inkling-2-mini model.
    api("/api/create", {"model": alias, "from": source, "renderer": "inkling2", "parser": "inkling2",
                        "parameters": {"num_ctx": ctx, "temperature": 1.0, "top_p": 1.0, "stop": []},
                        "stream": False})
    api("/api/generate", {"model": alias, "prompt": "", "keep_alive": -1})  # load it now
    pct, _ = loaded_fit()
    print(f"Alias '{alias}' -> {source}, num_ctx={ctx}, {pct:.0f}% GPU", flush=True)


def start_tunnel() -> str:
    relay = HERE / "keepalive_proxy.py"
    if not relay.exists():
        raise SystemExit(f"Missing {relay}")
    subprocess.run(["pkill", "-x", "cloudflared"])
    subprocess.run(["pkill", "-f", "[k]eepalive_proxy.py"])
    time.sleep(1)
    subprocess.Popen(["python3", str(relay)], stdout=open("/tmp/relay.log", "w"), stderr=subprocess.STDOUT)
    subprocess.Popen(["cloudflared", "tunnel", "--url", "http://127.0.0.1:11435",
                      "--http-host-header", "127.0.0.1:11434", "--no-autoupdate"],
                     stdout=open("/tmp/cloudflared.log", "w"), stderr=subprocess.STDOUT)
    for _ in range(60):
        time.sleep(1)
        m = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", Path("/tmp/cloudflared.log").read_text())
        if m:
            url = m.group(0)
            break
    else:
        raise SystemExit("No tunnel URL in /tmp/cloudflared.log")
    for _ in range(20):
        try:
            with urllib.request.urlopen(f"{url}/api/tags", timeout=15) as r:
                if r.status == 200:
                    return url
        except Exception:
            time.sleep(2)
    print("WARNING: tunnel URL not reachable yet (DNS can lag a few seconds).")
    return url


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--source", default=DEFAULT_SOURCE, help="Ollama/HF model reference to pull")
    p.add_argument("--alias", default="caveling-2-mini", help="Ollama alias to create")
    p.add_argument("--ctx", type=int, help="Fixed num_ctx (skip auto-probe)")
    p.add_argument("--restart", action="store_true", help="Restart Ollama to re-apply env")
    p.add_argument("--no-tunnel", action="store_true", help="Skip relay + tunnel")
    a = p.parse_args()

    install()
    start_ollama(a.restart)
    print(f"Pulling {a.source} ...", flush=True)
    api("/api/pull", {"model": a.source, "stream": False}, timeout=7200)
    ctx = a.ctx or probe_ctx(a.source)
    make_alias(a.alias, a.source, ctx)
    if not a.no_tunnel:
        url = start_tunnel()
        print(f"\nLIVE TUNNEL URL: {url}\nPut it in .env as COLAB_OLLAMA_URL. No auth: keep it private.")


if __name__ == "__main__":
    main()
