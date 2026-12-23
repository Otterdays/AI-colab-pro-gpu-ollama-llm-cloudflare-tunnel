#!/usr/bin/env python3
"""Point local tools at the current Colab tunnel (URL changes every session).

    python3 scripts/use_tunnel.py https://<rand>.trycloudflare.com [--ctx 122880] [--model qwen4]

Updates:
  .env                              COLAB_OLLAMA_URL
  ~/.config/opencode/opencode.json  provider "colab" (also used by T3 Code via its OpenCode provider)
  ~/.hermes/config.yaml             providers.colab + model_aliases.caveling (via `hermes config set`)
Backs up each file it touches to <file>.bak once. Context defaults to the live num_ctx from /api/ps.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODEL = "caveling-2-mini"  # override with --model
NAMES = {"caveling-2-mini": ("Caveling-2-Mini", "caveling"), "qwen4": ("Qwen4-35B-A3B", "qwen4"),
         "glimmer": ("Muse Glimmer 1.5", "glimmer")}  # label, Hermes alias
OPENCODE = Path.home() / ".config/opencode/opencode.json"


def backup(p: Path) -> None:
    b = p.with_name(p.name + ".bak")
    if p.exists() and not b.exists():
        shutil.copy2(p, b)


def live_ctx(url: str) -> int | None:
    try:
        with urllib.request.urlopen(f"{url}/api/ps", timeout=20) as r:
            models = json.load(r).get("models", [])  # loaded name may be the alias or its HF source
            if models:
                return int(models[0]["context_length"])
    except Exception:
        pass
    return None


def set_env(url: str) -> None:
    env = ROOT / ".env"
    text = env.read_text() if env.exists() else ""
    lines = [l for l in text.splitlines() if not l.startswith("# STALE")]
    out, done = [], False
    for l in lines:
        if l.startswith("COLAB_OLLAMA_URL="):
            l, done = f"COLAB_OLLAMA_URL={url}", True
        out.append(l)
    if not done:
        out.insert(0, f"COLAB_OLLAMA_URL={url}")
    out = [l for l in out if not l.startswith("COLAB_MODEL=")] + [f"COLAB_MODEL={MODEL}"]
    env.write_text("\n".join(out) + "\n")
    print(f".env -> {url}")


def set_opencode(url: str, ctx: int) -> None:
    OPENCODE.parent.mkdir(parents=True, exist_ok=True)
    cfg = json.loads(OPENCODE.read_text()) if OPENCODE.exists() else {"$schema": "https://opencode.ai/config.json"}
    backup(OPENCODE)
    cfg.setdefault("provider", {})["colab"] = {
        "npm": "@ai-sdk/openai-compatible",
        "name": "Colab",
        "options": {"baseURL": f"{url}/v1", "apiKey": "ollama", "timeout": False},
        "models": {MODEL: {"name": f"{NAMES.get(MODEL, (MODEL, MODEL))[0]} (Colab)", "tool_call": True, "reasoning": True,
                           "limit": {"context": ctx, "output": 32768}}},
    }
    OPENCODE.write_text(json.dumps(cfg, indent=2) + "\n")
    print(f"OpenCode provider colab -> {url}/v1 (model colab/{MODEL}, ctx {ctx})")


def set_hermes(url: str, ctx: int) -> None:
    if not shutil.which("hermes"):
        print("hermes not installed; skipped")
        return
    path = subprocess.run(["hermes", "config", "path"], capture_output=True, text=True).stdout.strip()
    if path:
        backup(Path(path))
    provider = {"api": f"{url}/v1", "api_key": "ollama", "transport": "openai_chat", "discover_models": False,
                "models": {MODEL: {"context_length": ctx}}}
    alias = {"model": MODEL, "provider": "colab"}
    name = NAMES.get(MODEL, (MODEL, MODEL))[1]
    for key, val in (("providers.colab", provider), (f"model_aliases.{name}", alias)):
        r = subprocess.run(["hermes", "config", "set", key, json.dumps(val)], capture_output=True, text=True)
        if r.returncode:
            sys.exit(f"hermes config set {key} failed: {r.stderr or r.stdout}")
    print(f"Hermes provider colab -> {url}/v1 (alias '{name}', ctx {ctx})")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("url")
    p.add_argument("--ctx", type=int, help="context length to advertise (default: live num_ctx)")
    p.add_argument("--model", help="model name served by the tunnel (default: caveling-2-mini)")
    a = p.parse_args()
    global MODEL
    MODEL = a.model or MODEL
    url = a.url.rstrip("/")
    if not re.match(r"^https://[a-z0-9-]+\.trycloudflare\.com$", url):
        sys.exit("Expected https://<rand>.trycloudflare.com")
    ctx = a.ctx or live_ctx(url) or 122880
    set_env(url)
    set_opencode(url, ctx)
    set_hermes(url, ctx)


if __name__ == "__main__":
    main()
