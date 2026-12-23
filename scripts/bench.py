#!/usr/bin/env python3
"""Benchmark the tunneled model: prefill tok/s, decode tok/s, time to first token, needle recall.

Works against Ollama or llama-server (same detection as chat.py). Reads .env like chat.py.
Run it when nobody else is using the single slot. Each size sends a fresh, nonce-prefixed
prompt so the prefix cache cannot hide prefill cost.

  python3 scripts/bench.py                   # sizes 4K,43K,100K
  python3 scripts/bench.py --sizes 8000,43000,100000,200000 --label g4-nvfp4
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import chat  # noqa: E402


def build_prompt(target_tokens: int, nonce: str, code: str) -> str:
    # ~4 chars/token; each line is ~14 tokens. Real token count comes from the server stats.
    lines = max(1, target_tokens // 14)
    mid = lines // 2
    rng = random.Random(nonce)
    out = [f"[run {nonce}] Log excerpt follows."]
    for i in range(lines):
        out.append(f"entry {i}: module_{rng.randrange(10**6):06d} status=ok latency_ms={rng.randrange(1000)}")
        if i == mid:
            out.append(f"NOTE: the vault access code is {code}.")
    out.append("Question: what is the vault access code? Answer with the code only.")
    return "\n".join(out)


def run_one(base: str, model: str, ollama: bool, target: int, max_new: int) -> dict:
    nonce = f"{random.randrange(16**8):08x}"
    code = f"{random.choice('ABCDEFGH')}{random.randrange(1000, 9999)}-{random.choice('QRSTUVWX')}{random.randrange(100, 999)}"
    prompt = build_prompt(target, nonce, code)
    msgs = [{"role": "user", "content": prompt}]
    if ollama:
        url = f"{base}/api/chat"
        payload = {"model": model, "messages": msgs, "stream": True, "options": {"num_predict": max_new}}
    else:
        url = f"{base}/v1/chat/completions"
        payload = {"model": model, "messages": msgs, "stream": True, "max_tokens": max_new}
    t0 = time.time()
    ttft = None
    text = ""
    final: dict = {}
    with chat._open(url, payload, timeout=3600) as resp:
        chunks = (json.loads(l) for l in resp if l.strip()) if ollama else chat.openai_chunks(resp)
        for c in chunks:
            if "error" in c:
                raise RuntimeError(c["error"])
            m = c.get("message") or {}
            piece = (m.get("content") or "") + (m.get("thinking") or "")
            if piece and ttft is None:
                ttft = time.time() - t0
            text += (m.get("content") or "") + (m.get("thinking") or "")
            if c.get("done"):
                final = c
    total = time.time() - t0
    pc, pns = final.get("prompt_eval_count", 0), final.get("prompt_eval_duration", 0)
    ec, ens = final.get("eval_count", 0), final.get("eval_duration", 0)
    return {
        "target": target,
        "prompt_tokens": pc,
        "prefill_tok_s": pc / (pns / 1e9) if pns else None,
        "decode_tok_s": ec / (ens / 1e9) if ens else None,
        "ttft_s": ttft,
        "total_s": total,
        "needle": code in text,
    }


def main() -> int:
    chat.load_dotenv(Path(__file__).resolve().parent.parent / ".env")
    p = argparse.ArgumentParser()
    p.add_argument("--url", default=os.environ.get("COLAB_OLLAMA_URL", "").rstrip("/"))
    p.add_argument("--model", default=os.environ.get("COLAB_MODEL", chat.DEFAULT_MODEL))
    p.add_argument("--sizes", default="4000,43000,100000", help="comma list of target prompt tokens")
    p.add_argument("--max-new", type=int, default=1500, help="cap on generated tokens (reasoning counts)")
    p.add_argument("--label", default="", help="free-text tag for the results line")
    a = p.parse_args()
    if not a.url:
        sys.exit("No URL: set COLAB_OLLAMA_URL in .env or pass --url")
    ollama = chat.is_ollama(a.url)
    print(f"# {a.label or a.model} | {a.url} | {'ollama' if ollama else 'llama-server'} | {time.strftime('%F %T')}")
    print(f"{'target':>8} {'prompt_tok':>10} {'prefill t/s':>12} {'decode t/s':>11} {'TTFT s':>8} {'total s':>8} needle")
    for size in [int(s) for s in a.sizes.split(",")]:
        try:
            r = run_one(a.url, a.model, ollama, size, a.max_new)
        except Exception as exc:  # keep going so one failure doesn't lose earlier rows
            print(f"{size:>8}  FAILED: {exc}")
            continue
        f = lambda v, d=1: f"{v:.{d}f}" if v is not None else "?"
        print(f"{r['target']:>8} {r['prompt_tokens']:>10} {f(r['prefill_tok_s']):>12} {f(r['decode_tok_s']):>11} "
              f"{f(r['ttft_s']):>8} {f(r['total_s']):>8} {'PASS' if r['needle'] else 'MISS'}")
    if ollama:
        for m in chat.request_json(f"{a.url}/api/ps", timeout=30).get("models", []):
            size, vram = m.get("size", 0), m.get("size_vram", 0)
            print(f"# loaded {m.get('name')} ctx={m.get('context_length', '?')} gpu={100 * vram / size:.0f}%" if size else "")
    return 0


if __name__ == "__main__":
    sys.exit(main())
