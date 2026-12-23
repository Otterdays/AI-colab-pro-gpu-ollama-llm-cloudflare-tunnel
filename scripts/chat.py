#!/usr/bin/env python3
"""Zero-dependency CLI client for your Colab-tunneled LLM (Ollama or llama.cpp's llama-server).

Replies are streamed. Cloudflare Quick Tunnels drop any request that sends nothing
back for ~100 s (HTTP 524), which a non-streamed reasoning model easily exceeds.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

DEFAULT_MODEL = "caveling-2-mini"


def load_dotenv(env_path: Path) -> None:
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def _open(url: str, payload: dict | None, timeout: int):
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data else "GET")
    try:
        return urllib.request.urlopen(req, timeout=timeout)
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        hint = " (Cloudflare timeout: the server sent nothing for ~100 s)" if exc.code == 524 else ""
        raise RuntimeError(f"HTTP {exc.code} from {url}{hint}: {body}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Could not reach {url}: {exc.reason}") from exc


def request_json(url: str, payload: dict | None = None, timeout: int = 60) -> dict:
    with _open(url, payload, timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def format_stats(resp: dict) -> str:
    eval_count = resp.get("eval_count", 0)
    eval_ns = resp.get("eval_duration", 0)
    prompt_count = resp.get("prompt_eval_count", 0)
    prompt_ns = resp.get("prompt_eval_duration", 0)
    parts: list[str] = []
    if eval_count and eval_ns:
        parts.append(f"decode: {eval_count / (eval_ns / 1e9):.2f} tok/s ({eval_count} tok)")
    if prompt_count and prompt_ns:
        parts.append(f"prompt: {prompt_count / (prompt_ns / 1e9):.2f} tok/s ({prompt_count} tok)")
    total_ns = resp.get("total_duration", 0)
    if total_ns:
        parts.append(f"total: {total_ns / 1e9:.1f} s")
    return " | ".join(parts)


def is_ollama(base_url: str) -> bool:
    """llama-server has no /api/* routes, only the OpenAI-compatible /v1/*."""
    try:
        request_json(f"{base_url}/api/tags", timeout=30)
        return True
    except RuntimeError as exc:
        if "HTTP 404" in str(exc):
            return False
        raise


def openai_chunks(resp):
    """Turn a /v1/chat/completions SSE stream into Ollama-shaped chunks."""
    for raw in resp:
        line = raw.decode("utf-8").strip()
        if line.startswith("{"):  # relay passes upstream errors through as bare JSON
            yield json.loads(line)
        if not line.startswith("data:") or line.endswith("[DONE]"):
            continue
        data = json.loads(line[5:])
        if "error" in data:
            yield data
        delta = (data.get("choices") or [{}])[0].get("delta", {})
        chunk = {"message": {"thinking": delta.get("reasoning_content"), "content": delta.get("content")}}
        t = data.get("timings")
        if t:
            chunk.update(done=True, eval_count=t["predicted_n"], eval_duration=t["predicted_ms"] * 1e6,
                         prompt_eval_count=t["prompt_n"], prompt_eval_duration=t["prompt_ms"] * 1e6)
        yield chunk


def ping(base_url: str) -> int:
    if not is_ollama(base_url):
        models = request_json(f"{base_url}/v1/models", timeout=30).get("data", [])
        print(f"Connected to {base_url} (llama-server)")
        for m in models:
            print(f"  - {m.get('id')}  context={(m.get('meta') or {}).get('n_ctx', '?')}")
        return 0
    tags = request_json(f"{base_url}/api/tags", timeout=30)
    models = tags.get("models", [])
    print(f"Connected to {base_url}")
    if not models:
        print("No models installed yet.")
    else:
        print("Installed models:")
        for m in models:
            print(f"  - {m.get('name')} ({m.get('size', 0) / (1024**3):.1f} GB)")
    loaded = request_json(f"{base_url}/api/ps", timeout=30).get("models", [])
    for m in loaded:
        size, vram = m.get("size", 0), m.get("size_vram", 0)
        gpu = f"{100 * vram / size:.0f}% GPU" if size else "?"
        print(f"Loaded: {m.get('name')}  context={m.get('context_length')}  {gpu}")
    return 0


def run_chat(
    base_url: str,
    model: str,
    prompt: str | None,
    system: str | None,
    show_thinking: bool,
    num_ctx: int | None,
) -> int:
    messages: list[dict[str, str]] = []
    if system:
        messages.append({"role": "system", "content": system})

    ollama = is_ollama(base_url)

    def send_turn(user_text: str) -> None:
        messages.append({"role": "user", "content": user_text})
        payload: dict = {"model": model, "messages": messages, "stream": True}
        if num_ctx:
            payload["options"] = {"num_ctx": num_ctx}
        reply_parts: list[str] = []
        final: dict = {}
        in_thinking = False
        print()
        # No read timeout per chunk beyond 15 min: model load + long reasoning.
        route = "/api/chat" if ollama else "/v1/chat/completions"
        with _open(f"{base_url}{route}", payload, timeout=900) as resp:
            chunks = (json.loads(r) for r in resp if r.strip()) if ollama else openai_chunks(resp)
            for chunk in chunks:
                if "error" in chunk:
                    raise RuntimeError(chunk["error"])
                msg = chunk.get("message", {})
                thinking = msg.get("thinking")
                if thinking:
                    if show_thinking:
                        if not in_thinking:
                            sys.stdout.write("\033[2m[thinking]\n")
                            in_thinking = True
                        sys.stdout.write(thinking)
                        sys.stdout.flush()
                    elif not in_thinking:
                        sys.stdout.write("\033[2m(thinking…)\033[0m\n")
                        sys.stdout.flush()
                        in_thinking = True
                content = msg.get("content")
                if content:
                    if in_thinking and show_thinking:
                        sys.stdout.write("\033[0m\n\n")
                    in_thinking = False
                    reply_parts.append(content)
                    sys.stdout.write(content)
                    sys.stdout.flush()
                if chunk.get("done"):
                    final = chunk
                    break
        if in_thinking and show_thinking:
            sys.stdout.write("\033[0m")
        messages.append({"role": "assistant", "content": "".join(reply_parts)})
        print("\n")
        stats = format_stats(final)
        if stats:
            print(f"[{stats}]")

    if prompt is not None:
        send_turn(prompt)
        return 0

    print(f"Chatting with {model} @ {base_url}")
    print("Type 'exit' or Ctrl+D to quit.\n")
    while True:
        try:
            user_text = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            return 0
        if not user_text:
            continue
        if user_text.lower() in {"exit", "quit", "/exit", "/quit"}:
            return 0
        try:
            send_turn(user_text)
        except RuntimeError as exc:
            messages.pop()
            print(f"\nError: {exc}", file=sys.stderr)


def main() -> int:
    project_root = Path(__file__).resolve().parent.parent
    load_dotenv(project_root / ".env")

    parser = argparse.ArgumentParser(description="Chat with a Colab-tunneled Ollama model.")
    parser.add_argument(
        "--url",
        default=os.environ.get("COLAB_OLLAMA_URL", "").rstrip("/"),
        help="Base URL of the Colab Ollama tunnel (or set COLAB_OLLAMA_URL in .env)",
    )
    parser.add_argument(
        "--model",
        default=os.environ.get("COLAB_MODEL", DEFAULT_MODEL),
        help=f"Ollama model tag (default: {DEFAULT_MODEL})",
    )
    parser.add_argument("--prompt", help="Send a single prompt and exit.")
    parser.add_argument("--system", help="Optional system prompt.")
    parser.add_argument(
        "--effort",
        help="Reasoning effort 0.0-0.99 (e.g. 0.2 low, 0.99 xhigh); sent as the model card's "
        "'Thinking effort level' system line.",
    )
    parser.add_argument("--think", action="store_true", help="Print the model's reasoning as it streams.")
    parser.add_argument(
        "--num-ctx",
        type=int,
        default=int(os.environ["COLAB_NUM_CTX"]) if os.environ.get("COLAB_NUM_CTX") else None,
        help="Override context length (default: whatever the model alias was created with).",
    )
    parser.add_argument("--ping", action="store_true", help="Check connectivity and list models.")
    args = parser.parse_args()

    if not args.url:
        print(
            "Error: No tunnel URL set. Pass --url https://<id>.trycloudflare.com "
            "or set COLAB_OLLAMA_URL in .env",
            file=sys.stderr,
        )
        return 1

    system = args.system
    if args.effort:
        effort_line = f"Thinking effort level: {args.effort}"
        system = f"{effort_line}\n{system}" if system else effort_line

    base_url = args.url.rstrip("/")
    try:
        if args.ping:
            return ping(base_url)
        return run_chat(base_url, args.model, args.prompt, system, args.think, args.num_ctx)
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
