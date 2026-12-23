#!/usr/bin/env python3
"""Solo and swarm (N requests at once) writing speed through the tunnel, at the model's real settings.

  python3 scripts/swarm_bench.py --par 1,4,8,16
"""
import argparse, json, os, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import chat  # noqa: E402

P = ["Write a Luau cooldown manager with server validation.", "Write a JavaScript A* pathfinder with diagonal moves.",
     "My Roblox game loses player data when servers shut down. Explain causes and design a fix.",
     "Write a Luau pet-following system with smooth movement.", "Design an XP curve and code it in Luau.",
     "Write a wave spawner in JavaScript.", "Write a Luau inventory with stacking and save support.",
     "Write a CSS and HTML shop menu for a game."]


def one(i, a, url):
    body = {"model": a.model, "messages": [{"role": "user", "content": f"{P[i % len(P)]} (variant {i})"}],
            "max_tokens": a.max_new, "reasoning_effort": a.effort}
    if a.draft is not None:
        body["speculative.n_max"] = a.draft
    req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json", "User-Agent": "curl/8"})
    d = json.load(urllib.request.urlopen(req, timeout=900))
    if "error" in d:
        raise RuntimeError(d["error"])
    return d["timings"]


def main():
    chat.load_dotenv(Path(__file__).resolve().parent.parent / ".env")
    p = argparse.ArgumentParser()
    p.add_argument("--par", default="1,4,8,16")
    p.add_argument("--model", default="glimmer")
    p.add_argument("--effort", default="xhigh")
    p.add_argument("--max-new", type=int, default=800)
    p.add_argument("--draft", type=int, help="force the draft length (default: relay auto-gear)")
    a = p.parse_args()
    url = os.environ["COLAB_OLLAMA_URL"].rstrip("/")
    for k in map(int, a.par.split(",")):
        t0 = time.time()
        with ThreadPoolExecutor(k) as ex:
            ts = list(ex.map(lambda i: one(i, a, url), range(max(2 * k, 4))))
        n, s = sum(t["predicted_n"] for t in ts), time.time() - t0
        each = sum(t["predicted_per_second"] for t in ts) / len(ts)
        print(f"{k:3d} at once: total {n / s:6.1f} tok/s | each {each:6.1f} tok/s | {n} tok in {s:.1f}s", flush=True)


if __name__ == "__main__":
    main()
