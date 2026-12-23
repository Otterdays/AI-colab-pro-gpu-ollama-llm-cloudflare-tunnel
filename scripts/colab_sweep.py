#!/usr/bin/env python3
"""Speed sweep for llama-server, run ON the Colab VM (/content). One server start per config.

Three workloads, temperature 0, low effort, real source code as context:
  short = write code from a short prompt
  long  = ~40K+ tokens of code in context, write new code   (also gives prefill speed)
  edit  = reprint a file with a small change                (n-gram drafting territory)
  conc  = optional: N short requests at once, total tok/s   (configs with par=N)

usage: python3 -u colab_sweep.py configs.json     # {"name": {"bin":dir, "m":gguf, "args":"...", "par":1}}
Appends JSON lines to /content/sweep.jsonl.
"""
import json, os, shlex, subprocess, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

PORT = 8099
SRC = "/content/llama.cpp"


def read(path, limit):
    return open(os.path.join(SRC, path), errors="replace").read()[:limit]


def ask(prompt, n):
    body = {"messages": [{"role": "user", "content": prompt}], "max_tokens": n, "temperature": 0,
            "reasoning_effort": "low"}
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=900))["timings"]


def fmt(t):
    dn = t.get("draft_n") or 0
    return {"tg": round(t["predicted_per_second"], 1), "n": t["predicted_n"],
            "acc": round((t.get("draft_n_accepted") or 0) / dn, 2) if dn else None}


SHORT = "Write a JavaScript class for a 2D game inventory with add, remove, stack limits, serialize and load. Code only."
LONG = ("Here is source code:\n" + read("common/arg.cpp", 170_000)
        + "\n\nWrite a new, self-contained C++ helper that parses a comma-separated list of key=value options "
          "in the same style as this file, with error handling and three usage examples. Code only.")
EDIT = ("```cpp\n" + read("common/sampling.cpp", 9_000)
        + "\n```\nReprint this code exactly, but rename every variable called `result` to `out`. Code only.")


def run(name, c):
    env = dict(os.environ, LD_LIBRARY_PATH=c["bin"] + ":" + os.environ.get("LD_LIBRARY_PATH", ""))
    cmd = [c["bin"] + "/llama-server", "-m", c["m"], "--port", str(PORT), "-c", "262144", "-ngl", "999",
           "-fa", "on", "--fit", "off", "--jinja"] + shlex.split(c["args"])
    if not any(a in cmd for a in ("-np", "--parallel")):
        cmd += ["-np", "1"]
    log = open("/content/sweep_server.log", "w")
    p = subprocess.Popen(cmd, env=env, stdout=log, stderr=log)
    row = {"name": name}
    try:
        t0 = time.time()
        while True:
            if p.poll() is not None or time.time() - t0 > 400:
                row["error"] = open("/content/sweep_server.log", errors="replace").read()[-600:]
                return row
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=3); break
            except OSError:
                time.sleep(1)
        row["load_s"] = round(time.time() - t0)
        ask("Say hi.", 16)
        row["short"] = fmt(ask(SHORT, 900))
        t = ask(LONG, 900)
        row["long"] = fmt(t)
        row["prefill"] = {"tokens": t["prompt_n"], "tps": round(t["prompt_per_second"])}
        row["edit"] = fmt(ask(EDIT, 1800))
        par = c.get("par", 1)
        if par > 1:
            t0 = time.time()
            with ThreadPoolExecutor(par) as ex:
                n = sum(x["predicted_n"] for x in ex.map(lambda i: ask(f"Task {i}. " + SHORT, 700), range(par)))
            row["conc"] = {"par": par, "total_tps": round(n / (time.time() - t0), 1)}
        row["vram_mib"] = int(subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]).split()[0])
    except Exception as e:  # keep sweeping
        row["error"] = repr(e)
    finally:
        p.terminate()
        try:
            p.wait(30)
        except subprocess.TimeoutExpired:
            p.kill(); p.wait()
    return row


if __name__ == "__main__":
    for name, c in json.load(open(sys.argv[1])).items():
        row = run(name, c)
        print(json.dumps(row), flush=True)
        with open("/content/sweep.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")
