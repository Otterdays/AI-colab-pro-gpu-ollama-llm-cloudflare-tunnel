#!/usr/bin/env python3
"""Race inference engines with ONE agent. Runs on the Colab VM.

  python3 -u solo_race.py llama:7 llama:15 muse:7 muse:15        # engine:draft length, main settings
  python3 -u solo_race.py --grid llama:7                         # temperature x effort on one engine
Speed = generated tokens / time from first token to last, streamed, same prompts for all.
"""
import glob, json, os, subprocess, sys, time, urllib.request

REL = os.environ.get("REL", "b13723")
P = ["Write a Luau cooldown manager module for Roblox with server validation.",
     "Write a JavaScript A* pathfinder for a grid with diagonal moves.",
     "My Roblox game loses player data when servers shut down. Explain the likely causes and design a fix.",
     "Write a Luau inventory with stacking and save support."]
MAIN = [(1.0, "xhigh")]
GRID = [(1.0, "xhigh"), (0.6, "xhigh"), (0.3, "xhigh"), (1.0, "high"), (0.6, "high"), (1.0, "low"), (0.3, "low")]


def one(port, model, prompt, temp, effort, n=600):
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": n, "temperature": temp,
            "top_p": 0.95, "top_k": 64, "reasoning_effort": effort, "stream": True,
            "stream_options": {"include_usage": True}}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    first = last = None
    used, t0 = 0, time.time()
    for line in urllib.request.urlopen(req, timeout=300):
        if not line.startswith(b"data:") or b"[DONE]" in line:
            continue
        d = json.loads(line[5:])
        if d.get("error"):
            raise RuntimeError(d["error"])
        used = (d.get("usage") or {}).get("completion_tokens", used)
        delta = (d.get("choices") or [{}])[0].get("delta") or {}
        if any(delta.get(k) for k in ("content", "reasoning_content", "reasoning")):
            last = time.time()
            first = first or last
    return used, last - first, first - t0, time.time() - t0


def start(spec):
    eng, n = spec.split(":")
    log = open(f"/content/race_{eng}.log", "w")
    env = dict(os.environ)
    if eng == "llama":
        b = os.path.dirname(glob.glob(f"/content/new/llama-{REL}*/llama-server")[0])
        rt = os.path.dirname(glob.glob(f"/content/new/cudart*{REL}*/libcudart.so*")[0])
        env["LD_LIBRARY_PATH"] = f"{b}:{rt}:/usr/lib64-nvidia"
        cmd = (f"{b}/llama-server -m /content/m/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf --port 8100 -c 65536 -np 1 -ngl 999 "
               f"-fa on --fit off --jinja -b 4096 -ub 2048 -bs -md /content/m/dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf "
               f"-ngld 999 --spec-type ngram-mod,draft-dflash --spec-draft-sampling probabilistic --spec-draft-n-max {n} "
               f"--spec-ngram-mod-n-match 24 --spec-ngram-mod-n-min 24 --spec-ngram-mod-n-max 64")
    else:
        cmd = f"/content/mi/bin/muse-inference serve --port 8100 --dflash --dflash-n-draft {n} --concurrency 1"
    p = subprocess.Popen(cmd.split(), env=env, stdout=log, stderr=log, start_new_session=True)
    t0 = time.time()
    while time.time() - t0 < 240:
        if p.poll() is not None:
            break
        try:
            m = json.load(urllib.request.urlopen("http://127.0.0.1:8100/v1/models", timeout=3))["data"][0]["id"]
            one(8100, m, "Say hi.", 1.0, "low", 16)
            return p, m, round(time.time() - t0)
        except Exception:
            time.sleep(1)
    print(spec, "FAILED:", open(log.name).read()[-900:], flush=True)
    stop(p)
    return None, None, None


def stop(p):
    try:
        os.killpg(p.pid, 15); p.wait(60)
    except (ProcessLookupError, subprocess.TimeoutExpired):
        try:
            os.killpg(p.pid, 9)
        except ProcessLookupError:
            pass
    time.sleep(2)


if __name__ == "__main__":
    args = sys.argv[1:]
    grid = "--grid" in args
    for spec in [a for a in args if a != "--grid"]:
        p, model, load = start(spec)
        if not p:
            continue
        for temp, effort in GRID if grid else MAIN:
            try:
                r = [one(8100, model, q, temp, effort) for q in P]
                tok, gen, wall = sum(x[0] for x in r), sum(x[1] for x in r), sum(x[3] for x in r)
                each = [round(x[0] / x[1]) for x in r]
                print(f"{spec:9s} temp {temp} {effort:6s} {tok / gen:6.1f} tok/s (with wait {tok / wall:6.1f}) each {each} load {load}s", flush=True)
            except Exception as e:
                print(spec, temp, effort, "ERROR", repr(e)[:300], open("/content/race_%s.log" % spec.split(":")[0]).read()[-500:], flush=True)
                break
        v = subprocess.run("nvidia-smi --query-gpu=memory.used --format=csv,noheader", shell=True, capture_output=True, text=True).stdout
        print(f"{spec:9s} VRAM {v.strip()}", flush=True)
        stop(p)
    print("RACE_DONE", flush=True)
