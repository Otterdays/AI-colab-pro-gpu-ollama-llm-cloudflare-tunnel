#!/usr/bin/env python3
"""Find the best draft length for 1, 2, 4 and 8 agents. Run ON the Colab VM after the Glimmer cell.

  python3 -u /content/colab_tune_agents.py      # about 10 min; Glimmer is OFFLINE while it runs
Then rerun the Glimmer cell with the winners: DRAFT=<n> SOLO_MAX=<agents on the drafting engine>.
Real settings only (temp 1.0, xhigh): temp 0 picks the wrong draft length.
"""
import glob, json, os, subprocess, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

B = os.path.dirname(glob.glob("/content/pre/llama-*/llama-server")[0])
RT = glob.glob("/content/pre/cudart*")[0]
M = "/content/m/"
P = ["Write a Luau cooldown manager with server validation.", "Write a JavaScript A* pathfinder with diagonal moves.",
     "My Roblox game loses player data when servers shut down. Explain causes and design a fix.",
     "Write a Luau pet-following system with smooth movement.", "Design an XP curve and code it in Luau.",
     "Write a wave spawner in JavaScript.", "Write a Luau inventory with stacking and save support.",
     "Write a CSS and HTML shop menu for a game."]
BASE = ("-ngl 999 -fa on -ctk f16 -ctv f16 --fit off --jinja -b 4096 -ub 2048 -bs -np 8 --kv-unified -c 262144 "
        "--temp 1.0 --top-p 0.95 --top-k 64 --port 8099")
SPEC = (f"-md {M}dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf -ngld 999 --spec-type ngram-mod,draft-dflash "
        "--spec-draft-sampling probabilistic --spec-ngram-mod-n-match 24 --spec-ngram-mod-n-min 24 "
        "--spec-ngram-mod-n-max 64 --spec-draft-n-max ")


def one(i):
    body = {"messages": [{"role": "user", "content": f"{P[i % 8]} (variant {i})"}], "max_tokens": 800,
            "seed": i, "reasoning_effort": "xhigh"}
    req = urllib.request.Request("http://127.0.0.1:8099/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=600))["timings"]["predicted_n"]


def test(name, args):
    env = dict(os.environ, LD_LIBRARY_PATH=f"{B}:{RT}:/usr/lib64-nvidia:" + os.environ.get("LD_LIBRARY_PATH", ""))
    log = open("/content/tune.log", "w")
    p = subprocess.Popen([B + "/llama-server", "-m", M + "Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf"] + (BASE + " " + args).split(),
                         env=env, stdout=log, stderr=log)
    row = {"name": name}
    try:
        for _ in range(180):
            if p.poll() is not None:
                raise RuntimeError(open("/content/tune.log").read()[-300:])
            try:
                urllib.request.urlopen("http://127.0.0.1:8099/health", timeout=3); break
            except OSError:
                time.sleep(1)
        one(99)
        for k in (1, 2, 4, 8):
            t0 = time.time()
            with ThreadPoolExecutor(k) as ex:
                n = sum(ex.map(one, range(max(2 * k, 8))))
            row[f"{k}_agents"] = round(n / (time.time() - t0), 1)
    except Exception as e:
        row["error"] = repr(e)
    finally:
        p.terminate(); p.wait()
    return row


if __name__ == "__main__":
    subprocess.run(["pkill", "-x", "llama-server"])
    while subprocess.run(["pgrep", "-x", "llama-server"], capture_output=True).returncode == 0:
        time.sleep(1)
    for n in (2, 3, 4, 5, 7):
        print(json.dumps(test(f"draft {n}", SPEC + str(n))), flush=True)
    print(json.dumps(test("no draft (swarm engine)", "")), flush=True)
    print("TUNE_DONE: now rerun the Glimmer cell")
