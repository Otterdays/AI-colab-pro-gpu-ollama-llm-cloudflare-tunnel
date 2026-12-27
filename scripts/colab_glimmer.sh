#!/usr/bin/env bash
# Muse Glimmer 1.5 on Colab, tuned. Run ON the VM in /content, next to keepalive_proxy.py.
#   bash colab_glimmer.sh          # Meta's 4-bit (QAT): fastest, about 2% quality loss
#   QUANT=q8 bash colab_glimmer.sh # 8-bit for hard problems (>=70 GB GPUs only)
#   DRAFT=4 SOLO_MAX=4 bash colab_glimmer.sh  # override draft length / engine switch point
# Boots on the official prebuilt llama.cpp, then on A100 builds the prefill patch in the
# background and swaps it in once the server has been idle for 60 s. Log: /content/patch.log
cd /content || exit 1
REL=b13526; T0=$(date +%s); el() { echo $(( $(date +%s) - T0 ))s; }
HF=https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF/resolve/main
GH=https://github.com/ggml-org/llama.cpp/releases/download/$REL
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
VRAM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
# G4 only (user rule, 2026-12-27). ANY_GPU=1 overrides, only if the user asks for it.
case "$GPU" in *"RTX PRO 6000"*) ;; *) [ "${ANY_GPU:-0}" = 1 ] || { echo "WRONG_GPU: got $GPU, need a G4 (RTX PRO 6000). Nothing installed. Delete this runtime."; exit 1; };; esac
[ "$VRAM" -ge 22000 ] || { echo "GPU too small: $GPU"; exit 1; }
if [ "$VRAM" -ge 70000 ]; then Q=${QUANT:-q4}; SWARM=16; KV=f16; else Q=q4; SWARM=0; KV=q8_0; fi
if [ "$Q" = q8 ]; then M=Muse-Glimmer-1.5-30B-Q8_0.gguf; D=dflash/dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf
else M=Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf; D=dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf; fi
if [ "$VRAM" -ge 70000 ]; then P=mmproj-Muse-Glimmer-1.5-30B-BF16.gguf; else P=mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf; fi
[ "$Q" = q8 ] && SWARM=0  # two 8-bit copies do not fit
echo "$GPU | $M | 262144 ctx per chat | swarm slots: $SWARM"

# 1. Downloads, all in parallel
mkdir -p m pre; PIDS=()
for f in "$M" "$D" "$P"; do wget -q -c -P m "$HF/$f" & PIDS+=($!); done
if [ ! -x pre/llama-$REL/llama-server ]; then
  for f in llama-$REL-bin-ubuntu-cuda-12.8-x64 cudart-llama-$REL-bin-ubuntu-cuda-12.8-x64; do
    (set -o pipefail; curl -fsSL $GH/$f.tar.gz | tar -xz -C pre) & PIDS+=($!); done
fi
command -v cloudflared >/dev/null || { curl -fsSL https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -o /usr/local/bin/cloudflared && chmod +x /usr/local/bin/cloudflared; }
for p in "${PIDS[@]}"; do wait $p || { echo DOWNLOAD_FAIL; exit 1; }; done
echo "downloads done $(el)"

# 2. Server launcher (reused by the patch swap)
SCR=/mnt/local-scratch; [ -d $SCR ] || SCR=/content
mkdir -p $SCR/kv $SCR/kv2
RAM=$(( $(awk '/MemTotal/{print int($2/1024)}' /proc/meminfo) * 25 / 100 ))
DISK=$(( $(df -Pm $SCR | awk 'NR==2{print $4}') * 30 / 100 ))
SOLO=4; SOLO_CTX=524288; [ "$VRAM" -ge 70000 ] || { SOLO=2; SOLO_CTX=262144; }
cat > serve.sh <<EOS
#!/usr/bin/env bash
# solo = speculative decoding, fastest for 1-2 chats (8081). swarm = plain batching, fastest for 3+ (8082).
cd /content; pkill -x llama-server; while pgrep -x llama-server >/dev/null; do sleep 1; done
B=/content/pre/llama-$REL
export LD_LIBRARY_PATH=\$B:/content/pre/cudart-llama-$REL-bin-ubuntu-cuda-12.8-x64:/usr/lib64-nvidia:\$LD_LIBRARY_PATH
COMMON="-m m/$M --mmproj m/$P -a glimmer --jinja -ngl 999 -fa on -ctk $KV -ctv $KV --fit off -b 4096 -ub 2048 -bs
  --kv-unified --kv-unified-per-slot 262144 --cache-ram $RAM --cache-disk-max-size $DISK --temp 1.0 --top-p 0.95 --top-k 64"
up() { for i in \$(seq 120); do curl -sf http://127.0.0.1:\$1/health >/dev/null && return 0; sleep 2; done; tail -n 15 \$2; return 1; }
nohup setsid \$B/llama-server \$COMMON --port 8081 -np $SOLO -c $SOLO_CTX --cache-disk $SCR/kv \\
  --spec-type ngram-mod,draft-dflash -md m/$(basename $D) -ngld 999 \\
  --spec-draft-n-max ${DRAFT:-7} --spec-draft-sampling probabilistic \\
  --spec-ngram-mod-n-match 24 --spec-ngram-mod-n-min 24 --spec-ngram-mod-n-max 64 > llama.log 2>&1 &
up 8081 llama.log || exit 1
[ $SWARM -gt 0 ] || exit 0
nohup setsid \$B/llama-server \$COMMON --port 8082 -np $SWARM -c 1048576 --cache-disk $SCR/kv2 > swarm.log 2>&1 &
up 8082 swarm.log
EOS
bash serve.sh || { echo SERVER_FAIL; exit 1; }
echo "server up $(el), VRAM $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"

# 3. Relay + tunnel (kept if already running, so the URL survives a rerun)
pkill -f "^python3 keepalive_proxy.py"; sleep 1
[ $SWARM -gt 0 ] && export SWARM_PORT=8082
export SOLO_MAX=${SOLO_MAX:-2}  # more agents than this = swarm engine
UPSTREAM_PORT=8081 nohup setsid python3 keepalive_proxy.py > relay.log 2>&1 &
if ! pgrep -x cloudflared >/dev/null; then
  nohup setsid cloudflared tunnel --url http://127.0.0.1:11435 --http-host-header 127.0.0.1:8081 --no-autoupdate > cf.log 2>&1 &
  for i in $(seq 30); do grep -q trycloudflare.com cf.log && break; sleep 1; done
fi
echo "GLIMMER_URL $(grep -o 'https://[a-z0-9-]*\.trycloudflare\.com' cf.log | head -1)  ready in $(el)"

# 4. A100 only: prefill patch (llama.cpp PR 35247), about 1.9x faster reading
case "$GPU" in *A100*) ;; *) exit 0;; esac
[ -e pre/PATCHED ] && { echo "A100 patch already live"; exit 0; }
pgrep -f patch.sh >/dev/null && { echo "A100 patch still building"; exit 0; }
cat > patch.sh <<EOS
cd /content; T0=\$(date +%s); rm -rf lp
git clone -q --depth 1 -b $REL https://github.com/ggml-org/llama.cpp lp || exit 1
python3 - <<'PY' || exit 1
p='/content/lp/ggml/src/ggml-cuda/mmq.cu'; s=open(p).read()
a="    if (!mmq_supported) {\n        return false;\n    }\n"
assert s.count(a)==1, "patch anchor moved (maybe merged upstream)"
open(p,'w').write(s.replace(a,"    if (cc == GGML_CUDA_CC_AMPERE && n_experts == 0 && ne11 >= 256) {\n        return false;\n    }\n\n"+a))
PY
cmake -S lp -B lp/build -DGGML_CUDA=ON -DGGML_BACKEND_DL=ON -DGGML_NATIVE=OFF -DBUILD_SHARED_LIBS=ON -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=80 > lp.log 2>&1 || exit 1
nice -n 10 cmake --build lp/build -j\$(nproc) --target ggml-cuda >> lp.log 2>&1 || { echo BUILD_FAIL; exit 1; }
SO=\$(find lp/build -name 'libggml-cuda.so*' -type f | head -1); echo "built \$SO in \$(( \$(date +%s)-T0 ))s"
idle=0; while [ \$idle -lt 12 ]; do
  { curl -s http://127.0.0.1:8081/slots; curl -s http://127.0.0.1:8082/slots; } | grep -q '"is_processing": *true' && idle=0 || idle=\$((idle+1)); sleep 5; done
T=\$(readlink -f pre/llama-$REL/libggml-cuda.so); cp "\$T" cuda_stock.so; rm "\$T"; cp "\$SO" "\$T"
if bash serve.sh && curl -s http://127.0.0.1:8081/completion -d '{"prompt":"Hi","n_predict":4}' | grep -q content && [ "\$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)" -gt 20000 ]; then touch pre/PATCHED; echo PATCH_LIVE
else rm "\$T"; cp cuda_stock.so "\$T"; bash serve.sh; echo PATCH_REVERTED; fi
EOS
nohup setsid bash patch.sh > patch.log 2>&1 &
echo "A100 patch building in background (restarts once, when idle)"
