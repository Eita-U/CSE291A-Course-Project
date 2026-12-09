#!/usr/bin/env bash
# Fit-gated adaptive concurrency. The client is FIFO. The new binary opens a
# slot only when a waiting request fits in the shared 8192-token pool.
# FIFO and demand-increase rows stay in results/phase2-shared-kv and are not rerun.
set -euo pipefail
export PYTHONUNBUFFERED=1

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
OUT="${OUT_DIR:-$ROOT/results/phase2-fit-increase}"
KEY="${SSH_KEY:-$HOME/.ssh/id_ed25519cs291ec2}"
HOST="${SSH_HOST:-ubuntu@35.87.122.248}"
LOCAL_PORT="${LOCAL_PORT:-18081}"
REMOTE_ROOT=/home/ubuntu/CSE291A-Course-Project
REMOTE_OUT="$REMOTE_ROOT/results/phase2-fit-increase"
ADAPTIVE=/mnt/pa3/llama.cpp-adaptive/build/bin/llama-server
mkdir -p "$OUT"

SSH=(ssh -i "$KEY" -o StrictHostKeyChecking=accept-new -o ServerAliveInterval=30 "$HOST")
SCP=(scp -i "$KEY" -o StrictHostKeyChecking=accept-new)

remote() {
  "${SSH[@]}" "$@"
}

copy_ctl() {
  "${SCP[@]}" "$ROOT/scripts/gpu_host_server_ctl.sh" "$HOST:$REMOTE_ROOT/scripts/gpu_host_server_ctl.sh"
  "${SCP[@]}" "$ROOT/inference_setup/start_server.sh" "$HOST:$REMOTE_ROOT/inference_setup/start_server.sh"
  remote chmod +x "$REMOTE_ROOT/scripts/gpu_host_server_ctl.sh" "$REMOTE_ROOT/inference_setup/start_server.sh"
}

ctl() {
  remote env SERVER_CTL_OUT="$REMOTE_OUT" "$REMOTE_ROOT/scripts/gpu_host_server_ctl.sh" "$@"
}

open_tunnel() {
  if lsof -nP -iTCP:"$LOCAL_PORT" -sTCP:LISTEN >/dev/null 2>&1; then
    echo "Reusing listener on 127.0.0.1:${LOCAL_PORT}"
    return 0
  fi
  ssh -i "$KEY" -o StrictHostKeyChecking=accept-new -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 \
    -f -N -L "${LOCAL_PORT}:127.0.0.1:8080" "$HOST"
  echo "Tunnel 127.0.0.1:${LOCAL_PORT} -> GPU host :8080"
}

write_memory_peaks() {
  local csv="$1" dest="$2"
  python3 - "$csv" "$dest" << 'PY'
import csv, json, sys
from pathlib import Path
path, dest = sys.argv[1], sys.argv[2]
out = {"rows": 0}
file = Path(path)
if file.is_file():
    rows = list(csv.DictReader(file.open()))
    out["rows"] = len(rows)
    for key in (
        "gpu_used_mib",
        "server_gpu_mib",
        "server_rss_bytes",
        "kv_cache_usage_ratio",
        "gpu_util_pct",
    ):
        vals = []
        for row in rows:
            raw = (row.get(key) or "").strip()
            if raw:
                vals.append(float(raw))
        out["peak_" + key] = max(vals) if vals else None
Path(dest).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
PY
}

run_case() {
  local tag="$1" scenario="$2" seed="$3"
  local dest="$OUT/$tag"
  if [ -f "$dest/comparison.json" ]; then
    echo "skip ${tag}"
    return 0
  fi
  echo "=== ${tag} scenario=${scenario} seed=${seed} ctx=8192 unified fit-increase ==="
  ctl start "$ADAPTIVE" 8192 4 "$tag" 1
  ctl monitor-start "$tag"
  mkdir -p "$dest"
  set +e
  python3 -m examples.run_adaptive_benchmark \
    --backend qwen \
    --server-eval \
    --fifo 4 \
    --max-limit 4 \
    --scenarios "$scenario" \
    --seed "$seed" \
    --timeout 900 \
    --backend-timeout 900 \
    --endpoint "http://127.0.0.1:${LOCAL_PORT}/v1/chat/completions" \
    --expect-adaptive \
    --out "$dest"
  local status=$?
  set -e
  ctl monitor-stop "$tag" || true
  "${SCP[@]}" "$HOST:$REMOTE_OUT/logs/monitor-${tag}.csv" "$dest/monitor.csv" || true
  "${SCP[@]}" "$HOST:$REMOTE_OUT/logs/server-${tag}.log" "$dest/server.log" || true
  write_memory_peaks "$dest/monitor.csv" "$dest/memory_peaks.json"
  if [ "$status" -ne 0 ]; then
    echo "Benchmark failed: ${tag}" >&2
    exit "$status"
  fi
}

copy_ctl
open_tunnel
echo "Disk on the GPU host:"
remote df -h / /mnt/pa3 || true

run_case "fit-dev-seed0" dev_saturated 0
run_case "fit-shared-seed0" shared_mix 0
run_case "fit-shared-seed1" shared_mix 1
run_case "fit-quiet-seed0" quiet 0
run_case "fit-quiet-seed1" quiet 1
run_case "fit-burst-seed0" burst 0
run_case "fit-burst-seed1" burst 1
run_case "fit-agent_mix-seed0" agent_mix 0
run_case "fit-agent_mix-seed1" agent_mix 1

echo "Done. Fit-increase results: $OUT"
