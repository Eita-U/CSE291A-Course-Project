#!/usr/bin/env bash
# One resident wide prompt, extra wides that do not fit beside it, and shorts that do.
# Fixed rows use the original binary. Demand-increase and fit-gated swap the adaptive
# server library. The client stays FIFO.
set -euo pipefail
export PYTHONUNBUFFERED=1

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
OUT="${OUT_DIR:-$ROOT/results/phase2-overlap}"
KEY="${SSH_KEY:-$HOME/.ssh/id_ed25519cs291ec2}"
HOST="${SSH_HOST:-ubuntu@35.87.122.248}"
LOCAL_PORT="${LOCAL_PORT:-18081}"
REMOTE_ROOT=/home/ubuntu/CSE291A-Course-Project
REMOTE_OUT="$REMOTE_ROOT/results/phase2-overlap"
ORIGINAL="$REMOTE_ROOT/llama.cpp/build/bin/llama-server"
ADAPTIVE=/mnt/pa3/llama.cpp-adaptive/build/bin/llama-server
IMPL=/mnt/pa3/llama.cpp-adaptive/build/bin/libllama-server-impl.so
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

select_impl() {
  local which="$1"
  ctl stop || true
  if [ "$which" = "demand" ]; then
    remote cp -a "${IMPL}.demand-increase" "$IMPL"
  elif [ "$which" = "fit" ]; then
    remote cp -a "${IMPL}.fit-increase" "$IMPL"
  fi
}

run_case() {
  local tag="$1" parallel="$2" seed="$3" mode="$4"
  local dest="$OUT/$tag"
  if [ -f "$dest/comparison.json" ]; then
    echo "skip ${tag}"
    return 0
  fi
  echo "=== ${tag} seed=${seed} mode=${mode} parallel=${parallel} overlap ==="
  if [ "$mode" = "fixed" ]; then
    ctl start "$ORIGINAL" 8192 "$parallel" "$tag" 1
  else
    select_impl "$mode"
    ctl start "$ADAPTIVE" 8192 4 "$tag" 1
  fi
  ctl monitor-start "$tag"
  mkdir -p "$dest"
  set +e
  if [ "$mode" = "fixed" ]; then
    python3 -m examples.run_adaptive_benchmark \
      --backend qwen \
      --server-eval \
      --fifo "$parallel" \
      --max-limit "$parallel" \
      --scenarios overlap_mix \
      --seed "$seed" \
      --timeout 900 \
      --backend-timeout 900 \
      --endpoint "http://127.0.0.1:${LOCAL_PORT}/v1/chat/completions" \
      --out "$dest"
  else
    python3 -m examples.run_adaptive_benchmark \
      --backend qwen \
      --server-eval \
      --fifo 4 \
      --max-limit 4 \
      --scenarios overlap_mix \
      --seed "$seed" \
      --timeout 900 \
      --backend-timeout 900 \
      --endpoint "http://127.0.0.1:${LOCAL_PORT}/v1/chat/completions" \
      --expect-adaptive \
      --out "$dest"
  fi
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
remote "test -f ${IMPL}.fit-increase || cp -a ${IMPL} ${IMPL}.fit-increase"
remote "test -f ${IMPL}.demand-increase"
echo "Disk on the GPU host:"
remote df -h / /mnt/pa3 || true

for seed in 0 1; do
  run_case "fixed-p1-overlap-seed${seed}" 1 "$seed" fixed
  run_case "fixed-p4-overlap-seed${seed}" 4 "$seed" fixed
  run_case "demand-overlap-seed${seed}" 4 "$seed" demand
  run_case "fit-overlap-seed${seed}" 4 "$seed" fit
done

select_impl fit
ctl stop || true
echo "Done. Overlap results: $OUT"
