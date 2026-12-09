#!/usr/bin/env bash
# New Phase 2 runs: burst-to-quiet scale-down and the task-quality set.
# Archived development, overlap, wide-then-short, quiet, burst, and agent
# results are not rerun. Pass one of: before-scale, scale, quality, all.
set -euo pipefail
export PYTHONUNBUFFERED=1

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
KEY="${SSH_KEY:-$HOME/.ssh/id_ed25519cs291ec2}"
HOST="${SSH_HOST:-ubuntu@35.87.122.248}"
LOCAL_PORT="${LOCAL_PORT:-18081}"
REMOTE_ROOT=/home/ubuntu/CSE291A-Course-Project
ADAPTIVE=/mnt/pa3/llama.cpp-adaptive/build/bin/llama-server
ORIGINAL="$REMOTE_ROOT/llama.cpp/build/bin/llama-server"
WHAT="${1:-all}"

SSH=(ssh -i "$KEY" -o StrictHostKeyChecking=accept-new -o ServerAliveInterval=30 "$HOST")
SCP=(scp -i "$KEY" -o StrictHostKeyChecking=accept-new)

remote() { "${SSH[@]}" "$@"; }

copy_ctl() {
  "${SCP[@]}" "$ROOT/scripts/gpu_host_server_ctl.sh" "$HOST:$REMOTE_ROOT/scripts/gpu_host_server_ctl.sh"
  "${SCP[@]}" "$ROOT/inference_setup/start_server.sh" "$HOST:$REMOTE_ROOT/inference_setup/start_server.sh"
  remote chmod +x "$REMOTE_ROOT/scripts/gpu_host_server_ctl.sh" "$REMOTE_ROOT/inference_setup/start_server.sh"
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
  python3 - "$1" "$2" << 'PY'
import csv, json, sys
from pathlib import Path
path, dest = sys.argv[1], sys.argv[2]
out = {"rows": 0}
file = Path(path)
if file.is_file():
    rows = list(csv.DictReader(file.open()))
    out["rows"] = len(rows)
    for key in (
        "gpu_used_mib", "server_gpu_mib", "server_rss_bytes",
        "kv_cache_usage_ratio", "gpu_util_pct", "cpu_pct",
    ):
        vals = []
        for row in rows:
            raw = (row.get(key) or "").strip()
            if raw:
                vals.append(float(raw))
        out["peak_" + key] = max(vals) if vals else None
    counters = (
        "adapt_invocations", "adapt_decisions", "adapt_fit_scans", "adapt_holds",
        "adapt_increases", "adapt_decreases_performance", "adapt_decreases_idle",
        "adapt_launch_checks", "adapt_launch_defers",
        "adapt_decision_us_sum", "adapt_decision_us_max", "adapt_decision_us_median",
    )
    last = {}
    for row in rows:
        for key in counters:
            raw = (row.get(key) or "").strip()
            if raw:
                last[key] = float(raw)
    out["controller"] = last
Path(dest).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
PY
}

run_case() {
  local out_root="$1" tag="$2" scenario="$3" seed="$4" bin="$5" parallel="$6" adaptive="$7"
  local dest="$out_root/$tag"
  local remote_out="$REMOTE_ROOT/results/$(basename "$out_root")"
  if [ -f "$dest/comparison.json" ]; then
    echo "skip ${tag}"
    return 0
  fi
  mkdir -p "$dest" "$out_root"
  echo "=== ${tag} scenario=${scenario} seed=${seed} parallel=${parallel} adaptive=${adaptive} ==="
  remote env SERVER_CTL_OUT="$remote_out" "$REMOTE_ROOT/scripts/gpu_host_server_ctl.sh" \
    start "$bin" 8192 "$parallel" "$tag" 1
  remote env SERVER_CTL_OUT="$remote_out" "$REMOTE_ROOT/scripts/gpu_host_server_ctl.sh" \
    monitor-start "$tag"
  local -a extra=()
  if [ "$adaptive" = "1" ]; then
    extra+=(--expect-adaptive)
  fi
  set +e
  python3 -m examples.run_adaptive_benchmark \
    --backend qwen \
    --server-eval \
    --fifo "$parallel" \
    --max-limit "$parallel" \
    --scenarios "$scenario" \
    --seed "$seed" \
    --timeout 900 \
    --backend-timeout 900 \
    --endpoint "http://127.0.0.1:${LOCAL_PORT}/v1/chat/completions" \
    ${extra+"${extra[@]}"} \
    --out "$dest"
  local status=$?
  set -e
  remote env SERVER_CTL_OUT="$remote_out" "$REMOTE_ROOT/scripts/gpu_host_server_ctl.sh" \
    monitor-stop "$tag" || true
  "${SCP[@]}" "$HOST:$remote_out/logs/monitor-${tag}.csv" "$dest/monitor.csv" || true
  "${SCP[@]}" "$HOST:$remote_out/logs/server-${tag}.log" "$dest/server.log" || true
  write_memory_peaks "$dest/monitor.csv" "$dest/memory_peaks.json"
  if [ "$status" -ne 0 ]; then
    echo "Benchmark failed: ${tag}" >&2
    exit "$status"
  fi
}

copy_ctl
open_tunnel

before_scale() {
  local out="$ROOT/results/phase2-scale-down-before"
  run_case "$out" "before-fit-seed0" scale_down 0 "$ADAPTIVE" 4 1
}

scale() {
  local out="$ROOT/results/phase2-scale-down"
  run_case "$out" "fit-seed0" scale_down 0 "$ADAPTIVE" 4 1
  run_case "$out" "fit-seed1" scale_down 1 "$ADAPTIVE" 4 1
  run_case "$out" "fixed4-seed0" scale_down 0 "$ORIGINAL" 4 0
  run_case "$out" "fixed4-seed1" scale_down 1 "$ORIGINAL" 4 0
}

quality() {
  local out="$ROOT/results/phase2-quality"
  run_case "$out" "fit-seed0" quality 0 "$ADAPTIVE" 4 1
  run_case "$out" "fit-seed1" quality 1 "$ADAPTIVE" 4 1
  run_case "$out" "fixed4-seed0" quality 0 "$ORIGINAL" 4 0
  run_case "$out" "fixed4-seed1" quality 1 "$ORIGINAL" 4 0
  run_case "$out" "fixed1-seed0" quality 0 "$ORIGINAL" 1 0
  run_case "$out" "fixed1-seed1" quality 1 "$ORIGINAL" 1 0
}

case "$WHAT" in
  before-scale) before_scale ;;
  scale) scale ;;
  quality) quality ;;
  all) scale; quality ;;
  *) echo "usage: $0 before-scale|scale|quality|all" >&2; exit 2 ;;
esac

remote env SERVER_CTL_OUT="$REMOTE_ROOT/results/phase2-scale-down" \
  "$REMOTE_ROOT/scripts/gpu_host_server_ctl.sh" stop || true
echo "Done ${WHAT}"
