#!/usr/bin/env bash
# Run the Phase 2 fixed-baseline comparison.
# The client runs on this machine. The GPU host only serves and records memory.
set -euo pipefail
export PYTHONUNBUFFERED=1

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
OUT="${OUT_DIR:-$ROOT/results/phase2-fixed-baseline}"
KEY="${SSH_KEY:-$HOME/.ssh/id_ed25519cs291ec2}"
HOST="${SSH_HOST:-ubuntu@35.87.122.248}"
LOCAL_PORT="${LOCAL_PORT:-18081}"
REMOTE_ROOT=/home/ubuntu/CSE291A-Course-Project
ORIGINAL="$REMOTE_ROOT/llama.cpp/build/bin/llama-server"
ADAPTIVE=/mnt/pa3/llama.cpp-adaptive/build/bin/llama-server
mkdir -p "$OUT"

SSH=(ssh -i "$KEY" -o StrictHostKeyChecking=accept-new -o ServerAliveInterval=30 "$HOST")
SCP=(scp -i "$KEY" -o StrictHostKeyChecking=accept-new)

remote() {
  "${SSH[@]}" "$@"
}

copy_ctl() {
  "${SCP[@]}" "$ROOT/scripts/gpu_host_server_ctl.sh" "$HOST:$REMOTE_ROOT/scripts/gpu_host_server_ctl.sh"
  remote chmod +x "$REMOTE_ROOT/scripts/gpu_host_server_ctl.sh"
}

ctl() {
  remote "$REMOTE_ROOT/scripts/gpu_host_server_ctl.sh" "$@"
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
  local tag="$1" bin="$2" ctx="$3" parallel="$4" scenario="$5" seed="$6" mode="$7"
  local dest="$OUT/$tag"
  if [ -f "$dest/comparison.json" ]; then
    echo "skip ${tag}"
    return 0
  fi
  echo "=== ${tag} scenario=${scenario} seed=${seed} mode=${mode} ==="
  ctl start "$bin" "$ctx" "$parallel" "$tag"
  ctl monitor-start "$tag"
  mkdir -p "$dest"
  set +e
  if [ "$mode" = adaptive ]; then
    python3 -m examples.run_adaptive_benchmark \
      --backend qwen \
      --server-eval \
      --fifo "$parallel" \
      --max-limit "$parallel" \
      --scenarios "$scenario" \
      --seed "$seed" \
      --endpoint "http://127.0.0.1:${LOCAL_PORT}/v1/chat/completions" \
      --expect-adaptive \
      --out "$dest"
  else
    python3 -m examples.run_adaptive_benchmark \
      --backend qwen \
      --server-eval \
      --fifo "$parallel" \
      --max-limit "$parallel" \
      --scenarios "$scenario" \
      --seed "$seed" \
      --endpoint "http://127.0.0.1:${LOCAL_PORT}/v1/chat/completions" \
      --out "$dest"
  fi
  local status=$?
  set -e
  ctl monitor-stop "$tag" || true
  "${SCP[@]}" "$HOST:$REMOTE_ROOT/results/phase2-fixed-baseline/logs/monitor-${tag}.csv" "$dest/monitor.csv" || true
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

for parallel in 1 2 4; do
  run_case "fixed-p${parallel}-dev-seed0" "$ORIGINAL" "$((2048 * parallel))" "$parallel" dev_saturated 0 fixed
done

WIN="$(python3 - "$OUT" << 'PY'
import csv, json, sys
from pathlib import Path
sys.path.insert(0, ".")
from workload.adaptive_benchmark import select_fixed_baseline
out = Path(sys.argv[1])
rows = []
for parallel in (1, 2, 4):
    path = out / f"fixed-p{parallel}-dev-seed0" / "summary.csv"
    row = list(csv.DictReader(path.open()))[0]
    rows.append({
        "concurrency": parallel,
        "throughput_rps": float(row["throughput_rps"]),
        "latency_p95_ms": float(row["latency_p95_ms"]),
        "failures": int(float(row["failures"] or 0)),
    })
choice = select_fixed_baseline(rows)
choice["rows"] = rows
choice["note"] = (
    "Selected from dev_saturated seed 0 only. "
    "Seed 1 of that workload, and quiet, burst, and agent_mix, are held out."
)
(out / "baseline.json").write_text(json.dumps(choice, indent=2) + "\n", encoding="utf-8")
print(choice["concurrency"])
PY
)"
echo "Selected fixed baseline: parallel=${WIN}"

run_held_out() {
  local parallel="$1" ctx="$2" prefix="$3" bin="$4" mode="$5" scenario="$6" seed="$7"
  run_case "${prefix}-${scenario}-seed${seed}" "$bin" "$ctx" "$parallel" "$scenario" "$seed" "$mode"
}

for seed in 0 1; do
  for scenario in quiet burst agent_mix; do
    run_held_out "$WIN" "$((2048 * WIN))" "fixed-p${WIN}" "$ORIGINAL" fixed "$scenario" "$seed"
    run_held_out 4 8192 "adaptive" "$ADAPTIVE" adaptive "$scenario" "$seed"
    if [ "$WIN" != "4" ]; then
      run_held_out 4 8192 "fixed-p4" "$ORIGINAL" fixed "$scenario" "$seed"
    fi
  done
done

run_held_out "$WIN" "$((2048 * WIN))" "fixed-p${WIN}" "$ORIGINAL" fixed dev_saturated 1
run_held_out 4 8192 "adaptive" "$ADAPTIVE" adaptive dev_saturated 1
if [ "$WIN" != "4" ]; then
  run_held_out 4 8192 "fixed-p4" "$ORIGINAL" fixed dev_saturated 1
fi

echo "Done. Baseline is parallel=${WIN}. Results: $OUT"
