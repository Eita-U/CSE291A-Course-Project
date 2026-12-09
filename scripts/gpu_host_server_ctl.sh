#!/usr/bin/env bash
# Start and stop llama-server on the GPU host. Invoked over SSH.
set -euo pipefail

ROOT=/home/ubuntu/CSE291A-Course-Project
OUT="${SERVER_CTL_OUT:-$ROOT/results/phase2-fixed-baseline}"
mkdir -p "$OUT/logs"

server_pids() {
  ps -eo pid,args | awk '/bin\/llama-server -m / {print $1}'
}

stop_all() {
  shopt -s nullglob
  for pidfile in "$OUT"/logs/server-*.pid "$OUT"/logs/monitor-*.pid; do
    pid="$(cat "$pidfile" 2>/dev/null || true)"
    if [ -n "${pid}" ]; then
      kill -- "-${pid}" 2>/dev/null || kill "${pid}" 2>/dev/null || true
    fi
  done
  shopt -u nullglob
  pids="$(server_pids || true)"
  if [ -n "${pids}" ]; then
    kill ${pids} 2>/dev/null || true
    sleep 2
    kill -9 ${pids} 2>/dev/null || true
  fi
  for _ in $(seq 1 30); do
    if ! curl -sf -m 1 http://127.0.0.1:8080/health >/dev/null 2>&1 \
      && ! curl -sf -m 1 http://127.0.0.1:8080/metrics >/dev/null 2>&1; then
      return 0
    fi
    sleep 1
  done
  echo "Port 8080 is still answering." >&2
  exit 1
}

cmd="${1:-}"
case "$cmd" in
  stop)
    stop_all
    ;;
  start)
    bin="${2:?binary}"
    ctx="${3:?ctx}"
    parallel="${4:?parallel}"
    tag="${5:?tag}"
    unified="${6:-0}"
    [ -x "$bin" ] || { echo "Missing binary: $bin" >&2; exit 1; }
    stop_all
    cd "$ROOT"
    setsid env \
      LLAMA_SERVER_BIN="$bin" PORT=8080 CTX_SIZE="$ctx" PARALLEL="$parallel" GPU_LAYERS=99 KV_UNIFIED="$unified" \
      bash inference_setup/start_server.sh >> "$OUT/logs/server-${tag}.log" 2>&1 < /dev/null &
    echo $! > "$OUT/logs/server-${tag}.pid"
    for _ in $(seq 1 90); do
      if curl -sf -m 2 http://127.0.0.1:8080/health >/dev/null 2>&1 \
        || curl -sf -m 2 http://127.0.0.1:8080/metrics >/dev/null 2>&1; then
        echo "READY ${tag}"
        exit 0
      fi
      sleep 2
    done
    echo "NOT_READY ${tag}" >&2
    tail -n 40 "$OUT/logs/server-${tag}.log" >&2 || true
    exit 1
    ;;
  monitor-start)
    tag="${2:?tag}"
    pid="$(server_pids | head -n 1)"
    [ -n "$pid" ] || { echo "llama-server is not running" >&2; exit 1; }
    csv="$OUT/logs/monitor-${tag}.csv"
    setsid bash -c '
      pid="$1"; csv="$2"
      clk=$(getconf CLK_TCK)
      prev_proc=""
      prev_ms=""
      metric() { printf "%s\n" "$1" | awk -v name="$2" "\$1==name {print \$2; exit}"; }
      echo "utc,gpu_used_mib,gpu_total_mib,gpu_util_pct,server_gpu_mib,server_rss_bytes,kv_cache_usage_ratio,cpu_pct,adapt_invocations,adapt_decisions,adapt_fit_scans,adapt_holds,adapt_increases,adapt_decreases_performance,adapt_decreases_idle,adapt_launch_checks,adapt_launch_defers,adapt_decision_us_sum,adapt_decision_us_max,adapt_decision_us_median" > "$csv"
      while true; do
        utc=$(date -u +%Y-%m-%dT%H:%M:%S.%NZ)
        gpu=$(nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits | head -n 1 | tr -d " ")
        app=$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits | tr -d " " | awk -F, -v p="$pid" "\$1==p {print \$2; exit}")
        rss=$(awk "/VmRSS/ {print \$2 * 1024}" /proc/"$pid"/status 2>/dev/null || true)
        metrics=$(curl -sf -m 1 http://127.0.0.1:8080/metrics || true)
        kv=$(metric "$metrics" "llamacpp:kv_cache_usage_ratio")
        now_ms=$(date +%s%3N)
        proc=$(awk "{print \$14+\$15}" /proc/"$pid"/stat 2>/dev/null || true)
        cpu=""
        if [ -n "$prev_proc" ] && [ -n "$proc" ] && [ -n "$prev_ms" ]; then
          dproc=$((proc - prev_proc))
          dms=$((now_ms - prev_ms))
          if [ "$dms" -gt 0 ]; then
            cpu=$(awk -v d="$dproc" -v c="$clk" -v ms="$dms" "BEGIN {printf \"%.2f\", (d * 100000.0) / (c * ms)}")
          fi
        fi
        prev_proc="$proc"
        prev_ms="$now_ms"
        echo "$utc,$gpu,${app},${rss},${kv},${cpu},$(metric "$metrics" llamacpp:adapt_invocations),$(metric "$metrics" llamacpp:adapt_decisions),$(metric "$metrics" llamacpp:adapt_fit_scans),$(metric "$metrics" llamacpp:adapt_holds),$(metric "$metrics" llamacpp:adapt_increases),$(metric "$metrics" llamacpp:adapt_decreases_performance),$(metric "$metrics" llamacpp:adapt_decreases_idle),$(metric "$metrics" llamacpp:adapt_launch_checks),$(metric "$metrics" llamacpp:adapt_launch_defers),$(metric "$metrics" llamacpp:adapt_decision_us_sum),$(metric "$metrics" llamacpp:adapt_decision_us_max),$(metric "$metrics" llamacpp:adapt_decision_us_median)" >> "$csv"
        sleep 0.5
      done
    ' bash "$pid" "$csv" >> "$OUT/logs/monitor-${tag}.nohup" 2>&1 < /dev/null &
    echo $! > "$OUT/logs/monitor-${tag}.pid"
    echo "MONITOR ${tag} pid=${pid}"
    ;;
  monitor-stop)
    tag="${2:?tag}"
    pidfile="$OUT/logs/monitor-${tag}.pid"
    if [ -f "$pidfile" ]; then
      pid="$(cat "$pidfile")"
      kill -- "-${pid}" 2>/dev/null || kill "${pid}" 2>/dev/null || true
    fi
    ;;
  *)
    echo "usage: gpu_host_server_ctl.sh stop|start|monitor-start|monitor-stop" >&2
    exit 1
    ;;
esac
