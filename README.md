# CSE291A Course Project

FIFO scheduling for memory-aware agent serving, plus the Phase 2 policies that sit on the same client and llama.cpp server. This repository contains the schedulers, the synthetic and trace workloads, the Qwen HTTP backend, and the scripts that install and start the server.

Python 3.11+. The scheduler and tests use the standard library. Graphs need matplotlib (`pip install -r requirements-bench.txt`). Real-model runs also need httpx (`pip install -r requirements-backend.txt`).

## Set up the GPU server

Server installation, the smoke test, and the monitor are in [inference_setup/README.md](inference_setup/README.md). From the repository root on the GPU host, the two installers build separate trees. `install_everything.sh` applies `llama-kv-metrics.patch` in `llama.cpp/`. `install_adaptive_server.sh` applies `fit-gated-llama-server.patch` in `llama.cpp-adaptive/`. Either installer can be run on its own.

```bash
bash inference_setup/install_everything.sh
bash inference_setup/install_adaptive_server.sh
```

Start the baseline server, or the adaptive server, and leave that process running:

```bash
PORT=8080 CTX_SIZE=8192 PARALLEL=4 GPU_LAYERS=99 KV_UNIFIED=1 \
  bash inference_setup/start_server.sh

LLAMA_SERVER_BIN=llama.cpp-adaptive/build/bin/llama-server \
  PORT=8080 CTX_SIZE=8192 PARALLEL=4 GPU_LAYERS=99 KV_UNIFIED=1 \
  bash inference_setup/start_server.sh
```

From a laptop, open a tunnel to the host. Use port 8080 for the microbenchmarks and trace replay, and port 18081 for the adaptive client commands below.

```bash
ssh -f -N -L 8080:127.0.0.1:8080 -i /path/to/private_key ubuntu@<gpu-host>
ssh -f -N -L 18081:127.0.0.1:8080 -i /path/to/private_key ubuntu@<gpu-host>
```

## Run locally

```bash
python3 -m unittest discover -v
python3 -m examples.basic_usage
python3 -m examples.workload_run
```

## FIFO microbenchmarks

Workloads, dummy agents, traces, and plots sit on `FIFOScheduler`. The default backend is `WorkloadMockLLM` on the local event loop. Pass `--backend qwen` only after the server is already listening. `--run-id` must match the `--out` directory name. `scripts/analyze_memory.py` reads that directory and warns when the JSONL `run_id` differs.

Default long prompts are 512 whitespace tokens so they fit one slot at `--ctx-size 4096 --parallel 2`. The 2048-word pad is only the `oversize_context` suite, which expects HTTP 400. Override the lengths with `--long-context-tokens` and `--oversize-context-tokens`.

```bash
python3 -m examples.run_microbenchmarks --quick
python3 -m examples.run_microbenchmarks --out results/microbenchmarks
python3 -m examples.run_microbenchmarks --backend qwen --quick
python3 -m examples.run_microbenchmarks --backend qwen \
  --endpoint http://127.0.0.1:8080/v1/chat/completions \
  --out results/microbenchmarks --run-id microbenchmarks \
  --trials 3 --warmup
```

Start `inference_setup/monitor.py` on the GPU host before the first suite and leave it running until the last suite finishes. Copy `gpu_system_metrics.csv` into the `--out` directory. Local `peak_benchmark_process_rss_bytes` is the benchmark process RSS. GPU memory, server RSS, and KV occupancy come from that CSV, joined to `suite_boundary_events.jsonl` by UTC.

```bash
python3 scripts/analyze_memory.py --run-id microbenchmarks
python3 scripts/summarize_microbenchmark.py --run-id microbenchmarks
python3 scripts/bundle_memory_analysis.py --run-id microbenchmarks
```

`analyze_memory.py` requires `utc_time`, `gpu_memory_used_mib`, `gpu_memory_total_mib`, `gpu_utilization_pct`, and `server_rss_bytes`. KV tokens, prompt-cache fields, and `server_gpu_memory_mib` are optional. `summarize_microbenchmark.py` writes `analysis_brief.md`. `bundle_memory_analysis.py` copies that brief and the memory tables into `memory_analysis_bundle/`.

## Trace replay

Prepare `data/processed/trace_32k.parquet` following [data/README.md](data/README.md).

```bash
python -m pip install pandas pyarrow numpy tqdm httpx psutil requests
```

The runner selects 20 sessions with seed 42. Each session uses its
recorded message histories and delays between steps (`pre_gap`).
Recorded output lengths set the generation limits, and prompt caching
is enabled.

Run the server, monitor, and replay in separate terminals from the
repository root. This example uses fixed FIFO with four slots and
separate per-slot KV caches.

```bash
# Terminal 1: start the server.
CTX_SIZE=131072 PARALLEL=4 KV_UNIFIED=0 bash inference_setup/start_server.sh
```

```bash
# Terminal 2: start monitoring once the server is ready.
run_dir=measurement/results/standalone/fifo-fixed-separate-kv
mkdir -p "$run_dir"
MONITOR_INTERVAL=0.2 MONITOR_OUTPUT="$run_dir/memory.csv" python inference_setup/monitor.py
```

```bash
# Terminal 3: replay the trace.
python -m examples.run_trace --scheduler fifo --concurrency 4 \
  --arrival-interval 0 --run-dir measurement/results/standalone/fifo-fixed-separate-kv
```

| Argument | Description |
| --- | --- |
| `--scheduler` | `fifo`, `ready-step`, `prefix-aware`, `slot-affinity`, `slot-affinity-ready`, or `slot-affinity-prefix`. |
| `--concurrency` | Maximum number of requests the replay scheduler can have in flight. Match it to the server's configured slot count for these experiments. |
| `--arrival-interval` | Delay in seconds between session arrivals. The default, `0`, submits all sessions at the start. |
| `--kv-budget` | Positive KV token budget required by the three `slot-affinity` modes. Use a shared KV pool with slot erasure enabled, as described below. |
| `--run-dir` | Output directory for the run. Use the same directory for the monitor CSV and choose a fresh directory for each run. |

To use Adaptive Concurrency, start the Adaptive server as described below
and select `fifo`, `ready-step`, or `prefix-aware`.

When replay finishes, stop the monitor with Ctrl-C and run this command
in the monitoring terminal.

```bash
python -m examples.run_trace_calculation "$run_dir"
```

| File | Contents |
| --- | --- |
| `results.json` | Run configuration, task and request results, and scheduler logs when available. |
| `memory.csv` | Timestamped GPU memory, server RSS, and available server metrics. |
| `metrics.json` | Aggregated performance, memory, cache reuse, and per-step context-growth metrics. |

All three files are stored in the run directory.

## Adaptive concurrency

The adaptive server uses one shared 8192-token pool. `--parallel` is the ceiling. The process starts at one slot, opens another only when a waiting request fits beside the reserved cells, and halves the live count after two seconds with nothing running and nothing waiting. Restart it before every workload so the live count begins at one. The client stays FIFO. Set `--fifo` and `--max-limit` to the server's `PARALLEL`. Pass `--expect-adaptive` only when the server is the adaptive binary.

`--scenarios` is `dev_saturated`, `quiet`, `burst`, `agent_mix`, `shared_mix`, `overlap_mix`, `scale_down`, or `quality`. `dev_saturated` is 36 requests of 256 tokens at 1.2/s. Seed 0 of that scenario is the fixed-concurrency comparison used to choose the baseline width.

```bash
python3 -m examples.run_adaptive_benchmark \
  --backend qwen --server-eval \
  --fifo 4 --max-limit 4 \
  --scenarios dev_saturated \
  --seed 0 --timeout 900 --backend-timeout 900 \
  --endpoint http://127.0.0.1:18081/v1/chat/completions \
  --out results/adaptive-dev

python3 -m examples.run_adaptive_benchmark \
  --backend qwen --server-eval \
  --fifo 4 --max-limit 4 \
  --scenarios shared_mix \
  --seed 0 --timeout 900 --backend-timeout 900 \
  --endpoint http://127.0.0.1:18081/v1/chat/completions \
  --expect-adaptive \
  --out results/adaptive-shared
```

Each run writes `comparison.json` and `summary.csv`. These sweeps restart the server per case and skip a directory that already has `comparison.json`.

```bash
SSH_HOST=ubuntu@<gpu-host> SSH_KEY=/path/to/private_key \
  bash scripts/run_phase2_shared_kv.sh

SSH_HOST=ubuntu@<gpu-host> SSH_KEY=/path/to/private_key \
  bash scripts/run_phase2_final.sh scale
```

`scripts/run_phase2_final.sh` also accepts `quality` and `all`.

## Ready-step priority

`ReadyStepScheduler` serves a ready final step ahead of an earlier non-final step when the runner has marked the final step. The mock comparison and the real-model smoke test:

```bash
python3 -m examples.run_ready_benchmark
python3 -m examples.run_ready_smoke --base-url http://127.0.0.1:18081 \
  --out results/ready-real-smoke
```

Workload settings and the combined pilot are in [docs/ready_step_integration.md](docs/ready_step_integration.md). Policy checks are in [docs/ready_step_policy.md](docs/ready_step_policy.md).

## Slot-affinity scheduler

`scheduler/slot_affinity.py` pins each agent to one llama.cpp slot so the next step reuses that slot's prefix. After a step, the slot is held for `--hold-s` seconds (default 2). An agent without a slot takes an empty slot first, then the least recently used slot. A request skipped `--max-skips` times (default 10) takes the next free slot.

`examples/run_scheduler_trace.py` replays the same 20 sessions as the Phase 1 concurrency run. Set `PARALLEL` equal to `--slots` and `CTX_SIZE` equal to `32768 * PARALLEL`.

```bash
CTX_SIZE=65536 PARALLEL=2 bash inference_setup/start_server.sh

python -m examples.run_scheduler_trace --scheduler fifo --slots 2
python -m examples.run_scheduler_trace --scheduler affinity --slots 2
```

Each run writes `measurement/results/phase2/<run_id>/results.json`. `--hold-s 0` turns the hold off. `--synthetic` runs 8 generated agents of 8 steps without the trace file. Change the size with `--agents`, `--steps`, and `--words-per-step`.

### Shared KV pool

With `--kv-unified`, slots share one pool. `--kv-budget N` tells the affinity scheduler to keep estimated occupancy within `N` tokens. It erases the least recently used idle context to make room. `--no-cache-idle-slots` keeps idle contexts on the GPU, and erasing a slot requires `--slot-save-path`.

```bash
CTX_SIZE=131072 PARALLEL=8 \
EXTRA_ARGS="--kv-unified --no-cache-idle-slots --slot-save-path /tmp/llama-slots" \
bash inference_setup/start_server.sh

python -m examples.run_scheduler_trace --scheduler affinity --slots 8 --kv-budget 120000 \
    --synthetic --words-per-step 2000
```

The summary then includes `failed_requests`, `peak_kv_usage_ratio`, `erased_contexts`, and per-request `kv_estimate`.

## Prefix-aware scheduling

`PrefixAwareScheduler` reorders within a bounded lookahead when prompts share a prefix, and it falls back to FIFO. Details and limits are in [PREFIX_AWARE_README.md](PREFIX_AWARE_README.md).

```bash
python -m unittest discover -s tests -p "test_prefix_aware.py" -v
python -m examples.prefix_shared_integration
python -m examples.prefix_agent_integration
```

`prefix_agent_integration` needs the SSH tunnel to a running llama.cpp server.

## Scheduler interface

```python
from scheduler import FIFOScheduler
from scheduler.mock_llm import MockLLMBackend

async def infer():
    async with FIFOScheduler(
        MockLLMBackend(), concurrency=2, request_timeout_s=60,
    ) as scheduler:
        result = await scheduler.submit({
            "request_id": "req_001",
            "task_id": "agent_001",
            "step_id": 2,
            "prompt": "Analyze the following document...",
            "generation_settings": {"max_tokens": 128, "temperature": 0},
        })
        return result
```

Share one scheduler across concurrent agent tasks. [examples/basic_usage.py](examples/basic_usage.py) runs two tasks. Simulated tool waits happen outside `submit` and occupy no worker. `submit` starts the workers. `start()` is also safe to call before shutdown.

### Request

`submit` accepts a dictionary or `InferenceRequest`.

| Field | Type | Meaning |
| --- | --- | --- |
| `request_id` | nonempty string | Unique among outstanding requests |
| `task_id` | nonempty string | Agent task identifier |
| `step_id` | nonnegative integer | Step in the agent workflow |
| `prompt` | string | Prompt built by the agent runner |
| `generation_settings` | dictionary, default `{}` | Passed through to the backend |

Malformed requests and duplicate outstanding IDs raise `ValueError` before enqueue. Unknown top-level fields are rejected. The request is copied at acceptance. IDs may be reused after completion.

### Backend

```python
async def generate(self, request: dict) -> dict:
    return {
        "response": "Generated text",
        "token_usage": {"prompt_tokens": 512, "completion_tokens": 120},
    }
```

`response` must be a string. `token_usage`, when present, maps strings to nonnegative integers. Missing usage is stored as `{}`. Backend exceptions and malformed results become failed responses. A backend `TimeoutError` becomes a timeout response. The scheduler does not retry. Close the HTTP client after the scheduler has shut down.

Backends use nonblocking async I/O. The scheduler timeout uses `asyncio.timeout` and defaults to 60 seconds from dispatch, excluding queue wait. `request_timeout_s=None` disables it.

### Response

```json
{
  "request_id": "req_001",
  "task_id": "agent_001",
  "step_id": 2,
  "response": "Generated text",
  "status": "success",
  "worker_id": 1,
  "timing_metadata": {
    "queue_entry_time": "2026-10-21T20:00:00Z",
    "execution_start_time": "2026-10-21T20:00:00.150Z",
    "execution_finish_time": "2026-10-21T20:00:02Z",
    "queue_time_ms": 150.0,
    "api_time_ms": 1850.0,
    "total_time_ms": 2000.0
  },
  "token_usage": {"prompt_tokens": 512, "completion_tokens": 120},
  "error": null
}
```

Terminal statuses are `success`, `failed`, `timeout`, and `cancelled`. Unsuccessful responses have `response: null`, empty usage, and an error string. Worker IDs are one-based. `get_status(request_id)` returns `queued` or `running`, or `None` after completion. The scheduler keeps no completed-result history.

Timestamps are UTC. `execution_start_time` is dispatch into the backend. `execution_finish_time` is completion, failure, timeout, or cancellation. Durations use `time.perf_counter()`.

| Metric | Definition |
| --- | --- |
| `queue_time_ms` | Dispatch minus queue entry |
| `api_time_ms` | Finish minus dispatch, including server queueing |
| `total_time_ms` | Finish minus queue entry |

For a cancelled request that never started, `worker_id` and `execution_start_time` are `null`, API time is zero, and queue time equals total time. The runner records task completion and tool waits. Server monitoring records inference memory.

## Scheduling and shutdown

- Dispatch order is the order in which `submit` enqueues, which is separate from completion order.
- A scheduler has `concurrency` workers, and each worker has one backend call in flight. Use a new scheduler for each benchmark concurrency.
- The queue is unbounded. The scheduler and backend share one event loop. A scheduler cannot restart after shutdown.
- `shutdown()` rejects new work, finishes accepted work, and joins the workers. Leaving an `async with` block does the same. With the timeout disabled, a backend that never returns keeps the drain waiting.
- `shutdown(graceful=False)` cancels in-flight calls and returns cancelled results for accepted work. An exception leaving the context manager uses this mode.
- Shutdown is idempotent. The first call selects the mode. Await `shutdown()` again to join a cleanup that is still running.
- Cancelling the task that is waiting on `submit` leaves the accepted request running. Keep that task alive until the result is returned if the run needs every record.

FIFO concurrency is the number of outstanding HTTP calls. The Phase 1 server uses `--parallel 2`, so concurrency 2 matches the slot count and concurrency 4 waits inside llama.cpp. Live calls go through `scheduler/qwen_backend.py`. The server is reached through the tunnel in [inference_setup/README.md](inference_setup/README.md).

## Layout

- `scheduler/fifo.py`: fixed-concurrency FIFO queue, worker pool, timing, and shutdown.
- `scheduler/ready.py`: final-step priority.
- `scheduler/slot_affinity.py`: slot pinning, holds, and the optional KV budget.
- `scheduler/prefix_aware.py`: bounded prefix reordering with FIFO fallback.
- `scheduler/metrics.py`: llama.cpp `/metrics` snapshots and in-process stand-ins.
- `scheduler/schemas.py`: request and response contract.
- `scheduler/mock_llm.py`: local async mock.
- `scheduler/qwen_backend.py`: HTTP client for a running llama.cpp server.
- `workload/`: synthetic profiles, the dummy-agent runner, suite metrics, plots, and the adaptive comparison.
- `examples/run_microbenchmarks.py`: mock or Qwen FIFO suite.
- `examples/run_adaptive_benchmark.py`: FIFO client for the adaptive server comparison.
- `examples/run_trace.py`: trace replay.
- `examples/run_scheduler_trace.py`: FIFO and slot-affinity trace or synthetic run.
- `inference_setup/`: installers, server start, smoke test, and monitor.
- `scripts/analyze_memory.py`: join the EC2 CSV to suite windows.
- `scripts/summarize_microbenchmark.py`: tables from trial metrics.
- `scripts/bundle_memory_analysis.py`: memory bundle, without traces.
- `tests/`: scheduler, workload, and backend checks.

The client queue and the server are separate. Adaptive concurrency changes how many llama.cpp slots accept work. The client remains FIFO.
