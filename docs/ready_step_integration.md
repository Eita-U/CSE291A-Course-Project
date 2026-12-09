# Ready-step integration and experiment runbook

This guide covers Yuchen's Phase 2 scheduler. It gives the integration points,
the settings used for the measured standalone results, and a pilot plan for the
team's combined configuration. Use the standalone commands to reproduce the
recorded results. Use the combined pilot to measure the integrated system.

## 1. Wire the workflow runner to the scheduler

- [`scheduler/ready.py`](../scheduler/ready.py) contains `ReadyStepScheduler`,
  the client-side policy. It inherits worker dispatch, the backend contract,
  and request timeout handling from `FIFOScheduler`.
- [`workload/runner.py`](../workload/runner.py) is the general scripted task
  runner. It already supplies task scopes and known final-step IDs when
  final-step priority is enabled.
- [`experiments/ready_tool_trials.py`](../experiments/ready_tool_trials.py)
  has the live-tool workload and `run_task` coroutine. It uses the HTTP
  adapter from [`experiments/ready_tool_smoke.py`](../experiments/ready_tool_smoke.py)
  to carry tool-call messages through llama.cpp's `/v1/chat/completions`.
- [`measurement/replay_trace.py`](../measurement/replay_trace.py) opens task
  scopes with unknown final-step IDs. Use the scripted workload for this
  comparison. The last row of a recorded trace can contain information that
  would be unavailable when a live scheduler makes its decision.

Use the existing inference backend interface. For the standalone performance
comparison, construct the schedulers as follows.

```python
from scheduler import FIFOScheduler, ReadyStepScheduler


def make_scheduler(backend, *, concurrency=2, enable_final_step_priority=False):
    if not enable_final_step_priority:
        return FIFOScheduler(backend, concurrency=concurrency)
    return ReadyStepScheduler(
        backend,
        concurrency=concurrency,
        prioritize_final_steps=True,
        prioritize_continuations=False,
        max_ready_wait_s=1.0,
        max_active_tasks=None,
    )
```

Run the scheduler as an async context manager. Schedule each task at its
offered arrival time, and for the ready-step arm wrap the whole workflow in
`async with scheduler.task_scope(task_id, final_step_id=final_step_id)`. Use
the final request's actual `step_id` when the workflow knows it at admission.
Call `await scheduler.submit(request)` for each step after its dependencies
and any tool result are ready. Keep at most one outstanding inference request
per task. Use the same runner and request data in the FIFO arm, which uses
`submit` without a task scope. [Request and response schema](../scheduler/schemas.py)

Priority is applied when a client worker takes from the ready queue. It can
select a later ready final step when the FIFO head is known to be non-final and
its wait is still below the aging threshold. An already-final, unknown, or aged
head keeps its turn. A task waiting for a tool releases its inference worker and
continues to count toward a finite active-task cap.

## 2. Reproduce the standalone evidence

| Setting | Recorded configuration |
| --- | --- |
| Work per seed | 18 tasks, 34 model requests, 16 real local file lookups. Six one-step tasks, eight one-tool workflows, four two-tool workflows. |
| Sustained arrivals | One task every 90–140 ms. |
| Burst arrivals | Six tasks per wave, with waves 600 ms apart. |
| Low-load control | One task every 950–1,100 ms. |
| Held-out seeds | 612021, 612022, and 612023 for each arrival pattern. |
| Model and concurrency | Qwen3-1.7B Q8_0 on an NVIDIA L4, `C=2`, two llama.cpp slots, 4,096 total context tokens. |
| Prompt reuse | `cache_prompt=False` on all measured tool-workflow requests. |
| Policy arms | Tuned FIFO, final-step priority with 1.713-second aging, and final-step priority with 1.0-second aging. All use unlimited active tasks. |
| Separate slow-tool comparison | At each delay of 0, 0.71605, or 4.0566 seconds after each file read, compare unlimited active tasks with `K=2` using the same ordering policy. |

Low load should rarely produce a ready-queue competition. Sustained and burst
arrivals are intended to create one. Inspect dispatch events to verify the
mechanism actually activated. The recorded 1.0-second policy reduced mean
completion time by 14.72% under sustained arrivals and 16.60% under bursts,
with approximately 2% lower throughput. The detailed results include p95,
paired slowdown, and quality. [Measured results](ready_tool_fairness.md#held-out-validation)

Run the following from the repository root. They check the scheduler and
rebuild the recorded summary from the raw measurements without a GPU.

```bash
python -m pip install -r requirements-backend.txt
python -m unittest -v tests.test_ready tests.test_ready_campaign

RUN_DIR=$(mktemp -d)
tar -xzf artifacts/ready-step/fairness-69-runs.tar.gz -C "$RUN_DIR"
python -m experiments.analyze_tool_fairness "$RUN_DIR/measurements"
cmp "$RUN_DIR/measurements/summary.csv" artifacts/ready-step/fairness-summary.csv
```

To rerun the standalone campaign on a GPU, set `SERVER_BIN` to the
llama-server binary, `MODEL` to the GGUF model file, and `OUT` to a new
directory. The campaign launches its own server for its two-slot configuration.

```bash
python -m experiments.ready_tool_fairness --out "$OUT" \
  --frozen-plan experiments/configs/phase1_ready_frozen.json \
  --server-bin "$SERVER_BIN" --model "$MODEL"
python -m experiments.analyze_tool_fairness "$OUT"
```

## 3. Build and run the combined pilot

1. **Use one workload across arms.** Start with the held-out burst workload
   from the archive at
   `measurements/manifests/heldout-burst-612021.json`. For additional paired
   runs, use the other two burst manifests. Then add the sustained workload
   and a low-load control if needed. Preserve task IDs, scheduled arrivals,
   query content, tool behavior, and generation limits across each pair.
2. **Use a server already started for each arm.** The team's adaptive
   benchmark currently drives its server with FIFO. For the combined
   comparison, reuse `run_task` and the tool adapter from the live-tool
   runner. Create the local lookup fixture from
   `{task["id"]: task["fixture"] for task in manifest["tasks"]}`.
   Connect the adapter to the active server's `/v1/chat/completions` endpoint,
   create the arm's scheduler, then start every `run_task` coroutine under
   that scheduler with a common monotonic origin. Reuse the server setup from
   the adaptive concurrency section on `phase2-main`. The standalone
   `trial()` helper launches and verifies a two-slot server, so use its
   workload and adapter here without calling that helper.
3. **Start with matched resources.** For the shared-KV pilot, use client
   `C=4`, server ceiling `PARALLEL=4`, `CTX_SIZE=8192`, and
   `KV_UNIFIED=1`. Hold the resource budget, model, and generation settings
   fixed across arms and record observed server parallelism. For an
   ordering-only check keep `cache_prompt=False`. For a cache-policy
   comparison, use repeated-prefix workloads and match request-level cache
   settings across arms where reuse itself is held fixed. The KV pool layout
   and the prompt-cache request flag control different things.
4. **Compare the arms below.** Keep `max_active_tasks=None` for the initial
   comparison. With long tool waits, the tested `K=2` setting can leave
   workers idle while new tasks wait to start.
5. **Verify activation before scaling.** Save scheduler dispatch events,
   task records and failures per arm, plus the server's live parallelism
   and deferred-request metrics. Check `final_priority_opportunity` and
   `final_priority_overtake` in the enabled arm. Record `reason=aged_fifo`
   for decisions that preserved an aged head. If the pilot shows zero
   opportunities, check final-step IDs and whether queueing occurs at the
   client or inside the server. Adjust the offered workload during piloting,
   then freeze the arrival schedule and replay it across arms.

| Arm | Client ordering | Server and other policies |
| --- | --- | --- |
| Fixed FIFO baseline | FIFO | Fixed server at the matched resource budget |
| Combined | Final-step priority with 1.0-second aging | Adaptive server and the team's other enabled policies |
| Combined without final-step priority | Final-step priority disabled | Same settings as the combined arm |

The combined-vs-baseline comparison measures the overall system. Comparing
the two combined arms isolates the effect of toggling final-step priority
within that configuration. Where another client policy shares the queue,
toggle final-step priority in the combined scheduler and retain the other
policy's behavior. Report mean and p95 **whole-task** completion time,
throughput, completion and failure counts, and answer quality. Keep requests
with matching seeds together when summarizing. The four-slot pilot requires a
new measurement. The archived percentages came from the two-slot standalone
comparison.
