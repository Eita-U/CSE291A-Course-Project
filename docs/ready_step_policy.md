# Ready-step prioritization and controlled release (Yuchen)

See the [Round 2 plan](ready_round2_plan.md) for the next development and evaluation stages. This document records the v1 implementation, protocol, and completed results.

## Scope

Development branch: `yuchen/ready-step-scheduler`, based on Phase 1 commit
`0b00bc3`. The remote default branch was verified as `phase1-main`; there is
no branch named `main`. Phase 1 FIFO stays unchanged.

The question is whether completing already-started agents before releasing
too many new agents improves end-to-end task behavior. This implementation
does not estimate KV bytes, adapt inference concurrency, manage cache eviction,
or execute tools. Task completion does not imply llama.cpp frees its KV cache.

## Policy

`ReadyStepScheduler` reuses the Phase 1 worker pool, timeout handling, response
validation, inference timing, and shutdown. Only its pull queue changes.

* `concurrency=C`: fixed maximum number of outstanding backend calls. Priority
  selection happens when a worker pulls; requests are not prematurely forwarded
  into an additional FIFO/backend queue.
* `max_active_tasks=K`: fixed cap on admitted but unfinished agents. New agents
  wait FIFO. `None` disables the cap. Task slots are released at scope exit,
  including on failure or cancellation, after accepted inference has finished.
* A continuation has a previous successful request in the same task scope.
  It is independent of zero/one-based step numbering. Never use future trace
  length or oracle remaining work to rank requests.
* Continuations precede first steps; within each class use FIFO.
* After `max_continuation_burst` continuation dispatches, a queued first step
  gets a turn. When the oldest ready request has waited `max_ready_wait_s`,
  dispatch it regardless of class. These are protections against overtaking,
  not hard latency guarantees: running requests are not preempted, and admission
  still depends on admitted agents eventually finishing.
* Tool waits retain a task admission but hold no inference worker. If all K
  agents are waiting for tools, workers may idle. This is an intentional cost
  of the first fixed-cap policy and must be evaluated, not hidden by starting
  extra agents above K.

Each agent must have a unique task ID for the scheduler lifetime and use an
explicit task scope. Submit only after its previous inference/tool dependency
finishes. Only one outstanding inference per task is accepted. Join agents
before shutting down the scheduler. Shutdown refuses still-unadmitted callers
explicitly; abort returns cancelled outcomes for accepted inference.

```python
from scheduler import ReadyStepScheduler
from workload.mock_backend import WorkloadMockLLM

async def example():
    async with ReadyStepScheduler(
        WorkloadMockLLM(), concurrency=2, max_active_tasks=4,
        max_continuation_burst=3, max_ready_wait_s=1.0,
    ) as scheduler:
        async with scheduler.task_scope("agent-1"):
            first = await scheduler.submit({
                "request_id": "a-1", "task_id": "agent-1", "step_id": 1,
                "prompt": "Step one", "generation_settings": {"max_tokens": 8},
            })
            # Await tools here before submitting a dependent next step.
```

`AgentTaskRunner` and the trace replayer automatically use `task_scope` if
the supplied scheduler exposes it; FIFO still works without this interface.
Scheduling metadata is separate from the model's generation settings.

## Measurement and offline checks

Task clocks start **before** waiting for admission. `admission_wait_ms` and
`task_admitted_time` are recorded separately. Request queue time remains
ready/enqueue-to-dispatch; it does not include task admission. All policy wait
therefore remains in task completion latency. `events` records arrivals,
admissions, ready steps, selection reasons, outcomes, and releases.

Selection uses an O(queue length) scan. `decision_ms` measures that selection
and its bookkeeping up to event emission, not total scheduler/telemetry cost.
The in-memory event log grows with the run and is intended for bounded
experiments; include monitoring/event recording overhead in real comparisons.

```bash
.venv/bin/python -m unittest discover -v
.venv/bin/python -m examples.run_ready_benchmark
.venv/bin/python -m examples.run_ready_benchmark --scenario single-step \
  --out results/phase2-ready-single-step.json
.venv/bin/python -m examples.run_ready_benchmark --scenario long-tools \
  --max-active-tasks 2 --out results/phase2-ready-long-tools.json
.venv/bin/python -m examples.run_ready_benchmark --arrival-interval-s 0.05 \
  --out results/phase2-ready-low-load.json
```

The command compares fixed-C FIFO, cap-only FIFO, priority-only, and the
combined policy with identical task IDs, profiles, prompt hashes, generation
budgets and mock output token counts. It fails if any task/request is missing
or fails, or if work differs. It writes task/request records, policy events,
completion latency, throughput, failure rate, admission/ready waits, per-profile
latency and ratios to FIFO, and selection overhead. Memory is explicitly null:
the mock has no GPU/KV model. It also does not evaluate semantic task quality.

These smoke runs verify behavior, not policy superiority. C/K/burst/aging
defaults are development settings, not tuned or hardware-optimal values.
The low-load and single-step scenarios expose limited scheduling opportunities;
long tools expose possible underutilization with a small task cap.

Before an AWS evaluation, fix model/precision, runtime, server slots, total KV
budget, cache settings and request semantics. Tune FIFO concurrency and policy
parameters on development sessions, then freeze them for held-out sessions and
arrival patterns. Repeat runs, report variability and task-level failures, and
measure GPU/KV pressure and full policy overhead. Analyze latency ratios and
worst waits separately for long/short and multi/single-step tasks. Trace replay
is a systems workload; it does not validate closed-loop agent quality.

## Real-model smoke test

With an already-running model and a private SSH tunnel, run:

```bash
.venv/bin/python -m examples.run_ready_smoke \
  --base-url http://127.0.0.1:18081 \
  --out results/phase2-ready-real-smoke-UNIQUE-RUN-ID
```

This sends 20 real requests: a four-request ordering probe, then four two-step
tasks each under FIFO and ready/release. The probe queues a new task before
an existing task's continuation and verifies the continuation is dispatched
first. The workload phase uses C=2 and K=2 and checks complete tasks, real
completion token usage, matched input hashes/budgets, task cap, and admission
wait inclusion. It captures health/model/slot/config snapshots, backend metrics,
request/task records, policy events, and source hashes. The output directory
must be new. The command neither starts a server nor changes its configuration.

On November 15, 2026, `results/phase2-ready-real-smoke-20261115/` passed against
Qwen3-1.7B Q8_0 on an L4 using llama.cpp `d854d98ba`, 4096 total context tokens
and two slots. All 20 requests succeeded. Both workload policies completed
4/4 tasks and 8/8 requests, each generating 48 completion tokens in total.
Sampled backend processing peaked at two requests, with no deferred requests
observed. GPU samples, launch metadata, server log and cleanup record accompany
the local smoke JSON. The temporary isolated server/tunnel were stopped after
the run; the EC2 instance itself was left running.

This is an end-to-end correctness result, not a tuned performance experiment,
quality evaluation, hard fairness guarantee, or demonstration of memory savings.

## Development selection and formal controlled-synthetic evaluation

Entry point: `python -m experiments.ready_campaign`. It writes a plan and
complete manifests before any measurements. Development and test task IDs and
prompt-content seeds are disjoint. Only development results enter selection.
The generated agents have scripted inputs and tools; they are not closed-loop
agents or real trace sessions. An arithmetic result embedded in each response
is checked programmatically in addition to measuring successful HTTP/task work.

Fixed main environment: Qwen3-1.7B Q8_0; 4 llama.cpp slots; 16384 total context
tokens, 4096 per slot; temperature 0, seed 42, cache_prompt=False. Every measured
condition starts a fresh server and sends two unmeasured warmup requests.
`ignore_eos=True` makes the 32/128-token output budgets exact; it is shared by
all policies and is an experimental control, not a normal agent generation
setting. Full outputs, hashes, usage, expected arithmetic answers and quality
checks are retained to expose shortened output or lost work.

Development workload: 12 mixed single/three-step tasks, 128/512 whitespace-word
contexts, 32/128 output tokens, 0/50 ms tool waits, burst arrivals. Two repetitions
per configuration. Tune FIFO C in {1,2,4}, then hold the chosen C fixed and test
(K,burst,aging seconds) in {(4,1,.25), (4,3,1), (8,1,.25), (8,3,1), (12,3,1)}.
Selection maximizes completed tasks, then arithmetic-quality-passing tasks,
then minimizes mean completion latency (failed tasks are penalized at 240 s).
The candidate set/objective is fixed in plan.json. This is a bounded candidate
search, not an exhaustive optimization. It generates 16 development runs.

`frozen_selection.json` is written before any real-model test run. Evaluation
uses FIFO C=1, selected FIFO, cap-only with the selected K, and selected complete
policy. Five held-out workload scenarios, each 12 tasks and three repetitions:
mixed burst; all single-step; three-step/one-second-tool mixture; one task/s
arrivals; and growing 512/1024-word contexts (+128 words per step). Scenario
names do not imply a workload is definitely below/above capacity; measured
queueing and throughput determine that. This gives 60 test runs. Run order is
deterministically shuffled in both phases, with identical workloads per repeat.

```bash
# Small offline pipeline test (new output directory required).
.venv/bin/python -m experiments.ready_campaign --backend mock --quick \
  --out results/ready-pipeline-check

# On the GPU host: uses existing model/binary, isolated loopback port.
python -m experiments.ready_campaign --backend qwen \
  --server-bin /path/to/llama.cpp/build/bin/llama-server \
  --model /path/to/Qwen3-1.7B-Q8_0.gguf \
  --port 18082 --out results/ready-formal-UNIQUE-RUN-ID

# Regenerate summaries without inference, then write analysis/validation.
python -m experiments.ready_campaign --summarize-only --out RUN_DIRECTORY
python -m experiments.analyze_ready --out RUN_DIRECTORY
```

The Qwen runner refuses to replace a service on its port, or start if the GPU
already has >256 MiB allocated. It starts/stops only its own model subprocess.
All experiments have request and suite timeouts, and record failed conditions
rather than silently dropping them. There is no automatic retry/resume that
could overwrite measured runs. Summaries are refreshed after each test run.

Outputs: `plan.json`, disjoint `manifests/`, source/model/runtime/environment
fingerprints, both selection files, frozen configuration, test order, and
`runs/*/{run.json,server.log,server_command.json,server_props.json}`. Each raw
run includes task/request records, full generated text, policy events, GPU/RSS
and KV samples. `per_run.csv` and `test_summary.csv` include medians/min/max,
long/short latency ratios vs matched tuned FIFO, failure rates, token counts,
quality, ready/admission waits and selection/client CPU overhead. The
human-readable `analysis.txt` and `validation.json` expose incomplete schedules,
work/output mismatch, quality differences and missing telemetry.

These bounded synthetic experiments do not replace a held-out realistic trace
evaluation or establish memory pressure near the L4 capacity limit. Fixed KV
allocation can make peak VRAM unchanged despite a different scheduling order.

### November 15 controlled-synthetic campaign results

Local artifacts: `results/phase2-ready-formal-20261115/`. All 76 conditions
completed (16 development, 60 test), with 912 operationally completed tasks and
1936 measured requests, no runtime failures, no shortened output budgets, and
no monitor errors. The frozen choice was C=4, K=12, burst=3, aging=1 s.
Source hashes, manifest hashes and split disjointness were verified; parameter
freezing preceded all test runs. The complete local suite passed 56 tests.

There was no stable advantage over tuned FIFO. Median paired p95 changes were
-0.31% on mixed bursts, +7.56% on single-step tasks, +0.48% on long tools,
+0.23% at the lower offered arrival rate, and +1.28% with growing contexts.
These differences include run variability and client bookkeeping; they are
not evidence of a priority benefit. Peak device memory stayed within
3826--3834 MiB, with no demonstrated memory reduction.

Mechanism diagnostics are decisive: the selected policy performed zero ready
queue overtakes in 372 test dispatches. K=12 did not bind the 12-task workloads,
and no task waited >1 ms for admission. Although events can say "continuation",
that request was already the oldest ready request. Thus the selected policy
behaved like FIFO on this test suite. Its tiny timing differences must not be
credited to priority or controlled release. Tighter caps were explored only on
development data and were not selected. Arithmetic quality outcomes also vary
slightly between runs/configurations; a claim of unchanged semantic quality
would be unsupported.

`analysis.txt`, `validation.json`, `mechanism_diagnostics.json`, and the paired
CSV summaries retain these negative results. A future study should use a new
development protocol to establish that priority actually changes ordering and
that task release binds under backlog; then freeze parameters and evaluate on
fresh held-out content. Do not retune on this already-observed test suite.
