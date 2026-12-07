# Fairness and slow-tool experiments for final-step priority

These experiments used Qwen3-1.7B Q8_0 on an NVIDIA L4 with two model slots, a total context of 4,096 tokens, and inference concurrency `C=2`, as in Phase 1. We tuned the ready-queue aging threshold on development workloads, then compared the selected policy with FIFO and the earlier 1.713-second policy on held-out workloads. A separate experiment measured how the active-task limit `K` affects scheduling when tasks wait for tools.

## Integration and benchmark setup

Use the same backend for both schedulers. The configuration below reproduces the ordering comparison.

```python
from scheduler import FIFOScheduler, ReadyStepScheduler

def make_scheduler(backend, use_final_step_priority):
    if use_final_step_priority:
        return ReadyStepScheduler(
            backend,
            concurrency=2,
            prioritize_final_steps=True,
            prioritize_continuations=False,
            max_ready_wait_s=1.0,
            max_active_tasks=None,
        )
    return FIFOScheduler(backend, concurrency=2)
```

Use the scheduler as an async context manager. For each workflow on `ReadyStepScheduler`, wrap the whole task in `async with scheduler.task_scope(task_id, final_step_id=final_step_id)`. Pass the final step's actual `step_id` when the workflow knows it up front. Submit each step with `await scheduler.submit(request)` after its dependencies and tool calls finish. Each request includes `request_id`, `task_id`, `step_id`, one of `prompt` or `messages`, and `generation_settings`. Each task can have one outstanding request at a time. `AgentTaskRunner` already supplies the final-step ID for fixed workflows. Trace replay supplies the task scope with an unknown final step, which preserves FIFO when that task is at the head. Use scripted workflows to reproduce final-step priority. [Request schema](../scheduler/schemas.py) · [Task runner](../workload/runner.py) · [Trace replay](../measurement/replay_trace.py)

The live-tool benchmark sends requests to llama.cpp's `/v1/chat/completions` endpoint through its benchmark adapter. The workflow runner parses and executes `read_fixture(color)` locally and sends the result in the next request. In a combined-policy experiment, compare runs with final-step priority enabled and disabled, with the other policies, backend, inputs, seeds, and arrival schedule matched. Check dispatch events for `final_priority_opportunity`, `final_priority_overtake`, and `reason=aged_fifo` alongside task completion time, throughput, and quality. A reorder requires a known non-final step at the FIFO head and a ready final step behind it when a worker becomes available. The sustained and burst workloads exercise this situation. Low load serves as a control. [Live-tool runner and adapter setup](../experiments/ready_tool_trials.py)

### Settings for the team comparison

| Setting | Measured standalone experiment | Suggested combined pilot |
| --- | --- | --- |
| Work per seed | 18 tasks, 34 model requests, and 16 tool lookups. Six direct answers, eight one-tool workflows, and four two-tool workflows. | Start with the same scripted mix and known final-step IDs. Check for a client-side ready backlog before scaling the workload. |
| Arrivals | Sustained at 90–140 ms apart, bursts of six every 600 ms, and low load at 950–1,100 ms apart. Three seeds per scenario. | Pilot the burst workload first. Match inputs and the offered arrival schedule across policies for each seed. |
| Concurrency and context | Client `C=2`, two server slots, and 4,096 total context tokens. | For the adaptive server's shared-KV setup, start at client `C=4`, server ceiling `PARALLEL=4`, `CTX_SIZE=8192`, and `KV_UNIFIED=1` in all arms. Log the server's live parallelism and deferred requests. |
| Prompt-cache reuse | `cache_prompt=False` in the tool requests. | Keep prompt reuse off for the ordering-only comparison. If the team evaluates a cache policy, use repeated-prefix workloads and the same request-level cache setting in each paired arm. |
| Ready-step policy | Final-step priority, 1.0-second aging, and unlimited active tasks. | Start with the same client policy settings. Keep the active-task cap unlimited in the primary comparison, especially when tool waits are long. |

To measure the combined system, compare fixed-concurrency FIFO with all policies enabled on the same workload and resource budget. Add one comparison with the same combined configuration and only final-step priority disabled if the report needs to isolate its contribution. Use task completion time and throughput for the top-level comparison. Check answer quality, failures, actual ready-step bypasses, and server parallelism to explain the results. The standalone gains were measured at `C=2`. Treat the combined configuration as a new measurement.

The current team adaptive benchmark drives its server with a FIFO client. For a combined run, route a scripted workflow runner through `ReadyStepScheduler` and point the runner's backend at the already-running adaptive server. Supply known `final_step_id` values and keep the same workflow in the control arms. The standalone command below launches a separate server with its own settings.

## Workloads and comparison

Each seed generated 18 tasks. Six asked for a direct answer, eight queried one value, and four queried two values in sequence. The model emitted structured function calls. The runner read a local JSON file on a separate thread, passed the result back to the model, and submitted the next step after the lookup returned. The predefined workflows supplied the final-step marker. The direct-answer prompt asked the model to copy four digits, avoiding ambiguity around the word “code.” The model could end generation naturally. Each split used its own seeds for task content, lookup keys, and arrival times. Policies shared all inputs within each seed.

| Split | Seeds | Scenarios and policies |
| --- | --- | --- |
| Development | 612011–612013 | Sustained and burst arrivals. Compare FIFO and aging thresholds of 1.713, 1.0, and 0.5 seconds. |
| Held-out validation | 612021–612023 | Sustained, burst, and low-load arrivals. Compare FIFO, the earlier policy, and the frozen candidate. |
| Slow tools | 612031–612033 | Burst arrivals. Add 0, 0.71605, or 4.0566 seconds after each file read. Compare unlimited active tasks with `K=2` at the same ordering policy. |

Sustained arrivals were 0.09–0.14 seconds apart. Bursts arrived in waves of six tasks every 0.60 seconds. Low-load arrivals were 0.95–1.10 seconds apart. Policy order rotated within each workload. Runs were serial, with a separate server launch and warmup for each run. We recorded manifest hashes, split assignments, and selection rules before execution. The plan included a paired development comparison that limited each queue head to two bypasses if both shorter aging thresholds failed the development criteria. The `max_head_skips` option enables that rule.

For each seed, we calculated the candidate-to-FIFO metric ratios and reported the median of three ratios per scenario. Mean completion time had to improve by at least 2% under contention and could increase by up to 5% under low load. The limits for overall p95, paired two-tool task slowdown p95, and paired single-step task slowdown p95 were 1.10×, 1.25×, and 1.50×, respectively. Throughput had to remain at least 95% of FIFO. We checked task and request completion, tool execution counts, paired inputs, per-task numeric answer regressions, and whether total generated tokens reached at least 99% of FIFO in each scenario. We also reported exact-format answer counts and differences in individual output lengths. Among eligible candidates, we chose the one with the smallest worst-case mean latency ratio across the two contended scenarios. The fallback was to freeze the candidate with the fewest violations for diagnostic testing and retain the failure records.

The slow-tool runs shared inputs and arrival times across the delay settings. The injected delays of 0.71605 and 4.0566 seconds came from percentiles of inter-request gaps following tool results in the trace. A task waiting for a tool holds an active-task slot and releases its inference worker. We integrated the number of idle workers over periods with a full `K` and tasks waiting to start. The result measures idle capacity in worker-seconds. At each delay, the reference used the same ordering policy with unlimited active tasks.

## Reproduction

Extract the archive from the repository root and run the analysis script to reproduce the tables. The archive includes the raw events, step requests and responses, GPU samples, workloads, and frozen selection. A separate snapshot records the source at launch. [69 raw AWS runs](../artifacts/ready-step/fairness-69-runs.tar.gz) · [Source at launch](../artifacts/ready-step/fairness-source-at-launch.tar.gz)

```sh
python -m pip install -r requirements-backend.txt
RUN_DIR=$(mktemp -d)
tar -xzf artifacts/ready-step/fairness-69-runs.tar.gz -C "$RUN_DIR"
python -m experiments.analyze_tool_fairness "$RUN_DIR/measurements"
```

To rerun on a GPU, set `SERVER_BIN` and `MODEL` to the paths for llama-server and Qwen3-1.7B Q8_0, and set `OUT` to a new directory. The runner starts the model server and runs the development, held-out, and slow-tool comparisons. Pass `--port` to use a different loopback port.

```sh
python -m experiments.ready_tool_fairness --out "$OUT" \
  --frozen-plan experiments/configs/phase1_ready_frozen.json \
  --server-bin "$SERVER_BIN" --model "$MODEL"
python -m experiments.analyze_tool_fairness "$OUT"
```

## Scheduler regression tests

Run the offline scheduler and campaign suites from the repository root.

```sh
python -m unittest -v tests.test_ready tests.test_ready_campaign
```

The scheduler tests cover final-step reordering, FIFO protection for an unknown or already-final head, aging and burst guards, the final-step head-skip limit, FIFO admission, concurrency bounds, tool dependencies, and slot release on errors or cancellation. The campaign tests cover deterministic separate splits, matched arrival and tool-delay conditions, selection on development data, and keeping failures in reported metrics. These tests use mock backends. The trace-replay case runs when `pandas` and `tqdm` are installed. [Scheduler tests](../tests/test_ready.py) · [Campaign tests](../tests/test_ready_campaign.py)

## Development selection

We compared four configurations in 24 development runs. All three final-step candidates passed the preset criteria. Each cell shows the median of three paired results against FIFO with the same seed.

| Aging threshold | Sustained mean completion time | Burst mean completion time | Burst overall p95 | Burst two-tool task slowdown p95 | Aging selections in sustained / burst |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original 1.713 s | −14.0% | −16.6% | +4.0% | 1.104× | 0 / 0 |
| 1.0 s | −14.6% | −17.9% | +3.9% | 1.103× | 0 / 4 |
| 0.5 s | −13.4% | −13.6% | +2.8% | 1.059× | 6 / 17 |

The worst-case mean latency ratios across the two contended scenarios were 0.854 for 1.0 second, 0.860 for the original policy, and 0.866 for 0.5 seconds. The preset selection rule froze 1.0 second. The 0.5-second policy dispatched waiting queue heads more often and brought burst two-tool task tail latency closer to FIFO, with smaller improvements in mean latency. Both shorter thresholds passed, so the head-skip-limit comparison was unnecessary in this AWS campaign.

## Held-out validation

Each policy processed the same 162 tasks across 27 runs. All 486 final answers matched exactly, and every tool result arrived before the next step entered the queue. After normalizing tool call IDs, requests paired between either priority policy and FIFO had identical inputs and actual output token counts. The 1.0-second policy improved mean completion time for all three seeds in both contended scenarios.

| 1.0-second policy vs. FIFO | Mean completion time | p50 | p95 | Throughput | Two-tool task slowdown p95 | Reorders / aging selections |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Low load | +0.04% | +0.35% | +0.09% | <0.01% | 1.003× | 0 / 0 |
| Sustained arrivals | −14.72% | −23.12% | −1.53% | −2.06% | 1.032× | 32 / 0 |
| Burst arrivals | −16.60% | −28.19% | +0.84% | −2.07% | 1.084× | 39 / 2 |

Both the 1.0- and 1.713-second policies passed all preset criteria. In a direct comparison within each seed, the 1.0-second threshold increased mean completion time by 0.22% under sustained arrivals and 0.25% under bursts. Neither threshold triggered aging under sustained arrivals. Under bursts, aging triggered twice with 1.0 second and zero times with 1.713 seconds. Most of the gains over FIFO came from prioritizing ready final steps. The new workloads reproduced that gain and provided limited evidence for choosing between the two thresholds. With three seeds per scenario and four two-tool tasks per batch, individual tasks can affect estimates of the tail. The direct-answer prompt also changed between campaigns, so both workload and threshold differences can contribute to the change in tail latency.

## Slow tools and the active-task limit

These 18 runs used a separate set of tasks. Each comparison pairs identical seeds and delays against the 1.0-second policy with unlimited active tasks. Both policies used `C=2`. The idle capacity column shows the median of the per-seed totals.

| Delay after each file read | K=2 mean completion time | K=2 overall p95 | K=2 throughput | Idle worker-seconds with a full cap and an admission backlog |
| --- | ---: | ---: | ---: | ---: |
| 0 | +16.46% | −14.50% | +1.12% | 0.02 |
| 0.716 s | +225.91% | +157.62% | −57.87% | 10.05 |
| 4.057 s | +413.59% | +278.26% | −72.31% | 56.82 |

At each delay, 48 of 54 tasks across the three `K=2` runs encountered a full cap before admission. With zero extra delay, almost all inference capacity remained usable, though the cap still determined when tasks could start. At longer delays, tasks waiting for tools held both active slots, preventing subsequent arrivals from submitting their first steps. Six slow-tool answers reversed the two returned numbers. All six came from the same task repeated under two caps and three delay settings. Tool arguments, call results, and execution counts matched across these runs.

Across 69 runs, 1,242 of 1,242 tasks finished, 2,346 of 2,346 model requests succeeded, and 1,104 actual file lookups ran with zero timeouts. Answers passed for 1,236 of 1,242 tasks. Sampled peak GPU memory was 2,478–2,480 MiB, and usage returned to 0 MiB after cleanup. These workloads measured the effects of ordering and admission under light memory pressure. Raw data and preset criteria are available for all three stages. The `summary.csv` file contains paired medians, quality, and mechanism metrics. The `integrity.json` file records the checks performed when recalculating results from the raw data.
