# Phase 2 Round 2 probes and workload validation

November 26, 2026. Yuchen recorded the mechanism checks and development workload pilots. The [Round 2 plan](ready_round2_plan.md) describes formal selection and held-out testing.

## Setup

The experiments used an AWS NVIDIA L4, Qwen3-1.7B Q8_0, four llama.cpp slots, and a total context of 16,384 tokens. Each pilot launched a separate server with the same configuration and warmed it up twice. The probe control dispatched requests in FIFO order and used the same event logging as the new policy. Concurrency calibration used the original Phase 1 FIFO. Prefix reuse was disabled for every probe, and the raw responses recorded `cache_n=0`. The runner simulated tool gaps with sleep.

Queue events recorded the original FIFO head, opportunities for competition, actual bypasses, and the reason for each guard decision. Task events recorded waiting for admission, taking a slot, and releasing it. The analysis integrated idle inference capacity over periods with both an admission backlog and a full `K`. The resulting worker-slot-seconds sum idle time across workers.

## Stage 1 — Mechanism probes

Eight real-Qwen runs completed all 136 tasks and 335 requests at the operational level. Outputs reached their fixed budgets, and the telemetry reported zero sampling errors. Arithmetic checks passed for 134 of 136 tasks. The two failures occurred in the long-tool-wait probe. All four ordering probe runs used the same tasks and passed 20 of 20 checks each.

| Condition | Opportunities | Actual bypasses | Guard triggers | Tasks waiting for admission |
| --- | ---: | ---: | ---: | ---: |
| FIFO | 15 | 0 | 0 | 0 |
| Continuation-first without guards | 27 | 27 across 8 tasks | 0 | 0 |
| Continuation-first with burst limit B=1 | 30 | 15 | 15 burst | 0 |
| Continuation-first with short aging | 15 | 0 | 15 aging | 0 |
| Long tool waits, FIFO with K=4 | 0 | 0 | 0 | 28/32 |

In the long-tool probe, the maximum admission wait was 46.54 seconds. The run accumulated 154.40 idle worker-slot-seconds with both a full cap and an admission backlog. In the first calibration, FIFO throughput at `C=1/2/4` was approximately 1.10/1.49/2.55 tasks/s on the same eight-task burst. At `C=4`, p50 and p95 API service times were 0.830 and 1.023 seconds. The 2.55 tasks/s figure estimates capacity for a small burst. Calibrate sustained arrivals on a representative mix before setting the formal arrival rates.

## Stage 2 — Development workload comparisons

Each row shows one paired pilot at `C=4`, with FIFO on the left and the candidate on the right. The three pairs completed all 192 tasks and 498 requests. Inputs, actual output token counts, and arithmetic outcomes matched within each pair. All 192 tasks passed the checks. Peak GPU memory was 3,832–3,836 MiB.

| Scenario and candidate | Mechanism | Mean task time (s) | p95 task time (s) | Tasks/s |
| --- | --- | ---: | ---: | ---: |
| Wave arrivals, continuation-first without guards | 34 bypasses across 10 tasks | 3.22 → 3.94 | 9.47 → 8.58 | 1.900 → 1.930 |
| Burst arrivals, K=4 | 28 tasks waited to start, with a maximum wait of 12.06 s | 6.68 → 7.50 | 14.63 → 13.62 | 1.981 → 2.113 |
| Burst arrivals with long tool waits, K=4 | 28 tasks waited to start, with a maximum wait of 48.15 s | 10.80 → 31.03 | 36.29 → 61.68 | 0.826 → 0.397 |

The wave scenario exposed a fairness tradeoff. Continuation-first without guards lowered overall p95 while the paired single-step slowdown p95 reached 2.72×. The long-tool scenario shared external arrivals and model inputs with the short-tool burst comparison and used a 4.15-second tool gap. At `K=4`, it accumulated approximately 154.77 idle worker-slot-seconds with a full cap and an admission backlog. The low-load control passed locally with the mock backend. The real-model low-load manifest was ready for development runs.

The next stage first screens burst and aging guard settings on wave and low-load scenarios. It then compares `K=C`, `2C`, `4C`, and unlimited admission at both tool gaps. After repetitions assess paired latency, fairness for short and long tasks, and quality, freeze the policy and a fresh test set. The single-run results here establish that the workloads exercise the mechanisms and expose their costs.

## Stage 3 — Development tuning entry point

`experiments.ready_round2_tune` repeats each condition twice with 24 tasks per scenario. It first runs the original FIFO at `C=1`, `2`, and `4` on wave and burst arrivals, chooses one `C`, and recalculates S95 from the measured API service times. The ordering screen compares continuation-first without guards, burst limits of 1 and 3, and aging thresholds of 1 and 4 times S95. Up to two candidates that pass the wave screen advance to a low-load check. The admission experiments independently compare `K=C`, `2C`, `4C`, and unlimited admission at short and long tool gaps with matched inputs and arrivals. If both mechanisms pass independently, the next step is a combined check. Round-robin, `B=7`, and `T=16` times S95 remain possible extensions.

Each scenario receives equal weight and uses the median ratio across paired repetitions. Selection requires at least a 2% reduction in mean task time. Each scenario must retain at least 95% of FIFO throughput and keep overall p95 at or below 110%. The paired slowdown p95 limits are 1.25× for eight-step tasks and 1.50× for single-step tasks. The development runs check completion, arithmetic outcomes, inputs, and actual output budgets per task. An eligible candidate must produce an observable bypass or admission block. The scoring rules, configuration, raw output, and frozen selection are saved with the run.

### Real Qwen results

All 912 tasks and 2,432 model requests completed across 38 development runs. Arithmetic checks passed for 864 tasks. Verification covered manifests, per-request inputs and actual output budgets, zero cache reuse, scheduling events, and raw-data integrity. The model server exited after completion. Peak GPU memory was 3,830–3,836 MiB.

- **FIFO baseline.** The wave and burst scenarios provided four runs per concurrency level at `C=1`, `2`, and `4`. The selected baseline used `C=4`. Its API service p95 was 1.377 seconds, yielding aging thresholds of 1.377 and 5.507 seconds.
- **Ordering.** All five candidates bypassed requests in both wave trials. Continuation-first without guards produced 42 bypasses and reduced overall completion p95 by 27.4%. Mean completion time increased by 15.2%, and paired single-step slowdown p95 was 3.14×. `B=1` reduced that slowdown to 2.04×, above the 1.50× limit. The remaining candidates also exceeded the single-step limit and increased mean completion time by 11.2%–17.3%. The low-load stage ran FIFO twice after all ordering candidates failed the first screen.
- **Admission limits.** All three finite `K` values caused admission blocking at both tool gap settings. With long tool waits and `K=4`, throughput fell 43.1%, p95 increased 50.8%, and the maximum admission wait was approximately 35.0 seconds. At `K=8`, throughput fell 13.9%. At `K=16`, short-tool p95 improved by approximately 10.7%, mean completion time was roughly unchanged in both scenarios, and some paired arithmetic outcomes differed.
- **Frozen selection.** FIFO with `C=4` and unlimited `K`. These findings came from the development set with two repetitions per condition. Held-out testing was pending when this pilot was recorded.

The `results/phase2-ready-round2-tune-qwen-20261126/` directory contains the source and raw-data archives, `results/selection_spec.json`, `results/paired_comparisons.csv`, and `results/frozen_selection.json`.

## Workload design

Version 1 used batches of 12 tasks. Each mixed batch contained four single-step tasks and eight three-step tasks. The standard mix, context-growth, and long-tool scenarios used simultaneous arrivals. These workloads remain available for interpreting the earlier results. Version 2 uses reproducible workload manifests with task IDs, steps, inputs, external arrival times, and tool waits between steps.

Each v2 batch contains 32 tasks and 83 model requests across 19 single-step, eight three-step, and five eight-step tasks. The tasks still use synthetic arithmetic with automatic answer checks. Two prompt lengths and three output budgets vary independently. The four scenarios form two matched comparisons.

| Pair | Shared inputs | Experimental factor |
| --- | --- | --- |
| low and competition | Tasks, steps, content, generation settings | Smooth low-rate arrivals versus waves of four and eight tasks followed by paced arrivals |
| burst and long-tools | Tasks, steps, content, generation settings, external arrivals | Inter-step gaps of zero or five times the calibrated service-time p50 |

The first mock workload increased only the arrival rate. FIFO recorded two competition opportunities and continuation-first made zero actual bypasses. Switching to two waves produced 21 bypasses under continuation-first and zero under low load. Use event records to confirm that a workload actually produces the intended competition.

The development and test generators use separate seeds and task IDs. Freeze test manifests before measuring performance. Full trace sessions can extend coverage of representative workloads while preserving context and step timings. To test semantic quality or actual tool calling, use workflows with tool results and verifiable goals.

## Reproduction

Run from the repository root. Real Qwen runs require paths to the model server binary and model file, a single GPU, and a free loopback port.

```bash
python -m experiments.ready_round2 --out results/round2-mock-pilot
python -m experiments.ready_round2 --stage validate-workloads \
  --calibration results/round2-mock-pilot/pilot_summary.json \
  --out results/round2-mock-workloads
python -m experiments.ready_round2_tune \
  --calibration results/round2-mock-pilot/pilot_summary.json \
  --out results/round2-mock-tune
```

The real runs are in `results/phase2-ready-round2-qwen-20261126/` and `results/phase2-ready-round2-qwen-workloads-20261126/`. Both directories include the source snapshot, raw requests and task events, model server configuration, GPU telemetry, and exit status.
