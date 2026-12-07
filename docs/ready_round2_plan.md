# Phase 2 Round 2 plan for ready-step priority and controlled release

Yuchen's work is based on `yuchen/ready-step-scheduler` and uses the original Phase 1 FIFO baseline. Round 2 added independent rule options, scheduling events, reproducible workloads, and entry points for pilots and development workload validation. The [pilot notes](ready_round2_pilot.md) record real-Qwen probes and development scenarios. This document describes the planned development selection and held-out evaluation.

## 1. Research question, scope, and previous evidence

At fixed model-serving resources, can prioritizing continuation steps and controlling when new agent tasks start improve full-task completion times while maintaining throughput, quality, and fairness?

This round focuses on task-level scheduling. KV estimation, feedback-based inference concurrency, request cost prediction, and cache eviction are separate directions. Cache reuse could be a separate collaboration.

### 1.1 Version 1 results

The original data is in `results/phase2-ready-formal-20261115/`.

- 16 development runs and 60 test runs, with 912 tasks completed at the operational level and 1,936 measured requests.
- Development selection chose `C=4`, `K=12`, a burst limit of 3, and 1-second aging.
- A new task's first step was already queued at 30 continuation arrivals. At 47 dispatch opportunities with that competition, aging selected the FIFO head.
- Across 372 dispatches by the candidate policy, there were zero queue bypasses and admission waits stayed below 1 ms.
- Each batch held 12 tasks, so the selected `K=12` produced no admission backlog.
- Performance was similar to tuned FIFO. Peak GPU memory was approximately 3,826–3,834 MiB.
- Inputs and actual output token counts matched. Some paired arithmetic outcomes differed.
- Prefix reuse was disabled, and the runner used scripted inputs generated in advance.

The tested settings encountered competition but selected the same order as FIFO. Use the v1 test results to motivate the new questions and explain coverage limits. Selection in Round 2 uses a new generator version, new content and arrival seeds, new arrival schedules, and new test sessions.

### 1.2 Hypotheses

| Hypothesis | Observable mechanism | Potential benefit | Cost or counterexample |
| --- | --- | --- | --- |
| H1 — Advancing an existing task could deliver complete results sooner | A continuation bypasses an earlier ready first step | Lower mean and p50 task completion time | Long agents overtake frequently, hurting new tasks, single-step tasks, or p95 |
| H2 — Limiting active tasks could reduce the concurrent working set | Tasks actually wait for admission | Less competition or state pressure | Inference workers sit idle during tool waits, reducing throughput |
| H3 — Fairness guards change the efficiency tradeoff | Burst, aging, or round-robin changes a dispatch decision | Limits delays for new or long tasks | A strong guard can produce the same order as FIFO |
| H4 — Advancing consecutive steps could improve cache locality, optional | Actual cache hits and less prefill work | Less repeated prefill or restore work | Retaining cache uses memory, and request order alone cannot guarantee a hit |

Evaluate H1 with cache reuse disabled. For H2, the client-side active-task limit controls admission. Backend slot KV has a separate lifetime. Evaluate H4 separately from the main experiments.

## 2. Parameters and system boundaries

| Symbol | Definition | Round 2 use |
| --- | --- | --- |
| C | Maximum number of outstanding model HTTP requests | Tune on development workloads, then hold fixed. Track server slots separately. |
| K | Maximum number of admitted, unfinished agent tasks | Includes tasks waiting for tools. Allow unlimited admission. |
| P | Number of parallel llama.cpp slots | Hold fixed within an experiment block. |
| B | Consecutive continuation selections allowed when first steps and continuations compete | Count across dispatches globally. |
| T | Aging threshold for a ready request | Starts at ready-queue entry. |
| S50/S95 | Measured request service-time percentiles from calibration | Record the workload, C, cache configuration, and API or backend timing definition. |
| μ | Empirical task capacity for a workload mix | Use to design arrival rates for that mix. |

Each task has at most one outstanding LLM request. Its next step becomes ready after the preceding inference and tool wait finish. A running generation proceeds to completion without preemption or requeueing.

The inference request releases a `C` slot on completion. A task retains its `K` slot during tool waits and releases it on completion or failure. Task admission slots and GPU slots are independent.

Use only information available at each scheduling decision. True remaining step counts, future output lengths, and full trace lengths can inform result groupings.

## 3. Implementation requirements

These are requirements for the Round 2 plan. Some experiments require additional entry points.

### 3.1 Independent policy options

| Policy | Definition | Purpose |
| --- | --- | --- |
| FIFO | Dispatch by actual enqueue order | Phase 1 baseline |
| Continuation-first | Select a ready continuation first, with FIFO within each class | Guard-free reference for observing the mechanism |
| Continuation with burst limit | Count consecutive priority selections when both first steps and continuations are ready. At B, serve the earliest first step and reset the counter. | Test fairness protection based on dispatch count |
| Continuation with aging | Serve the oldest ready request after T, and otherwise use continuation-first. Run this candidate with the burst guard disabled. | Test fairness protection based on elapsed time |
| Task round-robin | Maintain a cursor over tasks in registration order. Select the next ready task after the cursor, skip tasks waiting for tools, and append new tasks at the end. | Simple task-aware fairness reference |
| Burst with aging, optional | Combine validated guards with aging taking precedence over burst. | Add only if the individual results justify a combined candidate. |

Support explicit `aging off` and `burst off` settings. Version and test any new behavior. Document how the existing burst counter differs from the proposed counting rule before changing it.

With one outstanding request per task, round-robin may produce the same dispatch order as FIFO. Check the recorded order before treating it as a separate mechanism.

The same fixed `K` can be applied to FIFO and to a selected policy. Keep `K` fixed during the main comparisons.

### 3.2 Task pools and manifests

Build full manifests from configurable task pools before runs begin. Record profile proportions, task count, seed, arrival pattern and parameters, step count, input size, output settings, tool delay, and context mode.

The manifest defines every task and step, planned arrivals, complete generation settings, input hashes, result checks, and dependencies. Each policy receives the same manifest and arrival schedule.

Use three explicit input modes.

1. Scripted steps with independent or shared reference text.
2. Trace or reference replay with fixed history containing recorded model answers and tool results.
3. Closed-loop agents that feed current model answers or tool results into the next input.

Start the main performance experiments with modes 1 and 2. Mode 3 supports independent correctness checks, with later prompts potentially differing across policies if generated answers differ.

### 3.3 Observability

Extend or clarify the existing event, request, and task records to capture the following.

- `task_arrival`, `task_admitted`, `step_ready`, `dispatch`, `tool_start/end`, and `task_terminal`.
- Comparable enqueue sequence numbers and the oldest ready request, first step, and continuation at each dispatch.
- Whether an earlier first step and a later continuation competed at that dispatch.
- The selected request, reason, whether it bypassed earlier ready requests, and how many it bypassed.
- Actual aging and burst decisions. Record bypasses separately from `reason=continuation`.
- `K` utilization, the number of tasks waiting for admission, and their wait times. Confirm a waiting task before reporting that the cap blocked admission.
- Ready backlog, in-flight requests, and worker idle time. Distinguish tool waits from an absence of external arrivals.
- Selection time, policy bookkeeping, and total client CPU time.

Stream events to JSONL where practical to limit memory use during long experiments. Account separately for API handler state, runner history, model KV, and disk artifacts.

## 4. Stage A — System calibration

### A1. Environment and resources

Record the EC2 instance and GPU, CPU and RAM, driver, model hash, llama.cpp commit and binary version, chat template, KV data type, `P`, total context, per-slot context, cache options, and HTTP timeout.

The initial synthetic reference configuration is Qwen3-1.7B Q8_0 with `P=4`, 16,384 total context tokens, and 4,096 per slot. Use calibration to decide whether to use that configuration. Once a block is frozen, give every policy the same resources.

Use a separate block to change server slots or KV budget. Report configured memory boundaries separately from the GPU's physical capacity. Begin by measuring the deployed machine. Per-task CPU and GPU memory prediction falls outside this stage.

### A2. Service times and input limits

- Cover short and long inputs and outputs. Initial output lengths are 16, 64, and 128 tokens.
- Measure input length with the model tokenizer after applying the full chat template. Word-count padding can still generate inputs. Report actual tokens.
- Leave headroom for the full prompt and output budget within a slot. Use a separate failure test for oversize inputs and keep the same input handling across policies.
- Profile `C=1`, `2`, and `4` at small scale, starting with at least eight requests per profile. Keep warmup separate from measurement.
- Record API time and any prompt, prefill, decode, and cache-token metrics exposed by the runtime. Mark absent metrics as unavailable.
- Measure service-time distributions and S50/S95. Convert aging settings to fixed seconds and use them throughout formal testing.

### A3. Arrival-rate calibration

Measure fixed-concurrency FIFO throughput and backlog trends on each candidate workload mix to estimate its capacity `μ`. Use sustained arrivals or replenish tasks long enough to observe steady behavior. A 12-task batch's arrival-to-drain throughput measures a finite batch.

Start with offered loads around 0.3μ, 0.7μ, near μ, and above μ. Use the observed backlog to label low load, saturation, and overload. The same arrival rate can correspond to different loads across workloads and machines.

Schedule top-level task arrivals open-loop. Each task still follows the inference, tool, and next-step dependency chain. Hold offered arrival times fixed across admission limits.

Save `calibration.json`, a hardware and runtime manifest, the capacity estimates and applicable range for each mix, and estimated run durations.

## 5. Stage B — Mechanism checks

Start with mock event-gated tests, then run small real-model probes. Use the probes to verify behavior ahead of formal performance evaluation.

### B1. Basic correctness

- FIFO preserves dispatch order. Concurrency and admission stay within `C` and `K`.
- Steps honor task dependencies, and tool waits release inference workers.
- Failure, timeout, cancellation, and shutdown release slots and resolve futures. Record terminal outcomes for every task.
- Task latency starts at the planned or observed arrival and includes admission wait. Run existing regression tests.

### B2. Competition and reordering probe

Let task A finish its first step, enqueue task B's first step before A's continuation, and observe the next worker dispatch.

- FIFO chooses B.
- Continuation-first without guards chooses A.
- A can run first with an unspent burst budget and a sufficiently large T.
- After the oldest request exceeds T, aging chooses it.
- Once the burst limit B is reached, the burst guard gives the first step its turn.

For the real-model probe, use measured service times to plan small waves. Development calibration can adjust arrival spacing until the workload creates competition. Freeze external arrivals in the formal manifest before executing it.

### B3. Controlled-release probe

Offer at least 4K tasks quickly enough to create admission pressure. Verify that some tasks wait for admission and that completion and failure release active-task slots.

In a separate counterexample, let all K active tasks wait for tools and measure idle inference workers. Keep the configured cap in force throughout.

### B4. Fairness and boundaries

- Use long agents with six to eight steps and short agents with one step. Continue arrivals within a bounded task count or time window.
- Use continuation-first without guards to reveal latency risk, then verify the guard behavior.
- Ready aging applies after queue entry. Track admission waits separately for tasks outside K.
- Round-robin and burst guards control opportunities to dispatch. Non-preemptive requests, long tool waits, and overload limit wall-clock guarantees.

### B5. Criteria for expanding development tuning

Use the following project-specific engineering criteria to decide when to expand the AWS matrix.

- Pass all correctness checks.
- In at least one targeted development scenario on the real model, observe at least 10 actual continuation bypasses across at least three tasks and include a FIFO control.
- In at least one scenario with a finite K, observe at least three tasks with explained nonzero admission waits and confirm the cap is respected.
- Reconstruct the aging and burst decisions and the slow-tool idle-worker counterexample from events.

If a criterion fails, diagnose selection, workload timing, or instrumentation before expanding the matrix. Keep counterexamples and label inactive mechanisms. Low-load and all-single-step controls can legitimately produce zero reorders.

## 6. Stage C — Development workloads and counterexamples

Assemble workloads from the task pool, save their manifests, and use small development runs to confirm the intended behavior.

| Scenario | Initial design | Question |
| --- | --- | --- |
| Wave competition | Start a wave of three-step tasks. Introduce a wave of first steps before the first requests are expected to finish. Use S50 to set a fixed arrival schedule. | Does the continuation bypass an earlier first step when both are ready? |
| Sustained mixed | Mix one-, three-, and eight-step tasks and outputs of 16, 64, and 128 tokens. Cover around 0.7μ, near μ, and brief overload. | How do backlog, completion time, and fairness change? |
| Burst backlog | Offer at least 8C tasks at once or in waves. The task count exceeds every finite K candidate. | Does controlled release bind, and what does it cost? |
| Tool-heavy | Use waits from 0 and approximately 0.5S50 to 2S50 or 5S50. Mix in single-step tasks that use no tools. | Does a small K leave workers idle, and would a larger K admit useful work? |
| Long-agent counterexample | Mix six- to eight-step agents with many quick single-step tasks. | Does continuation-first hurt short or newly arrived tasks? |
| Low-load control | Pace arrivals below measured capacity. Include an all-single-step scenario. | What overhead appears when the queue has little or no competition? |
| Context growth | Increase fixed history over successive steps while keeping actual token lengths within slot limits. | How do service time and logical KV usage change? |

Start with `N=32` for main development and test batches when `C≤4`. This gives `K=4/8/16` a chance to create a backlog. Preregister `N=64` as an optional burst. For sustained experiments, configure a fixed arrival window and drain rule.

Vary step count, prompt length, and output length independently so the experiment can distinguish task structure from request cost. Record mix proportions in the configuration and freeze short and long task definitions before reviewing results.

Report makespan separately from mean completion time. Finishing some tasks sooner can lower mean completion time at the same total work and throughput.

## 7. Stage D — Limited development tuning

### D1. Select tuned FIFO

Hold `P` fixed, start with `C=1/2/4`, and leave `K` unlimited. Treat `C>P` as a separate server-side queueing diagnostic.

Use several development mixes to select one `C` for all test cases. Freeze the objective and mix weights first. Start with equal weights. Include a tuned concurrent FIFO baseline in the main comparison.

### D2. Select ordering with unlimited admission

Start with nine configurations. Use FIFO, continuation-first without guards, three burst limits `B∈{1,3,7}`, three aging thresholds `T∈{1,4,16}` times calibrated S95, and one defined round-robin policy. Test burst and aging independently in the initial screen.

Document the reference distribution for S95 after calibration and freeze thresholds in seconds. Include an explicit off setting as a reference. Add a small set of combined burst and aging candidates if the individual results suggest complementary benefits.

Start with two repetitions in the competition and fairness counterexample scenarios. Retain records for candidates that are clearly slower, degrade quality, or violate fairness. Advance only eligible candidates.

### D3. Select K and check the combination

Test `K∈{C,2C,4C,unlimited}` using both FIFO and the selected ordering rule, covering at least burst backlog and tool-heavy scenarios. Label any reused unlimited result with matching inputs and configuration.

Choose one ordering rule and one K across the development scenarios, then run a small confirmation. Performance can change when independently selected parameters are combined. If unlimited admission performs best, keep it and report the result for the tested range.

### D4. Objective and guardrails

Record the final selection rules in `selection_spec.json` during calibration or development. The initial criteria are below.

- Minimize mean full-task completion time. Weight scenarios equally and normalize against tuned FIFO so that larger scenarios have comparable influence.
- Report p50 and p95 alongside the mean.
- Use the same tasks, generation settings, and quality checks. Disclose new failures, quality regressions, and shorter outputs.
- Initially require at least 95% of tuned FIFO throughput, overall p95 at most 110%, and paired slowdown p95 at most 1.25× for the predefined long-task group. Explain and freeze any revisions before viewing test results.
- Report ready and admission waits for new tasks as absolute percentiles and maxima. A reference wait of zero makes a ratio undefined.
- If guardrails fail, FIFO and unlimited admission remain valid outcomes.

If model numerical variability affects quality checks, report paired outcome changes and the failed tasks. Set any noninferiority margin, rationale, and sample size before testing.

Save all candidates, development results, the selection rationale, mechanism activation counts, and code, configuration, and manifest hashes. Generate `frozen_selection.json` before evaluation and use it for the duration of testing.

## 8. Stage E — Fresh held-out evaluation

### E1. Splits and leakage prevention

- Use the v2 namespace and new task content and arrival seeds. Reserve the v1 test results as historical evidence.
- Use distinct synthetic development and test content, IDs, and arrivals. Include held-out mixes or rates alongside workloads from similar distributions.
- Split real traces by complete session. Check for duplicates and group by source or shared prefix when needed to keep related sessions together.
- Record dataset revision, session IDs, filtering reasons, and counts. Apply the same filters to all policies, including cases that lead to failures.
- Keep held-out latency and throughput out of design selection until the freeze. Unit and mock checks can verify manifest structure before real-model measurement.

### E2. Main comparison groups

| Group | Ordering | K | C |
| --- | --- | --- | --- |
| G1 | Tuned FIFO | Unlimited | Selected in development |
| G2 | Selected task-aware rule | Unlimited | Same as G1 |
| G3 | FIFO | Selected fixed K | Same as G1 |
| G4 | Selected task-aware rule | Same as G3 | Same as G1 |

The four groups isolate ordering and admission. A few `C=1` FIFO runs can provide diagnostic context. If groups behave identically in a workload, mark them as equivalent when interpreting the mechanism.

### E3. Formal synthetic matrix

Start with six scenarios. Use wave competition, sustained mix, burst backlog, tool-heavy, a long-agent counterexample, and a low-load control. Context growth can be a preregistered variant of the sustained mix and extended separately if the budget allows.

Four main groups, three repetitions, and six scenarios yield 72 initial runs. Use pilot durations to decide on any reduction before freezing. Keep scenarios with expected benefits, little effect, and possible regressions.

Repeat the same inputs and arrival schedules to measure timing variability. Use separate seeds to assess generalization across content. Shuffle policy order within blocks using a fixed seed and run serially on the shared GPU.

If development shows a high coefficient of timing variation, the plan can raise repetitions to five for every comparison group before the freeze.

### E4. Real-trace block

Use the existing LMCache traces to evaluate representativeness, preserving complete sessions, recorded histories, and tool gaps. Start with two arrival patterns (burst and paced), four groups, and three repetitions, for 24 runs. Begin with four complete held-out sessions per run.

Freeze sessions and counts before measuring test performance. If the pilot is too costly, reduce the number of complete sessions per run before freezing. Retain difficult steps and record failed sessions in the evaluation.

If representative full sessions exceed the main block's 4,096-token slots, create a separate long-context block after confirming hardware capacity. One candidate uses `P=2`, a total context of 65,536 tokens, and 32,768 tokens per slot. Select `C∈{1,2}`, ordering, and `K` on trace development sessions, then give each policy the same configuration within the block. Compare absolute performance within each resource block.

Trace replay evaluates fixed, recorded histories. Output length can vary with natural end-of-sequence generation even when the budget is identical. Record actual token differences and runtime cache behavior. Assess the quality of generated agent behavior with closed-loop validation.

### E5. Arrival window and drain

- Schedule task arrivals independently of admission and dispatch. Task completion time starts at arrival.
- Save planned arrivals and actual submission lag to distinguish load generator delays from queueing at the model server.
- For a finite batch, report completed tasks divided by the entire arrival-to-drain window and label the measurement as batch throughput.
- For sustained arrivals, report completions per second during the measurement window, end-of-window backlog, drain time after arrivals stop, and final results for the whole cohort.
- For overload, use a bounded arrival window and explicit timeouts. Record a terminal or incomplete status for every remaining task.

## 9. Metrics, failures, and mechanism analysis

### 9.1 Primary metrics and guardrails

| Category | Required measurements |
| --- | --- |
| Task completion | Offered, admitted, operationally completed, and quality-passed counts. Mean, p50, p95, and maximum completion time. |
| Request and tool timing | Ready-to-dispatch wait, API time, available prefill and decode times, and tool wait. |
| Capacity | Achieved throughput, backlog, worker idle time, and task admission wait. |
| Fairness | First versus continuation steps, single- versus multi-step tasks, and short versus long tasks. Include matched-task slowdown and maximum wait. |
| Memory | Sampled GPU VRAM, server CPU RSS, and KV token count or occupancy ratio. Record preallocated capacity and sample cadence. |
| Correctness | Request and task failures, timeouts, cancellations, and reasons for incomplete or skipped steps. |
| Work and quality | Prompt and settings hashes, actual output tokens, full text, a fixed checker, and changes in paired quality outcomes. |
| Overhead | Selection function time, other policy bookkeeping, client CPU, and monitoring settings. |

Task completion time includes admission, ready-queue wait, model requests, and tool waits. Record task admission time separately from request queue time.

If latency covers successful tasks only, report failure rates and incomplete counts alongside it. Long-task timeouts can otherwise make p95 look better. Preregister any deadline or penalty thresholds and keep the original timing measurements.

Streaming inputs and events enables a separate host-memory evaluation. If the runner still preloads every prompt, a smaller `K` leaves that prompt storage in place.

### 9.2 Mechanism activation

Generate the following for every run.

1. The number of continuations queued behind first steps.
2. The number of dispatches with actual competition.
3. Actual bypasses and their share of competition opportunities.
4. Actual selections by aging, burst, and round-robin, including those that match FIFO.
5. Admission waits induced by `K`, their durations, backlog, and idle worker time during tool waits.

Use these metrics to explain which decisions the policy changed before interpreting performance. Verify dispatch changes against event order and a tuned baseline.

### 9.3 Interpreting memory

Track model weights, GPU compute buffers, preallocated KV capacity, occupied KV tokens, the CPU prompt cache, runner state, and disk artifacts separately.

KV occupancy can include cached tokens in idle slots. Task completion can leave allocated VRAM in place, and `K` controls task admission independently of slot assignment. Base causal claims about reclaiming memory on observed reclamation or unloading.

## 10. Cache and tool-calling extensions

Disable cache reuse in the main synthetic block to isolate scheduling. Use an explicit, fixed cache configuration for real trace replay and interpret each block in the context of its runtime settings.

If adding a cache experiment with Chengjun, use the following setup.

- Use accumulated histories with matching token prefixes and verify actual hits.
- Compare FIFO and the selected policy with the same server resources, cache toggle, capacity, and eviction policy. Use a separate cache on/off comparison to measure the cache contribution.
- Save per-request cached tokens, actual prefill tokens and time, slot information when exposed, and CPU restore and copy costs.
- Document backend similarity-based slot selection separately from client task priority. Treat sticky slots as a separate intervention.
- Record prompt tokenization, prefill, and decode as distinct costs.

The main scheduling workload can use controlled tool waits. A separate closed-loop correctness experiment, such as a calculator workflow, should parse structured tool calls, execute them, and feed the results back into the model. Identify simulated waits and actual tool executions in the results.

## 11. Batch entry points, artifacts, and execution budget

### 11.1 Proposed entry points

Use a dedicated module and configuration version for Round 2 so the v1 generator and results remain reproducible. The paths below are an illustrative layout.

```text
experiments/ready_v2/
    calibrate.py       # Calibrate system, request, and workload capacity
    build_manifest.py  # Assemble task pools, content, and arrival splits
    probe.py           # Verify mechanisms with mock and real probes
    tune.py            # Read development manifests only
    evaluate.py        # Run a frozen selection
    analyze.py         # Report metrics, work, quality, activation, and fairness
configs/ready_v2/
    system.json
    workload_pool.json
    development.json
    selection_spec.json
    evaluation.json
```

The proposed CLI distinguishes `--backend mock/qwen`, `--dry-run`, `--manifest`, `--frozen-selection`, `--out`, and `--max-wall-seconds`.

The dry run should report the matrix, estimated run count, maximum request count, estimated GPU time, and storage needs. Base time estimates on measured pilot durations per condition.

### 11.2 Artifacts by stage

```text
results/ready-v2-CAMPAIGN-ID/
    protocol.json / selection_spec.json
    environment.json / dependency_versions.json
    source-at-launch.tar.gz / source_hashes.json
    calibration/ / probes/ / mechanism_gate.json
    manifests/{development,evaluation}/
    development_runs/
    frozen_selection.json
    evaluation_schedule.json
    evaluation_runs/RUN-ID/
        inputs.jsonl / requests.jsonl / tasks.jsonl / events.jsonl
        telemetry.jsonl / server.log / run_status.json
    analysis/{per_run.csv,summary.csv,fairness.csv,activation.csv}
    validation.json / analysis.txt / figures/
    campaign_status.json / cleanup.json
```

Save the source commit if available and the actual worktree source hashes. Resume unstarted runs only when source, configuration, manifest, and frozen selection hashes match. Keep failed runs and assign a new run ID to each retry.

### 11.3 Budget and execution order

1. Complete mock correctness and mechanism checks locally.
2. Run at most eight small real-model AWS probes and pilots to verify costs and instrumentation ahead of the full matrix.
3. After calibration, set the development budget and screen a small set of ordering rules before evaluating K.
4. After the development criteria pass and selection is frozen, run the synthetic evaluation within its frozen budget. Budget complete trace sessions separately.
5. Start with 72 synthetic runs and 24 trace runs. Record the final counts based on pilot duration and available resources before observing formal test performance.
6. Set wall-time budgets and timeouts for each stage, request, and run. Save partial results as they arrive. At a stopping condition, record status, release campaign-owned processes, and mark incomplete campaigns accordingly.

Run the model on an isolated loopback port after confirming the shared GPU is free. Use the team's existing model files and environment. Verify the server exits and releases the GPU afterward. The team decides when to stop the EC2 instance.

## 12. Acceptance checks and follow-up decisions

### Development acceptance

- Pass the original FIFO regression tests and tests for new rules, lifecycle handling, and failures.
- Document the settings for unguarded priority, burst, aging, round-robin, and `K`. Check that events can reconstruct decisions.
- Verify real bypasses, admission blocking, and fairness counterexamples in the development probes.
- Record data splits, generator versions, candidate rules, objectives, budgets, and analysis definitions.

### Formal evaluation validity

- Use the same offered tasks and arrival schedules in every group. Record admission and arrival separately.
- Record terminal states for all conditions and repetitions. Retain failures, timeouts, and quality changes.
- Verify that selection was frozen before formal testing and that source, manifest, and configuration hashes match.
- Check CPU, GPU, and KV monitoring. Mark missing measurements as unavailable.
- Report mechanism statistics alongside latency changes and retain scenarios with neutral results or regressions.

### Decisions based on results

- If the policy rarely activates, diagnose workload coverage and selection rules on development data. Validate revisions with fresh held-out content.
- If it activates without reducing latency, retain the finding and examine compute limits, tool waits, and fairness tradeoffs before adding rules.
- If the mean improves while tail latency or long-task fairness regresses, use the preregistered guardrails to decide whether to keep the policy.
- If gains are consistent and quality holds, test external validity with real traces and different arrivals. Report the resource and workload ranges where the gain appears.
- For cache experiments or new hardware, use a separate block with its own development calibration and a matched resource comparison within the block.

Use the results to identify conditions where the policy is worth using.

## 13. References and existing entry points

- [Current policy, v1 protocol, and first-round results](ready_step_policy.md) document the implemented behavior and measured results.
- [ReadyStepScheduler](../scheduler/ready.py) and [the original FIFO scheduler](../scheduler/fifo.py) document selection order and task lifecycle.
- [The v1 experiment runner](../experiments/ready_campaign.py) and [analysis module](../experiments/analyze_ready.py) keep the initial protocol reproducible.
- [Trace sources, revisions, and preprocessing](../data/README.md) document complete-session splits and tokenizer and template matching.
- [Runtime cache notes](../inference_setup/kv_cache_notes.md) provide context for interpreting the actual binary, flags, and cache telemetry.
- [LMCache agent traces](https://github.com/LMCache/lmcache-agent-trace) provide a public workload and trace reference.
- [MLPerf Endpoints measurement guidance](https://docs.mlcommons.org/endpoints-submission-docs/understand/what-is-mlperf-endpoints/) informs workload selection, latency and throughput tradeoffs, and result reporting. The project uses it as a reference.
