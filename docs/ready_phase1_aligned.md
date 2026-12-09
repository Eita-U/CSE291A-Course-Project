# Ready-step experiments under the Phase 1 configuration

## Setup and comparisons

The experiments used Qwen3-1.7B Q8_0 on an AWS NVIDIA L4, with two llama.cpp slots and a total context of 4,096 tokens, or 2,048 tokens per slot. We used the Phase 1 `FIFOScheduler` and microbenchmark definitions. After the original warmup, we reran `isolated_steps` and `isolated_tool_delay` once each. This reproduction covers two of the suites and repetitions in the Phase 1 report.

For the scheduling experiments, we first ran repeated development comparisons of FIFO at `C=1` and `C=2`. Using the selected `C`, we paired policies within each scenario, with two repetitions per condition and 12 tasks per repetition. Each pair shared inputs, arrivals, generation budgets, and tool gaps. We saved the policy, arrival parameters, and workload hashes before testing. The main experiments disabled prefix reuse. We checked that the actual input token count, including the chat template, and the configured output budget fit within a slot.

| Experiment | Shared setup | Candidates |
| --- | --- | --- |
| Nearly finished tasks arrive first | Two two-step tasks in the first wave, followed by a mix of multi-step and single-step tasks | FIFO, continuation-first, and final-step priority |
| Long tasks arrive first | Two eight-step tasks in the first wave, followed mostly by single-step tasks | FIFO, continuation-first, and final-step priority |
| Sensitivity to tool waits | Identical steps, inputs, and arrivals at all three intervals | FIFO and K=C at 0.05, approximately 0.72, and approximately 4.06 seconds |

The runner marks the final step for known workflows. Requests must be ready to enter the queue. The scheduler serves the FIFO head if it can finish its task, if its final-step status is unknown, or if it has already waited twice the calibrated service-time p95. Aging starts at ready-queue entry. The tool gap determines when a dependent request becomes ready, so the scheduler can make decisions from current state.

## Results

The original Phase 1 reruns of `isolated_steps` and `isolated_tool_delay` completed all 32 tasks and 80 requests. The suites ran at 2.69 and 1.80 tasks/s, respectively. The server confirmed two slots of 2,048 tokens each. Development calibration selected `C=2`, with API service p50 and p95 of 0.411 and 0.856 seconds. The final-step policy used an aging threshold of approximately 1.713 seconds.

The following table uses the original FIFO measurement on the same workload as the reference. Percentages are medians across two paired runs. Single-step slowdown is the p95 of per-task candidate-to-FIFO completion-time ratios for single-step tasks.

| Scenario and policy | Mean task time | Overall p95 | Throughput | Single-step slowdown p95 |
| --- | ---: | ---: | ---: | ---: |
| Nearly finished tasks first, continuation-first | −20.3% | −3.4% | −4.7% | 2.66× |
| Nearly finished tasks first, final-step priority | −14.5% | −1.2% | −2.0% | 1.48× |
| Long tasks first, continuation-first | +28.8% | −0.1% | +0.2% | 5.33× |
| Long tasks first, final-step priority | −11.5% | −0.1% | +0.9% | 1.46× |

Final-step priority reordered 16 and 14 requests in the two workloads, respectively. When nearly finished tasks arrived first, continuation-first improved the mean more, while final-step priority produced lower tail waits for single-step tasks. When long tasks arrived first, final-step priority let single-step tasks finish sooner. Continuation-first let the early eight-step tasks repeatedly bypass new arrivals. Changes in overall p95 were small. Most gains were in mean and median completion time.

### Tool gaps and admission limits

| Gap | K=2 mean task time | K=2 overall p95 | K=2 throughput | Maximum K=2 admission wait |
| --- | ---: | ---: | ---: | ---: |
| Phase 1, 0.05 s | −9.5% | −2.4% | −1.3% | 4.12 s |
| Trace median, approximately 0.72 s | +50.9% | +50.8% | −35.3% | 6.66 s |
| Trace p90, approximately 4.06 s | +222.4% | +125.4% | −55.6% | 20.01 s |

At each gap, 20 tasks across the two `K=2` repetitions waited for admission. At the longest gap, a run accumulated 32.46 idle worker-slot-seconds with both a full cap and an admission backlog. Median observed waits for the three settings were approximately 50.5, 716.6, and 4,057.2 milliseconds. The Phase 1 setting of 50 milliseconds serves as the short-gap control. The two longer settings show the admission cost at typical and longer trace gaps.

The 28 new comparison runs completed all 336 tasks and 680 model requests. Arithmetic checks passed for 334 tasks. Both failures occurred under continuation-first when long tasks arrived first. Paired arithmetic outcomes matched for final-step priority. Per-request inputs and realized output budgets matched, and `cache_n` was zero. The largest actual input plus output budget was 665 tokens, and peak GPU memory was 2,480–2,488 MiB. These workloads exercise ordering and waits with ample room in a 2,048-token slot. We verified server shutdown and GPU cleanup.

## Workload audit

- **Phase 1 synthetic suites.** The original settings used one- and three-step tasks, fixed tool waits of 0 or 0.05 seconds, and a separate tool-delay suite. The runner simulated tool waits with sleep.
- **Phase 2 v1 held-out workloads.** The audit covered all five manifests. Each batch had 12 tasks. The mixed batches had four single-step and eight three-step tasks. Tool waits were mostly 0 or 0.05 seconds, with 1 second in the long-tool group. Prompts and arithmetic answers were generated in advance.
- **Phase 2 v2 development workloads.** The 24-task tuning mix had 14 single-step, six three-step, and four eight-step tasks. The tool sensitivity comparison used 0 and 4.152 seconds. The latter was five times the Qwen request service p50 measured at the time. Ordering experiments used waves. Tool sensitivity pairs shared arrivals. These workloads simulated tool waits with scripted inputs. API tool execution, tool-result feedback, and tool failures were outside their scope.
- **Full 32k trace.** The audit covered 376 complete sessions and 9,496 requests. The history included a tool role in 164 sessions. In 2,812 follow-up requests, the newly added history ended with a tool result. The p25, p50, p90, and p95 gaps for those requests were 0.091, 0.716, 4.057, and 6.446 seconds. The corresponding p50 and p90 for all follow-up requests were 0.705 and 2.257 seconds. The `pre_gap` interval runs from the end of a response to the next request and can include tool latency, application processing, and other waits.
- **Context fit.** In 0 of 376 complete sessions did every step fit within 2,048 tokens when adding recorded Qwen input tokens, including the chat template, and output length. The synthetic comparison uses trace percentiles as fixed delays to represent typical and longer waits. The full trace distribution, tool behavior, and context growth require broader workloads.

## Reproduction entry points

`experiments.audit_ready_workloads` reads manifests and aggregate trace fields. It uses message roles for the audit. `experiments.phase1_reference` reruns the two original suites. `experiments.ready_phase1_aligned` reads the audit output and runs development calibration and paired comparisons. Each entry point accepts `--help`. Output directories for these runs are `results/phase1-aligned-audit-20261127/`, `results/phase1-aligned-reference-20261127/`, and `results/phase1-aligned-qwen-20261127/`, respectively.

## Further held-out validation

`experiments.ready_validation` loads the frozen parameters from the previous round. It uses two slots, a total context of 4,096 tokens, `C=2`, unlimited `K`, and 1.713-second aging. Each scenario uses three fresh seeds and 24 tasks per seed. FIFO and final-step priority share inputs, arrivals, and wait schedules. Policy order alternates, and the 12 pairs are shuffled using a fixed seed. The near-limit scenario uses the live server's chat template and tokenizer to check that input plus output budget fits. The other requests also record actual token usage. Tool waits are simulated at the Phase 1 gap of 0.05 seconds and the trace gaps of 0.716 and 4.057 seconds.

Mean latency must improve by at least 2% under contention, and low-load mean latency may increase by up to 5%. The checks also require overall p95 at most 110% of FIFO, throughput at least 95%, and paired slowdown p95 at most 1.50× for single-step tasks and 1.25× for eight-step tasks. We verify completion counts, inputs, actual output budgets, and paired arithmetic quality. We compute percentiles within each paired run and report the median across three pairs. Raw data is in `results/phase1-heldout-qwen-20261127/`.

`experiments.ready_tool_smoke` separately uses a structured Qwen tool call to read a controlled local fixture and checks when the next model request enters the ready queue. A small adapter transports the structured response. The test also records the FIFO fallback when the head request has unknown final-step status. Measurements from this workflow and the 24 performance runs are saved separately.

### Held-out results

The 24 real-model runs completed all 576 tasks and 1,164 requests. All tasks passed arithmetic checks and had matching output budgets. Actual inputs plus output budgets for near-limit requests were 1,540–1,850 tokens. Independent checks covered the original FIFO, frozen policy, manifest hashes, output lengths, zero prefix reuse, scheduling events, and GPU cleanup. Sampled peak GPU memory for each run was 2,480–2,488 MiB.

| Scenario | Mean completion time | Overall p95 | Throughput | Single-step slowdown p95 | Reorders |
| --- | ---: | ---: | ---: | ---: | ---: |
| Completion contention | −5.60% | −1.81% | −1.18% | 1.016× | 24 |
| Long tasks arrived first | −2.06% | −0.29% | +0.24% | 1.010× | 23 |
| Low load | +0.05% | <0.01% | <0.01% | 1.007× | 0 |
| Near the context limit | −2.26% | −0.40% | +0.24% | 0.997× | 9 |

All four scenarios passed the frozen criteria. Mean completion time fell in all three seed pairs in each contended scenario. The gains were concentrated in mean completion time. Overall p95, throughput, and GPU memory changed little. There were zero opportunities to reorder at low load, with a mean latency change of approximately +0.05%. These performance results use synthetic workloads with fixed output budgets. The tool smoke test verifies the scheduling boundary.

The live tool workflow passed after explicitly setting `chat_template_kwargs.enable_thinking=false`. The first run used `/no_think` in the prompt and received the call in the reasoning field. The rerun returned structured `tool_calls`. The fixture lookup returned 7319, which Qwen used in the answer. An independent request ran while the tool waited, the next ready event followed the tool result, and an unknown final-step status at the queue head preserved FIFO order. Evidence is in `results/phase1-tool-smoke-retry-qwen-20261127/measurements/smoke_result.json`.

## Paired experiments with actual tool calls

Each batch contains 18 tasks. Six ask for a direct response, eight perform one lookup, and four perform two consecutive lookups. Qwen generates a structured `read_fixture(color)` call. The runner validates the function and arguments, then reads local JSON on a separate thread. The model receives the result with the original tool call ID before continuing. For two-lookup tasks, the expected answer lists both numbers in call order. These experiments use no injected tool delay. Each workflow defines its number of steps in advance.

Three fresh seeds cover low load with arrivals 0.95–1.10 seconds apart, sustained arrivals 0.09–0.14 seconds apart, and bursts of six tasks every 0.60 seconds. Each seed shares task content across scenarios with different arrival schedules. Policies share inputs and parameters within each pair. Policy order alternates, and blocks are shuffled. Each run launches a server and warms it up twice. The setup uses two 2,048-token slots, `C=2`, unlimited `K`, and 1.713-second aging. The model uses temperature zero and may end generation naturally. The primary metric is the median ratio of mean task completion time across the three seeds. We also report actual output tokens, answer values and order, and paired slowdown for single-step and two-tool tasks.

Run the following commands from the repository root. Set `SERVER_BIN` and `MODEL` to the llama-server and Qwen3-1.7B Q8_0 paths, and set `OUT` to a new directory. The archive contains raw runs and paired statistics. [18 initial AWS runs](../artifacts/ready-step/initial-18-runs.tar.gz)

```sh
python -m experiments.ready_tool_trials --out "$OUT" \
  --frozen-plan experiments/configs/phase1_ready_frozen.json \
  --server-bin "$SERVER_BIN" --model "$MODEL"
python -m experiments.audit_ready_tool_trials "$OUT"
```

### Paired results

Across the 18 runs, all 324 tasks, 612 model requests, and 288 actual lookups completed, with zero timeouts. The audit verified request inputs, the mapping between tool call IDs and results, and that each tool returned before the next step was submitted. Request contents matched within each pair after normalizing generated call IDs. Sampled peak GPU memory was 2,478–2,480 MiB, and the largest input plus output budget was 331 tokens.

| Arrival pattern | Mean completion time | p50 | p95 | Throughput | Reorders | Two-tool task slowdown p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Low load | +0.06% | −0.04% | +0.07% | <0.01% | 0 | 1.003× |
| Sustained arrivals | −20.90% | −37.82% | +0.67% | +0.04% | 41 | 1.009× |
| Burst arrivals | −22.09% | −35.30% | +15.15% | −0.95% | 43 | 1.392× |

Mean completion time fell for all three seeds under sustained and burst arrivals. Of 84 reorders, 53 advanced final steps with tool results and 31 selected single-step tasks that could finish immediately. All 84 opportunities preceded the aging threshold. The p95 queue wait for single-step requests fell from 882 to 202 milliseconds under sustained arrivals and from 1,200 to 268 milliseconds under bursts, using the median across three seeds. Scenario medians of per-run tool time p95 ranged from 0.23 to 2.89 milliseconds. Policy selection p95 was approximately 0.010–0.011 milliseconds. Under bursts, overall p95 and two-tool task slowdown exceeded the 1.10× and 1.25× thresholds used in the prior held-out validation.

Both policies returned the required numbers in order for all 108 tool tasks. The direct-answer numeric check passed for 48 of 54 FIFO tasks and 45 of 54 final-step priority tasks. All three paired regressions came from direct answers at one seed. In the recorded examples, the model interpreted a request to repeat a numeric code as a request to write Python. Under the strict format of digits separated by whitespace, both policies passed 114 of 162 tasks. Five of 306 paired requests across nine pairs had different actual output lengths. FIFO generated 4,753 tokens and final-step priority generated 4,762. Mean completion time still fell by 19.9%–24.6% in the four contended pairs with identical lengths for every request. Latency statistics include every task, including failed answer checks.

These results show lower mean completion time under ready-queue contention with fast local tools. The burst result also shows higher latency for longer tasks and some variation in direct-answer quality. Each scenario uses three seeds. Slow external tools, unknown workflow lengths, and GPU memory pressure remain outside this workload. The measurement directory contains the frozen plan, raw requests and scheduling events, paired metrics, and audit results in `frozen.json`, `runs/`, `pairs.json`, and `audit.json`, respectively.
