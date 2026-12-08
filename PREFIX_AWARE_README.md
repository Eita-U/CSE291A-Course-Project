# Phase 2: Prefix-Aware Scheduling

## Implementation

Implemented PrefixAwareScheduler as an extension of the existing FIFO scheduler.

Features:
- Common-prefix-based request prioritization
- Bounded lookahead
- Aging protection against starvation
- FIFO fallback
- Compatible with the existing AgentTaskRunner and QwenHTTPBackend
- Per-dispatch scheduling decision records

## Functional Validation

1. Unit tests: 7/7 passed.
2. Mock Agent workload integration: passed.
3. Real Qwen3-1.7B Agent integration:
   - 8/8 agent tasks succeeded
   - 16/16 requests succeeded
   - 16/16 responses were nonempty
   - 12 prefix-based selections
   - 3 actual request reorderings

The real-model test used the existing synthetic AgentTaskRunner,
QwenHTTPBackend, concurrency=1, and non-thinking generation.

## Reproduce

From the project root:

Unit tests:
python -m unittest discover -s tests -p "test_prefix_aware.py" -v

Mock agent integration:
python -m examples.prefix_shared_integration

Real Qwen agent integration (requires an active SSH tunnel to the llama.cpp server):
python -m examples.prefix_agent_integration

## Limitations

- Prefix affinity is estimated using common text characters, not exact token IDs.
- Recent prompt history does not guarantee KV cache residency.
- The current implementation does not control KV cache retention or eviction.
- Real-model integration verifies execution and nonempty responses, not semantic quality.
- The existing FIFO comparison was affected by cache warm-up.
- No reliable performance improvement over FIFO has been established.

## Next Step

Perform controlled FIFO versus Prefix-aware benchmarks with
comparable cache states and shared-prefix / low-prefix workloads.
## Exploratory FIFO vs Prefix-Aware Results

Model: Qwen3-1.7B-Q8_0
Scheduler concurrency: 1
Workload: 9 independent prefix-rich requests per run

Round 1:
- FIFO: 6.269 s, cache hit ratio 62.65%
- Prefix-aware: 6.489 s, cache hit ratio 63.43%

Round 2 (reversed execution order):
- Prefix-aware: 6.345 s, cache hit ratio 63.91%
- FIFO: 6.160 s, cache hit ratio 63.81%

All runs completed 9/9 requests successfully.
Prefix-aware changed request execution order as intended.

Conclusion:
The scheduling mechanism is functional, but no consistent
performance improvement over FIFO was observed.

Limitations:
- Cache state was not fully reset between runs.
- Different trial tags were used to reduce cross-run cache reuse.
- The synthetic workload is small and prefix-rich.
- Results do not establish semantic response quality or
  generalize to realistic agent workloads.
