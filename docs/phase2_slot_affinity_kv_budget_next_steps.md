# Slot Affinity and KV Budget: Limits and Next Steps

2026-12-08 · Isabella Tang · Results: [phase2_slot_affinity_kv_budget_report.md](phase2_slot_affinity_kv_budget_report.md)

## Limits of the tests so far

- **One run per scheduler.** Differences of a few percent may be run-to-run noise.
- **Synthetic workload only.** The agents are generated, not the real agent traces. The real traces have more agents (20) and longer histories, so results there may differ.
- **Test 1 was too small to stress memory.** The RAM backup cache held most of FIFO's lost conversations, which hides part of slot affinity's benefit.
- **No same-memory baseline for Test 2.** We compared FIFO and the KV budget only in shared-pool mode, not against per-slot mode with the same memory.
- **Timeout too short for Test 2.** One request passed the 180 s limit while recomputing an erased conversation, which ended that agent's task.

## Next steps

- [ ] Cap how many requests run at once (for example 4) while keeping all 8 conversations cached, to fix the slowdown.
- [ ] Raise the request timeout to 600 s so slow requests do not end an agent's task.
- [ ] Add a per-slot baseline with the same memory (4 slots of 32,768 tokens) for a fair comparison.
- [ ] Repeat each setting 3 times before trusting differences of a few percent.
- [ ] Tune the skip limit and hold time to reduce the slowest agent's delay.
- [ ] Run both improvements on the real agent traces.
