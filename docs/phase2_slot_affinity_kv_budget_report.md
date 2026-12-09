# Phase 2 Scheduler Improvements: Slot Affinity and KV Budget

2026-12-08 · Isabella Tang · Code: `scheduler/slot_affinity.py`, `examples/run_scheduler_trace.py` (branch `isa/kv`)

## Summary

We added two improvements to the Phase 1 FIFO scheduler. **Slot affinity** cut prompt processing time by 19% in a small test, but did not yet raise overall throughput. **The KV budget** stopped the shared KV pool from crashing: FIFO completed 0 of 8 agent tasks, the new scheduler completed 7 of 8. An ablation run with slot affinity but no budget crashed just like FIFO, so the budget is what prevents the crash.

Each result comes from one run per scheduler on a synthetic workload, so treat the numbers as early evidence, not final results.

## How we tested

Both tests replay made-up agents whose conversations grow every step, like the real agent traces. Each step resends the whole conversation so far plus about 1,000 or 2,000 new words. Agents share no text with each other and wait 0.7 s (a tool call) between steps.

| | Test 1: slot affinity | Test 2: KV budget |
| --- | --- | --- |
| Server KV mode | Per slot: each slot reserves its own memory | Shared pool (`--kv-unified`) |
| Slots | 2, with 32,768 tokens each | 8, sharing 131,072 tokens |
| Agents | 8 agents, 8 steps each | 8 agents, 8 steps each |
| Context size | About 7,000 tokens on average | Up to about 25,000 tokens per agent |
| Fits in memory? | Yes | No: about 200,000 tokens by the end |

Everything ran on the g6.xlarge (NVIDIA L4) with Qwen3-1.7B Q8_0. Each scheduler ran once, on a freshly started server. We measured cache reuse and pool usage from llama.cpp's `/metrics`, and timing from each request.

## Improvement 1: slot affinity

### The problem with FIFO

llama.cpp reuses an agent's earlier conversation only while it is still in a slot. FIFO gives a freed slot to whoever is next in line, usually another agent, which overwrites the old conversation. The agent's next step must then recompute its whole history, or llama.cpp copies it back from a backup in CPU RAM.

In Phase 1's real traces, only about 38% of prompt tokens were reused, even though about 95% of each prompt repeated the previous step. In Test 1, FIFO's reuse came almost entirely from 48 restores out of the RAM backup.

### The fix

- Each agent is sent to the same slot every time (llama.cpp's `id_slot` field).
- After a step finishes, its slot is held for up to 2 s for that agent's next step.
- An agent without a slot takes an empty slot first, then the least recently used one.
- For fairness, a request passed over 10 times goes next anyway.

### Results (Test 1)

| Metric | FIFO | Slot affinity | Change |
| --- | --- | --- | --- |
| Requests sent to their own slot | not tracked | 58% | |
| Prompt tokens reused | 58.4% | 64.3% | +5.9 points |
| Restores from the RAM backup | 48 | 10 | −79% |
| Prompt processing time | 29.2 s | 23.6 s | −19% |
| Mean request time | 2.10 s | 1.56 s | −26% |
| Mean task time | 60.3 s | 54.4 s | −10% |
| Whole run | 67.3 s | 70.6 s | +5% |
| p95 queueing time | 11.7 s | 16.5 s | +41% |

### Did it solve the problem?

**Partly.** Agents kept their history, so there was less recomputing and requests and tasks got faster. But the whole run finished 3 s later: one agent waited through the full skip limit, which is the cost of holding slots.

The test was small enough that the RAM backup saved most of FIFO's lost contexts. With the real traces (20 agents at about 18,000 tokens each), it cannot, so the gain should be larger there. That has not been measured yet.

## Improvement 2: KV budget for the shared pool

### The problem with FIFO

In shared-pool mode, slots use only the memory their conversation needs, so more agents' history can stay on the GPU. But nothing stops the pool from filling up. When it is full, llama.cpp clears idle slots one at a time in slot-number order. If that is not enough, it fails **every** running request with "Context size has been exceeded."

In Test 2, the pool reached 99.99% and all 8 agents failed at once, 2 min 8 s into the run.

### The fix

This builds on slot affinity:

- Before sending a request, estimate its size: its text length converted to tokens (learned from earlier responses), plus `max_tokens`.
- Send it only if the pool stays under a budget, here 120,000 of the 131,072 tokens.
- To make room, erase the least recently used idle conversation through llama.cpp's slot-erase API.
- If a large request does not fit yet, smaller ones may go first, within the same skip limit.

### Results (Test 2)

| Metric | FIFO | KV budget |
| --- | --- | --- |
| Tasks completed | 0 of 8 | 7 of 8 |
| "Context size exceeded" failures | 8 | 0 |
| Peak pool usage | 99.99% | 89.6% |
| Prompt tokens reused | 69.3% (before the crash) | 61.4% |
| Conversations erased on purpose | none | 12 |
| Size estimate vs actual size | not estimated | 1.02× median (1.01–1.35×) |
| Run time | Crashed at 2 min 8 s | 6 min 48 s |

### Did it solve the problem?

**Yes, for the crash.** The pool stayed under budget, no request failed for lack of memory, and the size estimates were close to exact.

It exposed a new problem: speed. Eight requests running at once on one GPU slowed each other down (median request 28.6 s). Agents whose history was erased had to recompute 18,000 to 25,000 tokens, which took 34 to 75 s. One of those requests passed the 180 s timeout, so 7 of 8 tasks finished instead of 8.

## Ablation: which part does what

To see what each improvement contributes, we turned them on one at a time against the same FIFO baseline. In Test 2 we added a run with slot affinity but **no** KV budget, so the only difference from the budget run is the budget itself.

| Setting | Tasks completed | Overflow failures | Peak pool usage | Prompt tokens reused | Prompt processing time | Run time |
| --- | --- | --- | --- | --- | --- | --- |
| **Test 1** (per slot, 2 slots) | | | | | | |
| FIFO | 8 of 8 | 0 | n/a | 58.4% | 29.2 s | 67.3 s |
| + slot affinity | 8 of 8 | 0 | n/a | 64.3% | 23.6 s | 70.6 s |
| **Test 2** (shared pool, 8 slots) | | | | | | |
| FIFO | 0 of 8 | 8 | 99.99% | 69.3% | crashed | crashed at 2 min 8 s |
| + slot affinity | 0 of 8 | 8 | 100% | 69.3% | crashed | crashed at 2 min 8 s |
| + slot affinity + KV budget | 7 of 8 | 0 | 89.6% | 61.4% | 617.1 s | 6 min 48 s |

"Overflow failures" are requests that failed with "Context size has been exceeded." Reuse comes from llama.cpp's `/metrics`; prompt processing time is the sum over all requests of the time llama.cpp spent reading the prompt, so it can exceed the run time when requests overlap. In Test 2, FIFO and affinity-only crashed before finishing, so their reuse covers only the steps before the crash.

What this shows:

- **The KV budget alone prevents the crash.** Slot affinity without the budget failed exactly like FIFO: all 8 agents failed at step 4 or 5, at the same moment, with the pool full. Adding only the budget took the run from 0 to 7 finished tasks and from 8 overflow failures to 0.
- **Slot affinity helps only when there are more agents than slots.** In Test 1 (8 agents, 2 slots) it raised reuse by 5.9 points and cut prompt time by 19%. In Test 2 (8 agents, 8 slots) it sent 83% of requests to their own slot but reuse did not change (69.3% for both). Most likely, with one slot per agent, llama.cpp already sends each agent back to the slot holding its history (it picks the slot whose cached text best matches the prompt), so there is nothing for affinity to save.
- **The budget costs reuse.** The budget run reused less (61.4% vs. 69.3%) because it erased 12 conversations to make room, and those agents had to recompute their history later.

We could not test the budget without slot affinity: the budget is built on the affinity scheduler, because it needs to know which agent owns which slot to choose what to erase.

Each setting ran once, on the synthetic workload. The Test 2 differences (0 vs. 7 finished tasks, 8 vs. 0 failures) are large enough that one run is convincing. The Test 1 run-time difference (+5%) is small enough that it may be noise.

## Limits: the trade-offs

- **Holding a slot vs. fairness.** Holding an agent's slot for its next step saves recomputing its history, but other requests wait meanwhile. That is why mean task time improved in Test 1 while the slowest agent, and so the whole run, finished later.
- **Skip limit: reuse vs. waiting time.** A higher skip limit keeps more agents on their own slot; a lower one caps how long any request waits. In a fake-server sweep with 20 agents on 2 slots, a limit of 3 gave 9% slot hits and a limit of 1,000 gave 83%, while p95 queueing time rose from 1.0 s to 2.7 s.
- **KV budget: safety vs. speed.** Staying under the budget prevents the crash, but it means erasing conversations, and every erased agent recomputes its whole history later. Requests may also wait for room instead of starting at once.
- **Budget headroom vs. memory use.** A lower budget leaves more margin for size estimates that are too small, but keeps part of the pool unused. Our budget kept about 8% (11,000 tokens) free; the largest estimate error was 35% too large, never too small.
- **More cached conversations vs. per-request speed.** The shared pool lets more agents' history stay on the GPU, but running all of them at once slows every request, as Test 2 showed.

Remaining limits of the tests themselves, and the next steps, are in [phase2_slot_affinity_kv_budget_next_steps.md](phase2_slot_affinity_kv_budget_next_steps.md).

## How to reproduce

See the "Phase 2: slot-affinity scheduler" section of the main `README.md`. Test 1 used `--scheduler fifo|affinity --slots 2 --synthetic` with `CTX_SIZE=65536 PARALLEL=2`. Test 2 used `--slots 8 --synthetic --words-per-step 2000` (FIFO; affinity alone; affinity with `--kv-budget 120000`) with `CTX_SIZE=131072 PARALLEL=8 EXTRA_ARGS="--kv-unified --no-cache-idle-slots --slot-save-path /tmp/llama-slots"`.
