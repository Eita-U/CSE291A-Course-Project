# Slot Affinity and KV Budget: Code Changes

2026-12-08 · Isabella Tang · Branch `isa/kv`, based on `phase1-main` (`0b00bc3`), with `phase2-main` merged in (PR #15) · Results: [phase2_slot_affinity_kv_budget_report.md](phase2_slot_affinity_kv_budget_report.md)

This lists every change made for the two improvements and how they fit with the other Phase 2 work. Both improvements live in one new scheduler class, `SlotAffinityScheduler`. The KV budget is an optional setting of that class, off by default.

## Files

| File | Status | What it does |
| --- | --- | --- |
| `scheduler/slot_affinity.py` | New | `SlotAffinityScheduler`: slot pinning, slot holds, skip limit, optional KV budget with eviction |
| `scheduler/fifo.py` | Changed | Moved result building and result checking into two module functions so both schedulers share them. FIFO behavior unchanged |
| `scheduler/schemas.py` | Changed | Four optional response fields, set only by `SlotAffinityScheduler` |
| `scheduler/__init__.py` | Changed | Exports `SlotAffinityScheduler` |
| `examples/run_scheduler_trace.py` | New | Runs FIFO or slot affinity on the trace or a synthetic workload; records `/metrics` and a summary |
| `measurement/synthetic_sessions.py` | New | Generates small agent sessions whose context grows each step |
| `inference_setup/start_server.sh` | Changed | Passes `EXTRA_ARGS` through to `llama-server` |
| `tests/test_slot_affinity.py` | New | 16 tests: holds, skip limit, eviction order, budget admission, timeouts, shutdown |
| `tests/test_synthetic_sessions.py` | New | 2 tests for the synthetic workload |
| `README.md` | Changed | New section "Phase 2: slot-affinity scheduler" |

No changes to `scheduler/qwen_backend.py` or `measurement/replay_trace.py`.

## `SlotAffinityScheduler`

Same public interface as `FIFOScheduler`: `submit`, `start`, `get_status`, `shutdown`, `async with`, and the `concurrency` property. It is a separate class, not a subclass of `FIFOScheduler`: it has no worker queue, and instead launches one task per slot.

```python
SlotAffinityScheduler(
    backend, slots=1, request_timeout_s=60.0,
    hold_s=2.0,        # seconds to hold a slot for its agent's next step; 0 = no hold
    max_skips=3,       # skips before a request takes the next free slot (the runner defaults to 10)
    kv_budget=None,    # tokens; None = no budget (improvement 1 only)
    evict=None,        # async callable(slot_index) that erases a server slot; used only with kv_budget
)
```

### How it decides

- It keeps one record per server slot: busy or not, which agent (`task_id`) it holds, when it was last used, its hold, and with a budget its token count.
- **Pinning.** Before calling the backend, it copies the request and sets `generation_settings["id_slot"]` to the slot index. The caller's request is not changed. `QwenHTTPBackend` already forwards every setting in the request body, so llama.cpp receives it unchanged.
- **Choice order when a slot is free:**
  1. A request skipped `max_skips` times goes first, to any free slot, even a held one. With a budget, if it doesn't fit, nothing else is sent until it does.
  2. A request whose agent's context is in a free slot goes to that slot.
  3. Otherwise the oldest request takes an empty slot first, then the least recently used one, never a held slot.
- **Holds.** After a successful step, the slot is reserved for its agent for `hold_s`, on a timer. Failed or timed-out steps don't hold, since the agent stops.
- **Skips.** A request gains a skip when a younger request is sent first, and once per held slot it is kept out of.

### KV budget (only when `kv_budget` is set)

- **Size estimate** = prompt characters / characters-per-token + `max_tokens`. Characters per token starts at 3.0 and becomes the smallest ratio seen in responses (`token_usage.prompt_tokens`), so estimates err on the large side.
- **Admission.** A request is sent only if (tokens of all slots) − (tokens of the slot it replaces) + (its estimate) ≤ `kv_budget`.
- **Eviction.** If it doesn't fit, it calls `evict` on idle slots, least recently used first, until it fits. It never evicts a held slot while other requests are running. If no request is running, held slots may go too, and a request too large even for an empty pool runs anyway.
- **Token counts.** A slot's count is the estimate while running, then `prompt_tokens + completion_tokens` from the response. A failed request resets it to 0. A timed-out request keeps its estimate, because the server may still be working.
- **Speed is not limited.** The budget caps memory only, not how many requests run at once. Every free slot may run.

### Result fields it adds

| Field | Meaning |
| --- | --- |
| `slot_id` | Server slot used (0-based); `worker_id` is `slot_id + 1` |
| `slot_hit` | `true` if the slot already held this agent's context |
| `skips` | Times the request was skipped before it was sent |
| `kv_estimate` | Estimated tokens; only with a budget |

`scheduler.stats` counts `evictions` (slots erased through `evict`) and `overwrites` (another agent's context replaced).

### Requirements

- `slots` must equal the server's `--parallel`, because slot `i` is sent as `id_slot = i`. The runner checks this with `/slots` and stops if they differ.
- With a budget, start the server with `--kv-unified --no-cache-idle-slots --slot-save-path <dir>`:
  - Without `--no-cache-idle-slots`, llama.cpp moves idle slots to RAM on every new request in shared-pool mode.
  - Erasing a slot (`POST /slots/<id>?action=erase`) requires `--slot-save-path`.

## Changes to shared files

- **`scheduler/fifo.py`.** Added `_build_response(item, status, …)` and `_validate_result(result)`. `FIFOScheduler._finish` and `_worker` now call them, with the same signatures and error messages as before. `_Pending`, `_utc_now`, `_finish`, `_queue` and `_worker` are unchanged, so `ReadyStepScheduler` and `PrefixAwareScheduler` on `phase2-main`, which import or override them, keep working.
- **`scheduler/schemas.py`.** `InferenceResponse` gains `slot_id`, `slot_hit`, `skips` and `kv_estimate` as `NotRequired`. Responses from other schedulers don't include them.
- **`inference_setup/start_server.sh`.** Adds `${EXTRA_ARGS:-}` to the `llama-server` command and prints it.

## Runner and workload

`examples/run_scheduler_trace.py`:

- `--scheduler fifo|affinity`, `--slots N`
- `--hold-s`, `--max-skips`, `--kv-budget`
- `--synthetic` with `--agents`, `--steps`, `--words-per-step`, or the trace with `--trace` and `--tasks-from` (by default the 20 Phase 1 sessions)
- `--timeout`, `--run-id`

It writes `measurement/results/phase2/<run_id>/results.json` in the Phase 1 format, plus:

- `config`
- `/metrics` before and after the run
- `kv_cache_usage_ratio` sampled every 0.5 s
- erase errors
- a `summary`: tasks, throughput, queueing time, cache reuse, RAM restores, failures, KV peak, slot hit rate, maximum skips, erasures

`measurement/synthetic_sessions.py`: `synthetic_sessions(n_agents, n_steps, words_per_step, output_tokens, pre_gap_s, seed)` returns `{session_id: rows}` with the trace columns `replay_trace` needs. The output is deterministic per seed, and agents share no prefix.

## Merging with `phase2-main`

**Already done.** `phase2-main` (through PR #14, `8173599`) is merged into `isa/kv`, so PR #15 merges into `phase2-main` with no conflicts. Two files had conflicts, neither in scheduling logic, and both were resolved by keeping both sides:

| File | Resolution |
| --- | --- |
| `scheduler/__init__.py` | `phase2-main`'s version (ready-step and metrics exports) plus `SlotAffinityScheduler` |
| `inference_setup/start_server.sh` | `phase2-main`'s `KV_UNIFIED` block plus `${EXTRA_ARGS:-}`. `KV_UNIFIED=1 EXTRA_ARGS="--no-cache-idle-slots --slot-save-path <dir>"` gives the same flags as the requirements above |

`README.md` merged without conflicts and keeps both sides' sections. If `phase2-main` changes again before PR #15 is merged, merge it into `isa/kv` again and rerun the tests.

Other notes:

- `measurement/replay_trace.py` on `phase2-main` uses `scheduler.task_scope` only if the scheduler has one. `SlotAffinityScheduler` has none, so replay works unchanged.
- Combining with `ReadyStepScheduler` or `PrefixAwareScheduler` needs code: both subclass `FIFOScheduler`'s worker queue, which `SlotAffinityScheduler` does not use. The simplest route is to add their ideas (ready-step task release, prefix reordering) to `SlotAffinityScheduler._choose`, which picks the next request.
- `scheduler/metrics.py` on `phase2-main` also reads `kv_cache_usage_ratio`. The runner here reads `/metrics` directly and does not use it.

## Testing

These need only the standard library:

```bash
python3 -m unittest tests.test_slot_affinity tests.test_synthetic_sessions tests.test_fifo
```

The full suite (`python3 -m unittest discover -s tests`) also needs `httpx`, for the backend tests. On the merged branch all 102 tests pass, including the ready-step, prefix-aware and FIFO tests.
