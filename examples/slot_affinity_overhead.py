"""Time SlotAffinityScheduler decisions on a mock replay of the 20-task run.

Each request keeps its real order, prompt/output token counts and max_tokens
from the GPU run; API times and tool gaps are scaled down by SCALE. The
backend is a mock, so only the scheduler's own decision cost is measured.

    python -m examples.slot_affinity_overhead <run_dir>/results.json [kv_budget]
"""
import asyncio, json, sys
from datetime import datetime
import numpy as np
from scheduler import SlotAffinityScheduler

SCALE = 0.01
CHARS_PER_TOKEN = 4
src = json.load(open(sys.argv[1]))
ts = lambda s: datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()

class MockBackend:
    def __init__(self, by_id): self.by_id = by_id
    async def generate(self, value):
        r = self.by_id[value["request_id"]]
        await asyncio.sleep(r["timing_metadata"]["api_time_ms"] / 1000 * SCALE)
        return {"response": "ok", "token_usage": dict(r["token_usage"])}

async def agent(scheduler, task):
    prev_finish = None
    for r in task["requests"]:
        tm = r["timing_metadata"]
        if prev_finish is not None:
            await asyncio.sleep(max(0.0, ts(tm["queue_entry_time"]) - prev_finish) * SCALE)
        await scheduler.submit({
            "request_id": r["request_id"], "task_id": r["task_id"], "step_id": r["step_id"],
            "prompt": "x" * (r["token_usage"]["prompt_tokens"] * CHARS_PER_TOKEN),
            "generation_settings": {"max_tokens": r["target_output_tokens"], "temperature": 0},
        })
        prev_finish = ts(tm["execution_finish_time"])

async def main():
    by_id = {r["request_id"]: r for t in src["tasks"].values() for r in t["requests"]}
    async def evict(index): await asyncio.sleep(0)
    scheduler = SlotAffinityScheduler(MockBackend(by_id), slots=4, request_timeout_s=180,
                                      hold_s=2.0 * SCALE, max_skips=10, kv_budget=int(sys.argv[2]) if len(sys.argv) > 2 else 120_000, evict=evict)
    await asyncio.gather(*(agent(scheduler, t) for t in src["tasks"].values()))
    await scheduler.shutdown()
    d = np.array(scheduler.decision_us)
    print(json.dumps({"decisions": len(d), "p50_us": float(np.median(d)), "p95_us": float(np.percentile(d, 95)),
                      "p99_us": float(np.percentile(d, 99)), "max_us": float(d.max()), "mean_us": float(d.mean()),
                      "evictions": scheduler.stats["evictions"]}))

asyncio.run(main())
