import asyncio
import random
from pathlib import Path
import json
import time
from datetime import datetime, timezone
import argparse
import httpx

from scheduler import FIFOScheduler
from scheduler import ReadyStepScheduler
from scheduler import SlotAffinityScheduler
from scheduler.prefix_aware import PrefixAwareScheduler
from scheduler.qwen_backend import QwenHTTPBackend
from measurement.trace_loader import load_trace, group_tasks
from measurement.replay_trace import replay_trace


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scheduler", choices=("fifo", "ready-step", "prefix-aware", "slot-affinity", "slot-affinity-ready", "slot-affinity-prefix"), required=True)
    parser.add_argument("--concurrency", type=int, required=True)
    parser.add_argument("--arrival-interval", type=float, default=0.0)
    parser.add_argument("--kv-budget", type=int)
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()

    if (args.scheduler == "slot-affinity" or args.scheduler == "slot-affinity-ready" or args.scheduler == "slot-affinity-prefix") and (args.kv_budget is None or args.kv_budget <= 0):
        parser.error(f"--scheduler {args.scheduler} requires a positive --kv-budget")

    scheduler = args.scheduler
    concurrency = args.concurrency
    arrival_interval = args.arrival_interval
    kv_budget = args.kv_budget
    run_dir = args.run_dir

    cache_prompt = True
    pre_gap_scale = 1.0
    
    df = load_trace("data/processed/trace_32k.parquet")
    tasks = group_tasks(df)

    random.seed(42)

    # For cache/context growth experiments
    # selected_task_ids = random.sample(list(tasks), 3)
    # task_index = 0
    # task_id = selected_task_ids[task_index]
    # random_tasks = {task_id: tasks[task_id]}

    # For none-cache/context growth experiments
    random_task_ids = random.sample(list(tasks), 20)
    random_tasks = {task_id: tasks[task_id] for task_id in random_task_ids}

    start_utc = datetime.now(timezone.utc).isoformat()
    started = time.perf_counter()

    logs = None

    if scheduler == "fifo":
        async with QwenHTTPBackend(
            endpoint="http://127.0.0.1:8080/v1/chat/completions",
            api_style="openai",
            timeout_s=180,
        ) as backend:
            async with FIFOScheduler(
                backend,
                concurrency=concurrency,
                request_timeout_s=180,
            ) as scheduler:
                results = await replay_trace(scheduler, random_tasks, cache_prompt, pre_gap_scale, arrival_interval)
    elif scheduler == 'ready-step':
        async with QwenHTTPBackend(
            endpoint="http://127.0.0.1:8080/v1/chat/completions",
            api_style="openai",
            timeout_s=180,
        ) as backend:
            async with ReadyStepScheduler(
                backend,
                concurrency=concurrency,
                request_timeout_s=180,
                max_active_tasks=None,
                prioritize_continuations=True,
                prioritize_final_steps=False,
                max_ready_wait_s=30.0,
            ) as scheduler:
                results = await replay_trace(scheduler, random_tasks, cache_prompt, pre_gap_scale, arrival_interval)
                logs = scheduler.events
    elif scheduler == "prefix-aware":
        async with QwenHTTPBackend(
            endpoint="http://127.0.0.1:8080/v1/chat/completions",
            api_style="openai",
            timeout_s=180,
        ) as backend:
            async with PrefixAwareScheduler(
                backend,
                concurrency=concurrency,
                request_timeout_s=180,
            ) as scheduler:
                results = await replay_trace(scheduler, random_tasks, cache_prompt, pre_gap_scale, arrival_interval)
                logs = scheduler.policy_decisions

    elif scheduler == "slot-affinity" or scheduler == "slot-affinity-ready" or scheduler == "slot-affinity-prefix":
        server = "http://127.0.0.1:8080"

        async with httpx.AsyncClient(base_url=server, timeout=30) as admin:
            response = await admin.get("/slots")
            response.raise_for_status()
            if len(response.json()) != concurrency:
                raise RuntimeError("Server slot count must match --concurrency")

            async def evict_slot(index: int) -> None:
                response = await admin.post(
                    f"/slots/{index}", params={"action": "erase"}
                )
                response.raise_for_status()

            async with QwenHTTPBackend(
                endpoint=f"{server}/v1/chat/completions",
                api_style="openai",
                timeout_s=180,
            ) as backend:
                async with SlotAffinityScheduler(
                    backend,
                    slots=concurrency,
                    request_timeout_s=180,
                    hold_s=2.0,
                    max_skips=10,
                    kv_budget=args.kv_budget,
                    evict=evict_slot,
                    ready_priority=(args.scheduler == "slot-affinity-ready"),
                    prefix_priority=(args.scheduler == "slot-affinity-prefix")
                ) as affinity:
                    results = await replay_trace(affinity, random_tasks, cache_prompt, pre_gap_scale,arrival_interval=arrival_interval,)
                logs = dict(affinity.stats)
                logs["decision_us"] = affinity.decision_us
                if args.scheduler == "slot-affinity-ready" or args.scheduler == "slot-affinity-prefix":
                    logs["policy_decisions"] = affinity.policy_decisions

    duration_ms = (time.perf_counter() - started) * 1000
    finish_utc = datetime.now(timezone.utc).isoformat()

    results = {
        "config": {
            "concurrency": concurrency,
            "cache_prompt": cache_prompt,
            "pre_gap_scale": pre_gap_scale,
            "arrival_interval": arrival_interval,
            "scheduler": args.scheduler,
            "kv_budget": kv_budget,
        },
        "timing_metadata": {
            "run_start_time": start_utc,
            "run_finish_time": finish_utc,
            "run_duration_ms": duration_ms,
        },
        "logs": logs,
        "tasks": results
    }
    output = Path( run_dir / "results.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(results, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    asyncio.run(main())