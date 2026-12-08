import asyncio
import json
from dataclasses import replace

from scheduler.prefix_aware import PrefixAwareScheduler
from workload import AgentTaskRunner, InstrumentationRecorder, generate_workloads
from workload.definitions import matrix_from_axes
from workload.mock_backend import WorkloadMockLLM

async def main():
    profiles = matrix_from_axes(
        {"short": 128, "long": 128},
        {"short": 8},
        (2,),
        (0.01,),
        prefix_mode="shared",
    )

    profiles = tuple(
        replace(p, shared_prefix_id=group)
        for p, group in zip(profiles, ("A", "B"))
    )

    generated = generate_workloads(profiles, tasks_per_profile=4)
    specs = tuple(
        task
        for i in range(4)
        for task in (generated[i], generated[i + 4])
    )

    recorder = InstrumentationRecorder()

    async with PrefixAwareScheduler(
        WorkloadMockLLM(),
        concurrency=1,
        lookahead=8,
        max_wait_s=100,
        min_shared_chars=64,
    ) as scheduler:
        tasks = await AgentTaskRunner(scheduler, recorder).run_tasks(specs)

    decisions = scheduler.policy_decisions

    print(json.dumps({
        "tasks": len(tasks),
        "requests": len(recorder.requests),
        "task_statuses": sorted(set(t.status for t in tasks)),
        "prefix_decisions": sum(d["reason"] == "prefix" for d in decisions),
        "reordered_requests": sum(
            d["selected_queued_index"] > 0 for d in decisions
        ),
        "decisions": decisions,
    }, indent=2))

asyncio.run(main())
