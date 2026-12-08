import asyncio
from dataclasses import replace

from scheduler.prefix_aware import PrefixAwareScheduler
from scheduler.qwen_backend import QwenHTTPBackend
from workload import AgentTaskRunner, InstrumentationRecorder, generate_workloads
from workload.definitions import matrix_from_axes

class NoThinkingQwenBackend(QwenHTTPBackend):
    async def generate(self, request):
        req = dict(request)
        req["generation_settings"] = dict(req.get("generation_settings", {}))
        req["generation_settings"]["chat_template_kwargs"] = {
            "enable_thinking": False
        }
        return await super().generate(req)

async def main():
    profiles = matrix_from_axes(
        {"short": 128, "long": 128},
        {"short": 128},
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
        task for i in range(4)
        for task in (generated[i], generated[i + 4])
    )

    backend = NoThinkingQwenBackend(
        "http://127.0.0.1:8080/v1/chat/completions",
        api_style="openai",
        model="/home/ubuntu/CSE291A-Course-Project/models/qwen3-1.7b/Qwen3-1.7B-Q8_0.gguf",
        timeout_s=180,
    )
    recorder = InstrumentationRecorder()

    try:
        async with PrefixAwareScheduler(
            backend,
            concurrency=1,
            lookahead=8,
            max_wait_s=100,
            min_shared_chars=64,
        ) as scheduler:
            tasks = await AgentTaskRunner(
                scheduler, recorder
            ).run_tasks(specs)

        rows = recorder.to_dict()["requests"]
        assert len(tasks) == 8, "Incorrect task count"
        assert len(rows) == 16, "Incorrect request count"
        assert all(t.status == "success" for t in tasks), "Agent task failed"
        assert all(r["status"] == "success" for r in rows), "Request failed"
        assert all(r["response_chars"] > 0 for r in rows), "Empty LLM response"
        print("INTEGRATION TEST PASSED")
        print("response_chars:", [r["response_chars"] for r in recorder.to_dict()["requests"]])
        print({
            "tasks": len(tasks),
            "requests": len(recorder.requests),
            "task_statuses": sorted(set(t.status for t in tasks)),
            "prefix_decisions": sum(
                d["reason"] == "prefix"
                for d in scheduler.policy_decisions
            ),
            "reordered_requests": sum(
                d["selected_queued_index"] > 0
                for d in scheduler.policy_decisions
            ),
        })
    finally:
        await backend.aclose()

asyncio.run(main())




