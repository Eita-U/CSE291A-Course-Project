"""Exercise a real Qwen function call and the scheduler's ready boundary."""

import argparse
import asyncio
from contextlib import AsyncExitStack
import json
from pathlib import Path
import re
import time

import httpx

from experiments.ready_campaign import model_server, write
from scheduler import ReadyStepScheduler


TOOL = {
    "type": "function",
    "function": {
        "name": "read_fixture",
        "description": "Look up the numeric code for a color in a local fixture.",
        "parameters": {
            "type": "object",
            "properties": {"color": {"type": "string", "enum": ["blue"]}},
            "required": ["color"],
        },
    },
}
PROMPT = "Use the read_fixture tool once to look up the code for blue. Do not guess. /no_think"


class ToolSmokeBackend:
    """Carry chat messages opaquely through the scheduler's string contract."""

    def __init__(self, client, endpoint):
        self.client = client
        self.endpoint = endpoint
        self.gates = {}
        self.received = set()

    async def generate(self, request):
        reply = await self.client.post(self.endpoint, json={
            **request["generation_settings"], "messages": request["messages"], "stream": False,
        })
        reply.raise_for_status()
        payload = reply.json()
        choice = payload["choices"][0]
        request_id = request["request_id"]
        self.received.add(request_id)
        if request_id in self.gates:
            await self.gates[request_id].wait()
        usage = {key: value for key, value in (payload.get("usage") or {}).items()
                 if type(value) is int and value >= 0}
        return dict(response=json.dumps(choice), token_usage=usage)


def request(task, step, messages, **settings):
    return dict(request_id=f"{task}-{step}", task_id=task, step_id=step, messages=messages,
                generation_settings=dict(max_tokens=80, temperature=0, seed=42,
                                         cache_prompt=False,
                                         chat_template_kwargs={"enable_thinking": False}) | settings)


def simple(task):
    return request(task, 0, [{"role": "user", "content": "Reply READY. /no_think"}], max_tokens=12)


def message(result):
    if result["status"] != "success":
        raise RuntimeError(f"{result['request_id']} failed: {result['error']}")
    return json.loads(result["response"])["message"]


async def wait_until(predicate):
    while not predicate():
        await asyncio.sleep(0.005)


async def run_checks(scheduler, backend, fixture, evidence):
    scheduler_events = evidence["workflow_events"]
    started, permit_tool_return = asyncio.Event(), asyncio.Event()
    messages = [{"role": "user", "content": PROMPT}]

    async def workflow():
        async with scheduler.task_scope("tool-agent", final_step_id=1):
            call_result = await scheduler.submit(request("tool-agent", 0, messages, tools=[TOOL],
                                                          tool_choice="required"))
            assistant = message(call_result)
            evidence["model_tool_message"] = assistant
            calls = assistant.get("tool_calls") or []
            if len(calls) != 1:
                raise ValueError(f"Expected one structured tool call, got {len(calls)}")
            call = calls[0]
            function = call["function"]
            if function["name"] != "read_fixture":
                raise ValueError("Unexpected tool")
            arguments = json.loads(function["arguments"])
            if arguments != {"color": "blue"}:
                raise ValueError(f"Unexpected fixture argument: {arguments}")
            scheduler_events["tool_started_s"] = time.perf_counter()
            started.set()
            await permit_tool_return.wait()
            values = json.loads(await asyncio.to_thread(fixture.read_text))
            code = values[arguments["color"]]
            evidence["tool_result"] = {"code": code}
            scheduler_events["tool_returned_s"] = time.perf_counter()
            followup = messages + [
                {"role": "assistant", "content": assistant.get("content") or "", "tool_calls": calls},
                {"role": "tool", "name": "read_fixture", "tool_call_id": call["id"],
                 "content": json.dumps({"code": code})},
                {"role": "user", "content": "Using the tool result, reply with the numeric code. /no_think"},
            ]
            final = message(await scheduler.submit(request("tool-agent", 1, followup, max_tokens=32)))
            evidence["model_final_message"] = final
            if not re.search(rf"\b{code}\b", final.get("content") or ""):
                raise ValueError("Final answer did not contain the fixture code")

    agent = asyncio.create_task(workflow())
    started_wait = asyncio.create_task(started.wait())
    try:
        done, _ = await asyncio.wait((agent, started_wait), return_when=asyncio.FIRST_COMPLETED)
        if agent in done:
            await agent
        async with scheduler.task_scope("independent", final_step_id=0):
            message(await scheduler.submit(simple("independent")))
        queued_while_waiting = any(e.get("request_id") == "tool-agent-1" for e in scheduler.events)
        evidence["final_queued_while_tool_waits"] = queued_while_waiting
        assert not queued_while_waiting
    finally:
        permit_tool_return.set()
        started_wait.cancel()
        await asyncio.gather(started_wait, return_exceptions=True)
    await agent
    ready = next(e for e in scheduler.events if e["event"] == "step_ready"
                 and e.get("request_id") == "tool-agent-1")
    assert ready["monotonic_s"] >= scheduler_events["tool_returned_s"]
    evidence["final_ready_s"] = ready["monotonic_s"]

    # The two scheduler workers hold completed Qwen responses so the FIFO
    # fallback is tested with an exact ready-queue ordering.
    async with AsyncExitStack() as scopes:
        for task, final in (("block-a", None), ("block-b", None), ("unknown-head", None), ("known-final", 0)):
            await scopes.enter_async_context(scheduler.task_scope(task, final_step_id=final))
        blockers = ("block-a-0", "block-b-0")
        backend.gates = {rid: asyncio.Event() for rid in blockers}
        jobs = [asyncio.create_task(scheduler.submit(simple(task))) for task in ("block-a", "block-b")]
        try:
            await wait_until(lambda: all(rid in backend.received for rid in blockers))
            for task in ("unknown-head", "known-final"):
                jobs.append(asyncio.create_task(scheduler.submit(simple(task))))
                await wait_until(lambda: scheduler.get_status(task + "-0") == "queued")
            backend.gates[blockers[0]].set()
            await wait_until(lambda: "unknown-head-0" in backend.received or "known-final-0" in backend.received)
        finally:
            for gate in backend.gates.values():
                gate.set()
        for result in await asyncio.gather(*jobs):
            message(result)
    events = [e for e in scheduler.events if e["event"] == "dispatch"
              and e["task_id"] in {"unknown-head", "known-final"}]
    evidence["fallback_dispatches"] = events
    assert [e["task_id"] for e in events] == ["unknown-head", "known-final"]
    assert events[0]["reason"] == "fifo" and events[0]["final_step"] is None


async def smoke(args):
    args.out.mkdir(parents=True, exist_ok=False)
    fixture = args.out / "fixture.json"
    write(fixture, {"blue": 7319})
    settings = json.loads(args.frozen_plan.read_text())
    final = next(c for c in settings["contenders"]["nearly-finished"] if c["policy"] == "final")
    evidence = dict(workflow_events={}, policy=final)
    try:
        async with model_server(args, args.out) as (_, _, base):
            async with httpx.AsyncClient(timeout=40) as client:
                backend = ToolSmokeBackend(client, base + "/v1/chat/completions")
                async with ReadyStepScheduler(
                    backend, concurrency=2, max_active_tasks=None, prioritize_continuations=False,
                    prioritize_final_steps=True, max_continuation_burst=None,
                    max_ready_wait_s=final["max_ready_wait_s"],
                ) as scheduler:
                    try:
                        async with asyncio.timeout(90):
                            await run_checks(scheduler, backend, fixture, evidence)
                    finally:
                        evidence["scheduler_events"] = scheduler.events
    except Exception as exc:
        evidence["status"] = "failed"
        evidence["error"] = repr(exc)
        raise
    else:
        evidence["status"] = "passed"
    finally:
        write(args.out / "smoke_result.json", evidence)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.set_defaults(backend="qwen", slots=2, total_context=4096)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--frozen-plan", type=Path, required=True)
    parser.add_argument("--server-bin", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--port", type=int, default=18084)
    asyncio.run(smoke(parser.parse_args()))


if __name__ == "__main__":
    main()
