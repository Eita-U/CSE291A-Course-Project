"""Small real-backend integration check; does not install or start a server."""

import argparse
import asyncio
import hashlib
import json
import subprocess
import time
from contextlib import AsyncExitStack
from dataclasses import replace
from pathlib import Path

import httpx

from scheduler import FIFOScheduler, ReadyStepScheduler
from scheduler.qwen_backend import QwenHTTPBackend
from workload.definitions import WorkloadProfile, generate_workloads
from workload.instrumentation import InstrumentationRecorder
from workload.runner import AgentTaskRunner


async def observe(client, base):
    snapshot = {}
    for route in ("health", "v1/models", "props", "slots", "metrics"):
        response = await client.get(f"{base}/{route}")
        snapshot[route] = {"http_status": response.status_code, "body": response.text}
    return snapshot


def req(rid, tid, prompt="Reply with the single word READY. /no_think", tokens=64):
    return dict(request_id=rid, task_id=tid, step_id=1, prompt=prompt,
                generation_settings={"max_tokens": tokens, "temperature": 0,
                                     "seed": 42})


async def wait_status(scheduler, rid, expected):
    async with asyncio.timeout(10):
        while scheduler.get_status(rid) != expected:
            await asyncio.sleep(0)


async def run(base, out):
    report = {"base_url": base, "kind": "real-model smoke, not a performance comparison",
              "started_utc": __import__("datetime").datetime.now(
                  __import__("datetime").timezone.utc).isoformat(),
              "base_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
              "source_sha256": {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                                for p in (Path("scheduler/ready.py"), Path("scheduler/fifo.py"),
                                          Path("scheduler/qwen_backend.py"),
                                          Path("workload/runner.py"), Path(__file__))}}
    out.mkdir(parents=True, exist_ok=False)
    stop = asyncio.Event()
    telemetry = []
    async with httpx.AsyncClient(timeout=10) as client:
        report["before"] = await observe(client, base)
        if report["before"]["health"]["http_status"] != 200:
            raise RuntimeError("Model is not healthy")
        model = json.loads(report["before"]["v1/models"]["body"])["data"][0]["id"]
        report["model"] = model

        async def monitor():
            while not stop.is_set():
                try:
                    response = await client.get(f"{base}/metrics")
                    telemetry.append(dict(monotonic_s=time.perf_counter(),
                                          http_status=response.status_code, body=response.text))
                except httpx.HTTPError as exc:
                    telemetry.append(dict(error=str(exc)))
                try:
                    await asyncio.wait_for(stop.wait(), 0.1)
                except TimeoutError:
                    pass

        sampler = asyncio.create_task(monitor())
        try:
            async with QwenHTTPBackend(f"{base}/v1/chat/completions", model=model,
                                       timeout_s=120) as backend:
                # First-step numbering is deliberately one-based. Seed A, hold
                # the only worker with B, then queue new C before A's ready step.
                async with ReadyStepScheduler(backend, concurrency=1, max_active_tasks=3,
                                              max_ready_wait_s=120) as scheduler, AsyncExitStack() as scopes:
                    for tid in ("existing", "blocker", "new"):
                        await scopes.enter_async_context(scheduler.task_scope(tid))
                    seed = await scheduler.submit(req("seed", "existing"))
                    blocker = asyncio.create_task(scheduler.submit(req(
                        "block", "blocker", "List numbers 1 through 40 separated by spaces. /no_think", 128)))
                    await wait_status(scheduler, "block", "running")
                    new = asyncio.create_task(scheduler.submit(req("new-first", "new")))
                    await wait_status(scheduler, "new-first", "queued")
                    continuation = asyncio.create_task(scheduler.submit(req("continue", "existing")))
                    await wait_status(scheduler, "continue", "queued")
                    responses = [seed, *await asyncio.gather(blocker, new, continuation)]
                    order = [e["request_id"] for e in scheduler.events if e["event"] == "dispatch"]
                    report["priority_probe"] = dict(responses=responses, events=scheduler.events,
                                                    dispatch_order=order)
                    if order != ["seed", "block", "continue", "new-first"]:
                        raise AssertionError(f"Unexpected dispatch order: {order}")

                profile = WorkloadProfile("real-two-step", "short", "short", 2, 0.03, 64, 64)
                specs = generate_workloads([profile], tasks_per_profile=4, seed=42)
                specs = tuple(replace(spec, steps=tuple(replace(
                    step, instruction="Reply with the single word READY. /no_think")
                    for step in spec.steps)) for spec in specs)
                report["workloads"] = {}
                for policy in ("fifo", "ready_release"):
                    recorder = InstrumentationRecorder()
                    scheduler = (FIFOScheduler(backend, concurrency=2) if policy == "fifo"
                                 else ReadyStepScheduler(backend, concurrency=2, max_active_tasks=2))
                    async with scheduler:
                        records = await AgentTaskRunner(scheduler, recorder).run_tasks(specs)
                    report["workloads"][policy] = dict(
                        **recorder.to_dict(), events=getattr(scheduler, "events", []))
                    if len(records) != 4 or any(r.status != "success" for r in records):
                        raise AssertionError(f"{policy}: incomplete/failed tasks")
                    if len(recorder.requests) != 8:
                        raise AssertionError("Unexpected request count")
                    if policy == "ready_release":
                        if max(e["active_tasks"] for e in scheduler.events) > 2:
                            raise AssertionError("Task admission cap exceeded")
                        if not any(r.admission_wait_ms > 1 for r in records):
                            raise AssertionError("No admission waiting observed")
                        if any(r.task_duration_ms < r.admission_wait_ms for r in records):
                            raise AssertionError("Task duration omits admission wait")
                def signature(run):
                    return sorted((r["request_id"], r["prompt_sha256"], r["max_tokens"])
                                  for r in run["requests"])
                if signature(report["workloads"]["fifo"]) != signature(report["workloads"]["ready_release"]):
                    raise AssertionError("Input workload differs between policies")
                all_results = [*responses, *(r for run in report["workloads"].values()
                                            for r in run["requests"])]
                if any(r["status"] != "success" or
                       r["token_usage"].get("completion_tokens", 0) <= 0 for r in all_results):
                    raise AssertionError("Missing success or real completion token usage")
                if any(not r["response"].strip() for r in responses):
                    raise AssertionError("Empty real-model response")
                report["passed"] = True
                report["successful_requests"] = len(all_results)
        except BaseException as exc:
            report["passed"] = False
            report["error"] = repr(exc)
            raise
        finally:
            stop.set()
            await sampler
            report["after"] = await observe(client, base)
            report["metrics_samples"] = telemetry
            (out / "smoke.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"passed": report["passed"], "model": model,
                      "successful_requests": report["successful_requests"],
                      "dispatch_order": report["priority_probe"]["dispatch_order"],
                      "output": str(out / "smoke.json")}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:18081")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    asyncio.run(run(args.base_url.rstrip("/"), args.out))
