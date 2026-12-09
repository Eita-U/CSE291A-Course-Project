"""Offline policy comparison. Synthetic timing is not a GPU performance claim."""

import argparse
import asyncio
import json
import subprocess
import time
from dataclasses import asdict
from pathlib import Path

from scheduler import FIFOScheduler, ReadyStepScheduler
from workload.benchmarks import percentile
from workload.definitions import default_matrix, generate_workloads
from workload.instrumentation import InstrumentationRecorder
from workload.mock_backend import WorkloadMockLLM
from workload.runner import AgentTaskRunner


async def compare(*, concurrency=2, max_active_tasks=4, scenario="mixed",
                  arrival_interval_s=0.0, seed=42, max_continuation_burst=3,
                  max_ready_wait_s=0.1):
    profiles = default_matrix(
        context_tokens={"short": 32, "long": 128},
        response_tokens={"short": 8, "long": 32},
        step_counts=(1,) if scenario == "single-step" else (1, 3),
        tool_delays_s=(0.05,) if scenario == "long-tools" else (0.0, 0.005),
    )
    specs = generate_workloads(profiles, seed=seed)
    runs = {}
    for policy in ("fifo", "cap_only", "priority_only", "ready_release"):
        backend = WorkloadMockLLM(delay_s=0.002, per_token_delay_s=0.0002,
                                  per_prompt_token_delay_s=0.00001)
        if policy == "fifo":
            scheduler = FIFOScheduler(backend, concurrency=concurrency)
        else:
            scheduler = ReadyStepScheduler(
                backend, concurrency=concurrency,
                max_active_tasks=None if policy == "priority_only" else max_active_tasks,
                prioritize_continuations=policy != "cap_only",
                max_continuation_burst=max_continuation_burst,
                max_ready_wait_s=max_ready_wait_s,
            )
        recorder = InstrumentationRecorder()
        runner = AgentTaskRunner(scheduler, recorder)

        async def arrive(index, spec):
            await asyncio.sleep(index * arrival_interval_s)
            return await runner.run_task(spec)

        started = time.perf_counter()
        async with scheduler:
            await asyncio.gather(*(arrive(i, spec) for i, spec in enumerate(specs)))
        wall = time.perf_counter() - started
        tasks = recorder.tasks
        decisions = [e["decision_ms"] for e in getattr(scheduler, "events", [])
                     if e["event"] == "dispatch"]
        by_profile = {}
        for profile in profiles:
            values = [t.task_duration_ms for t in tasks if t.profile_name == profile.name]
            by_profile[profile.name] = {
                "p50_ms": percentile(values, 50), "p95_ms": percentile(values, 95),
                "max_ms": max(values),
            }
        runs[policy] = {
            "summary": {
                "tasks_offered": len(specs),
                "tasks_completed": sum(t.status == "success" for t in tasks),
                "requests_completed": sum(r.status == "success" for r in recorder.requests),
                "failure_rate": sum(t.status != "success" for t in tasks) / len(specs),
                "task_p50_ms": percentile([t.task_duration_ms for t in tasks], 50),
                "task_p95_ms": percentile([t.task_duration_ms for t in tasks], 95),
                "task_max_ms": max(t.task_duration_ms for t in tasks),
                "task_throughput_per_s": sum(t.status == "success" for t in tasks) / wall,
                "max_admission_wait_ms": max(t.admission_wait_ms for t in tasks),
                "max_ready_wait_ms": max(r.timing_metadata["queue_time_ms"] for r in recorder.requests),
                "completion_tokens": sum(t.completion_tokens for t in tasks),
                "decision_p95_ms": percentile(decisions, 95),
                "peak_gpu_memory_mib": None,
                "wall_time_s": wall,
            },
            "by_profile": by_profile,
            **recorder.to_dict(),
            "policy_events": getattr(scheduler, "events", []),
        }
    # Compare identities, budgets, prompt hashes and actual output counts, not
    # merely aggregate throughput (which can hide skipped or shortened work).
    def signature(run):
        return sorted((r["request_id"], r["prompt_sha256"], r["max_tokens"],
                       r["token_usage"].get("completion_tokens"), r["status"])
                      for r in run["requests"])
    equivalent = all(signature(run) == signature(runs["fifo"]) for run in runs.values())
    expected_requests = sum(len(spec.steps) for spec in specs)
    complete = all(run["summary"]["tasks_completed"] == len(specs)
                   and run["summary"]["requests_completed"] == expected_requests
                   for run in runs.values())
    if not equivalent or not complete:
        raise RuntimeError("Mock workload equivalence/completion check failed")
    fifo_times = {task["task_id"]: task["task_duration_ms"]
                  for task in runs["fifo"]["tasks"]}
    for run in runs.values():
        for profile, metrics in run["by_profile"].items():
            ratios = [task["task_duration_ms"] / fifo_times[task["task_id"]]
                      for task in run["tasks"] if task["profile_name"] == profile]
            metrics["max_latency_ratio_to_fifo"] = max(ratios)
    return {
        "config": dict(concurrency=concurrency, max_active_tasks=max_active_tasks,
                       scenario=scenario, arrival_interval_s=arrival_interval_s, seed=seed,
                       max_continuation_burst=max_continuation_burst,
                       max_ready_wait_s=max_ready_wait_s),
        "backend": "WorkloadMockLLM; no GPU memory or semantic quality model",
        "profiles": [asdict(p) for p in profiles],
        "workload_equivalent": equivalent, "all_tasks_completed": complete, "runs": runs,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/phase2-ready-mock.json"))
    parser.add_argument("--concurrency", type=int, default=2)
    parser.add_argument("--max-active-tasks", type=int, default=4)
    parser.add_argument("--scenario", choices=("mixed", "single-step", "long-tools"), default="mixed")
    parser.add_argument("--arrival-interval-s", type=float, default=0.0)
    args = parser.parse_args()
    if not 0 <= args.arrival_interval_s < float("inf"):
        parser.error("--arrival-interval-s must be finite and non-negative")
    report = asyncio.run(compare(concurrency=args.concurrency,
                                max_active_tasks=args.max_active_tasks,
                                scenario=args.scenario,
                                arrival_interval_s=args.arrival_interval_s))
    report["base_commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    report["working_tree_dirty"] = bool(subprocess.check_output(["git", "status", "--porcelain"], text=True).strip())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    for policy, run in report["runs"].items():
        print(policy, json.dumps(run["summary"]))
    print("All tasks completed with equivalent mock requests/outputs:", args.out)


if __name__ == "__main__":
    main()
