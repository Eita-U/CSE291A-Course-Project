"""Round 2 workload generator and staged controlled-release experiment."""

import argparse
import asyncio
import hashlib
import json
import random
import subprocess
from pathlib import Path

from experiments.ready_campaign import FixedMock, condition, digest, utc, write
from workload.benchmarks import percentile


SCENARIOS = ("low", "competition", "burst", "long-tools")
VERSION = "ready-controlled-v2"


def manifest(split, scenario, *, count, service_s, capacity, step_counts=None, namespace=None):
    """Keep inputs paired for the two arrival levels and the two tool gaps."""
    if split not in {"pilot", "dev", "test"}:
        raise ValueError("Invalid workload split")
    if scenario not in {*SCENARIOS, "profile", "probe"}:
        raise ValueError("Invalid scenario")
    family = {"low": "paced", "competition": "paced",
              "burst": "burst", "long-tools": "burst"}.get(scenario, scenario)
    if namespace:
        family = f"{namespace}-{family}"
    rng = random.Random(f"{VERSION}:{split}:{family}")
    arrivals = random.Random(f"{VERSION}:{split}:{family}:arrivals")
    shapes = [8, 8, 3, 3, 1, 1, 1, 1]
    tail = [1, 1, 1, 3, 3, 1, 1, 8]
    if scenario == "profile":
        shapes = [3, 3, 3, 3, 1, 1, 1, 1]
    context_lengths = [64, 384] * ((count + 1) // 2)
    output_budgets = [16, 32, 64] * ((count + 2) // 3)
    rng.shuffle(context_lengths)
    rng.shuffle(output_budgets)
    tasks = []
    target = 0.0
    for i in range(count):
        steps = (step_counts[i] if step_counts is not None else
                 shapes[i] if i < len(shapes) else tail[(i - len(shapes)) % len(tail)])
        if scenario == "low" and i:
            target += arrivals.uniform(0.95, 1.05) / (0.30 * capacity)
        elif scenario == "competition" and 4 <= i < 12:
            # Give the four initial agents a head start. The second wave must
            # already be queued when those agents' follow-up steps become ready.
            target = service_s * 0.15
        elif scenario == "competition" and i >= 12:
            # Pace the tail so the entire arrival window still approximates the
            # target offered rate, even though the first two waves are bursty.
            stretch = (count - 1) / (count - 12)
            target += stretch * arrivals.uniform(0.90, 1.10) / (0.90 * capacity)
        elif scenario == "probe" and i == 4:
            target = service_s * 0.15
        tid = f"{split}-{family}-{i:02d}"
        a, b = rng.randrange(10, 80), rng.randrange(10, 80)
        words = ["alpha", "bravo", "charlie", "delta", "echo"]
        prefix = " ".join(rng.choices(words, k=context_lengths[i]))
        requests = []
        for step in range(steps):
            prompt = (f"Reference text (use only the arithmetic below): {prefix}\n"
                      f"Task {tid}, step {step}. Compute {a}+{b + step}. "
                      "Start your reply with ANSWER = followed by the result in digits. /no_think")
            requests.append(dict(request_id=f"{tid}-s{step}", task_id=tid, step_id=step,
                                 prompt=prompt, expected_answer=a + b + step,
                                 generation_settings=dict(max_tokens=output_budgets[i],
                                                          temperature=0, seed=42, ignore_eos=True,
                                                          cache_prompt=False)))
        tasks.append(dict(task_id=tid, arrival_s=target,
                          tool_delay_s=5 * service_s if scenario == "long-tools" else 0,
                          long_task=steps >= 8, requests=requests))
    return dict(version=VERSION, split=split, scenario=scenario, tasks=tasks,
                arrival_pattern="overlapping-waves-then-paced" if scenario == "competition" else scenario,
                calibration=dict(service_s=service_s, burst_capacity_proxy_tasks_s=capacity))


class ProfiledMock(FixedMock):
    async def generate(self, request):
        # Different output budgets cost different amounts in the scheduling mock.
        await asyncio.sleep(0.003 + request["generation_settings"]["max_tokens"] * 0.00035)
        return await super().generate(request)


def config(name, concurrency, *, priority=False, cap=None, burst=None, aging=None, observed_fifo=False):
    policy = "ready" if priority else "cap_only" if cap is not None or observed_fifo else "fifo"
    return dict(name=name, policy=policy, concurrency=concurrency, max_active_tasks=cap,
                max_continuation_burst=burst, max_ready_wait_s=aging)


def mechanism(run):
    events = run["raw"]["events"]
    dispatch = [event for event in events if event["event"] == "dispatch"]
    overtakes = [event for event in dispatch if event["overtake"]]
    waiting = [event for event in events if event["event"] == "task_admission_blocked"]
    outstanding = 0
    previous = None
    idle_slot_s = 0.0
    concurrency = run["config"]["concurrency"]
    cap = run["config"]["max_active_tasks"]
    for event in events:
        if (previous and cap is not None and previous["active_tasks"] >= cap
                and previous["waiting_tasks"]):
            gap = event["monotonic_s"] - previous["monotonic_s"]
            idle_slot_s += gap * max(0, concurrency - outstanding)
        outstanding += (event["event"] == "step_ready") - (event["event"] == "step_finished")
        previous = event
    return dict(dispatches=len(dispatch),
                priority_opportunities=sum(event["priority_opportunity"] for event in dispatch),
                overtakes=len(overtakes), overtaking_tasks=len({event["task_id"] for event in overtakes}),
                final_priority_opportunities=sum(event.get("final_priority_opportunity", False) for event in dispatch),
                final_overtakes=sum(event.get("final_priority_overtake", False) for event in dispatch),
                aging_dispatches=sum(event["reason"] == "aged_fifo" for event in dispatch),
                burst_dispatches=sum(event["reason"] == "new_task_turn" for event in dispatch),
                blocked_admissions=len(waiting),
                max_active_tasks=max((event["active_tasks"] for event in events), default=None),
                idle_slot_s_with_full_cap_and_waiters=idle_slot_s)


def matched(run, baseline):
    requests = {r["request_id"]: r for r in run["raw"]["requests"]}
    ref_requests = {r["request_id"]: r for r in baseline["raw"]["requests"]}
    tasks = {t["task_id"]: t for t in run["raw"]["tasks"]}
    ref_tasks = {t["task_id"]: t for t in baseline["raw"]["tasks"]}
    common = tasks.keys() & ref_tasks.keys()
    return dict(same_request_inputs=requests.keys() == ref_requests.keys()
                and all(r["input_sha256"] == ref_requests[key]["input_sha256"]
                        for key, r in requests.items()),
                same_output_budget_realized=requests.keys() == ref_requests.keys()
                and all(r["token_usage"].get("completion_tokens")
                        == ref_requests[key]["token_usage"].get("completion_tokens")
                        for key, r in requests.items()),
                quality_regressions=sum(ref_tasks[key]["quality_pass"] and not tasks[key]["quality_pass"]
                                        for key in common),
                quality_improvements=sum(tasks[key]["quality_pass"] and not ref_tasks[key]["quality_pass"]
                                         for key in common),
                long_task_slowdown_p95=percentile([
                    tasks[key]["task_duration_ms"] / ref_tasks[key]["task_duration_ms"]
                    for key in common if tasks[key]["planned_requests"] >= 8
                    and tasks[key]["status"] == ref_tasks[key]["status"] == "success"], 95),
                single_step_slowdown_p95=percentile([
                    tasks[key]["task_duration_ms"] / ref_tasks[key]["task_duration_ms"]
                    for key in common if tasks[key]["planned_requests"] == 1
                    and tasks[key]["status"] == ref_tasks[key]["status"] == "success"], 95))


async def run_one(args, workload, settings, repeat=0):
    path = args.out / "manifests" / f"{workload['split']}-{workload['scenario']}.json"
    if path.exists():
        if digest(json.loads(path.read_text())) != digest(workload):
            raise ValueError(f"Mismatch with saved workload {path}")
    else:
        write(path, workload)
    return await condition(args, args.out, workload, settings, repeat, mock_factory=ProfiledMock)


def environment(args):
    sources = [path for folder in ("scheduler", "experiments") for path in Path(folder).glob("*.py")]
    env = dict(backend=args.backend, started_utc=utc(),
               source_sha256={str(path): hashlib.sha256(path.read_bytes()).hexdigest()
                              for path in sorted(sources)})
    if args.backend == "qwen":
        env.update(model_sha256=subprocess.check_output(["sha256sum", args.model], text=True).split()[0],
                   runtime_version=subprocess.run([args.server_bin, "--version"], check=True,
                                                  capture_output=True, text=True).stderr,
                   gpu=subprocess.check_output(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                                                "--format=csv,noheader"], text=True).strip())
    return env


async def pilot(args):
    args.out.mkdir(parents=True, exist_ok=False)
    write(args.out / "environment.json", environment(args))
    profile = manifest("pilot", "profile", count=8, service_s=1, capacity=1)
    profiles = [await run_one(args, profile, config(f"fifo-c{c}", c)) for c in (1, 2, 4)]
    profile_four = profiles[-1]
    service = [r["timing_metadata"]["api_time_ms"] / 1000 for r in profile_four["raw"]["requests"]
               if r["status"] == "success"]
    service50, service95 = percentile(service, 50), percentile(service, 95)
    capacity = profile_four["summary"]["throughput_tasks_s"]
    if not service50 or not capacity or any(r["summary"]["failure_rate"] for r in profiles):
        raise RuntimeError("Cannot calibrate with an incomplete profile")
    probe = manifest("pilot", "probe", count=20, service_s=service50, capacity=capacity)
    tools = manifest("pilot", "long-tools", count=32, service_s=service50, capacity=capacity)
    settings = [config("fifo-observed", 4, observed_fifo=True), config("continuation", 4, priority=True),
                config("burst-b1", 4, priority=True, burst=1),
                config("aging-t-short", 4, priority=True, aging=service50 * 0.15)]
    runs = [await run_one(args, probe, cfg) for cfg in settings]
    cap = await run_one(args, tools, config("cap-k4", 4, cap=4))
    behavior = {r["config"]["name"]: mechanism(r) for r in [*runs, cap]}
    pure = behavior["continuation"]
    admission = behavior["cap-k4"]
    gates = dict(ordering=(pure["overtakes"] >= 10 and pure["overtaking_tasks"] >= 3
                           and behavior["fifo-observed"]["overtakes"] == 0),
                 cap=(admission["blocked_admissions"] >= 3 and admission["max_active_tasks"] == 4),
                 tool_idle=admission["idle_slot_s_with_full_cap_and_waiters"] > 0,
                 aging=behavior["aging-t-short"]["aging_dispatches"] > 0,
                 burst=behavior["burst-b1"]["burst_dispatches"] > 0,
                 all_completed=all(r["summary"]["failure_rate"] == 0 for r in [*profiles, *runs, cap]),
                 same_work=all(comparison["same_request_inputs"] and comparison["same_output_budget_realized"]
                               for comparison in (matched(r, runs[0]) for r in runs)))
    write(args.out / "pilot_summary.json", dict(backend=args.backend, service_p50_s=service50,
          service_p95_s=service95, burst_capacity_proxy_tasks_s=capacity,
          profiles=[dict(config=r["config"], summary=r["summary"]) for r in profiles],
          behavior=behavior, gates=gates, probes=[dict(config=r["config"], summary=r["summary"])
                                                for r in [*runs, cap]]))
    if not all(gates.values()):
        raise RuntimeError(f"Pilot gates were not all met: {gates}")


async def validate_workloads(args):
    calibration = json.loads(args.calibration.read_text())
    if calibration["backend"] != args.backend or not all(calibration["gates"].values()):
        raise ValueError("Use a passing pilot from the same backend")
    args.out.mkdir(parents=True, exist_ok=False)
    write(args.out / "environment.json", environment(args))
    workloads = {scenario: manifest("dev", scenario, count=32,
                                   service_s=calibration["service_p50_s"],
                                   capacity=calibration["burst_capacity_proxy_tasks_s"])
                 for scenario in SCENARIOS}
    for scenario, workload in workloads.items():
        write(args.out / "manifests" / f"dev-{scenario}.json", workload)
    checks = {}
    for scenario in args.scenario or SCENARIOS:
        baseline = await run_one(args, workloads[scenario], config("fifo-observed", 4, observed_fifo=True))
        candidate = (config("continuation", 4, priority=True) if scenario in {"low", "competition"}
                     else config("cap-k4", 4, cap=4))
        run = await run_one(args, workloads[scenario], candidate)
        checks[scenario] = dict(baseline=baseline["summary"], candidate=run["summary"],
                                baseline_behavior=mechanism(baseline), candidate_behavior=mechanism(run),
                                matched=matched(run, baseline))
        write(args.out / "workload_validation.json",
              dict(backend=args.backend, pilot_sha256=digest(calibration), checks=checks))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("mock", "qwen"), default="mock")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--server-bin")
    parser.add_argument("--model")
    parser.add_argument("--port", type=int, default=18083)
    parser.add_argument("--stage", choices=("pilot", "validate-workloads"), default="pilot")
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--scenario", choices=SCENARIOS, action="append")
    args = parser.parse_args()
    if args.backend == "qwen" and (not args.server_bin or not args.model):
        parser.error("Qwen requires --server-bin and --model")
    if args.stage == "validate-workloads":
        if not args.calibration:
            parser.error("Workload validation requires --calibration from a passing pilot")
        asyncio.run(validate_workloads(args))
    else:
        asyncio.run(pilot(args))


if __name__ == "__main__":
    main()
