"""Sealed development selection and held-out evaluation for ready-step release.

Controlled synthetic agents, real Qwen or an offline mock. No trace-quality claim.
"""

import argparse
import asyncio
import csv
import hashlib
import json
import platform
import random
import re
import socket
import statistics
import subprocess
import time
from contextlib import asynccontextmanager, nullcontext
from datetime import datetime, timezone
from pathlib import Path

from scheduler import FIFOScheduler, ReadyStepScheduler
from workload.benchmarks import percentile


def utc():
    return datetime.now(timezone.utc).isoformat()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    tmp.replace(path)


def manifest(split, scenario, n=12):
    """Distinct IDs/content seeds; test manifests are never read by selection."""
    assert split in ("dev", "test")
    rng = random.Random(f"ready-v1:{split}:{scenario}")
    tasks = []
    for i in range(n):
        steps = 1 if scenario == "single_step" or i % 3 == 0 else 3
        context = (512 if i % 2 else 1024) if scenario == "context_growth" else (128 if i % 2 else 512)
        budget = 32 if i % 2 else 128
        delay = 1.0 if scenario == "long_tools" else (0.05 if i % 2 else 0.0)
        tid = f"{split}-{scenario}-{i:02d}"
        a, b = rng.randrange(10, 80), rng.randrange(10, 80)
        requests = []
        prefix = " ".join(rng.choice(("alpha", "bravo", "charlie", "delta", "echo"))
                          for _ in range(context + 256))
        for step in range(steps):
            words = context + (step * 128 if scenario == "context_growth" else 0)
            # Tool inputs and conversations are scripted, independent of the
            # generated text, so all policies do exactly the same offered work.
            answer = a + b + step
            prompt = ("Reference context:\n" + " ".join(prefix.split()[:words]) +
                      f"\nTask {tid}, step {step}. Compute {a}+{b + step}. "
                      "Start your response with ANSWER = the numeric result. "
                      "Then explain arithmetic with examples until the token budget is exhausted. /no_think")
            requests.append(dict(request_id=f"{tid}-s{step}", task_id=tid, step_id=step,
                                 prompt=prompt, expected_answer=answer,
                                 generation_settings=dict(max_tokens=budget, temperature=0,
                                                          seed=42, ignore_eos=True, cache_prompt=False)))
        tasks.append(dict(task_id=tid, arrival_s=i * (1.0 if scenario == "low_load" else 0.0),
                          tool_delay_s=delay, long_task=(steps > 1), requests=requests))
    if scenario != "low_load":
        rng.shuffle(tasks)
    return dict(version="ready-controlled-v1", split=split, scenario=scenario, tasks=tasks,
                semantics="scripted synthetic agent; fixed output budget, ignore_eos, cache_prompt=False")


def plan():
    return dict(version=1, backend_slots=4, total_context_tokens=16384,
                dev_repeats=2, test_repeats=3,
                objective="maximize successful tasks then quality-passing tasks; minimize mean task latency",
                dev_scenarios=["mixed_burst"],
                test_scenarios=["mixed_burst", "single_step", "long_tools", "low_load", "context_growth"],
                fifo_candidates=[dict(name=f"fifo-c{c}", policy="fifo", concurrency=c) for c in (1, 2, 4)],
                ready_candidates=[dict(name=f"ready-k{k}-b{b}-a{age}", policy="ready", concurrency=None,
                                       max_active_tasks=k, max_continuation_burst=b, max_ready_wait_s=age)
                                  for k, b, age in ((4, 1, 0.25), (4, 3, 1.0),
                                                    (8, 1, 0.25), (8, 3, 1.0),
                                                    (12, 3, 1.0))])


class FixedMock:
    async def generate(self, request):
        count = request["generation_settings"]["max_tokens"]
        await asyncio.sleep(0.001)
        match = re.search(r"Compute (\d+)\+(\d+)", request["prompt"])
        answer = int(match[1]) + int(match[2])
        return dict(response=f"ANSWER = {answer}\n" + "explanation " * count,
                    token_usage=dict(prompt_tokens=len(request["prompt"].split()), completion_tokens=count))


def parse_metrics(text):
    parsed = {}
    for line in text.splitlines():
        if line.startswith("llamacpp:"):
            key, _, value = line.partition(" ")
            try:
                parsed[key.split(":", 1)[1]] = float(value)
            except ValueError:
                pass
    return parsed


def gpu_sample(pid):
    line = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu",
                                    "--format=csv,noheader,nounits"], text=True).splitlines()[0]
    used, total, util = map(float, line.split(","))
    fields = Path(f"/proc/{pid}/status").read_text().splitlines()
    rss = next(int(s.split()[1]) * 1024 for s in fields if s.startswith("VmRSS:"))
    return dict(gpu_memory_mib=used, gpu_total_mib=total, gpu_utilization_pct=util, server_rss_bytes=rss)


@asynccontextmanager
async def model_server(args, directory, mock_factory=FixedMock):
    if args.backend == "mock":
        yield mock_factory(), None, None
        return
    import httpx
    from scheduler.qwen_backend import QwenHTTPBackend
    with socket.socket() as sock:
        if sock.connect_ex(("127.0.0.1", args.port)) == 0:
            raise RuntimeError("Experiment port is already in use; refusing to replace service")
    used = float(subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used",
                                         "--format=csv,noheader,nounits"], text=True).splitlines()[0])
    if used > 256:
        raise RuntimeError("GPU is in use; refusing to mix experiments with teammate traffic")
    cmd = [args.server_bin, "-m", args.model, "--host", "127.0.0.1", "--port", str(args.port),
           "--ctx-size", str(getattr(args, "total_context", 16384)),
           "--parallel", str(getattr(args, "slots", 4)), "--n-gpu-layers", "99",
           "--metrics", "--slots", "--jinja"]
    write(directory / "server_command.json", cmd)
    with (directory / "server.log").open("w") as log:
        process = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
        try:
            base = f"http://127.0.0.1:{args.port}"
            async with httpx.AsyncClient(timeout=5) as client:
                async with asyncio.timeout(60):
                    while True:
                        if process.poll() is not None:
                            raise RuntimeError("Model server exited during startup")
                        try:
                            if (await client.get(base + "/health")).status_code == 200:
                                break
                        except httpx.HTTPError:
                            pass
                        await asyncio.sleep(0.1)
                props = {}
                for route in ("v1/models", "props", "slots"):
                    response = await client.get(base + "/" + route)
                    props[route] = dict(status=response.status_code, body=response.text)
                write(directory / "server_props.json", props)
            async with QwenHTTPBackend(base + "/v1/chat/completions", timeout_s=120) as backend:
                # Identical, unmeasured warmup after each fresh server startup.
                for _ in range(getattr(args, "server_warmups", 2)):
                    await backend.generate(dict(prompt="Reply READY. /no_think",
                                                generation_settings=dict(max_tokens=16, temperature=0,
                                                                         cache_prompt=False)))
                yield backend, process.pid, base
        finally:
            process.terminate()
            try:
                await asyncio.to_thread(process.wait, 15)
            except subprocess.TimeoutExpired:
                process.kill()
                await asyncio.to_thread(process.wait)
            # Give the driver time to account for the released CUDA context.
            await asyncio.sleep(0.2)


async def execute(backend, workload, config, pid=None, base=None):
    if config["policy"] == "fifo":
        scheduler = FIFOScheduler(backend, concurrency=config["concurrency"], request_timeout_s=120)
    else:
        scheduler = ReadyStepScheduler(backend, concurrency=config["concurrency"], request_timeout_s=120,
                                      max_active_tasks=config["max_active_tasks"],
                                      prioritize_continuations=config["policy"] == "ready",
                                      prioritize_final_steps=config["policy"] == "final",
                                      max_continuation_burst=config["max_continuation_burst"],
                                      max_ready_wait_s=config["max_ready_wait_s"])
    samples, tasks, requests = [], [], []
    stop = asyncio.Event()

    async def sample():
        import httpx
        async with httpx.AsyncClient(timeout=3) as client:
            while not stop.is_set():
                s = dict(utc=utc())
                try:
                    s.update(await asyncio.to_thread(gpu_sample, pid))
                    response = await client.get(base + "/metrics")
                    response.raise_for_status()
                    s["metrics"] = parse_metrics(response.text)
                except Exception as exc:
                    s["error"] = repr(exc)
                samples.append(s)
                try:
                    await asyncio.wait_for(stop.wait(), 0.2)
                except TimeoutError:
                    pass

    sampler = asyncio.create_task(sample()) if pid else None
    origin = time.perf_counter()
    cpu_start = time.process_time()

    async def agent(task):
        target = origin + task["arrival_s"]
        await asyncio.sleep(max(0, target - time.perf_counter()))
        actual_arrival = time.perf_counter()
        records = []
        scope = getattr(scheduler, "task_scope", None)
        metadata = {"final_step_id": task["requests"][-1]["step_id"]} if config["policy"] == "final" else {}
        async with (scope(task["task_id"], **metadata) if scope else nullcontext()) as admission:
            for index, spec in enumerate(task["requests"]):
                gap_s = task["tool_delay_s"] if index else 0.0
                gap_started = time.perf_counter()
                if index:
                    await asyncio.sleep(gap_s)
                gap_ms = (time.perf_counter() - gap_started) * 1000 if index else 0.0
                request = {k: v for k, v in spec.items() if k != "expected_answer"}
                result = await scheduler.submit(request)
                text = result.get("response") or ""
                answer = re.search(r"ANSWER\s*=\s*(\d+)", text)
                record = dict(**result, expected_answer=spec["expected_answer"],
                              quality_pass=bool(answer and int(answer[1]) == spec["expected_answer"]),
                              simulated_gap_s=gap_s, observed_gap_ms=gap_ms,
                              input_sha256=digest(request), output_sha256=hashlib.sha256(text.encode()).hexdigest(),
                              output_budget=spec["generation_settings"]["max_tokens"])
                records.append(record)
                requests.append(record)
                if result["status"] != "success":
                    break
            finished = time.perf_counter()
            successful = len(records) == len(task["requests"]) and all(r["status"] == "success" for r in records)
            tasks.append(dict(task_id=task["task_id"], long_task=task["long_task"],
                              status="success" if successful else (records[-1]["status"] if records else "failed"),
                              quality_pass=successful and all(r["quality_pass"] for r in records),
                              planned_requests=len(task["requests"]), completed_requests=len(records),
                              task_duration_ms=(finished - target) * 1000,
                              arrival_lag_ms=(actual_arrival - target) * 1000,
                              admission_wait_ms=admission.admission_wait_ms if admission else 0.0))

    run_error = None
    try:
        async with scheduler:
            async with asyncio.timeout(240):
                await asyncio.gather(*(agent(task) for task in workload["tasks"]))
    except Exception as exc:
        run_error = repr(exc)
    finally:
        stop.set()
        if sampler:
            await sampler
    wall = time.perf_counter() - origin
    return dict(tasks=tasks, requests=requests, samples=samples,
                events=getattr(scheduler, "events", []), wall_s=wall,
                client_cpu_ms=(time.process_time() - cpu_start) * 1000,
                run_error=run_error)


def summarize(raw, workload):
    tasks, requests, samples = raw["tasks"], raw["requests"], raw["samples"]
    succeeded = [t for t in tasks if t["status"] == "success"]
    values = [t["task_duration_ms"] for t in succeeded]
    def peak(key):
        return max((s[key] for s in samples if key in s), default=None)
    def metric_peak(key):
        return max((s["metrics"][key] for s in samples if key in s.get("metrics", {})), default=None)
    offered = len(workload["tasks"])
    return dict(tasks_offered=offered, tasks_completed=len(succeeded),
                requests_planned=sum(len(t["requests"]) for t in workload["tasks"]),
                requests_recorded=len(requests),
                quality_tasks=sum(t["quality_pass"] for t in tasks),
                task_mean_ms=statistics.mean(values) if values else None,
                task_p50_ms=percentile(values, 50), task_p95_ms=percentile(values, 95),
                task_max_ms=max(values, default=None),
                penalized_mean_ms=statistics.mean([t["task_duration_ms"] if t["status"] == "success"
                                                  else 240000 for t in tasks]) if tasks else 240000,
                throughput_tasks_s=len(succeeded) / raw["wall_s"],
                failure_rate=(offered - len(succeeded)) / offered,
                timeout_tasks=sum(t["status"] == "timeout" for t in tasks),
                output_tokens=sum(r["token_usage"].get("completion_tokens", 0) for r in requests),
                output_budget_violations=sum(r["status"] == "success" and
                                            r["token_usage"].get("completion_tokens") != r["output_budget"]
                                            for r in requests),
                quality_request_rate=sum(r["quality_pass"] for r in requests) / len(requests) if requests else 0,
                max_admission_wait_ms=max((t["admission_wait_ms"] for t in tasks), default=0),
                ready_wait_p95_ms=percentile([r["timing_metadata"]["queue_time_ms"] for r in requests], 95),
                peak_gpu_memory_mib=peak("gpu_memory_mib"), peak_server_rss_bytes=peak("server_rss_bytes"),
                peak_kv_tokens=metric_peak("kv_cache_tokens"),
                peak_kv_ratio=metric_peak("kv_cache_usage_ratio"),
                peak_backend_processing=metric_peak("requests_processing"),
                peak_backend_deferred=metric_peak("requests_deferred"),
                selection_p95_ms=percentile([e["decision_ms"] for e in raw["events"]
                                             if "decision_ms" in e], 95),
                client_cpu_ms=raw["client_cpu_ms"], wall_s=raw["wall_s"],
                monitor_samples=len(samples), monitor_errors=sum("error" in s for s in samples))


async def condition(args, root, workload, config, repeat, mock_factory=FixedMock):
    run_id = f"{workload['split']}-{workload['scenario']}-{config['name']}-r{repeat}"
    directory = root / "runs" / run_id
    directory.mkdir(parents=True, exist_ok=False)
    run = dict(run_id=run_id, split=workload["split"], scenario=workload["scenario"],
               config=config, repeat=repeat, manifest_sha256=digest(workload), started_utc=utc())
    started = time.perf_counter()
    try:
        async with model_server(args, directory, mock_factory) as (backend, pid, base):
            raw = await execute(backend, workload, config, pid, base)
        run["raw"] = raw
        run["summary"] = summarize(raw, workload)
        if raw["run_error"]:
            raise RuntimeError(raw["run_error"])
        run["run_status"] = "completed"
    except Exception as exc:
        run["run_status"] = "error"
        run["error"] = repr(exc)
    run["finished_utc"] = utc()
    run["total_wall_s"] = time.perf_counter() - started
    write(directory / "run.json", run)
    print(json.dumps({k: run[k] for k in ("run_id", "run_status", "total_wall_s")} |
                     {"summary": run.get("summary"), "error": run.get("error")}), flush=True)
    if run["run_status"] == "error":
        raise RuntimeError(f"Run failed; recorded in {directory}: {run['error']}")
    return run


def select(runs):
    """No test inputs accepted. A whole candidate must have all dev repetitions."""
    if any(r["split"] != "dev" for r in runs):
        raise ValueError("Selection may use development runs only")
    groups = {}
    for run in runs:
        groups.setdefault(run["config"]["name"], []).append(run)
    def score(group):
        return (-sum(r["summary"]["tasks_completed"] for r in group),
                -sum(r["summary"]["quality_tasks"] for r in group),
                statistics.mean(r["summary"]["penalized_mean_ms"] for r in group))
    name = min(groups, key=lambda name: (score(groups[name]), name))
    return dict(config=groups[name][0]["config"], score=score(groups[name]),
                development_run_ids=[r["run_id"] for r in runs],
                candidate_scores={name: score(group) for name, group in groups.items()})


def aggregate(root):
    runs = [json.loads(p.read_text()) for p in sorted((root / "runs").glob("*/run.json"))]
    groups = {}
    rows = []
    for run in runs:
        if run["run_status"] == "completed":
            rows.append(dict(run_id=run["run_id"], split=run["split"], scenario=run["scenario"],
                             policy=run["config"]["name"], repeat=run["repeat"], **run["summary"]))
            if run["split"] == "test":
                groups.setdefault((run["scenario"], run["config"]["name"]), []).append(run)
    aggregate_rows = []
    for (scenario, policy), group in groups.items():
        record = dict(scenario=scenario, policy=policy, repeats=len(group))
        for key in group[0]["summary"]:
            vals = [r["summary"][key] for r in group if isinstance(r["summary"].get(key), (float, int))]
            if vals:
                record[key + "_median"] = statistics.median(vals)
                record[key + "_min"] = min(vals)
                record[key + "_max"] = max(vals)
        fairness = []
        equivalence = []
        for run in group:
            ref = next((r for r in runs if r["split"] == "test" and r["scenario"] == scenario
                        and r["repeat"] == run["repeat"] and r["config"]["name"] == "fifo_tuned"), None)
            if ref is None:
                continue
            ref_tasks = {t["task_id"]: t for t in ref["raw"]["tasks"]}
            ref_requests = {r["request_id"]: r for r in ref["raw"]["requests"]}
            for task in run["raw"]["tasks"]:
                fairness.append(dict(task_id=task["task_id"], long_task=task["long_task"],
                                     ratio=task["task_duration_ms"] / ref_tasks[task["task_id"]]["task_duration_ms"]))
            equivalence.append(set(ref_requests) == {r["request_id"] for r in run["raw"]["requests"]}
                               and all(r["input_sha256"] == ref_requests[r["request_id"]]["input_sha256"]
                                       and r["token_usage"].get("completion_tokens") == ref_requests[r["request_id"]]["token_usage"].get("completion_tokens")
                                       for r in run["raw"]["requests"] if r["request_id"] in ref_requests))
        record["matched_inputs_outputs_to_tuned_fifo"] = all(equivalence) if equivalence else None
        for long in (False, True):
            vals = [f["ratio"] for f in fairness if f["long_task"] == long]
            if vals:
                record[("long" if long else "short") + "_latency_ratio_p95"] = percentile(vals, 95)
                record[("long" if long else "short") + "_latency_ratio_max"] = max(vals)
        aggregate_rows.append(record)
    def csv_write(name, data):
        if data:
            keys = list(dict.fromkeys(k for r in data for k in r))
            with (root / name).open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=keys)
                writer.writeheader()
                writer.writerows(data)
    csv_write("per_run.csv", rows)
    csv_write("test_summary.csv", aggregate_rows)
    summary = dict(runs_total=len(runs), run_errors=[r["run_id"] for r in runs if r["run_status"] != "completed"],
                   test_results=aggregate_rows)
    write(root / "summary.json", summary)
    return summary


async def campaign(args):
    root = args.out
    root.mkdir(parents=True, exist_ok=False)
    experiment_plan = plan()
    if args.quick:
        experiment_plan.update(dev_repeats=1, test_repeats=1, test_scenarios=["mixed_burst"])
        experiment_plan["ready_candidates"] = experiment_plan["ready_candidates"][:1]
    write(root / "plan.json", experiment_plan)
    workloads = {(split, scenario): manifest(split, scenario, n=3 if args.quick else 12)
                 for split, scenarios in (("dev", experiment_plan["dev_scenarios"]),
                                          ("test", experiment_plan["test_scenarios"])) for scenario in scenarios}
    ids = {split: {task["task_id"] for (s, _), m in workloads.items() if s == split for task in m["tasks"]}
           for split in ("dev", "test")}
    assert ids["dev"].isdisjoint(ids["test"])
    for (split, scenario), workload in workloads.items():
        write(root / "manifests" / f"{split}-{scenario}.json", workload)
    sources = {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
               for folder in ("scheduler", "experiments") for p in Path(folder).glob("*.py")}
    environment = dict(python=platform.python_version(), platform=platform.platform(), backend=args.backend,
                       source_sha256=sources, started_utc=utc(), arguments=vars(args) | {"out": str(root)})
    if args.backend == "qwen":
        environment["model_sha256"] = (await asyncio.to_thread(subprocess.check_output,
                                                            ["sha256sum", args.model], text=True)).split()[0]
        environment["runtime_version"] = subprocess.run([args.server_bin, "--version"],
                                                        capture_output=True, text=True).stderr
        environment["gpu"] = subprocess.check_output(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                                                      "--format=csv,noheader"], text=True)
    write(root / "environment.json", environment)
    runs = []
    fifo_jobs = [(config, repeat) for config in experiment_plan["fifo_candidates"]
                 for repeat in range(experiment_plan["dev_repeats"])]
    random.Random(104).shuffle(fifo_jobs)
    for config, repeat in fifo_jobs:
        runs.append(await condition(args, root, workloads["dev", "mixed_burst"], config, repeat))
    fifo = select(runs)
    write(root / "fifo_selection.json", fifo)
    ready_runs = []
    ready_jobs = [(config | {"concurrency": fifo["config"]["concurrency"]}, repeat)
                  for config in experiment_plan["ready_candidates"]
                  for repeat in range(experiment_plan["dev_repeats"])]
    random.Random(105).shuffle(ready_jobs)
    for config, repeat in ready_jobs:
        ready_runs.append(await condition(args, root, workloads["dev", "mixed_burst"], config, repeat))
    ready = select(ready_runs)
    frozen = dict(frozen_utc=utc(), fifo=fifo, ready=ready, plan_sha256=digest(experiment_plan),
                  dev_manifest_sha256=digest(workloads["dev", "mixed_burst"]))
    write(root / "frozen_selection.json", frozen)
    selected = ready["config"]
    configs = [dict(name="fifo_reference", policy="fifo", concurrency=1),
               fifo["config"] | {"name": "fifo_tuned"},
               selected | {"name": "cap_only", "policy": "cap_only"},
               selected | {"name": "ready_release"}]
    jobs = [(scenario, config, repeat) for scenario in experiment_plan["test_scenarios"]
            for config in configs for repeat in range(experiment_plan["test_repeats"])]
    random.Random(106).shuffle(jobs)
    write(root / "test_schedule.json", jobs)
    for scenario, config, repeat in jobs:
        await condition(args, root, workloads["test", scenario], config, repeat)
        aggregate(root)
    aggregate(root)
    write(root / "completed.json", dict(finished_utc=utc(), frozen_selection_sha256=digest(frozen)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("mock", "qwen"), default="mock")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--server-bin")
    parser.add_argument("--model")
    parser.add_argument("--port", type=int, default=18082)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--summarize-only", action="store_true")
    args = parser.parse_args()
    if args.summarize_only:
        aggregate(args.out)
    else:
        if args.backend == "qwen" and (not args.server_bin or not args.model):
            parser.error("Qwen requires --server-bin and --model")
        asyncio.run(campaign(args))


if __name__ == "__main__":
    main()
