"""Paired FIFO and known-final-step trials with real local tool execution on Qwen."""

import argparse
import asyncio
import json
import random
import re
import statistics
import time
from contextlib import nullcontext
from pathlib import Path

import httpx

from experiments.ready_campaign import digest, gpu_sample, model_server, utc, write
from experiments.ready_round2 import environment
from experiments.ready_tool_smoke import ToolSmokeBackend, message, request
from scheduler import FIFOScheduler, ReadyStepScheduler
from workload.benchmarks import percentile

SCENARIOS = ("low", "sustained", "burst")
SEEDS = (120101, 120102, 120103)
COLORS = ("blue", "green", "red", "yellow")
TOOL = {"type": "function", "function": {
    "name": "read_fixture", "description": "Return the numeric code for the specified color.",
    "parameters": {"type": "object", "properties": {"color": {"type": "string", "enum": list(COLORS)}},
                   "required": ["color"], "additionalProperties": False}}}


def workload(scenario, seed):
    content = random.Random(seed)
    arrivals = random.Random(f"{scenario}/{seed}")
    counts = [0] * 6 + [1] * 8 + [2] * 4
    content.shuffle(counts)
    tasks = []
    arrival = 0.0
    for i, count in enumerate(counts):
        if scenario == "burst":
            arrival = (i // 6) * 0.60 + (arrivals.uniform(0.002, 0.025) * (i % 6))
        elif i:
            bounds = (0.95, 1.10) if scenario == "low" else (0.09, 0.14)
            arrival += arrivals.uniform(*bounds)
        tasks.append(dict(id=f"s{seed}-t{i:02}", arrival_s=arrival,
                          fixture=dict(zip(COLORS, content.sample(range(1000, 9999), 4))),
                          keys=content.sample(COLORS, count), direct=content.randrange(1000, 9999)))
    return dict(scenario=scenario, seed=seed, tasks=tasks)


def ask(text):
    return {"role": "user", "content": text + " /no_think"}


async def run_task(scheduler, spec, fixture, origin):
    tid, keys = spec["id"], spec["keys"]
    target = origin + spec["arrival_s"]
    await asyncio.sleep(max(0.0, target - time.perf_counter()))
    arrived = time.perf_counter()
    result = dict(task_id=tid, target_s=target, arrived_s=arrived, n_tools=len(keys),
                  expected=[spec["fixture"][key] for key in keys] or [spec["direct"]],
                  requests=[], calls=[], quality=False, completed=False)
    history = []

    async def submit(step, **settings):
        query = request(tid, step, list(history), **settings)
        submitted = time.perf_counter()
        response = await scheduler.submit(query)
        result["requests"].append(dict(query=query, response=response, submitted_s=submitted))
        return message(response)

    scope = (scheduler.task_scope(tid, final_step_id=len(keys))
             if isinstance(scheduler, ReadyStepScheduler) else nullcontext())
    async with scope:
        try:
            for step, color in enumerate(keys):
                history.append(ask(f"Use read_fixture once to look up the code for {color}."))
                assistant = await submit(step, tools=[TOOL], tool_choice="required")
                calls = assistant.get("tool_calls") or []
                if len(calls) != 1:
                    raise ValueError(f"Expected one structured call, received {len(calls)}")
                call = calls[0]
                func = call["function"]
                arguments = json.loads(func["arguments"])
                if (not call.get("id") or call.get("type") != "function" or func["name"] != "read_fixture"
                        or arguments != {"color": color}):
                    raise ValueError(f"Invalid tool call: {call!r}")
                start = time.perf_counter()
                data = json.loads(await asyncio.to_thread(fixture.read_text))
                code = data[tid][arguments["color"]]
                read_done = time.perf_counter()
                delay = spec.get("tool_delay_s", 0)
                if delay:
                    await asyncio.sleep(delay)
                end = time.perf_counter()
                result["calls"].append(dict(step=step, name=func["name"], arguments=arguments, code=code,
                                            call_id=call["id"], start_s=start, read_done_s=read_done, end_s=end))
                history.extend([{"role": "assistant", "content": assistant.get("content") or "", "tool_calls": calls},
                                {"role": "tool", "name": func["name"], "tool_call_id": call["id"],
                                 "content": json.dumps({"code": code})}])
            prompt = ("List the numeric codes returned by the tools in the order the tools were called. "
                      "Reply with only the codes separated by spaces." if keys else
                      spec.get("direct_prompt", f"Repeat the code {spec['direct']}. Reply with only the code."))
            history.append(ask(prompt))
            final = await submit(len(keys), max_tokens=48)
            result["answer"] = final.get("content") or ""
            result["quality"] = (not final.get("tool_calls")
                                 and re.findall(r"\d+", result["answer"]) == list(map(str, result["expected"])))
            result["completed"] = True
        except (RuntimeError, OSError, ValueError, KeyError, TypeError) as exc:
            result["error"] = repr(exc)
    result["finished_s"] = time.perf_counter()
    result["latency_ms"] = (result["finished_s"] - target) * 1000
    return result


async def monitor(pid, stop, samples):
    while not stop.is_set():
        samples.append(await asyncio.to_thread(gpu_sample, pid))
        try:
            await asyncio.wait_for(stop.wait(), 0.25)
        except TimeoutError:
            pass


async def trial(args, folder, work, config):
    folder.mkdir(parents=True)
    fixture = folder / "fixture.json"
    write(fixture, {t["id"]: t["fixture"] for t in work["tasks"]})
    samples = []
    async with model_server(args, folder) as (_, pid, base):
        slots = json.loads(json.loads((folder / "server_props.json").read_text())["slots"]["body"])
        if [s["n_ctx"] for s in slots] != [2048, 2048]:
            raise ValueError("Expected two 2048-token slots")
        async with httpx.AsyncClient(timeout=45) as client:
            backend = ToolSmokeBackend(client, base + "/v1/chat/completions")
            if config["policy"] == "fifo":
                scheduler = FIFOScheduler(backend, concurrency=config["concurrency"])
            else:
                scheduler = ReadyStepScheduler(backend, concurrency=config["concurrency"],
                                               prioritize_continuations=False, prioritize_final_steps=True,
                                               max_active_tasks=config["max_active_tasks"],
                                               max_head_skips=config.get("max_head_skips"),
                                               max_ready_wait_s=config["max_ready_wait_s"],
                                               max_continuation_burst=config["max_continuation_burst"])
            stop = asyncio.Event()
            sampler = asyncio.create_task(monitor(pid, stop, samples))
            try:
                async with scheduler, asyncio.timeout(135):
                    origin = time.perf_counter()
                    tasks = await asyncio.gather(*(run_task(scheduler, t, fixture, origin) for t in work["tasks"]))
            finally:
                stop.set()
                await sampler
    events = getattr(scheduler, "events", [])
    body = dict(manifest_sha256=digest(work), config=config, origin=origin,
                tasks=tasks, samples=samples, events=events)
    write(folder / "raw.json", body)
    return body


def summary(body):
    tasks = body["tasks"]
    reqs = [q for t in tasks for q in t["requests"]]
    calls = [c for t in tasks for c in t["calls"]]
    responses = [q["response"] for q in reqs]
    delays = [t["latency_ms"] for t in tasks]
    dispatches = [e for e in body["events"] if e["event"] == "dispatch"]
    return dict(tasks=len(tasks), completed=sum(t["completed"] for t in tasks), quality=sum(t["quality"] for t in tasks),
                requests=len(reqs), planned_requests=sum(t["n_tools"] + 1 for t in tasks),
                successful_requests=sum(q["status"] == "success" for q in responses),
                timeouts=sum(q["status"] == "timeout" for q in responses), tools=len(calls),
                planned_tools=sum(t["n_tools"] for t in tasks),
                tokens=sum(q["token_usage"].get("completion_tokens", 0) for q in responses),
                mean_ms=statistics.mean(delays), p50_ms=percentile(delays, 50), p95_ms=percentile(delays, 95),
                throughput=sum(t["completed"] for t in tasks) / (max(t["finished_s"] for t in tasks) - body["origin"]),
                queue_p95_ms=percentile([q["timing_metadata"]["queue_time_ms"] for q in responses], 95),
                single_queue_p95_ms=percentile([t["requests"][0]["response"]["timing_metadata"]["queue_time_ms"]
                                                for t in tasks if not t["n_tools"]], 95),
                tool_p50_ms=percentile([(c["end_s"]-c["start_s"]) * 1000 for c in calls], 50),
                tool_p95_ms=percentile([(c["end_s"]-c["start_s"]) * 1000 for c in calls], 95),
                peak_gpu_mib=max(s["gpu_memory_mib"] for s in body["samples"]),
                decision_p95_ms=percentile([e["decision_ms"] for e in dispatches], 95),
                chances=sum(e["final_priority_opportunity"] for e in dispatches),
                overtakes=sum(e["final_priority_overtake"] for e in dispatches),
                aged=sum(e["reason"] == "aged_fifo" for e in dispatches))


def paired(fifo, final):
    if fifo["manifest_sha256"] != final["manifest_sha256"]:
        raise ValueError("Workload changed within pair")
    first, second = map(summary, (fifo, final))
    metrics = ("mean_ms", "p50_ms", "p95_ms", "throughput")
    row = dict(fifo=first, final=second, ratios={k: second[k]/first[k] for k in metrics})
    baseline = {t["task_id"]: t for t in fifo["tasks"]}
    lengths, single_slowdowns, two_call_slowdowns = [], [], []
    for t in final["tasks"]:
        b = baseline[t["task_id"]]
        for q, a in zip(t["requests"], b["requests"], strict=False):
            lengths.append(q["response"]["token_usage"].get("completion_tokens") ==
                           a["response"]["token_usage"].get("completion_tokens"))
        slowdown = t["latency_ms"] / b["latency_ms"]
        if not t["n_tools"]:
            single_slowdowns.append(slowdown)
        elif t["n_tools"] == 2:
            two_call_slowdowns.append(slowdown)
    row.update(single_slowdown_p95=percentile(single_slowdowns, 95),
               two_tool_slowdown_p95=percentile(two_call_slowdowns, 95),
               matched_request_lengths=len(lengths), output_length_mismatches=lengths.count(False))
    return row


async def main(args):
    prior = json.loads(args.frozen_plan.read_text())
    fifo = prior["fifo"]
    final = next(c for c in prior["contenders"]["nearly-finished"] if c["policy"] == "final")
    assert fifo["concurrency"] == final["concurrency"] == 2 and final["max_active_tasks"] is None
    args.out.mkdir(parents=True, exist_ok=False)
    blocks = [(scenario, seed) for scenario in SCENARIOS for seed in SEEDS]
    works = {f"{s}-{k}": workload(s, k) for s, k in blocks}
    random.Random("tool-order-20261201").shuffle(blocks)
    jobs = [(f"{s}-{k}", cfg) for s, k in blocks for cfg in
            ((fifo, final) if (SCENARIOS.index(s) + SEEDS.index(k)) % 2 == 0 else (final, fifo))]
    write(args.out / "frozen.json", dict(created=utc(), parent_sha256=digest(prior), configs=[fifo, final],
                                        jobs=[(name, c["name"]) for name, c in jobs],
                                        manifests={k: digest(w) for k, w in works.items()},
                                        inference="temperature 0, natural EOS, no thinking, cache_prompt false",
                                        primary="within-seed mean completion latency, median of three paired ratios",
                                        tool_execution="local JSON read in worker thread, no artificial delay"))
    for name, work in works.items():
        write(args.out / "manifests" / (name + ".json"), work)
    write(args.out / "environment.json", environment(args))
    smoke = workload("burst", 119901)
    smoke["tasks"] = [next(t for t in smoke["tasks"] if len(t["keys"]) == k) for k in (0, 1, 2)]
    for cfg in (fifo, final):
        s = summary(await trial(args, args.out / "preflight" / cfg["name"], smoke, cfg))
        if (s["quality"], s["tools"], s["successful_requests"]) != (3, 3, 6):
            raise RuntimeError(f"Real tool preflight failed for {cfg['name']}: {s}")
    print("Both structured-tool preflights passed", flush=True)
    groups, pairs = {}, {}
    for i, (name, cfg) in enumerate(jobs, 1):
        folder = args.out / "runs" / f"{name}-{cfg['name']}"
        raw = await trial(args, folder, works[name], cfg)
        s = summary(raw)
        write(folder / "summary.json", s)
        print(f"{i}/18 {name} {cfg['name']}: quality={s['quality']}/{s['tasks']} "
              f"tools={s['tools']} overtakes={s['overtakes']}", flush=True)
        groups.setdefault(name, {})[cfg["policy"]] = raw
        if len(groups[name]) == 2:
            pairs[name] = paired(groups[name]["fifo"], groups[name]["final"])
            del groups[name]
            write(args.out / "pairs.json", pairs)
    comparisons = {}
    for case in SCENARIOS:
        trials = [pairs[f"{case}-{seed}"] for seed in SEEDS]
        comparisons[case] = dict(
            ratios={k: statistics.median(p["ratios"][k] for p in trials) for k in trials[0]["ratios"]},
            single_slowdown_p95=statistics.median(p["single_slowdown_p95"] for p in trials),
            two_tool_slowdown_p95=statistics.median(p["two_tool_slowdown_p95"] for p in trials),
            overtakes=sum(p["final"]["overtakes"] for p in trials),
            opportunities=sum(p["final"]["chances"] for p in trials),
            mean_faster_pairs=sum(p["ratios"]["mean_ms"] < 1 for p in trials))
    write(args.out / "comparison.json", comparisons)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.set_defaults(backend="qwen", slots=2, total_context=4096)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--frozen-plan", type=Path, required=True)
    parser.add_argument("--server-bin", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--port", type=int, default=18084)
    asyncio.run(main(parser.parse_args()))
