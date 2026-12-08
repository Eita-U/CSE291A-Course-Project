"""Independent paired validation of the frozen final-step scheduler."""

import argparse
import asyncio
import csv
from pathlib import Path
import json
import random
import statistics

from experiments.ready_campaign import condition, digest, model_server, utc, write
from experiments.ready_phase1_aligned import paired
from experiments.ready_round2 import ProfiledMock, environment, manifest
from workload.benchmarks import percentile


SCENARIOS = ("finish-competition", "long-first", "low-load", "near-limit")
CLOSE = (2, 2, 3, 3, 3, 1, 3, 1, 1, 3, 1, 8, 2, 1, 1, 3, 1, 1, 1, 2, 1, 3, 1, 1)
LONG = (8, 8, 1, 1, 1, 1, 1, 1, 3, 1, 1, 1, 2, 3, 1, 1, 1, 3, 1, 1, 3, 1, 1, 1)
LIMITS = dict(contended_mean_max=0.98, low_load_mean_max=1.05, task_p95_max=1.10,
              throughput_min=0.95, single_slowdown_p95_max=1.50, long_slowdown_p95_max=1.25)


def workload(scenario, repeat, gaps, scale):
    family = "long" if scenario == "long-first" else "close"
    shapes = LONG if family == "long" else CLOSE
    namespace = f"phase1-heldout-20261127-{family}-s{repeat}"
    work = manifest("test", "burst", count=len(shapes), service_s=1, capacity=1,
                    step_counts=shapes, namespace=namespace)
    rng = random.Random(namespace + "-arrivals")
    waves = [0.0, rng.uniform(0.06, 0.15), rng.uniform(0.60, 0.98), rng.uniform(1.40, 2.05)]
    gap_draws = [gaps[0], gaps[0], gaps[0], gaps[1], gaps[1], gaps[2]]
    gap_index = 0
    arrival = 0.0
    for i, task in enumerate(work["tasks"]):
        if scenario == "low-load":
            arrival = arrival + rng.uniform(1.10, 1.50) if i else 0.0
        else:
            wave = 0 if i < 2 else 1 if i < 9 else 2 if i < 17 else 3
            arrival = waves[wave] + (rng.uniform(0.0, 0.032) if wave else 0.0)
        task["arrival_s"] = arrival * scale
        if len(task["requests"]) > 1:
            # Preserve close successors in the first wave; distribute measured
            # short, typical, and tail gaps among the remaining scripted tasks.
            if i < 2:
                gap = gaps[0] if i == 0 or family == "close" else gaps[1]
            else:
                gap = gap_draws[(gap_index + repeat * 2) % len(gap_draws)]
                gap_index += 1
            task["tool_delay_s"] = gap * scale
    work.update(version="ready-phase1-heldout-v1", scenario=scenario, seed=namespace,
                arrival_pattern="paced" if scenario == "low-load" else "four-waves")
    return work


async def token_count(client, base, text):
    template = await client.post(base + "/apply-template", json={
        "messages": [{"role": "user", "content": text}]})
    template.raise_for_status()
    tokens = await client.post(base + "/tokenize", json={
        "content": template.json()["prompt"], "add_special": True, "parse_special": True})
    tokens.raise_for_status()
    return len(tokens.json()["tokens"])


async def populate_long_context(args, workloads):
    target_min, target_max = 1500, 1900
    long_requests = [r for w in workloads if w["scenario"] == "near-limit"
                     for t in w["tasks"] for r in t["requests"]]
    if args.backend == "mock":
        for req in long_requests:
            preamble, newline, tail = req["prompt"].partition("\n")
            req["prompt"] = preamble + (" alpha" * 1350) + newline + tail
        return {}
    import httpx

    estimates = {}
    folder = args.out / "token_preflight"
    folder.mkdir()
    async with model_server(args, folder) as (_, _, base):
        async with httpx.AsyncClient(timeout=10) as client:
            for i, req in enumerate(long_requests):
                preamble, newline, tail = req["prompt"].partition("\n")
                budget = req["generation_settings"]["max_tokens"]
                target = [1540, 1700, 1850][i % 3]
                count = await token_count(client, base, req["prompt"])
                pad = max(0, target - count - budget)
                for _ in range(4):
                    text = preamble + (" alpha" * pad) + newline + tail
                    total = await token_count(client, base, text) + budget
                    if target_min <= total <= target_max:
                        break
                    pad = max(0, pad + target - total)
                else:
                    raise RuntimeError(f"Could not fit the context target for {req['request_id']}: {total}")
                req["prompt"] = text
                estimates[req["request_id"]] = total
    return estimates


def short_delay_penalty(run, baseline):
    tasks = {t["task_id"]: t for t in run["raw"]["tasks"]}
    matched_ms = [tasks[t["task_id"]]["task_duration_ms"] - t["task_duration_ms"]
                  for t in baseline["raw"]["tasks"] if t["planned_requests"] == 1 and t["task_id"] in tasks
                  and tasks[t["task_id"]]["status"] == t["status"] == "success"]
    return percentile(matched_ms, 95)


def analyze(groups):
    comparisons = {}
    for scenario in SCENARIOS:
        if any((scenario, repeat, arm) not in groups for repeat in range(3) for arm in ("fifo-c2", "final")):
            continue
        pairs = []
        for repeat in range(3):
            run = groups[scenario, repeat, "final"]
            baseline = groups[scenario, repeat, "fifo-c2"]
            row = paired(run, baseline) | {"repeat": repeat}
            row["single_extra_ms_p95"] = short_delay_penalty(run, baseline)
            pairs.append(row)
        metrics = ("task_mean_ms_ratio", "task_p50_ms_ratio", "task_p95_ms_ratio",
                   "throughput_tasks_s_ratio", "single_extra_ms_p95")
        medians = {metric: statistics.median(row[metric] for row in pairs) for metric in metrics}
        for metric in ("single_step_slowdown_p95", "long_task_slowdown_p95"):
            values = [p["paired_work"][metric] for p in pairs if p["paired_work"][metric] is not None]
            medians[metric] = statistics.median(values) if values else None
        violations = []
        mean_max = LIMITS["low_load_mean_max"] if scenario == "low-load" else LIMITS["contended_mean_max"]
        for value, maximum in (("task_mean_ms_ratio", mean_max), ("task_p95_ms_ratio", LIMITS["task_p95_max"]),
                               ("single_step_slowdown_p95", LIMITS["single_slowdown_p95_max"]),
                               ("long_task_slowdown_p95", LIMITS["long_slowdown_p95_max"])):
            if medians[value] is not None and medians[value] > maximum:
                violations.append(value)
        if medians["throughput_tasks_s_ratio"] < LIMITS["throughput_min"]:
            violations.append("throughput_tasks_s_ratio")
        if any(p["paired_work"]["quality_regressions"] for p in pairs):
            violations.append("paired_quality_regression")
        if any(not (p["paired_work"]["same_request_inputs"] and p["paired_work"]["same_output_budget_realized"])
               or p["candidate_summary"]["output_budget_violations"] or p["baseline_summary"]["output_budget_violations"]
               or p["candidate_summary"]["failure_rate"] or p["baseline_summary"]["failure_rate"] for p in pairs):
            violations.append("work_or_completion_mismatch")
        comparisons[scenario] = dict(pairs=pairs, medians=medians, criteria_met=not violations, violations=violations,
                                     mean_faster_repeats=sum(p["task_mean_ms_ratio"] < 1 for p in pairs),
                                     final_overtakes=sum(p["mechanism"]["final_overtakes"] for p in pairs),
                                     final_opportunities=sum(p["mechanism"]["final_priority_opportunities"] for p in pairs))
    return comparisons


async def validate(args):
    prior = json.loads(args.frozen_plan.read_text())
    fifo = prior["fifo"]
    final = next(c for c in prior["contenders"]["nearly-finished"] if c["policy"] == "final")
    if fifo["name"] != "fifo-c2" or any(c["concurrency"] != 2 or c["max_active_tasks"] is not None
                                      for c in (fifo, final)):
        raise ValueError("Expected the Phase 1 two-slot frozen settings")
    trace = json.loads(args.audit.read_text())["trace"]["whole_32k_trace"]["recent_tool_gap_s"]
    gaps = 0.05, trace["p50"], trace["p90"]
    scale = 0.025 if args.backend == "mock" else 1.0
    args.out.mkdir(parents=True, exist_ok=False)
    write(args.out / "environment.json", environment(args))
    inputs = {(s, r): workload(s, r, gaps, scale) for s in SCENARIOS for r in range(3)}
    estimates = await populate_long_context(args, list(inputs.values()))
    if estimates:
        write(args.out / "token_preflight" / "predicted_input_plus_budget.json", estimates)
    blocks = [(s, r) for s in SCENARIOS for r in range(3)]
    random.Random("phase1-heldout-order-20261127").shuffle(blocks)
    jobs = [(s, r, cfg) for s, r in blocks
            for cfg in ([fifo, final] if (SCENARIOS.index(s) + r) % 2 == 0 else [final, fifo])]
    spec = dict(frozen_utc=utc(), source_frozen_plan_sha256=digest(prior), slots=2, context_total=4096,
                context_per_slot=2048, tasks_per_case=24, tool_gaps_s=gaps, mock_timing_scale=scale,
                limits=LIMITS, policies=[fifo, final], runs=[(s,r,c["name"]) for s,r,c in jobs],
                manifest_sha256={f"{s}-r{r}": digest(w) for (s,r),w in inputs.items()},
                repeats_use_distinct_seeds=True, note="median of within-seed pairs, three pairs per scenario")
    write(args.out / "frozen_validation.json", spec)
    for (s, r), w in inputs.items():
        write(args.out / "manifests" / f"{s}-r{r}.json", w)
    groups = {}
    for scenario, repeat, cfg in jobs:
        write(args.out / "progress.json", dict(completed_runs=len(groups), scenario=scenario,
                                              repeat=repeat, policy=cfg["name"]))
        run = await condition(args, args.out, inputs[scenario, repeat], cfg, repeat, mock_factory=ProfiledMock)
        if args.backend == "qwen":
            if run["summary"]["monitor_errors"] or not run["summary"]["monitor_samples"]:
                raise RuntimeError(f"Incomplete backend monitoring in {run['run_id']}")
            props_path = args.out / "runs" / run["run_id"] / "server_props.json"
            slots = json.loads(json.loads(props_path.read_text())["slots"]["body"])
            if len(slots) != 2 or any(s["n_ctx"] != 2048 for s in slots):
                raise RuntimeError(f"Unexpected server slots for {run['run_id']}")
            used = [q["token_usage"]["prompt_tokens"] + q["output_budget"]
                    for q in run["raw"]["requests"] if q["status"] == "success"]
            if not used or max(used) > 2048 or (scenario == "near-limit" and min(used) < 1450):
                raise RuntimeError(f"Invalid measured prompt lengths for {run['run_id']}")
        groups[scenario, repeat, cfg["name"]] = run
        results = analyze(groups)
        write(args.out / "comparison.json", results)
    with (args.out / "paired_summary.csv").open("w", newline="") as out:
        rows = [dict(scenario=case, **row["medians"], criteria_met=row["criteria_met"],
                     violations=";".join(row["violations"]), mean_faster_repeats=row["mean_faster_repeats"],
                     final_overtakes=row["final_overtakes"], final_opportunities=row["final_opportunities"])
                for case, row in results.items()]
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write(args.out / "progress.json", dict(completed_runs=len(groups), stage="complete"))
    write(args.out / "completed.json", dict(runs=len(groups), frozen_validation_sha256=digest(spec),
                                            finished_utc=utc()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.set_defaults(slots=2, total_context=4096)
    parser.add_argument("--backend", choices=("mock", "qwen"), default="mock")
    parser.add_argument("--frozen-plan", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--server-bin")
    parser.add_argument("--model")
    parser.add_argument("--port", type=int, default=18084)
    args = parser.parse_args()
    if args.backend == "qwen" and (not args.server_bin or not args.model):
        parser.error("Qwen requires --server-bin and --model")
    asyncio.run(validate(args))


if __name__ == "__main__":
    main()
