"""Paired ready-step evaluation with the original Phase 1 slot and context sizes."""

import argparse
import asyncio
import json
from pathlib import Path
import random
import statistics

from experiments.ready_campaign import digest, utc, write
from experiments.ready_round2 import config, environment, manifest, matched, mechanism, run_one
from workload.benchmarks import percentile


MIXES = {
    "nearly-finished": (2, 2, 3, 3, 3, 3, 1, 1, 3, 3, 1, 1),
    "long-first": (8, 8, 1, 1, 1, 1, 1, 1, 3, 3, 1, 1),
    "tool": (3, 3, 1, 1, 2, 2, 1, 1, 2, 2, 1, 1),
}


def workload(split, scenario, mix, *, second_wave_s=0.0, gap_s=0.0):
    shapes = MIXES[mix]
    work = manifest(split, "burst", count=len(shapes), service_s=1, capacity=1,
                    step_counts=shapes)
    for i, task in enumerate(work["tasks"]):
        task["arrival_s"] = 0.0 if i < 2 else second_wave_s
        task["tool_delay_s"] = gap_s
    return dict(version="ready-phase1-aligned-v1", split=split, scenario=scenario,
                mix=mix, second_wave_s=second_wave_s, simulated_pre_gap_s=gap_s, tasks=work["tasks"])


def paired(run, baseline):
    current, ref = run["summary"], baseline["summary"]
    ratios = {metric + "_ratio": current[metric] / ref[metric]
              for metric in ("task_mean_ms", "task_p50_ms", "task_p95_ms", "throughput_tasks_s")}
    return dict(run_id=run["run_id"], baseline_id=baseline["run_id"], **ratios,
                candidate_summary=current, baseline_summary=ref,
                paired_work=matched(run, baseline), mechanism=mechanism(run))


def measure_service(runs):
    seconds = [req["timing_metadata"]["api_time_ms"] / 1000 for run in runs
               for req in run["raw"]["requests"] if req["status"] == "success"]
    return dict(p50=percentile(seconds, 50), p95=percentile(seconds, 95))


async def experiment(args):
    trace = json.loads(args.audit.read_text())["trace"]["whole_32k_trace"]
    tool_gap = trace["recent_tool_gap_s"]
    gaps = {"tool-phase1-short": 0.05, "tool-trace-p50": tool_gap["p50"], "tool-trace-p90": tool_gap["p90"]}
    args.out.mkdir(parents=True, exist_ok=False)
    write(args.out / "environment.json", environment(args))
    spec = dict(slots=args.slots, context_total=args.total_context,
                context_per_slot=args.total_context // args.slots,
                development_repeats=2, test_repeats=args.repeats,
                fifo_candidates=[1, 2], ranking="completed tasks, realized output budget, then mean latency",
                tools=dict(short_phase1_s=0.05, trace_p50_s=gaps["tool-trace-p50"],
                           trace_p90_s=gaps["tool-trace-p90"], trace_audit_sha256=digest(trace)),
                ordered_test=["nearly-finished", "long-first"], cap_test=list(gaps),
                final_guard="FIFO when the head is already finishing or unknown, plus aging at 2x C-specific S95",
                case_scope="fixed-output synthetic comparison; step gaps simulate only elapsed inter-step delay")
    write(args.out / "spec.json", spec)
    runs = {}

    async def block(stage, conditions):
        jobs = list(conditions)
        random.Random(f"phase1-aligned:{stage}").shuffle(jobs)
        for work, cfg, repeat in jobs:
            write(args.out / "progress.json", dict(stage=stage, completed_runs=len(runs),
                      scenario=work["scenario"], config=cfg["name"], repeat=repeat))
            run = await run_one(args, work, cfg, repeat)
            summary = run["summary"]
            if args.backend == "qwen":
                if summary["monitor_errors"] or not summary["monitor_samples"]:
                    raise RuntimeError(f"Missing monitoring for {run['run_id']}")
                if any(req["token_usage"].get("prompt_tokens", 0) + req["output_budget"]
                       > spec["context_per_slot"] for req in run["raw"]["requests"]):
                    raise RuntimeError(f"At least one prompt plus budget exceeds the slot in {run['run_id']}")
            if not summary["tasks_completed"]:
                raise RuntimeError(f"No tasks completed in {run['run_id']}")
            runs[(work["scenario"], cfg["name"], repeat)] = run

    cal = workload("dev", "calibration", "nearly-finished", second_wave_s=0.05)
    fifo = [config(f"fifo-c{c}", c) for c in spec["fifo_candidates"]]
    await block("calibrate", [(cal, cfg, r) for cfg in fifo for r in range(2)])
    scores = {}
    for cfg in fifo:
        group = [runs["calibration", cfg["name"], r] for r in range(2)]
        scores[cfg["name"]] = dict(service_s=measure_service(group), summaries=[r["summary"] for r in group],
                                  run_ids=[r["run_id"] for r in group])
    def rank(cfg):
        metrics = scores[cfg["name"]]["summaries"]
        return (-sum(m["tasks_completed"] for m in metrics),
                sum(m["output_budget_violations"] for m in metrics),
                statistics.mean(m["task_mean_ms"] for m in metrics))
    selected = min(fifo, key=rank)
    service = scores[selected["name"]]["service_s"]
    c = selected["concurrency"]
    wave_s = max(0.02, min(0.20, 0.15 * service["p50"]))
    final = config("final", c, priority=True, aging=2 * service["p95"]) | {"policy": "final"}
    continuation = config("continuation", c, priority=True)
    capped = config(f"cap-k{c}", c, cap=c)
    workloads = {name: workload("test", name, name, second_wave_s=wave_s) for name in spec["ordered_test"]}
    workloads.update({name: workload("test", name, "tool", gap_s=gap) for name, gap in gaps.items()})
    contenders = ({name: [continuation, final] for name in spec["ordered_test"]} |
                  {name: [capped] for name in spec["cap_test"]})
    frozen = dict(frozen_utc=utc(), scores=scores, fifo=selected, original_c2_reference=c != 2,
                  contenders=contenders, manifest_sha256={name: digest(m) for name, m in workloads.items()},
                  spec_sha256=digest(spec), wave_s=wave_s)
    write(args.out / "frozen_plan.json", frozen)

    comparisons = {}
    for stage, scenarios in (("ordering", spec["ordered_test"]), ("tool_gaps", spec["cap_test"])):
        await block(stage, [(workloads[name], cfg, r) for name in scenarios for r in range(args.repeats)
                            for cfg in [selected, *contenders[name], *([fifo[1]] if c != 2 else [])]])
        for name in scenarios:
            comparisons[name] = {}
            for cfg in contenders[name]:
                pairs = [paired(runs[name, cfg["name"], r], runs[name, selected["name"], r])
                         for r in range(args.repeats)]
                metrics = ("task_mean_ms_ratio", "task_p50_ms_ratio", "task_p95_ms_ratio",
                           "throughput_tasks_s_ratio")
                comparisons[name][cfg["name"]] = dict(pairs=pairs, median_ratios={
                    key: statistics.median(row[key] for row in pairs) for key in metrics})
        write(args.out / "comparison.json", comparisons)
    write(args.out / "progress.json", dict(stage="complete", completed_runs=len(runs)))
    write(args.out / "completed.json", dict(finished_utc=utc(), runs=len(runs),
                                            frozen_plan_sha256=digest(frozen)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.set_defaults(slots=2, total_context=4096)
    parser.add_argument("--backend", choices=("mock", "qwen"), default="mock")
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--server-bin")
    parser.add_argument("--model")
    parser.add_argument("--port", type=int, default=18084)
    parser.add_argument("--repeats", type=int, default=2)
    args = parser.parse_args()
    if args.backend == "qwen" and (not args.server_bin or not args.model):
        parser.error("Qwen requires --server-bin and --model")
    if args.repeats < 2:
        parser.error("Use at least two repetitions for each paired condition")
    asyncio.run(experiment(args))


if __name__ == "__main__":
    main()
