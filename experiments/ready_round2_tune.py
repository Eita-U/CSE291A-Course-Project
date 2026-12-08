"""Staged, paired development selection for the ready-step policy."""

import argparse
import asyncio
import json
import random
import statistics
from pathlib import Path

from experiments.ready_campaign import digest, utc, write
from experiments.ready_round2 import config, environment, manifest, matched, mechanism, run_one
from workload.benchmarks import percentile


SCENARIOS = ("competition", "low", "burst", "long-tools")
LIMITS = dict(throughput_ratio_min=0.95, task_p95_ratio_max=1.10,
              long_slowdown_p95_max=1.25, single_slowdown_p95_max=1.50,
              mean_ratio_max=0.98)


def relative(run, baseline):
    summary, ref = run["summary"], baseline["summary"]
    quality = matched(run, baseline)
    return dict(run_id=run["run_id"], baseline_id=baseline["run_id"],
                scenario=run["scenario"], repeat=run["repeat"],
                mean_ratio=summary["task_mean_ms"] / ref["task_mean_ms"],
                p95_ratio=summary["task_p95_ms"] / ref["task_p95_ms"],
                throughput_ratio=summary["throughput_tasks_s"] / ref["throughput_tasks_s"],
                incomplete_tasks=summary["tasks_offered"] - summary["tasks_completed"],
                max_admission_wait_ms=summary["max_admission_wait_ms"],
                **quality, **mechanism(run))


def rate_candidate(pairs, *, require_activation):
    by_scenario = {}
    for pair in pairs:
        by_scenario.setdefault(pair["scenario"], []).append(pair)
    medians = {}
    violations = []
    for scenario, group in sorted(by_scenario.items()):
        metrics = {}
        for metric in ("mean_ratio", "p95_ratio", "throughput_ratio",
                       "long_task_slowdown_p95", "single_step_slowdown_p95"):
            values = [pair[metric] for pair in group if pair[metric] is not None]
            metrics[metric] = statistics.median(values) if values else None
        medians[scenario] = metrics
        for metric, bound in (("p95_ratio", "task_p95_ratio_max"),
                              ("long_task_slowdown_p95", "long_slowdown_p95_max"),
                              ("single_step_slowdown_p95", "single_slowdown_p95_max")):
            if metrics[metric] is not None and metrics[metric] > LIMITS[bound]:
                violations.append(f"{scenario}:{metric}")
        if metrics["throughput_ratio"] < LIMITS["throughput_ratio_min"]:
            violations.append(f"{scenario}:throughput_ratio")
    if any(pair["incomplete_tasks"] for pair in pairs):
        violations.append("incomplete_tasks")
    if any(pair["quality_regressions"] for pair in pairs):
        violations.append("quality_regressions")
    if any(not (pair["same_request_inputs"] and pair["same_output_budget_realized"]) for pair in pairs):
        violations.append("workload_changed")
    if require_activation == "ordering" and not any(pair["overtakes"] for pair in pairs):
        violations.append("no_overtakes")
    if require_activation == "cap" and not any(pair["blocked_admissions"] for pair in pairs):
        violations.append("no_blocked_admissions")
    mean_ratio = statistics.mean(metric["mean_ratio"] for metric in medians.values())
    return dict(pairs=pairs, scenario_medians=medians, mean_ratio=mean_ratio,
                violations=violations, selectable=not violations and mean_ratio <= LIMITS["mean_ratio_max"])


async def tune(args):
    calibration = json.loads(args.calibration.read_text())
    if calibration["backend"] != args.backend or not all(calibration["gates"].values()):
        raise ValueError("A passing pilot with the same backend is needed")
    args.out.mkdir(parents=True, exist_ok=False)
    env = environment(args)
    write(args.out / "environment.json", env)
    profile_s50 = calibration["service_p50_s"]
    capacity = calibration["burst_capacity_proxy_tasks_s"]
    workloads = {scenario: manifest("dev", scenario, count=args.tasks, service_s=profile_s50,
                                   capacity=capacity) for scenario in SCENARIOS}
    workload_hashes = {name: digest(w) for name, w in workloads.items()}
    repeats = range(args.repeats)
    basis = dict(stage="baseline", status="running", completed_runs=0)
    write(args.out / "progress.json", basis)
    spec = dict(created_utc=utc(), calibration_sha256=digest(calibration),
                repeats=args.repeats, tasks_per_workload=args.tasks, workload_sha256=workload_hashes,
                fifo_concurrency=[1, 2, 4], fifo_scenarios=["competition", "burst"],
                order_screen="competition", order_confirmation="low", max_order_confirmations=2,
                order_candidates=["continuation", "burst-b1", "burst-b3", "aging-1s95", "aging-4s95"],
                cap_multipliers=[1, 2, 4], cap_scenarios=["burst", "long-tools"],
                primary="equal-weight scenario mean-latency ratios; each is the median of paired runs",
                baseline_primary="complete tasks and preserve arithmetic quality, then minimize equally weighted mean latency ratios",
                limits=LIMITS, tool_gap_s=5 * profile_s50, provisional_burst_rate=capacity,
                joint_confirmation="evaluate the selected ordering and cap together if both separately pass")
    write(args.out / "selection_spec.json", spec)
    runs = {}

    async def block(stage, scenarios, configs):
        jobs = [(scenario, cfg, repeat) for scenario in scenarios for repeat in repeats for cfg in configs]
        random.Random(f"ready-r2-tune:{stage}").shuffle(jobs)
        for scenario, cfg, repeat in jobs:
            key = scenario, cfg["name"], repeat
            if key in runs:
                continue
            write(args.out / "progress.json", dict(stage=stage, status="running", completed_runs=len(runs),
                                                   next_run=dict(scenario=scenario, config=cfg, repeat=repeat)))
            run = await run_one(args, workloads[scenario], cfg, repeat)
            if not run["summary"]["tasks_completed"]:
                raise RuntimeError(f"No tasks completed in {run['run_id']}")
            if args.backend == "qwen" and (not run["summary"]["monitor_samples"]
                    or run["summary"]["monitor_errors"]):
                raise RuntimeError(f"Incomplete backend monitoring in {run['run_id']}")
            runs[key] = run

    def pairs(candidate, reference, scenarios):
        return [relative(runs[scenario, candidate["name"], repeat],
                         runs[scenario, reference["name"], repeat])
                for scenario in scenarios for repeat in repeats]

    fifo = [config(f"fifo-c{c}", c) for c in spec["fifo_concurrency"]]
    await block("baseline", spec["fifo_scenarios"], fifo)
    baseline_scores = {}
    for candidate in fifo:
        key = candidate["name"]
        group = [runs[scenario, key, rep]["summary"] for scenario in spec["fifo_scenarios"] for rep in repeats]
        comparisons = pairs(candidate, fifo[0], spec["fifo_scenarios"])
        score = (-sum(row["tasks_completed"] for row in group),
                 -sum(row["quality_tasks"] for row in group),
                 statistics.mean(pair["mean_ratio"] for pair in comparisons))
        baseline_scores[key] = dict(score=score, paired=comparisons)
    baseline = min(fifo, key=lambda candidate: baseline_scores[candidate["name"]]["score"])
    c = baseline["concurrency"]
    service = [req["timing_metadata"]["api_time_ms"] / 1000
               for scenario in spec["fifo_scenarios"] for repeat in repeats
               for req in runs[scenario, baseline["name"], repeat]["raw"]["requests"]
               if req["status"] == "success"]
    s95 = percentile(service, 95)
    write(args.out / "baseline_selection.json",
          dict(config=baseline, scores=baseline_scores, selected_service_p95_s=s95))
    order = [config("continuation", c, priority=True),
             config("burst-b1", c, priority=True, burst=1),
             config("burst-b3", c, priority=True, burst=3),
             config("aging-1s95", c, priority=True, aging=s95),
             config("aging-4s95", c, priority=True, aging=4 * s95)]
    competition = [spec["order_screen"]]
    await block("order_screen", competition, order)
    screen = {candidate["name"]: rate_candidate(pairs(candidate, baseline, competition),
                                               require_activation="ordering") for candidate in order}
    finalists = sorted((cfg for cfg in order if screen[cfg["name"]]["selectable"]),
                       key=lambda cfg: screen[cfg["name"]]["mean_ratio"])[:spec["max_order_confirmations"]]
    write(args.out / "order_screen.json", dict(candidates=order, screen=screen, finalists=finalists))
    await block("low_baseline", [spec["order_confirmation"]], [baseline])
    if finalists:
        await block("order_confirmation", [spec["order_confirmation"]], finalists)
    order_scores = {cfg["name"]: rate_candidate(pairs(cfg, baseline, ["competition", "low"]),
                                               require_activation="ordering") for cfg in finalists}
    best_order = min((cfg for cfg in finalists if order_scores[cfg["name"]]["selectable"]),
                     key=lambda cfg: order_scores[cfg["name"]]["mean_ratio"], default=baseline)
    write(args.out / "order_selection.json", dict(config=best_order, confirmation=order_scores))

    cap = [config(f"cap-k{k*c}", c, cap=k*c) for k in spec["cap_multipliers"]]
    await block("cap_burst", ["burst"], cap)
    write(args.out / "cap_burst_screen.json", {cfg["name"]: rate_candidate(pairs(cfg, baseline, ["burst"]),
                                                    require_activation="cap") for cfg in cap})
    await block("cap_tools", ["long-tools"], [baseline, *cap])
    cap_scores = {cfg["name"]: rate_candidate(pairs(cfg, baseline, spec["cap_scenarios"]),
                                             require_activation="cap") for cfg in cap}
    best_cap = min((cfg for cfg in cap if cap_scores[cfg["name"]]["selectable"]),
                   key=lambda cfg: cap_scores[cfg["name"]]["mean_ratio"], default=baseline)
    write(args.out / "cap_selection.json", dict(config=best_cap, candidates=cap_scores))
    joint_result = None
    if best_order != baseline and best_cap != baseline:
        combo = best_order | {"name": "ready-release", "max_active_tasks": best_cap["max_active_tasks"]}
        await block("joint_confirmation", SCENARIOS, [combo])
        joint_result = rate_candidate(pairs(combo, baseline, SCENARIOS), require_activation="ordering")
        if not any(pair["blocked_admissions"] for pair in joint_result["pairs"]):
            joint_result["selectable"] = False
            joint_result["violations"].append("no_blocked_admissions")
        write(args.out / "joint_confirmation.json", joint_result)

    freeze = dict(frozen_utc=utc(), fifo=baseline, ordering=best_order, controlled_release=best_cap,
                  combined_policy_passed=joint_result["selectable"] if joint_result else None,
                  selection_spec_sha256=digest(spec), source_sha256=env["source_sha256"],
                  development_manifest_sha256=workload_hashes,
                  development_run_ids=sorted(run["run_id"] for run in runs.values()))
    write(args.out / "frozen_selection.json", freeze)
    write(args.out / "progress.json", dict(stage="complete", status="completed", completed_runs=len(runs)))
    write(args.out / "completed.json", dict(finished_utc=utc(), frozen_selection_sha256=digest(freeze)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("mock", "qwen"), default="mock")
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--server-bin")
    parser.add_argument("--model")
    parser.add_argument("--port", type=int, default=18083)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--tasks", type=int, default=24)
    args = parser.parse_args()
    if args.backend == "qwen" and (not args.server_bin or not args.model):
        parser.error("Qwen requires --server-bin and --model")
    if args.tasks < 20 or args.repeats < 2:
        parser.error("Use at least 20 tasks and 2 repetitions per development condition")
    asyncio.run(tune(args))


if __name__ == "__main__":
    main()
