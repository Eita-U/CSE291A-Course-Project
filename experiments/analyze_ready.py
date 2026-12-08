"""Human-readable analysis of a sealed ready-step campaign; no model calls."""

import argparse
import json
import statistics
from collections import Counter
from datetime import datetime
from pathlib import Path


def analyze(root):
    root = Path(root)
    summary = json.loads((root / "summary.json").read_text())
    frozen = json.loads((root / "frozen_selection.json").read_text())
    plan = json.loads((root / "plan.json").read_text())
    runs = [json.loads(p.read_text()) for p in (root / "runs").glob("*/run.json")]
    tests = [r for r in runs if r["split"] == "test"]
    expected = len(plan["test_scenarios"]) * 4 * plan["test_repeats"]
    quality_comparisons = []
    quality_outcomes = []
    paired = []
    diagnostics = []
    for run in tests:
        reference = next((r for r in tests if r["scenario"] == run["scenario"]
                          and r["repeat"] == run["repeat"] and r["config"]["name"] == "fifo_tuned"), None)
        if not reference or run.get("run_status") != "completed":
            continue
        pending = []
        overtakes = 0
        for event in run["raw"]["events"]:
            if event["event"] == "step_ready":
                pending.append(event["request_id"])
            elif event["event"] == "dispatch":
                overtakes += pending.index(event["request_id"]) > 0
                pending.remove(event["request_id"])
        diagnostics.append(dict(run_id=run["run_id"], scenario=run["scenario"],
                                policy=run["config"]["name"],
                                queue_overtakes=overtakes,
                                dispatch_reasons=dict(Counter(e["reason"] for e in run["raw"]["events"]
                                                              if e["event"] == "dispatch")),
                                tasks_waiting_over_1ms=sum(t["admission_wait_ms"] > 1 for t in run["raw"]["tasks"])))
        quality_comparisons.append(run["summary"]["quality_tasks"] == reference["summary"]["quality_tasks"])
        reference_quality = {r["request_id"]: r["quality_pass"] for r in reference["raw"]["requests"]}
        quality_outcomes.append({r["request_id"]: r["quality_pass"] for r in run["raw"]["requests"]}
                                == reference_quality)
        if run["config"]["name"] == "ready_release":
            paired.append(dict(scenario=run["scenario"], repeat=run["repeat"],
                               p50_change_pct=100 * (run["summary"]["task_p50_ms"] / reference["summary"]["task_p50_ms"] - 1),
                               p95_change_pct=100 * (run["summary"]["task_p95_ms"] / reference["summary"]["task_p95_ms"] - 1),
                               throughput_change_pct=100 * (run["summary"]["throughput_tasks_s"] / reference["summary"]["throughput_tasks_s"] - 1)))
    checks = dict(expected_test_runs=expected, observed_test_runs=len(tests),
                  complete_schedule=len(tests) == expected and (root / "completed.json").exists(),
                  no_run_errors=not summary["run_errors"],
                  all_offered_tasks_completed=all(r.get("summary", {}).get("tasks_completed") ==
                                                  r.get("summary", {}).get("tasks_offered", -1) for r in tests),
                  fixed_output_budgets=all(r.get("summary", {}).get("output_budget_violations", -1) == 0 for r in tests),
                  matched_work=all(r["matched_inputs_outputs_to_tuned_fifo"] for r in summary["test_results"]),
                  matched_arithmetic_task_quality=bool(quality_comparisons) and all(quality_comparisons),
                  matched_per_request_quality_outcomes=bool(quality_outcomes) and all(quality_outcomes),
                  frozen_before_test=bool(tests) and datetime.fromisoformat(frozen["frozen_utc"]) <
                  min(datetime.fromisoformat(r["started_utc"]) for r in tests),
                  telemetry_present=all(r.get("summary", {}).get("monitor_samples", 0) > 0 for r in tests)
                  if json.loads((root / "environment.json").read_text())["backend"] == "qwen" else None)
    report = ["READY-STEP PRIORITIZATION AND CONTROLLED RELEASE: CONTROLLED SYNTHETIC STUDY", "",
              "This study uses a real model when environment.backend=qwen. It is not realistic trace replay.",
              "Dev/test IDs and content seeds are disjoint. Selection uses development runs only.",
              "Fixed model, precision, 4 backend slots and 16384 total context tokens; fresh server per condition.",
              "Cache_prompt=False, ignore_eos=True, identical prompts and fixed output token budgets across policies.",
              "Task latency includes task admission and scheduled-arrival lag; p50/p95 cover successful tasks.",
              "Quality is a programmatic arithmetic-answer check, not a general agent-quality evaluation.",
              "Memory is sampled; a fixed allocated KV pool may produce unchanged peak VRAM.",
              "Client CPU includes transport/monitoring; selection_ms is only queue selection cost.", "",
              "FROZEN SELECTION", json.dumps(frozen, indent=2), "", "VALIDATION", json.dumps(checks, indent=2), "",
              "TEST RESULTS (median across repetitions; per_run.csv retains variability)",
              "scenario | policy | tasks | quality tasks | p50 s | p95 s | tasks/s | GPU MiB | KV ratio"]
    for row in sorted(summary["test_results"], key=lambda r: (r["scenario"], r["policy"])):
        gpu = row.get("peak_gpu_memory_mib_median")
        kv = row.get("peak_kv_ratio_median")
        report.append(f"{row['scenario']} | {row['policy']} | {row['tasks_completed_median']:g} | "
                      f"{row['quality_tasks_median']:g} | {row['task_p50_ms_median']/1000:.3f} | "
                      f"{row['task_p95_ms_median']/1000:.3f} | {row['throughput_tasks_s_median']:.3f} | {gpu} | {kv}")
    report.extend(["", "PAIRED READY_RELEASE CHANGES VS TUNED FIFO (negative latency is better)"])
    for scenario in plan["test_scenarios"]:
        comparisons = [r for r in paired if r["scenario"] == scenario]
        if comparisons:
            report.append(scenario)
            for key in ("p50_change_pct", "p95_change_pct", "throughput_change_pct"):
                vals = [r[key] for r in comparisons]
                report.append(f"  {key}: median {statistics.median(vals):+.2f}%, range [{min(vals):+.2f}%, {max(vals):+.2f}%]")
    report.extend(["", "LIMITS",
                   "Three repeats estimate variability, not a precise confidence interval. Only 12 tasks per workload.",
                   "Fixed-length output is an experimental control and is not normal EOS-driven generation.",
                   "No tuned cache policy comparison is claimed: the mechanism does not manage caches.",
                   "Long-task latency ratios and worst admission waits are in test_summary.csv; improvements in median may harm tails.",
                   "No claim of GPU-memory savings, arbitrary workload generalization, or hard starvation freedom follows from this study."])
    selected_diagnostics = [d for d in diagnostics if d["policy"] == "ready_release"]
    total_overtakes = sum(d["queue_overtakes"] for d in selected_diagnostics)
    report.extend(["", "MECHANISM ACTIVATION",
                   f"Ready/release dispatches that bypassed an earlier ready request: {total_overtakes}.",
                   f"Tasks with >1 ms task-admission wait: {sum(d['tasks_waiting_over_1ms'] for d in selected_diagnostics)}.",
                   "A continuation selection reason alone does not prove that priority changed FIFO order."])
    if selected_diagnostics and total_overtakes == 0:
        report.append("No ready-queue reordering occurred in the selected policy's test runs. These runs do not establish a benefit from prioritization.")
    (root / "analysis.txt").write_text("\n".join(report) + "\n")
    (root / "validation.json").write_text(json.dumps(checks, indent=2) + "\n")
    (root / "mechanism_diagnostics.json").write_text(json.dumps(diagnostics, indent=2) + "\n")
    return checks


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    print(json.dumps(analyze(parser.parse_args().out), indent=2))
