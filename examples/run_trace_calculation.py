import json
from pathlib import Path
import argparse

from measurement.calculate_metrics import load_data, filter_memory_by_time, calculate_failures, calculate_peak_memory, calculate_queueing_time, calculate_task_completion_time, calculate_throughput, calculate_output_length_difference, calculate_prefix_metrics, calculate_context_growth, calculate_prompt_cache_ram, calculate_concurrency_change, calculate_dispatch_reordering, calculate_generation_metrics, calculate_slot_affinity_metrics, calculate_decision_overhead, calculate_output_agreement, calculate_task_slowdown

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    parser.add_argument(
        "--baseline", type=Path,
        help="Run directory of a baseline (e.g. FIFO) on the same trace, for output and fairness checks",
    )
    args = parser.parse_args()
    run_dir = args.run_dir

    results, memory = load_data(run_dir / "results.json", run_dir / "memory.csv")
    filtered_memory = filter_memory_by_time(results, memory)

    metrics = {
        "task_completion_time": calculate_task_completion_time(results),
        "queueing_time": calculate_queueing_time(results),
        "throughput_tasks_per_s": calculate_throughput(results),
        "failures": calculate_failures(results),
        "memory": calculate_peak_memory(filtered_memory),
        "calculate_output_length_difference": calculate_output_length_difference(results),
        "prefix_metrics": calculate_prefix_metrics(results),
        "concurrency_change": calculate_concurrency_change(filtered_memory),
        "prompt_cache_ram": calculate_prompt_cache_ram(memory),
        "dispatch_reordering": calculate_dispatch_reordering(results),
        "generation": calculate_generation_metrics(results),
        "slot_affinity": calculate_slot_affinity_metrics(results),
        "context_growth": calculate_context_growth(results, filtered_memory),
        "decision_overhead": calculate_decision_overhead(results),
    }
    if args.baseline is not None:
        baseline = json.loads((args.baseline / "results.json").read_text(encoding="utf-8"))
        metrics["output_agreement"] = calculate_output_agreement(results, baseline)
        metrics["task_slowdown"] = calculate_task_slowdown(results, baseline)
    output = run_dir / "metrics.json"
    output.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

if __name__ == "__main__":
    main()
