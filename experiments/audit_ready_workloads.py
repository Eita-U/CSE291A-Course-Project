"""Audit scheduling manifests and aggregate a processed trace without prompt text."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path

from experiments.ready_campaign import write
from workload.benchmarks import percentile


def distribution(values):
    return {key: percentile(values, p) for key, p in
            (("min", 0), ("p25", 25), ("p50", 50), ("p75", 75), ("p90", 90), ("p95", 95), ("max", 100))}


def audit_manifest(path):
    work = json.loads(path.read_text())
    tasks = work["tasks"]
    steps = [request for task in tasks for request in task["requests"]]
    arrivals = [task["arrival_s"] for task in tasks]
    gaps = [task["tool_delay_s"] for task in tasks for _ in task["requests"][1:]]
    return dict(split=work["split"], scenario=work["scenario"], tasks=len(tasks), requests=len(steps),
                step_counts=dict(Counter(len(t["requests"]) for t in tasks)),
                arrival_end_s=max(arrivals), initial_arrivals=arrivals.count(min(arrivals)),
                simulated_gap_counts=dict(Counter(gaps)),
                output_budget_counts=dict(Counter(r["generation_settings"]["max_tokens"] for r in steps)),
                input_words=distribution([len(r["prompt"].split()) for r in steps]),
                scripted_prompts=all("prompt" in r and "messages" not in r for r in steps),
                cache_prompt_counts=dict(Counter(str(r["generation_settings"].get("cache_prompt")) for r in steps)))


def audit_trace(path):
    import pyarrow.parquet as pq
    grouped = {}
    parquet = pq.ParquetFile(path)
    columns = ["session_id", "step", "pre_gap", "input_tokens", "output_length", "input.list.element.role"]
    for batch in parquet.iter_batches(batch_size=512, columns=columns):
        for row in batch.to_pylist():
            grouped.setdefault(row["session_id"], []).append(row)

    def characterize(groups):
        followups, tool_recent, other, input_totals = [], [], [], []
        tool_sessions, steps_from_tool, gap_invalid = 0, 0, 0
        for rows in groups:
            rows = sorted(rows, key=lambda row: row["step"])
            previous_roles = []
            used_tool = False
            for index, row in enumerate(rows):
                roles = [message["role"] for message in row["input"]]
                used_tool |= "tool" in roles
                input_totals.append(row["input_tokens"] + row["output_length"])
                if index:
                    # A contiguous tool result at the end of the newly supplied
                    # history is evidence of a preceding tool turn. The gap can
                    # include any processing between requests.
                    prior = roles[len(previous_roles):] if roles[:len(previous_roles)] == previous_roles else roles[-1:]
                    after_tool = bool(prior and prior[-1] == "tool")
                    steps_from_tool += after_tool
                    gap = row["pre_gap"]
                    if gap is None or not math.isfinite(gap) or gap < 0:
                        gap_invalid += 1
                    else:
                        followups.append(gap)
                        (tool_recent if after_tool else other).append(gap)
                previous_roles = roles
            tool_sessions += used_tool
        return dict(sessions=len(groups), rows=sum(map(len, groups)),
                    steps_per_session=distribution([len(rows) for rows in groups]),
                    sessions_with_tool_history=tool_sessions,
                    followup_steps=len(followups), invalid_gaps=gap_invalid, recent_tool_followups=steps_from_tool,
                    positive_gap_count=sum(value > 0 for value in followups),
                    gap_s=distribution(followups), recent_tool_gap_s=distribution(tool_recent),
                    other_followup_gap_s=distribution(other), input_plus_output_tokens=distribution(input_totals))

    sessions = list(grouped.values())
    def fits(rows, cap):
        return all(r["input_tokens"] + r["output_length"] <= cap for r in rows)
    return dict(parquet_bytes=path.stat().st_size, total_rows=parquet.metadata.num_rows,
                trace_grouping="whole sessions; first request excluded from gap distributions",
                tool_marker="latest message in newly supplied history has role=tool",
                whole_32k_trace=characterize(sessions),
                estimated_fit_2048=characterize([rows for rows in sessions if fits(rows, 2048)]),
                estimated_fit_1900_with_margin=characterize([rows for rows in sessions if fits(rows, 1900)]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path)
    parser.add_argument("--manifests", type=Path, action="append", default=[])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    audited = {str(folder): {path.stem: audit_manifest(path) for path in sorted(folder.glob("*.json"))}
               for folder in args.manifests}
    output = {"manifests": audited}
    if args.trace:
        output["trace"] = audit_trace(args.trace)
    write(args.out, output)


if __name__ == "__main__":
    main()
