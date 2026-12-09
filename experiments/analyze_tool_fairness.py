"""Verify the measured blocks against their frozen design and export a compact summary."""

import argparse
import csv
import json
import statistics
from collections import Counter
from datetime import datetime
from pathlib import Path

from experiments.ready_campaign import digest, write
from experiments.ready_tool_fairness import aggregate, compare, inspect_run, ranking


def read(path):
    return json.loads(path.read_text())


def idle_with_backlog(raw):
    """Integral of unused scheduler workers while K is full and admission is backlogged."""
    cap = raw["config"]["max_active_tasks"]
    if cap is None:
        return 0.0
    in_flight = set()
    events = raw["events"]
    total = 0.0
    for index, event in enumerate(events):
        if event["event"] == "dispatch":
            in_flight.add(event["request_id"])
        if event["event"] == "step_finished":
            in_flight.remove(event["request_id"])
        if index + 1 < len(events) and event["waiting_tasks"] and event["active_tasks"] >= cap:
            gap = events[index+1]["monotonic_s"] - event["monotonic_s"]
            total += gap * (raw["config"]["concurrency"] - len(in_flight))
    assert not in_flight
    return total


def analyze(root):
    design, selection = read(root/"design.json"), read(root/"selection.json")
    chosen = selection["winner"]
    frozen_time = datetime.fromisoformat(selection["frozen"])
    assert read(root/"completed.json")["selected"] == chosen
    assert all(set(design["seeds"][a]).isdisjoint(design["seeds"][b])
               for a, b in (("dev", "heldout"), ("dev", "slow"), ("heldout", "slow")))
    assert set(design["manifests"]) == {path.stem for path in (root/"manifests").glob("*.json")}
    dev = read(root/"dev-aging/comparison.json")
    fallback_needed = all(any(row["violations"] for row in dev[name].values()) for name in ("age-0.5", "age-1.0"))
    assert fallback_needed == (root/"dev-skips").exists()
    if fallback_needed:
        dev.update(read(root/"dev-skips/comparison.json"))
    scores = ranking(dev)
    assert digest(scores) == digest(selection["ranking"]) and scores[0]["name"] == chosen["name"]
    stages = ["dev-aging"] + (["dev-skips"] if fallback_needed else []) + ["heldout", "slow-tools"]
    rows, totals, resources = [], Counter(), []
    for stage in stages:
        path = root/stage
        split = "dev" if stage.startswith("dev") else "slow" if stage == "slow-tools" else "heldout"
        reference = chosen["name"] if split == "slow" else "fifo-c2"
        order = read(path/"order.json")
        assert sorted((case,seed) for case,seed,_ in order) == sorted(
            (case,seed) for case in design["cases"][split] for seed in design["seeds"][split])
        saved = read(path/"comparison.json")
        pairs_by_arm = {}
        expected_dirs = set()
        for case, seed, cfgs in order:
            work = read(root/"manifests"/f"{split}-{case}-{seed}.json")
            assert digest(work) == design["manifests"][f"{split}-{case}-{seed}"]
            arms = {}
            for cfg in cfgs:
                name = cfg["name"]
                folder = path/"runs"/f"{case}-{seed}-{name}"
                expected_dirs.add(folder.name)
                raw = read(folder/"raw.json")
                assert raw["config"] == cfg
                assert [s["n_ctx"] for s in json.loads(read(folder/"server_props.json")["slots"]["body"])] == [2048, 2048]
                assert raw["samples"] and inspect_run(work, raw)["summary"] == read(folder/"summary.json")
                times = [r["response"]["timing_metadata"] for t in raw["tasks"] for r in t["requests"]]
                if split != "dev":
                    assert all(datetime.fromisoformat(t["queue_entry_time"]) >= frozen_time for t in times)
                else:
                    assert all(datetime.fromisoformat(t["execution_finish_time"]) <= frozen_time for t in times)
                totals["runs"] += 1
                data = read(folder/"summary.json")
                for k in ("tasks", "completed", "quality", "requests", "successful_requests", "timeouts", "tools"):
                    totals[k] += data[k]
                resources.append(data["peak_gpu_mib"])
                arms[name] = raw
            for name, raw in arms.items():
                if name == reference:
                    continue
                row = compare(work, arms[reference], raw) | {"seed":seed}
                paired_rows = saved[name][case]["pairs"]
                assert next(p for p in paired_rows if p["seed"] == seed) == row
                pairs_by_arm.setdefault((name,case,reference), []).append((row,idle_with_backlog(raw)))
            if split == "heldout" and chosen["name"] != "final":
                winner = arms[chosen["name"]]
                direct = compare(work, arms["final"], winner) | {"seed": seed}
                key = (chosen["name"], case, "final")
                pairs_by_arm.setdefault(key, []).append((direct, idle_with_backlog(winner)))
        assert expected_dirs == {p.name for p in (path/"runs").iterdir()}
        for (name, case, ref), measurements in pairs_by_arm.items():
            pairs = [p for p,_ in measurements]
            group = aggregate(pairs, case)
            if ref == reference:
                assert group == saved[name][case]
            ratios = group["ratios"]
            median = statistics.median
            rows.append(dict(stage=stage, case=case, candidate=name, reference=ref, **ratios,
                             opportunities=sum(p["final"]["final_priority_opportunities"] for p in pairs),
                             overtakes=sum(p["final"]["final_overtakes"] for p in pairs),
                             aged=sum(p["final"]["aged"] for p in pairs),
                             skip_guard=sum(p["final"]["skip_limit_dispatches"] for p in pairs),
                             max_skips=max(p["final"]["max_head_skips_observed"] for p in pairs),
                             admission_blocked=sum(p["final"]["blocked_admissions"] for p in pairs),
                             idle_backlog_slot_s=median(value for _,value in measurements),
                             quality_lost=sum(p["quality_losses"] for p in pairs),
                             quality_gained=sum(p["quality_gains"] for p in pairs),
                             errors=sum(p["final"]["tasks"]-p["final"]["completed"] for p in pairs),
                             input_differences=sum(p["input_differences"] for p in pairs),
                             unequal_output_lengths=sum(p["output_length_mismatches"] for p in pairs),
                             numeric_reference=sum(p["fifo"]["quality"] for p in pairs),
                             numeric_candidate=sum(p["final"]["quality"] for p in pairs),
                             exact_reference=sum(p["fifo"]["exact_answers"] for p in pairs),
                             exact_candidate=sum(p["final"]["exact_answers"] for p in pairs),
                             decision_p95_ms=median(p["final"]["decision_p95_ms"] for p in pairs),
                             reference_mean_ms=median(p["fifo"]["mean_ms"] for p in pairs),
                             candidate_mean_ms=median(p["final"]["mean_ms"] for p in pairs),
                             tool_p50_ms=median(p["final"]["tool_p50_ms"] for p in pairs),
                             mean_faster_seeds=sum(p["ratios"]["mean_ms"] < 1 for p in pairs),
                             violations=",".join(group.get("violations", [])) if ref == reference else ""))
    with (root/"summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    write(root/"integrity.json", dict(totals=totals, winner=chosen, peak_gpu_mib=[min(resources), max(resources)],
                                      heldout_after_freeze=True, verified_rows=len(rows)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("measurements", type=Path)
    analyze(parser.parse_args().measurements)
