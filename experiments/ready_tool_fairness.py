"""Develop and freeze a fair final-step policy, then run independent Qwen trials."""

import argparse
import asyncio
import json
import random
import statistics
from collections import Counter
from pathlib import Path

from experiments.audit_ready_tool_trials import canonical_query
from experiments.ready_campaign import digest, utc, write
from experiments.ready_round2 import environment, mechanism
from experiments.ready_tool_trials import paired, summary, trial, workload

SEEDS = {"dev": (612011, 612012, 612013), "heldout": (612021, 612022, 612023),
         "slow": (612031, 612032, 612033)}
CASES = {"dev": ("sustained", "burst"), "heldout": ("sustained", "burst", "low"),
         "slow": ("local", "typical", "tail")}
GAPS = {"local": 0.0, "typical": 0.71605, "tail": 4.0566}
LIMITS = dict(contended_mean=0.98, low_mean=1.05, overall_p95=1.10,
              two_tool_slowdown_p95=1.25, single_slowdown_p95=1.50, throughput_min=0.95,
              output_tokens_min=0.99)


def make_work(split, case, seed):
    work = workload("burst" if split == "slow" else case, seed)
    for task in work["tasks"]:
        task["direct_prompt"] = (f"The verification number is {task['direct']}. "
                                 "Copy the four decimal digits. Answer with digits only.")
        task["tool_delay_s"] = GAPS.get(case, 0)
    return work | dict(split=split, case=case, version="ready-tool-fairness-v1")


def inspect_run(work, raw):
    specs = {t["id"]: t for t in work["tasks"]}
    tasks = {t["task_id"]: t for t in raw["tasks"]}
    assert raw["manifest_sha256"] == digest(work) and tasks.keys() == specs.keys()
    assert len(tasks) == len(raw["tasks"]) == 18
    requests, lengths = {}, {}
    for tid, task in tasks.items():
        spec = specs[tid]
        assert abs(task["target_s"] - raw["origin"] - spec["arrival_s"]) < 1e-8
        expected = [spec["fixture"][k] for k in spec["keys"]] or [spec["direct"]]
        assert task["expected"] == expected
        for i, call in enumerate(task["calls"]):
            assert call["arguments"] == {"color": spec["keys"][i]} and call["code"] == expected[i]
            assert call["end_s"] >= call["read_done_s"] >= call["start_s"]
            assert call["end_s"] - call["read_done_s"] + 0.00001 >= spec["tool_delay_s"]
        for i, req in enumerate(task["requests"]):
            query, response = req["query"], req["response"]
            rid = response["request_id"]
            assert rid == query["request_id"] and rid not in requests
            assert query["step_id"] == i and query["task_id"] == tid
            if i:
                call = task["calls"][i-1]
                previous = json.loads(task["requests"][i-1]["response"]["response"])["message"]["tool_calls"]
                tool = query["messages"][-2]
                assert previous == query["messages"][-3]["tool_calls"]
                assert len(previous) == 1 and previous[0]["id"] == tool["tool_call_id"] == call["call_id"]
                assert json.loads(tool["content"]) == {"code": call["code"]}
                assert call["end_s"] <= req["submitted_s"]
            requests[rid] = digest(canonical_query(query))
            if response["status"] == "success":
                usage = response["token_usage"]
                budget = query["generation_settings"]["max_tokens"]
                assert usage["prompt_tokens"] + budget <= 2048 and usage["completion_tokens"] <= budget
                lengths[rid] = usage["completion_tokens"]
    cfg = raw["config"]
    events = raw["events"]
    skips = Counter(e["fifo_head_request_id"] for e in events if e.get("final_priority_overtake"))
    max_skips = max(skips.values(), default=0)
    if cfg.get("max_head_skips"):
        assert max_skips <= cfg["max_head_skips"]
    if cfg["policy"] == "final":
        ready = {e["request_id"]: e for e in events if e["event"] == "step_ready"}
        dispatch = {e["request_id"]: e for e in events if e["event"] == "dispatch"}
        assert ready.keys() == dispatch.keys() == requests.keys()
        for t in tasks.values():
            for i, req in enumerate(t["requests"]):
                rid = req["query"]["request_id"]
                assert req["submitted_s"] <= ready[rid]["monotonic_s"] <= dispatch[rid]["monotonic_s"]
                assert dispatch[rid]["final_step"] == (i == t["n_tools"])
    stats = summary(raw) | mechanism({"config": cfg, "raw": raw})
    stats.update(max_head_skips_observed=max_skips, skip_limit_dispatches=sum(
        e.get("reason") == "head_skip_limit" for e in events))
    return dict(inputs=requests, lengths=lengths, summary=stats)


def compare(work, fifo, candidate):
    baseline, opt = (inspect_run(work, raw) for raw in (fifo, candidate))
    row = paired(fifo, candidate)
    row.update(fifo=baseline["summary"], final=opt["summary"],
               input_differences=sum(baseline["inputs"].get(k) != opt["inputs"].get(k)
                                     for k in baseline["inputs"].keys() | opt["inputs"].keys()))
    tasks = {t["task_id"]: t for t in fifo["tasks"]}
    row["quality_losses"] = sum(tasks[t["task_id"]]["quality"] and not t["quality"] for t in candidate["tasks"])
    row["quality_gains"] = sum(t["quality"] and not tasks[t["task_id"]]["quality"] for t in candidate["tasks"])
    for key, raw in (("fifo", fifo), ("final", candidate)):
        row[key]["exact_answers"] = sum(t.get("answer", "").split() == list(map(str, t["expected"]))
                                        for t in raw["tasks"])
    return row


def aggregate(pairs, case):
    median = statistics.median
    ratios = {k: median(p["ratios"][k] for p in pairs) for k in pairs[0]["ratios"]}
    ratios.update({k: median(p[k] for p in pairs) for k in ("single_slowdown_p95", "two_tool_slowdown_p95")})
    ratios["output_tokens"] = sum(p["final"]["tokens"] for p in pairs) / sum(p["fifo"]["tokens"] for p in pairs)
    failures = []
    for key, limit in (("mean_ms", LIMITS["low_mean" if case == "low" else "contended_mean"]),
                       ("p95_ms", LIMITS["overall_p95"]),
                       ("single_slowdown_p95", LIMITS["single_slowdown_p95"]),
                       ("two_tool_slowdown_p95", LIMITS["two_tool_slowdown_p95"])):
        if ratios[key] > limit:
            failures.append(key)
    for key, limit in (("throughput", LIMITS["throughput_min"]), ("output_tokens", LIMITS["output_tokens_min"])):
        if ratios[key] < limit:
            failures.append(key)
    if any(p["input_differences"] or p["quality_losses"] for p in pairs):
        failures.append("paired_work_or_quality")
    if any(arm["completed"] != arm["tasks"] or arm["tools"] != arm["planned_tools"]
           or arm["successful_requests"] != arm["planned_requests"] for p in pairs for arm in (p["fifo"], p["final"])):
        failures.append("completion")
    if case in GAPS:
        return dict(ratios=ratios, pairs=pairs, reference="uncapped selected policy", descriptive=True)
    return dict(ratios=ratios, violations=failures, pairs=pairs)


def block_order(stage, cases, seeds, configs):
    blocks = [(case, seed) for case in cases for seed in seeds]
    rng = random.Random(f"tool-fairness/{stage}")
    rng.shuffle(blocks)
    arms = list(configs)
    rng.shuffle(arms)
    order = []
    for case, seed in blocks:
        offset = (cases.index(case) + seeds.index(seed)) % len(arms)
        order.append((case, seed, arms[offset:] + arms[:offset]))
    return order


async def evaluate(args, stage, split, configs, manifests):
    blocks = block_order(stage, CASES[split], SEEDS[split], configs)
    folder = args.out / stage
    write(folder / "order.json", blocks)
    records = {cfg["name"]: {case: [] for case in CASES[split]} for cfg in configs[1:]}
    for case, seed, ordered in blocks:
        work = manifests[split, case, seed]
        raw = {}
        for cfg in ordered:
            path = folder / "runs" / f"{case}-{seed}-{cfg['name']}"
            body = await trial(args, path, work, cfg)
            metrics = inspect_run(work, body)["summary"]
            write(path / "summary.json", metrics)
            print(stage, case, seed, cfg["name"], "completed", metrics["completed"],
                  "quality", metrics["quality"], "aging", metrics["aged"], flush=True)
            raw[cfg["name"]] = body
        for cfg in configs[1:]:
            records[cfg["name"]][case].append(compare(work, raw[configs[0]["name"]], raw[cfg["name"]]) | {"seed": seed})
    results = {name: {case: aggregate(pairs, case) for case, pairs in cases.items()}
               for name, cases in records.items()}
    write(folder / "comparison.json", results)
    return results


def ranking(results):
    scores = []
    for name, cases in results.items():
        violations = [(case, v) for case, row in cases.items() for v in row["violations"]]
        worst_mean = max(row["ratios"]["mean_ms"] for row in cases.values())
        scores.append(dict(name=name, violations=violations, worst_mean=worst_mean))
    return sorted(scores, key=lambda row: (len(row["violations"]), row["worst_mean"], row["name"]))


async def campaign(args):
    prior = json.loads(args.frozen_plan.read_text())
    fifo = prior["fifo"]
    old = next(c for c in prior["contenders"]["nearly-finished"] if c["policy"] == "final")
    assert fifo["concurrency"] == old["concurrency"] == 2 and old["max_active_tasks"] is None
    early = [old | dict(name=f"age-{age}", max_ready_wait_s=age) for age in (0.5, 1.0)]
    capped = old | dict(name="head-skips-2", max_head_skips=2)
    arms = {c["name"]: c for c in [old, *early, capped]}
    args.out.mkdir(parents=True, exist_ok=False)
    manifests = {(split, case, seed): make_work(split, case, seed) for split in CASES
                 for case in CASES[split] for seed in SEEDS[split]}
    assert len({s for seeds in SEEDS.values() for s in seeds}) == sum(map(len, SEEDS.values()))
    hashes = {}
    for (split, case, seed), w in manifests.items():
        key = f"{split}-{case}-{seed}"
        hashes[key] = digest(w)
        write(args.out / "manifests" / (key + ".json"), w)
    write(args.out / "design.json", dict(started=utc(), parent_sha256=digest(prior), seeds=SEEDS, cases=CASES,
          gaps_s=GAPS, manifests=hashes, aging_configs=[fifo,old,*early], conditional=capped, limits=LIMITS,
          primary="median of per-seed ratios; minimize worst contended mean among passing dev candidates",
          fallback="If neither shorter aging passes both dev cases, compare two skips with fresh matched FIFO runs "
                   "on the same dev inputs. If all fail, freeze fewest violations then lowest worst mean as diagnostic.",
          heldout="FIFO, original, selected; deduplicate if original selected",
          slow="same frozen ordering on both arms; compare K=2 to unlimited at each delay; descriptive only"))
    write(args.out / "environment.json", environment(args))
    dev = await evaluate(args, "dev-aging", "dev", [fifo, old, *early], manifests)
    if not any(not row["violations"] for row in ranking(dev) if row["name"] in [c["name"] for c in early]):
        dev.update(await evaluate(args, "dev-skips", "dev", [fifo, capped], manifests))
    scores = ranking(dev)
    winner = arms[scores[0]["name"]]
    write(args.out / "selection.json", dict(frozen=utc(), winner=winner, ranking=scores,
                                            dev_eligible=not scores[0]["violations"]))
    print("FROZEN", winner["name"], "dev violations", scores[0]["violations"], flush=True)
    test_configs = [fifo, old] + ([winner] if winner != old else [])
    await evaluate(args, "heldout", "heldout", test_configs, manifests)
    await evaluate(args, "slow-tools", "slow", [winner, winner | dict(name="k2", max_active_tasks=2)], manifests)
    write(args.out / "completed.json", dict(utc=utc(), selected=winner))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.set_defaults(backend="qwen", slots=2, total_context=4096)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--frozen-plan", type=Path, required=True)
    parser.add_argument("--server-bin", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--port", type=int, default=18084)
    asyncio.run(campaign(parser.parse_args()))
