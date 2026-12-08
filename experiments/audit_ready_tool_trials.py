"""Verify the raw paired Qwen tool runs and summarize matched work and fairness."""

import argparse
import json
import re
import statistics
from pathlib import Path

from experiments.ready_campaign import digest, write


def read(path):
    return json.loads(path.read_text())


def canonical_query(query):
    # The server chooses opaque call IDs. Their links are checked before normalization.
    copy = json.loads(json.dumps(query))
    for msg in copy["messages"]:
        msg.pop("tool_call_id", None)
        for call in msg.get("tool_calls", []):
            call.pop("id", None)
    return copy


def audit(root):
    frozen = read(root / "frozen.json")
    assert len(frozen["jobs"]) == len(set(map(tuple, frozen["jobs"]))) == 18
    assert len(frozen["manifests"]) == 9
    pairs, overtakes_by_workflow = {}, {}
    totals = dict(tasks=0, completed=0, quality=0, requests=0, successful_requests=0, tools=0, timeouts=0)
    max_context = 0
    memory = []
    for name, arm in frozen["jobs"]:
        manifest = read(root / "manifests" / f"{name}.json")
        run = root / "runs" / f"{name}-{arm}"
        raw = read(run / "raw.json")
        assert digest(manifest) == raw["manifest_sha256"] == frozen["manifests"][name]
        assert raw["config"] == next(c for c in frozen["configs"] if c["name"] == arm)
        assert sorted(t["task_id"] for t in raw["tasks"]) == sorted(t["id"] for t in manifest["tasks"])
        assert len(raw["tasks"]) == 18 and raw["samples"]
        assert read(run / "fixture.json") == {t["id"]: t["fixture"] for t in manifest["tasks"]}
        assert [s["n_ctx"] for s in json.loads(read(run / "server_props.json")["slots"]["body"])] == [2048, 2048]
        summary = read(run / "summary.json")
        for key in totals:
            totals[key] += summary[key]
        memory.append(max(s["gpu_memory_mib"] for s in raw["samples"]))
        events = raw["events"]
        ready = {e["request_id"]: e for e in events if e["event"] == "step_ready"}
        dispatch = {e["request_id"]: e for e in events if e["event"] == "dispatch"}
        inputs, lengths, outcomes = {}, {}, {}
        specs = {t["id"]: t for t in manifest["tasks"]}
        for task in raw["tasks"]:
            spec = specs[task["task_id"]]
            expected = [spec["fixture"][k] for k in spec["keys"]] or [spec["direct"]]
            assert expected == task["expected"]
            assert abs(task["target_s"] - (raw["origin"] + spec["arrival_s"])) < 1e-8
            answer = task.get("answer", "")
            final_calls = (json.loads(task["requests"][-1]["response"]["response"])["message"].get("tool_calls")
                           if task["completed"] else None)
            assert task["quality"] == (task["completed"] and not final_calls
                                       and re.findall(r"\d+", answer) == list(map(str, expected)))
            outcomes[task["task_id"]] = dict(quality=task["quality"], tools=len(spec["keys"]),
                                              exact=answer.split() == list(map(str, expected)))
            for step, item in enumerate(task["requests"]):
                query, response = item["query"], item["response"]
                rid = response["request_id"]
                assert rid == query["request_id"] and query["step_id"] == response["step_id"] == step
                if step:
                    call = task["calls"][step-1]
                    assert call["end_s"] <= item["submitted_s"] and call["start_s"] <= call["end_s"]
                    assert call["arguments"] == {"color": spec["keys"][step-1]} and call["code"] == expected[step-1]
                    tool = query["messages"][-2]
                    # The local tool result is tied to the original structured model output.
                    prev = json.loads(task["requests"][step-1]["response"]["response"])["message"]["tool_calls"]
                    assert query["messages"][-3]["tool_calls"] == prev and len(prev) == 1
                    assert tool["tool_call_id"] == call["call_id"] == prev[0]["id"]
                    assert json.loads(tool["content"]) == {"code": call["code"]}
                if arm == "final":
                    assert item["submitted_s"] <= ready[rid]["monotonic_s"] <= dispatch[rid]["monotonic_s"]
                    assert dispatch[rid]["final_step"] == (step == len(spec["keys"]))
                    assert dispatch[rid]["final_priority_overtake"] == (dispatch[rid]["fifo_head_request_id"] != rid)
                inputs[rid] = digest(canonical_query(query))
                if response["status"] == "success":
                    usage = response["token_usage"]
                    lengths[rid] = usage["completion_tokens"]
                    assert usage["completion_tokens"] <= query["generation_settings"]["max_tokens"]
                    max_context = max(max_context, usage["prompt_tokens"] + query["generation_settings"]["max_tokens"])
        if arm == "final":
            assert set(ready) == set(dispatch) == set(inputs)
            overtakes_by_workflow[name] = {
                count: sum(e["final_priority_overtake"] and len(specs[e["task_id"]]["keys"]) == count
                           for e in dispatch.values()) for count in (0, 1, 2)}
        assert sum(t["completed"] for t in raw["tasks"]) == summary["completed"]
        assert sum(t["quality"] for t in raw["tasks"]) == summary["quality"]
        assert sum(len(t["calls"]) for t in raw["tasks"]) == summary["tools"]
        assert len(inputs) == summary["requests"]
        pairs.setdefault(name, {})[arm] = (inputs, lengths, summary, outcomes)
    assert max_context <= 2048
    pair_work = {}
    for name, arms in pairs.items():
        base, opt = arms["fifo-c2"], arms["final"]
        assert set(base[0]) == set(opt[0])
        pair_work[name] = dict(canonical_input_differences=sum(v != opt[0][k] for k, v in base[0].items()),
                               actual_output_length_differences=sum(v != opt[1].get(k) for k, v in base[1].items()),
                               fifo_output_tokens=base[2]["tokens"], final_output_tokens=opt[2]["tokens"])
        for arm, record in arms.items():
            outcomes = list(record[3].values())
            pair_work[name][arm] = dict(
                numeric_pass=sum(t["quality"] for t in outcomes), exact_pass=sum(t["exact"] for t in outcomes),
                tool_task_pass=sum(t["quality"] for t in outcomes if t["tools"]),
                direct_task_pass=sum(t["quality"] for t in outcomes if not t["tools"]))
        pair_work[name]["quality_lost"] = sum(v["quality"] and not opt[3][k]["quality"] for k,v in base[3].items())
        pair_work[name]["quality_gained"] = sum(not v["quality"] and opt[3][k]["quality"] for k,v in base[3].items())
    breakdown = {}
    for scenario in ("low", "sustained", "burst"):
        breakdown[scenario] = {}
        for arm in ("fifo-c2", "final"):
            summaries = [p[arm][2] for name, p in pairs.items() if name.startswith(scenario + "-")]
            breakdown[scenario][arm] = {k: statistics.median(s[k] for s in summaries) for k in
                                        ("mean_ms", "p50_ms", "p95_ms", "throughput", "tool_p50_ms",
                                         "tool_p95_ms", "queue_p95_ms", "single_queue_p95_ms")}
            if arm == "final":
                breakdown[scenario][arm]["decision_p95_ms"] = statistics.median(s["decision_p95_ms"] for s in summaries)
    return dict(runs=18, totals=totals, pairs=pair_work, median_per_run=breakdown,
                overtakes_by_tool_count=overtakes_by_workflow,
                max_input_plus_output_budget=max_context, peak_gpu_mib_range=[min(memory), max(memory)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    write(args.root / "audit.json", audit(args.root))
