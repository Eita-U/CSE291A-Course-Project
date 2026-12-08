import asyncio
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from experiments.ready_campaign import (FixedMock, aggregate, campaign, digest, execute,
                                        manifest, select, summarize)
from experiments.analyze_ready import analyze
from experiments.ready_round2 import manifest as round2_manifest


class CampaignTests(unittest.IsolatedAsyncioTestCase):
    def test_round2_arrival_and_tool_conditions_are_paired(self):
        workloads = {name: round2_manifest("dev", name, count=32, service_s=0.2, capacity=2)
                     for name in ("low", "competition", "burst", "long-tools")}
        low, competition, burst, tools = workloads.values()
        for left, right in ((low, competition), (burst, tools)):
            self.assertEqual([t["requests"] for t in left["tasks"]],
                             [t["requests"] for t in right["tasks"]])
        self.assertEqual([t["arrival_s"] for t in burst["tasks"]],
                         [t["arrival_s"] for t in tools["tasks"]])
        self.assertEqual({t["tool_delay_s"] for t in tools["tasks"]}, {1.0})
        self.assertEqual([t["arrival_s"] for t in competition["tasks"][:4]], [0.0] * 4)
        self.assertEqual([t["arrival_s"] for t in competition["tasks"][4:12]], [0.03] * 8)
        self.assertGreater(low["tasks"][-1]["arrival_s"], competition["tasks"][-1]["arrival_s"])
        self.assertEqual({len(t["requests"]) for t in low["tasks"]}, {1, 3, 8})
        self.assertEqual(len(low["tasks"]), 32)
        test = round2_manifest("test", "low", count=32, service_s=0.2, capacity=2)
        self.assertTrue({t["task_id"] for t in low["tasks"]}.isdisjoint(t["task_id"] for t in test["tasks"]))
        self.assertNotEqual(low["tasks"][0]["requests"][0]["prompt"].split("\n")[0],
                            test["tasks"][0]["requests"][0]["prompt"].split("\n")[0])

    def test_split_is_disjoint_and_deterministic(self):
        dev, test = manifest("dev", "mixed_burst"), manifest("test", "mixed_burst")
        self.assertEqual(digest(dev), digest(manifest("dev", "mixed_burst")))
        self.assertTrue({t["task_id"] for t in dev["tasks"]}.isdisjoint(
            t["task_id"] for t in test["tasks"]))
        self.assertNotEqual(dev["tasks"][0]["requests"][0]["prompt"],
                            test["tasks"][0]["requests"][0]["prompt"])

    def test_selection_refuses_test_data(self):
        with self.assertRaises(ValueError):
            select([{"split": "test"}])

    async def test_task_failure_remains_in_denominator(self):
        class Failing:
            async def generate(self, request):
                raise RuntimeError("injected failure")
        m = manifest("dev", "mixed_burst", n=3)
        raw = await execute(Failing(), m, dict(policy="fifo", concurrency=2))
        s = summarize(raw, m)
        self.assertEqual(s["failure_rate"], 1)
        self.assertEqual(s["tasks_completed"], 0)
        self.assertEqual(s["tasks_offered"], 3)
        self.assertGreater(s["requests_planned"], s["requests_recorded"])

    async def test_fixed_mock_workload_matches_cap_and_priority(self):
        m = manifest("test", "mixed_burst", n=4)
        signatures = []
        for policy in ("fifo", "cap_only", "ready"):
            config = dict(policy=policy, concurrency=2, max_active_tasks=2,
                          max_continuation_burst=1, max_ready_wait_s=0.1)
            raw = await execute(FixedMock(), m, config)
            s = summarize(raw, m)
            self.assertEqual(s["tasks_completed"], 4)
            self.assertEqual(s["quality_tasks"], 4)
            self.assertEqual(s["output_budget_violations"], 0)
            signatures.append(sorted((r["request_id"], r["input_sha256"], r["token_usage"])
                                     for r in raw["requests"]))
        self.assertEqual(signatures[0], signatures[1])
        self.assertEqual(signatures[0], signatures[2])

    async def test_complete_quick_campaign_freezes_then_evaluates_and_summarizes(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "campaign"
            args = SimpleNamespace(out=out, backend="mock", quick=True, server_bin=None,
                                   model=None, port=18082)
            with contextlib.redirect_stdout(io.StringIO()):
                await campaign(args)
            frozen = json.loads((out / "frozen_selection.json").read_text())
            self.assertTrue(all(r.startswith("dev-") for r in frozen["ready"]["development_run_ids"]))
            summary = aggregate(out)
            self.assertEqual(summary["runs_total"], 8)
            self.assertEqual(summary["run_errors"], [])
            self.assertTrue(all(r["matched_inputs_outputs_to_tuned_fifo"] for r in summary["test_results"]))
            self.assertTrue((out / "completed.json").is_file())
            self.assertTrue((out / "test_summary.csv").is_file())
            checks = analyze(out)
            self.assertTrue(checks["complete_schedule"])
            self.assertTrue(checks["matched_per_request_quality_outcomes"])
            # A changed quality result must remain visible in the final analysis.
            p = next((out / "runs").glob("test-*-ready_release-*/run.json"))
            changed = json.loads(p.read_text())
            changed["summary"]["quality_tasks"] -= 1
            changed["raw"]["requests"][0]["quality_pass"] = False
            p.write_text(json.dumps(changed))
            aggregate(out)
            checks = analyze(out)
            self.assertFalse(checks["matched_arithmetic_task_quality"])
            self.assertFalse(checks["matched_per_request_quality_outcomes"])


if __name__ == "__main__":
    unittest.main()
