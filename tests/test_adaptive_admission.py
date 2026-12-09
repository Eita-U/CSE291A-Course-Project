"""Server-side adaptive concurrency workloads. These tests do not replace the FIFO suite."""

import asyncio
import unittest
from pathlib import Path

from scheduler.metrics import LlamaCppMetricsSource, parse_llamacpp_metrics
from scheduler.schemas import InferenceRequest
from workload.adaptive_benchmark import (
    KNEE_CTX_SIZE,
    KNEE_PARALLEL,
    KNEE_SLOT_TOKENS,
    LIVE_CTX_SIZE,
    LIVE_PARALLEL,
    LIVE_SLOT_TOKENS,
    AdaptiveBenchConfig,
    ArrivalPhase,
    JobClass,
    Scenario,
    build_phase_schedule,
    build_schedule,
    describe_server_caps,
    describe_server_phases,
    knee_scenarios,
    live_scenarios,
    _run_phases,
    select_scenarios,
    build_agent_tasks,
    output_check,
    select_fixed_baseline,
    server_burst_jobs,
    server_cap_jobs,
    server_eval_open_jobs,
    overlap_mix_schedule,
    quality_schedule,
    quality_tasks,
    scale_down_scenario,
    score_quality_response,
    shared_mix_scenario,
    server_scenarios,
    steady_after_settle,
    summarize_parallel_trace,
)
from workload.pressure_backend import PressureModel


class ServerAdaptiveBenchmarkTest(unittest.IsolatedAsyncioTestCase):
    def test_live_scenarios_match_four_slot_server(self):
        rows = live_scenarios(True)
        self.assertEqual(
            [item.name for item in rows],
            ["live_decode", "live_kv", "live_mixed", "live_arrival", "live_saturated"],
        )
        for item in rows:
            self.assertEqual(item.model.slots, LIVE_PARALLEL)
            self.assertEqual(item.model.capacity_tokens, LIVE_CTX_SIZE)
            for job in item.classes:
                self.assertLess(job.prompt_tokens + job.max_tokens, 1100)
                self.assertGreater(job.prompt_tokens, 0)
        self.assertEqual(LIVE_CTX_SIZE // LIVE_PARALLEL, LIVE_SLOT_TOKENS)
        kv = next(item for item in rows if item.name == "live_kv")
        self.assertEqual(kv.arrival_rate_rps, 1.5)
        self.assertEqual(kv.classes[0].prompt_tokens, 1050)
        prompts = [item[1]["prompt"] for item in build_schedule(kv, seed=1)]
        self.assertEqual(len(set(prompts)), len(prompts))
        self.assertTrue(all(len(prompt.split()) == 1050 for prompt in prompts))
        self.assertGreater(len({prompt.split()[2] for prompt in prompts}), 1)
        salted_a = build_schedule(kv, seed=1, prompt_salt="fifo_1")
        salted_b = build_schedule(kv, seed=1, prompt_salt="adaptive")
        self.assertEqual([item[0] for item in salted_a], [item[0] for item in salted_b])
        self.assertNotEqual(salted_a[0][1]["prompt"], salted_b[0][1]["prompt"])
        heavy = next(item for item in rows if item.name == "live_saturated")
        self.assertEqual(heavy.classes[0].max_tokens, 256)
        self.assertGreater(heavy.arrival_rate_rps, 1.0)
        selected = select_scenarios(AdaptiveBenchConfig(
            out_dir=Path("."), scenario_profile="live", quick=True,
        ))
        self.assertEqual([item.name for item in selected], [item.name for item in rows])

    def test_live_knee_is_opt_in_on_a_two_slot_server(self):
        rows = knee_scenarios(False)
        self.assertEqual([item.name for item in rows], ["live_knee"])
        item = rows[0]
        self.assertEqual(item.model.slots, KNEE_PARALLEL)
        self.assertEqual(item.model.capacity_tokens, KNEE_CTX_SIZE)
        self.assertEqual(KNEE_CTX_SIZE // KNEE_PARALLEL, KNEE_SLOT_TOKENS)
        self.assertEqual(item.classes[0].max_tokens, 256)
        self.assertGreater(item.arrival_rate_rps, 0.40)
        self.assertLess(item.arrival_rate_rps, 0.75)
        self.assertEqual(item.n_requests, 30)
        selected = select_scenarios(AdaptiveBenchConfig(
            out_dir=Path("."),
            scenario_profile="live",
            scenario_names=("live_knee",),
        ))
        self.assertEqual([row.name for row in selected], ["live_knee"])
        default = select_scenarios(AdaptiveBenchConfig(
            out_dir=Path("."), scenario_profile="live",
        ))
        self.assertNotIn("live_knee", [row.name for row in default])
        self.assertNotIn("live_server", [row.name for row in default])

    def test_live_server_has_three_loads_on_one_process(self):
        rows = server_scenarios(False)
        self.assertEqual([item.name for item in rows], ["live_server"])
        item = rows[0]
        self.assertEqual(item.model.slots, LIVE_PARALLEL)
        self.assertEqual(item.model.capacity_tokens, LIVE_CTX_SIZE)
        self.assertEqual([phase.name for phase in item.phases], ["quiet", "load", "release"])
        quiet, load, release = item.phases
        self.assertLessEqual(quiet.arrival_rate_rps, 0.5)
        self.assertEqual(quiet.job.max_tokens, 32)
        self.assertGreaterEqual(quiet.n_requests, 10)
        self.assertEqual(load.job.max_tokens, 256)
        self.assertGreater(load.arrival_rate_rps, 1.0)
        self.assertGreaterEqual(load.n_requests, 36)
        self.assertEqual(release.job.max_tokens, quiet.job.max_tokens)
        self.assertEqual(release.arrival_rate_rps, quiet.arrival_rate_rps)
        for job in item.classes:
            self.assertLess(job.prompt_tokens + job.max_tokens, 1100)
        selected = select_scenarios(AdaptiveBenchConfig(
            out_dir=Path("."),
            scenario_profile="live",
            scenario_names=("live_server",),
        ))
        self.assertEqual([row.name for row in selected], ["live_server"])
        prompts = []
        offset = 0
        for phase in item.phases:
            schedule = build_phase_schedule(item, phase, seed=1, prompt_salt="server_parallel", index_offset=offset)
            self.assertEqual(len(schedule), phase.n_requests)
            for _t, request_body in schedule:
                parsed = InferenceRequest.parse(request_body)
                self.assertEqual(parsed.generation_settings["max_tokens"], phase.job.max_tokens)
                prompts.append(parsed.prompt)
            offset += phase.n_requests
        self.assertEqual(len(set(prompts)), len(prompts))

    def test_server_cap_ladder_starts_at_one_slot(self):
        jobs = server_cap_jobs(False)
        self.assertEqual([job.name for job in jobs], ["short_1", "cap_1", "cap_2", "cap_4", "short_4"])
        self.assertEqual([job.concurrency for job in jobs], [1, 1, 2, 4, 4])
        saturated = jobs[1].scenario
        self.assertEqual(saturated.n_requests, 36)
        self.assertEqual(saturated.classes[0].max_tokens, 256)
        self.assertGreater(saturated.arrival_rate_rps, 1.0)
        short = jobs[0].scenario
        self.assertEqual(short.classes[0].max_tokens, 32)
        self.assertGreater(short.arrival_rate_rps, 3.0)
        self.assertEqual(jobs[0].scenario.seed, jobs[4].scenario.seed)
        self.assertNotEqual(jobs[0].salt, jobs[4].salt)
        arrivals_a = [item[0] for item in build_schedule(saturated, seed=1, prompt_salt="cap_1")]
        arrivals_b = [item[0] for item in build_schedule(saturated, seed=1, prompt_salt="cap_4")]
        self.assertEqual(arrivals_a, arrivals_b)
        self.assertNotEqual(
            build_schedule(saturated, seed=1, prompt_salt="cap_1")[0][1]["prompt"],
            build_schedule(saturated, seed=1, prompt_salt="cap_4")[0][1]["prompt"],
        )
        default = select_scenarios(AdaptiveBenchConfig(
            out_dir=Path("."), scenario_profile="live",
        ))
        self.assertNotIn("live_server_cap", [row.name for row in default])

    def test_short_burst_starts_at_one_slot_and_releases_the_ceiling(self):
        jobs = server_burst_jobs(False)
        self.assertEqual([job.name for job in jobs], ["short_climb"])
        job = jobs[0]
        self.assertEqual(job.concurrency, LIVE_PARALLEL)
        self.assertEqual(job.scenario.classes[0].max_tokens, 32)
        self.assertGreaterEqual(job.scenario.arrival_rate_rps, 6.0)
        self.assertGreaterEqual(job.scenario.n_requests, 90)
        self.assertLess(job.scenario.classes[0].prompt_tokens + job.scenario.classes[0].max_tokens, 1100)

    def test_steady_window_drops_requests_that_started_during_the_climb(self):
        import datetime as dt
        base = dt.datetime(2026, 1, 1, tzinfo=dt.timezone.utc)

        def item(start_s: float, api_ms: float) -> dict:
            start = base + dt.timedelta(seconds=start_s)
            return {
                "status": "success",
                "timing_metadata": {
                    "execution_start_time": start.isoformat(),
                    "execution_finish_time": (start + dt.timedelta(milliseconds=api_ms)).isoformat(),
                    "total_time_ms": api_ms,
                    "api_time_ms": api_ms,
                    "queue_time_ms": 0.0,
                },
                "token_usage": {"completion_tokens": 256},
            }

        steady = steady_after_settle(
            [item(1.0, 2000), item(12.0, 3000), item(14.0, 3100)],
            [(0.0, 1), (5.0, 2), (8.0, 4), (16.0, 4)],
            cap=4,
            started_at_utc=base.isoformat(),
            t_end=20.0,
        )
        self.assertTrue(steady["settled"])
        self.assertEqual(steady["t_settle_s"], 8.0)
        self.assertEqual(steady["requests"], 2)
        self.assertEqual(steady["parallel_min"], 4)
        already = steady_after_settle(
            [item(1.0, 500)],
            [(0.2, 1), (3.0, 1)],
            cap=1,
            started_at_utc=base.isoformat(),
            t_end=4.0,
        )
        self.assertEqual(already["t_settle_s"], 0.0)
        self.assertEqual(already["requests"], 1)
        text = describe_server_caps([
            {
                "name": "cap_1",
                "client_concurrency": 1,
                "server_parallel": {"final": 1},
                "steady": {"settled": True, "throughput_rps": 0.44, "api_p50_ms": 2200, "parallel_min": 1},
            },
            {
                "name": "cap_4",
                "client_concurrency": 4,
                "server_parallel": {"final": 4},
                "steady": {"settled": True, "throughput_rps": 1.02, "api_p50_ms": 3000, "parallel_min": 4},
            },
        ])
        self.assertIn("0.44 req/s", text)
        self.assertIn("1.36×", text)

    def test_phase_reading_distinguishes_stay_climb_and_hold(self):
        text = describe_server_phases([
            {
                "name": "quiet",
                "api_p50_ms": 300,
                "parallel": {"samples": 4, "initial": 1, "final": 1, "max": 1, "increases": 0, "decreases": 0},
            },
            {
                "name": "load",
                "parallel": {"samples": 8, "initial": 1, "final": 4, "max": 4, "increases": 3, "decreases": 0},
            },
            {
                "name": "release",
                "api_p50_ms": 480,
                "parallel": {"samples": 4, "initial": 4, "final": 4, "max": 4, "increases": 0, "decreases": 0},
            },
        ])
        self.assertIn("stayed on 1 slot", text)
        self.assertIn("from 1 to 4", text)
        self.assertIn("kept those slots", text)
        self.assertIn("300 ms", text)
        self.assertIn("480 ms", text)

    async def test_phased_run_drains_one_load_before_the_next(self):
        short = JobClass("short", 1.0, 4, 2)
        heavy = JobClass("heavy", 1.0, 4, 4)
        scenario = Scenario(
            name="phases",
            description="drain order",
            expected_benefit="high",
            arrival_rate_rps=80.0,
            n_requests=9,
            classes=(short, heavy),
            model=PressureModel(
                slots=4,
                capacity_tokens=10_000,
                base_delay_s=0.001,
                per_prompt_token_s=0.0,
                per_completion_token_s=0.01,
            ),
            seed=1,
            note="order",
            phases=(
                ArrivalPhase("quiet", 80.0, 3, short, "fit"),
                ArrivalPhase("load", 80.0, 3, heavy, "climb"),
                ArrivalPhase("release", 80.0, 3, short, "after"),
            ),
        )

        def factory(backend):
            from scheduler import FIFOScheduler
            return FIFOScheduler(backend, concurrency=4, request_timeout_s=5)

        from workload.adaptive_benchmark import _mock_backend, _mock_metrics
        backend = _mock_backend(scenario)
        try:
            run, rows = await _run_phases(
                scenario=scenario,
                scheduler_factory=factory,
                backend=backend,
                metrics=_mock_metrics(backend, scenario),
                seed=1,
                prompt_salt="server_parallel",
                parallel_trace=[],
            )
        finally:
            closer = getattr(backend, "aclose", None)
            if closer:
                result = closer()
                if asyncio.iscoroutine(result):
                    await result
        self.assertEqual([row["name"] for row in rows], ["quiet", "load", "release"])
        self.assertEqual(run["successes"], 9)
        self.assertGreaterEqual(rows[1]["t_start_s"], rows[0]["t_end_s"])
        self.assertGreaterEqual(rows[2]["t_start_s"], rows[1]["t_end_s"])
        self.assertEqual(rows[0]["max_tokens"], 2)
        self.assertEqual(rows[1]["max_tokens"], 4)

    def test_metrics_parser_reads_kv_and_deferred(self):
        text = "\n".join([
            "# help",
            "llamacpp:kv_cache_usage_ratio 0.25",
            "llamacpp:kv_cache_tokens 512",
            "llamacpp:kv_cache_tokens_max 2048",
            "llamacpp:requests_deferred 2",
            "llamacpp:requests_processing 1",
            "llamacpp:parallel_live 2",
            "llamacpp:ignored 1",
            "other 3",
        ])
        snap = parse_llamacpp_metrics(text)
        self.assertEqual(snap.usage_ratio(), 0.25)
        self.assertEqual(snap.requests_deferred, 2)
        self.assertEqual(snap.requests_processing, 1)
        self.assertEqual(snap.parallel_live, 2.0)
        absent = parse_llamacpp_metrics("llamacpp:kv_cache_usage_ratio 0.1\n")
        self.assertIsNone(absent.parallel_live)

    def test_parallel_trace_keeps_only_slot_changes(self):
        summary = summarize_parallel_trace([
            (0.0, 1),
            (0.5, 1),
            (3.2, 2),
            (6.0, 2),
            (9.4, 1),
        ])
        self.assertEqual(summary["initial"], 1)
        self.assertEqual(summary["final"], 1)
        self.assertEqual(summary["max"], 2)
        self.assertEqual(summary["increases"], 1)
        self.assertEqual(summary["decreases"], 1)
        self.assertEqual(
            [item["parallel_live"] for item in summary["changes"]],
            [1, 2, 1],
        )
        missing = parse_llamacpp_metrics("llamacpp:kv_cache_tokens 10\nllamacpp:kv_cache_tokens_max 40\n")
        self.assertAlmostEqual(missing.usage_ratio(), 0.25)
        zero = parse_llamacpp_metrics("llamacpp:kv_cache_usage_ratio 0\n")
        self.assertEqual(zero.usage_ratio(), 0.0)

    async def test_metrics_source_records_a_failed_read(self):
        source = LlamaCppMetricsSource("http://127.0.0.1:1", timeout_s=0.3)
        snap = await source.read()
        self.assertIsNone(snap)
        self.assertTrue(source.last_error)



class ServerEvalScheduleTest(unittest.TestCase):
    def test_open_workloads_keep_the_same_shape_at_every_slot_count(self):
        jobs = server_eval_open_jobs(False)
        self.assertEqual([job.name for job in jobs], ["dev_saturated", "quiet", "burst"])
        dev, quiet, burst = jobs
        self.assertEqual(dev.scenario.n_requests, 36)
        self.assertEqual(dev.scenario.classes[0].max_tokens, 256)
        self.assertEqual(quiet.scenario.arrival_rate_rps, 0.4)
        self.assertEqual(quiet.scenario.classes[0].max_tokens, 32)
        self.assertGreaterEqual(burst.scenario.n_requests, 90)
        self.assertGreaterEqual(burst.scenario.arrival_rate_rps, 6.0)

    def test_agent_tasks_share_arrivals_and_split_length(self):
        left = build_agent_tasks(n_tasks=8, rate=0.6, seed=3, salt="a")
        right = build_agent_tasks(n_tasks=8, rate=0.6, seed=3, salt="b")
        self.assertEqual([task["arrival_s"] for task in left], [task["arrival_s"] for task in right])
        self.assertEqual([task["job_class"] for task in left], ["short", "long"] * 4)
        self.assertNotEqual(left[0]["prompts"], right[0]["prompts"])
        self.assertEqual(len(left[0]["prompts"]), 2)
        self.assertEqual(left[1]["max_tokens"], 256)
        self.assertEqual(left[0]["max_tokens"], 32)

    def test_baseline_prefers_throughput_then_tail_then_fewer_slots(self):
        chosen = select_fixed_baseline([
            {"concurrency": 1, "throughput_rps": 0.40, "latency_p95_ms": 1000, "failures": 0},
            {"concurrency": 2, "throughput_rps": 0.90, "latency_p95_ms": 2000, "failures": 0},
            {"concurrency": 4, "throughput_rps": 0.92, "latency_p95_ms": 4000, "failures": 0},
        ])
        self.assertEqual(chosen["concurrency"], 2)

        wide = select_fixed_baseline([
            {"concurrency": 1, "throughput_rps": 0.40, "latency_p95_ms": 1000, "failures": 0},
            {"concurrency": 4, "throughput_rps": 1.10, "latency_p95_ms": 5000, "failures": 0},
        ])
        self.assertEqual(wide["concurrency"], 4)

    def test_shared_mix_wide_budget_fits_once_in_8192(self):
        scenario = shared_mix_scenario(False)
        wide, short = scenario.phases
        self.assertEqual(wide.name, "wide")
        self.assertEqual(short.name, "short")
        self.assertGreaterEqual(wide.job.prompt_tokens, 2500)
        self.assertLessEqual(wide.job.max_tokens, 64)
        self.assertEqual(short.job.max_tokens, 256)
        self.assertGreater(short.arrival_rate_rps, 1.0)
        # 1.56 tokens/word is the measured filler rate. One budget stays under
        # 8192. Two budgets do not.
        one = wide.job.prompt_tokens * 1.56 + wide.job.max_tokens
        self.assertLess(one, 8192)
        self.assertGreater(2 * one, 8192)

    def test_overlap_mix_puts_fitting_shorts_beside_one_wide_prompt(self):
        schedule = overlap_mix_schedule(0, "overlap")
        kinds = [item["request_id"].split("-")[1] for _clock, item in schedule]
        self.assertEqual(kinds[0], "resident")
        self.assertEqual(kinds.count("extra"), 1)
        self.assertEqual(kinds.count("short"), 8)
        clocks = [clock for clock, _item in schedule]
        self.assertEqual(clocks[0], 0.0)
        self.assertEqual(kinds[1], "short")
        self.assertLess(clocks[1], clocks[kinds.index("extra")])
        resident = schedule[0][1]["generation_settings"]["max_tokens"]
        short = schedule[1][1]["generation_settings"]["max_tokens"]
        extra_item = next(item for _clock, item in schedule if item["request_id"].startswith("overlap-extra"))
        extra = extra_item["generation_settings"]["max_tokens"]
        self.assertTrue(schedule[0][1]["generation_settings"]["ignore_eos"])
        self.assertEqual(resident, 512)
        self.assertEqual(extra, 64)
        self.assertEqual(short, 32)
        wide = 3000 * 1.56
        self.assertGreater(wide + resident + wide + extra, 8192)
        self.assertLess(wide + resident + 64 * 1.56 + short, 8192)

    def test_scale_down_leaves_a_silent_gap_before_the_slow_phase(self):
        scenario = scale_down_scenario(False)
        burst, quiet = scenario.phases
        self.assertEqual(burst.n_requests, 20)
        self.assertEqual(burst.job.max_tokens, 256)
        self.assertGreater(burst.arrival_rate_rps, 1.0)
        self.assertEqual(quiet.lead_s, 8.0)
        self.assertEqual(quiet.job.max_tokens, 32)
        self.assertLess(quiet.arrival_rate_rps, 0.5)
        schedule = build_phase_schedule(scenario, quiet, 0, "scale", 20)
        self.assertEqual(schedule[0][0], 8.0)
        self.assertGreater(schedule[1][0], 8.0)

    def test_quality_tasks_have_distinct_validators(self):
        tasks = quality_tasks()
        self.assertGreaterEqual(len(tasks), 10)
        self.assertEqual(len({item["id"] for item in tasks}), len(tasks))
        schedule = quality_schedule()
        self.assertEqual(len(schedule), len(tasks))
        self.assertEqual(
            [item["prompt"] for _clock, item in schedule],
            [item["prompt"] for item in tasks],
        )
        prompts = [item["prompt"] for item in tasks]
        self.assertEqual(prompts, quality_schedule() and [item["prompt"] for _c, item in quality_schedule()])
        self.assertTrue(score_quality_response(tasks[0], "75")["correct"])
        self.assertFalse(score_quality_response(tasks[0], "The total is 74")["correct"])
        self.assertTrue(score_quality_response(tasks[0], "48 + 27 = 75")["correct"])
        by_id = {item["id"]: item for item in tasks}
        self.assertTrue(score_quality_response(by_id["sort-integers"], "2, 2, 5, 9")["correct"])
        self.assertFalse(score_quality_response(by_id["sort-integers"], "9, 2, 5, 2")["correct"])
        self.assertTrue(score_quality_response(by_id["alpha-colors"], "blue, green, red")["correct"])
        self.assertTrue(score_quality_response(by_id["json-sum"], '{"sum": 42}')["correct"])
        self.assertFalse(score_quality_response(by_id["json-sum"], '{"sum": 41}')["correct"])
        self.assertTrue(score_quality_response(by_id["compare-15-20"], "no")["correct"])
        self.assertFalse(score_quality_response(by_id["compare-15-20"], "yes")["correct"])
        self.assertTrue(score_quality_response(by_id["invoice"], "Invoice INV-4419.")["correct"])

    def test_output_check_counts_early_stops(self):
        results = [
            {"status": "success", "token_usage": {"completion_tokens": 32}},
            {"status": "success", "token_usage": {"completion_tokens": 10}},
            {"status": "failed", "token_usage": {}},
        ]
        check = output_check(results, [32, 32, 32])
        self.assertEqual(check["short_outputs"], 1)
        self.assertEqual(check["checked"], 2)


if __name__ == "__main__":
    unittest.main()
