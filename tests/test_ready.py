"""Offline event-gated policy tests. No model server or network required."""

import asyncio
import importlib.util
import unittest
from contextlib import AsyncExitStack

from scheduler import ReadyStepScheduler
from examples.run_ready_benchmark import compare
from workload.definitions import default_matrix, generate_workloads
from workload.instrumentation import InstrumentationRecorder
from workload.runner import AgentTaskRunner


def request(rid, tid, step=1):
    return dict(request_id=rid, task_id=tid, step_id=step, prompt="same prompt",
                generation_settings={"max_tokens": 8})


async def until(predicate):
    for _ in range(1000):
        if predicate():
            return
        await asyncio.sleep(0)
    raise AssertionError("Expected state was not reached")


class ControlledBackend:
    def __init__(self):
        self.started = asyncio.Queue()
        self.gates = {}
        self.active = 0
        self.peak = 0

    def release(self, rid):
        self.gates.setdefault(rid, asyncio.Event()).set()

    async def generate(self, req):
        rid = req["request_id"]
        self.active += 1
        self.peak = max(self.active, self.peak)
        self.started.put_nowait(rid)
        try:
            await self.gates.setdefault(rid, asyncio.Event()).wait()
            if rid == "fail":
                raise RuntimeError("injected failure")
            return dict(response="same output", token_usage={"completion_tokens": 8})
        finally:
            self.active -= 1


class ReadyStepTests(unittest.IsolatedAsyncioTestCase):
    async def started(self, backend, expected):
        self.assertEqual(await asyncio.wait_for(backend.started.get(), 1), expected)

    async def enqueue(self, scheduler, req):
        pending = asyncio.create_task(scheduler.submit(req))
        await until(lambda: scheduler.get_status(req["request_id"]) is not None)
        return pending

    async def selection_case(self, *, priority=True, burst=3, age=False):
        backend = ControlledBackend()
        async with ReadyStepScheduler(
            backend, max_active_tasks=None, prioritize_continuations=priority,
            max_continuation_burst=burst, max_ready_wait_s=0.01 if age else None,
        ) as scheduler, AsyncExitStack() as stack:
            for tid in ("a", "d", "blocker", "new"):
                await stack.enter_async_context(scheduler.task_scope(tid))
            for tid in ("a", "d"):
                backend.release(tid + "0")
                await scheduler.submit(request(tid + "0", tid, step=100))
                await self.started(backend, tid + "0")
            block = await self.enqueue(scheduler, request("block", "blocker"))
            await self.started(backend, "block")
            new = await self.enqueue(scheduler, request("new0", "new", step=99))
            a = await self.enqueue(scheduler, request("a1", "a", step=101))
            d = await self.enqueue(scheduler, request("d1", "d", step=101))
            if age:
                await asyncio.sleep(0.02)
            backend.release("block")
            expected = ["new0", "a1", "d1"] if age or not priority else (
                ["a1", "new0", "d1"] if burst == 1 else ["a1", "d1", "new0"])
            for rid in expected:
                await self.started(backend, rid)
                backend.release(rid)
            self.assertTrue(all(r["status"] == "success" for r in
                                await asyncio.gather(block, new, a, d)))
            self.assertEqual(backend.peak, 1)
            dispatch = [e for e in scheduler.events if e["event"] == "dispatch"]
            self.assertFalse(dispatch[0]["continuation"])
            self.assertFalse(next(e for e in dispatch if e["request_id"] == "new0")["continuation"])
            return dispatch

    async def test_continuations_overtake_new_steps_and_keep_class_fifo(self):
        await self.selection_case()

    async def test_burst_limit_gives_new_task_a_turn(self):
        events = await self.selection_case(burst=1)
        self.assertEqual(next(e for e in events if e["request_id"] == "new0")["reason"], "new_task_turn")

    async def test_aging_overrides_priority(self):
        events = await self.selection_case(age=True, burst=None)
        self.assertEqual(next(e for e in events if e["request_id"] == "new0")["reason"], "aged_fifo")

    async def test_independent_guards_and_mechanism_events(self):
        events = await self.selection_case(burst=None)
        overtakes = [event for event in events if event["overtake"]]
        self.assertEqual([event["request_id"] for event in overtakes], ["a1", "d1"])
        self.assertTrue(all(event["fifo_head_request_id"] == "new0" for event in overtakes))

    async def test_final_step_priority_and_protected_fifo_heads(self):
        for head_final, expected in [(2, ["a1", "new"]), (1, ["new", "a1"]),
                                     (None, ["new", "a1"])]:
            with self.subTest(head_final=head_final):
                backend = ControlledBackend()
                async with ReadyStepScheduler(
                    backend, max_active_tasks=None, prioritize_continuations=False,
                    prioritize_final_steps=True, max_ready_wait_s=None,
                ) as scheduler, AsyncExitStack() as stack:
                    await stack.enter_async_context(scheduler.task_scope("a", final_step_id=2))
                    await stack.enter_async_context(scheduler.task_scope("blocker"))
                    await stack.enter_async_context(scheduler.task_scope("b", final_step_id=head_final))
                    backend.release("a0")
                    await scheduler.submit(request("a0", "a"))
                    await self.started(backend, "a0")
                    blocked = await self.enqueue(scheduler, request("block", "blocker"))
                    await self.started(backend, "block")
                    newcomer = await self.enqueue(scheduler, request("new", "b"))
                    final = await self.enqueue(scheduler, request("a1", "a", 2))
                    backend.release("block")
                    for rid in expected:
                        await self.started(backend, rid)
                        backend.release(rid)
                    await asyncio.gather(blocked, newcomer, final)
                    moves = [e["request_id"] for e in scheduler.events if e.get("final_priority_overtake")]
                    self.assertEqual(moves, ["a1"] if head_final == 2 else [])

    async def test_final_skip_limit_serves_head_then_resets_for_next_head(self):
        backend = ControlledBackend()
        sequence = [("block", 1), ("a", 2), ("b", 2), ("x", 1), ("y", 1), ("z", 1)]
        async with ReadyStepScheduler(
            backend, max_active_tasks=None, prioritize_continuations=False, prioritize_final_steps=True,
            max_head_skips=2, max_ready_wait_s=None,
        ) as scheduler, AsyncExitStack() as stack:
            jobs = []
            for tid, final in sequence:
                await stack.enter_async_context(scheduler.task_scope(tid, final_step_id=final))
                jobs.append(await self.enqueue(scheduler, request(tid, tid)))
                if tid == "block":
                    await self.started(backend, tid)
            backend.release("block")
            for rid in ("x", "y", "a", "z", "b"):
                await self.started(backend, rid)
                backend.release(rid)
            await asyncio.gather(*jobs)
            guarded = [e["request_id"] for e in scheduler.events if e.get("reason") == "head_skip_limit"]
            self.assertEqual(guarded, ["a"])

    async def test_uncontested_continuation_does_not_spend_burst(self):
        backend = ControlledBackend()
        async with ReadyStepScheduler(backend, max_active_tasks=None, max_continuation_burst=1,
                                      max_ready_wait_s=None) as scheduler, AsyncExitStack() as stack:
            for tid in ("a", "blocker", "new"):
                await stack.enter_async_context(scheduler.task_scope(tid))
            for rid in ("a0", "a1"):
                backend.release(rid)
                await scheduler.submit(request(rid, "a"))
                await self.started(backend, rid)
            block = await self.enqueue(scheduler, request("block", "blocker"))
            await self.started(backend, "block")
            newcomer = await self.enqueue(scheduler, request("new0", "new"))
            followup = await self.enqueue(scheduler, request("a2", "a"))
            backend.release("block")
            for rid in ("a2", "new0"):
                await self.started(backend, rid)
                backend.release(rid)
            await asyncio.gather(block, newcomer, followup)

    async def test_cap_only_preserves_fifo(self):
        await self.selection_case(priority=False)

    async def test_task_cap_fifo_release_and_cancellation_of_waiting_task(self):
        backend = ControlledBackend()
        async with ReadyStepScheduler(backend, max_active_tasks=1) as s:
            admitted = []
            releases = {tid: asyncio.Event() for tid in ("a", "b", "c")}

            async def agent(tid):
                async with s.task_scope(tid):
                    admitted.append(tid)
                    await releases[tid].wait()

            a = asyncio.create_task(agent("a"))
            await until(lambda: admitted == ["a"])
            b = asyncio.create_task(agent("b"))
            c = asyncio.create_task(agent("c"))
            await until(lambda: len(s._task_waiters) == 2)
            b.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await b
            self.assertEqual(s.active_task_count, 1)
            self.assertEqual(admitted, ["a"])
            releases["a"].set()
            await a
            await until(lambda: admitted == ["a", "c"])
            releases["c"].set()
            await c
            self.assertEqual([e["task_id"] for e in s.events if e["event"] == "task_admission_blocked"],
                             ["b", "c"])
            self.assertEqual(s.active_task_count, 0)
            self.assertLessEqual(max(e["active_tasks"] for e in s.events), 1)

    async def test_concurrency_bound_and_one_outstanding_step(self):
        backend = ControlledBackend()
        async with ReadyStepScheduler(backend, concurrency=2, max_active_tasks=3) as s, AsyncExitStack() as stack:
            for tid in ("a", "b", "c"):
                await stack.enter_async_context(s.task_scope(tid))
            pending = [await self.enqueue(s, request(tid, tid)) for tid in ("a", "b", "c")]
            await self.started(backend, "a")
            await self.started(backend, "b")
            self.assertEqual(s.get_status("c"), "queued")
            with self.assertRaises(ValueError):
                await s.submit(request("a-next", "a", 2))
            for tid in ("a", "b", "c"):
                backend.release(tid)
            await asyncio.gather(*pending)
            self.assertEqual(backend.peak, 2)
        with self.assertRaises(RuntimeError):
            await s.submit(request("late", "a"))

    async def test_failure_and_timeout_release_task_admission(self):
        backend = ControlledBackend()
        backend.release("fail")
        async with ReadyStepScheduler(backend, max_active_tasks=1, request_timeout_s=0.02) as s:
            async with s.task_scope("a"):
                failed = await s.submit(request("fail", "a"))
            async with s.task_scope("b"):
                timeout = await s.submit(request("timeout", "b"))
            backend.release("ok")
            async with s.task_scope("c"):
                success = await s.submit(request("ok", "c"))
            self.assertEqual([failed["status"], timeout["status"], success["status"]],
                             ["failed", "timeout", "success"])
            self.assertEqual(s.active_task_count, 0)

    async def test_cancelled_submit_owner_retains_slot_until_inference_finishes(self):
        backend = ControlledBackend()
        async with ReadyStepScheduler(backend, max_active_tasks=1) as s:
            async def agent():
                async with s.task_scope("a"):
                    await s.submit(request("a", "a"))
            a = asyncio.create_task(agent())
            await self.started(backend, "a")
            a.cancel()
            await asyncio.sleep(0)
            self.assertEqual(s.active_task_count, 1)
            backend.release("a")
            with self.assertRaises(asyncio.CancelledError):
                await a
            self.assertEqual(s.active_task_count, 0)

    async def test_abort_resolves_steps_and_unadmitted_tasks(self):
        backend = ControlledBackend()
        s = ReadyStepScheduler(backend, max_active_tasks=2)
        async def agent(tid):
            async with s.task_scope(tid):
                return await s.submit(request(tid, tid))
        a = asyncio.create_task(agent("a"))
        await self.started(backend, "a")
        b = asyncio.create_task(agent("b"))
        await until(lambda: s.get_status("b") == "queued")
        c = asyncio.create_task(agent("c"))
        await until(lambda: len(s._task_waiters) == 1)
        await s.shutdown(graceful=False)
        self.assertEqual((await a)["status"], "cancelled")
        self.assertEqual((await b)["status"], "cancelled")
        with self.assertRaisesRegex(RuntimeError, "before admission"):
            await c
        self.assertEqual(s.active_task_count, 0)
        self.assertEqual(backend.active, 0)
        await s.shutdown()

    async def test_repeated_owner_cancellation_does_not_leak_admission(self):
        backend = ControlledBackend()
        async with ReadyStepScheduler(backend, max_active_tasks=1) as s:
            async def agent():
                async with s.task_scope("a"):
                    await s.submit(request("a", "a"))
            a = asyncio.create_task(agent())
            await self.started(backend, "a")
            a.cancel()
            await until(lambda: bool(s._scope_cleanups))
            a.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await a
            self.assertEqual(s.active_task_count, 1)
            backend.release("a")
            await until(lambda: s.active_task_count == 0)

    async def test_tools_hold_no_worker_and_dependencies_remain_sequential(self):
        backend = ControlledBackend()
        async with ReadyStepScheduler(backend, max_active_tasks=2) as s:
            tool_ready = asyncio.Event()
            tool_started = asyncio.Event()
            async def agent():
                async with s.task_scope("a"):
                    await s.submit(request("a0", "a"))
                    tool_started.set()
                    await tool_ready.wait()
                    await s.submit(request("a1", "a", 2))
            a = asyncio.create_task(agent())
            await self.started(backend, "a0")
            backend.release("a0")
            await tool_started.wait()
            self.assertIsNone(s.get_status("a1"))
            async with s.task_scope("b"):
                b = await self.enqueue(s, request("b0", "b"))
                await self.started(backend, "b0")
                backend.release("b0")
                await b
            tool_ready.set()
            await self.started(backend, "a1")
            backend.release("a1")
            await a

    async def test_runner_total_time_includes_admission_wait(self):
        backend = ControlledBackend()
        profiles = default_matrix(context_tokens={"short": 12}, response_tokens={"short": 8},
                                  step_counts=(1,), tool_delays_s=(0.0,))
        specs = generate_workloads(profiles[:1], tasks_per_profile=2)
        recorder = InstrumentationRecorder()
        async with ReadyStepScheduler(backend, max_active_tasks=1) as s:
            run = asyncio.create_task(AgentTaskRunner(s, recorder).run_tasks(specs))
            rid = await asyncio.wait_for(backend.started.get(), 1)
            await until(lambda: len(s._task_waiters) == 1)
            await asyncio.sleep(0.01)
            backend.release(rid)
            backend.release(await asyncio.wait_for(backend.started.get(), 1))
            results = await run
        self.assertGreater(results[1].admission_wait_ms, 0)
        self.assertGreaterEqual(results[1].task_duration_ms, results[1].admission_wait_ms)
        self.assertEqual(len(recorder.requests), 2)

    async def test_four_policy_mock_comparison_preserves_work(self):
        report = await compare()
        self.assertTrue(report["workload_equivalent"])
        self.assertTrue(report["all_tasks_completed"])
        for run in report["runs"].values():
            self.assertEqual(run["summary"]["failure_rate"], 0)
            self.assertIsNone(run["summary"]["peak_gpu_memory_mib"])

    @unittest.skipUnless(importlib.util.find_spec("pandas") and importlib.util.find_spec("tqdm"),
                         "Trace integration requires optional pandas/tqdm dependencies")
    async def test_trace_replay_uses_same_task_lifecycle_without_http(self):
        import pandas as pd
        from measurement.replay_trace import replay_task
        from workload.mock_backend import WorkloadMockLLM

        class Progress:
            def set_postfix(self, *args, **kwargs):
                pass
            def update(self, count):
                pass

        task = pd.DataFrame([dict(session_id="trace", step=step, pre_gap=0,
                                  input=[{"role": "user", "content": "same input"}],
                                  output_length=8) for step in (1, 2)])
        async with ReadyStepScheduler(WorkloadMockLLM(), max_active_tasks=1) as s:
            result = await replay_task(s, task, Progress(), {"failed": 0, "timeout": 0, "skipped": 0})
            self.assertEqual(result["n_steps_completed"], 2)
            self.assertEqual(result["status"], "success")
            self.assertGreaterEqual(result["timing_metadata"]["task_duration_ms"],
                                    result["timing_metadata"]["admission_wait_ms"])
            dispatch = [e for e in s.events if e["event"] == "dispatch"]
            self.assertEqual([e["continuation"] for e in dispatch], [False, True])
            self.assertEqual(s.active_task_count, 0)

    async def test_validation_and_explicit_lifecycle(self):
        for kwargs in ({"max_active_tasks": 0}, {"max_continuation_burst": True},
                       {"max_ready_wait_s": float("nan")}, {"max_ready_wait_s": 0},
                       {"prioritize_continuations": 1}):
            with self.assertRaises(ValueError):
                ReadyStepScheduler(ControlledBackend(), **kwargs)
        async with ReadyStepScheduler(ControlledBackend()) as s:
            with self.assertRaisesRegex(ValueError, "task_scope"):
                await s.submit(request("x", "x"))
            async with s.task_scope("x"):
                with self.assertRaises(ValueError):
                    async with s.task_scope("x"):
                        pass


if __name__ == "__main__":
    unittest.main()
