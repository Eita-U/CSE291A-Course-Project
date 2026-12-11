import asyncio
import unittest

from scheduler import SlotAffinityScheduler


def request(agent, step):
    return {
        "request_id": f"{agent}-{step}", "task_id": agent, "step_id": step,
        "prompt": f"{agent} step {step}",
        "generation_settings": {"max_tokens": 16, "temperature": 0},
    }


async def eventually(predicate):
    async with asyncio.timeout(2):
        while not predicate():
            await asyncio.sleep(0)


class SlotBackend:
    """Records the slot each request was pinned to; gates control completion."""

    def __init__(self):
        self.started = []  # (request_id, id_slot)
        self.gates = {}
        self.active = 0
        self.peak = 0

    async def generate(self, value):
        rid = value["request_id"]
        self.started.append((rid, value["generation_settings"]["id_slot"]))
        self.active += 1
        self.peak = max(self.peak, self.active)
        try:
            await self.gates.setdefault(rid, asyncio.Event()).wait()
            return {"response": rid, "token_usage": {"completion_tokens": 1}}
        finally:
            self.active -= 1

    def release(self, rid):
        self.gates.setdefault(rid, asyncio.Event()).set()

    def started_ids(self):
        return [rid for rid, _ in self.started]


class SlotAffinityTests(unittest.IsolatedAsyncioTestCase):
    async def make(self, backend, **kwargs):
        scheduler = SlotAffinityScheduler(backend, **kwargs)
        self.addAsyncCleanup(scheduler.shutdown, graceful=False)
        return scheduler

    async def run_step(self, scheduler, backend, agent, step):
        task = asyncio.create_task(scheduler.submit(request(agent, step)))
        await eventually(lambda: f"{agent}-{step}" in backend.started_ids())
        backend.release(f"{agent}-{step}")
        return await task

    async def test_held_slot_goes_back_to_its_agent(self):
        backend = SlotBackend()
        scheduler = await self.make(backend, slots=1, hold_s=10, max_skips=3)
        first = await self.run_step(scheduler, backend, "A", 1)
        self.assertFalse(first["slot_hit"])
        # B arrives during A's tool wait: the slot is held for A.
        b = asyncio.create_task(scheduler.submit(request("B", 1)))
        await asyncio.sleep(0.01)
        self.assertEqual(backend.started_ids(), ["A-1"])
        second = await self.run_step(scheduler, backend, "A", 2)
        self.assertTrue(second["slot_hit"])
        self.assertEqual(second["slot_id"], 0)
        # B was skipped by the first hold, by A-2 jumping ahead, and by the
        # second hold: at the limit of 3 it takes the slot.
        await eventually(lambda: "B-1" in backend.started_ids())
        backend.release("B-1")
        result = await b
        self.assertFalse(result["slot_hit"])
        self.assertEqual(result["skips"], 3)

    async def test_records_decision_time(self):
        backend = SlotBackend()
        scheduler = await self.make(backend, slots=1, hold_s=10, max_skips=3)
        result = await self.run_step(scheduler, backend, "A", 1)
        self.assertGreaterEqual(result["decision_us"], 0)
        # B waits behind A's hold, so some decisions dispatch nothing; all are logged.
        b = asyncio.create_task(scheduler.submit(request("B", 1)))
        await asyncio.sleep(0.01)
        self.assertGreater(len(scheduler.decision_us), 1)
        self.assertTrue(all(us >= 0 for us in scheduler.decision_us))
        await scheduler.shutdown(graceful=False)
        await b

    async def test_hold_expires_when_agent_does_not_return(self):
        backend = SlotBackend()
        scheduler = await self.make(backend, slots=1, hold_s=0.05, max_skips=10)
        await self.run_step(scheduler, backend, "A", 1)
        b = asyncio.create_task(scheduler.submit(request("B", 1)))
        await eventually(lambda: "B-1" in backend.started_ids())
        backend.release("B-1")
        result = await b
        self.assertEqual(result["status"], "success")
        self.assertEqual(result["skips"], 1)

    async def test_skip_limit_overrides_hold(self):
        backend = SlotBackend()
        scheduler = await self.make(backend, slots=1, hold_s=10, max_skips=2)
        await self.run_step(scheduler, backend, "A", 1)
        b = asyncio.create_task(scheduler.submit(request("B", 1)))
        await asyncio.sleep(0.01)
        # A's step 2 reuses the held slot and skips B a second time...
        await self.run_step(scheduler, backend, "A", 2)
        # ...so B reaches the limit and takes the slot despite the new hold.
        await eventually(lambda: "B-1" in backend.started_ids())
        backend.release("B-1")
        result = await b
        self.assertEqual(result["skips"], 2)
        self.assertEqual(backend.started_ids(), ["A-1", "A-2", "B-1"])

    async def test_agents_keep_their_slots_and_eviction_is_lru(self):
        backend = SlotBackend()
        scheduler = await self.make(backend, slots=2, hold_s=0, max_skips=3)
        await self.run_step(scheduler, backend, "A", 1)
        await self.run_step(scheduler, backend, "B", 1)
        slots = dict(backend.started)
        self.assertNotEqual(slots["A-1"], slots["B-1"])  # empty slot before eviction
        second = await self.run_step(scheduler, backend, "A", 2)
        self.assertTrue(second["slot_hit"])
        self.assertEqual(second["slot_id"], slots["A-1"])
        # C evicts the least recently used context, B's.
        third = await self.run_step(scheduler, backend, "C", 1)
        self.assertEqual(third["slot_id"], slots["B-1"])

    async def test_concurrency_never_exceeds_slots(self):
        backend = SlotBackend()
        scheduler = await self.make(backend, slots=3, hold_s=0)
        tasks = [asyncio.create_task(scheduler.submit(request(f"agent{i}", 1))) for i in range(8)]
        await eventually(lambda: len(backend.started) == 3)
        for i in range(8):
            backend.release(f"agent{i}-1")
            await tasks[i]
        results = await asyncio.gather(*tasks)
        self.assertEqual(backend.peak, 3)
        self.assertEqual({r["slot_id"] for r in results}, {0, 1, 2})
        self.assertTrue(all(r["status"] == "success" for r in results))

    async def test_timeout_and_failure_free_the_slot(self):
        class Failing:
            async def generate(self, value):
                if value["request_id"] == "A-1":
                    await asyncio.sleep(10)
                if value["request_id"] == "B-1":
                    raise RuntimeError("boom")
                return {"response": "ok"}

        scheduler = await self.make(Failing(), slots=1, hold_s=10, request_timeout_s=0.05)
        results = await asyncio.gather(
            scheduler.submit(request("A", 1)), scheduler.submit(request("B", 1)),
            scheduler.submit(request("C", 1)),
        )
        self.assertEqual([r["status"] for r in results], ["timeout", "failed", "success"])

    async def test_graceful_shutdown_drains_past_holds(self):
        backend = SlotBackend()
        scheduler = SlotAffinityScheduler(backend, slots=1, hold_s=10)
        await self.run_step(scheduler, backend, "A", 1)
        b = asyncio.create_task(scheduler.submit(request("B", 1)))
        await asyncio.sleep(0.01)
        shutdown = asyncio.create_task(scheduler.shutdown())
        await eventually(lambda: "B-1" in backend.started_ids())
        backend.release("B-1")
        await shutdown
        self.assertEqual((await b)["status"], "success")
        with self.assertRaises(RuntimeError):
            await scheduler.submit(request("C", 1))

    async def test_abort_cancels_running_and_waiting(self):
        backend = SlotBackend()
        scheduler = SlotAffinityScheduler(backend, slots=1, hold_s=0)
        tasks = [asyncio.create_task(scheduler.submit(request(f"agent{i}", 1))) for i in range(3)]
        await eventually(lambda: len(backend.started) == 1)
        await scheduler.shutdown(graceful=False)
        statuses = [r["status"] for r in await asyncio.gather(*tasks)]
        self.assertEqual(statuses, ["cancelled"] * 3)

    async def test_request_snapshot_is_not_mutated(self):
        backend = SlotBackend()
        scheduler = await self.make(backend, slots=1)
        value = request("A", 1)
        task = asyncio.create_task(scheduler.submit(value))
        await eventually(lambda: backend.started)
        backend.release("A-1")
        await task
        self.assertNotIn("id_slot", value["generation_settings"])

    def test_validation(self):
        for kwargs in ({"slots": 0}, {"slots": 1.5}, {"hold_s": -1}, {"hold_s": float("inf")},
                       {"max_skips": 0}, {"request_timeout_s": 0}, {"kv_budget": 0}, {"kv_budget": 1.5}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                SlotAffinityScheduler(object(), **kwargs)



def sized(agent, step, chars):
    value = request(agent, step)
    value["prompt"] = "x" * chars
    value["generation_settings"] = {"max_tokens": 0}
    return value


class TokenBackend(SlotBackend):
    """Reports 3 characters per prompt token, the scheduler's starting guess."""

    async def generate(self, value):
        result = await super().generate(value)
        result["token_usage"] = {"prompt_tokens": len(value["prompt"]) // 3, "completion_tokens": 0}
        return result


class KVBudgetTests(unittest.IsolatedAsyncioTestCase):
    async def make(self, backend, **kwargs):
        self.erased = []

        async def evict(index):
            self.erased.append(index)

        scheduler = SlotAffinityScheduler(backend, evict=evict, **kwargs)
        self.addAsyncCleanup(scheduler.shutdown, graceful=False)
        return scheduler

    async def test_waits_for_room_then_erases_idle_context(self):
        backend = TokenBackend()
        scheduler = await self.make(backend, slots=2, hold_s=0, kv_budget=100)
        a = asyncio.create_task(scheduler.submit(sized("A", 1, 150)))   # 50 tokens
        await eventually(lambda: backend.started)
        b = asyncio.create_task(scheduler.submit(sized("B", 1, 210)))   # 70 tokens
        await asyncio.sleep(0.01)
        self.assertEqual(backend.started_ids(), ["A-1"])  # 50 + 70 > 100
        backend.release("A-1")
        await a
        # A's idle 50 tokens must go for B to fit.
        await eventually(lambda: "B-1" in backend.started_ids())
        a_slot = dict(backend.started)["A-1"]
        self.assertEqual(self.erased, [a_slot])
        backend.release("B-1")
        self.assertEqual((await b)["kv_estimate"], 70)
        self.assertEqual(scheduler.stats["evictions"], 1)

    async def test_small_request_bypasses_large_one(self):
        backend = TokenBackend()
        scheduler = await self.make(backend, slots=3, hold_s=0, kv_budget=100)
        a = asyncio.create_task(scheduler.submit(sized("A", 1, 180)))   # 60
        await eventually(lambda: backend.started)
        b = asyncio.create_task(scheduler.submit(sized("B", 1, 180)))   # 60: no room
        c = asyncio.create_task(scheduler.submit(sized("C", 1, 90)))    # 30: fits
        await eventually(lambda: "C-1" in backend.started_ids())
        self.assertNotIn("B-1", backend.started_ids())
        for rid in ("A-1", "C-1", "B-1"):
            backend.release(rid)
        results = await asyncio.gather(a, b, c)
        self.assertEqual(results[1]["skips"], 1)

    async def test_request_at_skip_limit_blocks_the_queue(self):
        backend = TokenBackend()
        scheduler = await self.make(backend, slots=3, hold_s=0, kv_budget=100, max_skips=1)
        a = asyncio.create_task(scheduler.submit(sized("A", 1, 180)))   # 60
        await eventually(lambda: backend.started)
        b = asyncio.create_task(scheduler.submit(sized("B", 1, 180)))   # 60
        c = asyncio.create_task(scheduler.submit(sized("C", 1, 60)))    # 20: bypasses B once
        await eventually(lambda: "C-1" in backend.started_ids())
        d = asyncio.create_task(scheduler.submit(sized("D", 1, 30)))    # 10 would fit...
        await asyncio.sleep(0.01)
        self.assertNotIn("D-1", backend.started_ids())  # ...but B is at the limit
        backend.release("A-1")
        await a
        await eventually(lambda: "B-1" in backend.started_ids())
        for rid in ("B-1", "C-1", "D-1"):
            backend.release(rid)
        await asyncio.gather(b, c, d)
        order = backend.started_ids()
        self.assertLess(order.index("B-1"), order.index("D-1"))

    async def test_held_context_kept_while_others_run(self):
        backend = TokenBackend()
        scheduler = await self.make(backend, slots=3, hold_s=10, kv_budget=100, max_skips=10)
        await asyncio.gather(
            scheduler.submit(sized("A", 1, 150)),                       # 50, then held
            self._finish_when_started(backend, "A-1"),
        )
        c = asyncio.create_task(scheduler.submit(sized("C", 1, 120)))   # 40, keeps running
        await eventually(lambda: "C-1" in backend.started_ids())
        b = asyncio.create_task(scheduler.submit(sized("B", 1, 90)))    # 30: needs A's room
        await asyncio.sleep(0.01)
        self.assertNotIn("B-1", backend.started_ids())
        self.assertEqual(self.erased, [])
        # Once nothing runs, the held context may go.
        backend.release("C-1")
        await c
        await eventually(lambda: "B-1" in backend.started_ids())
        self.assertEqual(len(self.erased), 1)
        backend.release("B-1")
        await b

    async def _finish_when_started(self, backend, rid):
        await eventually(lambda: rid in backend.started_ids())
        backend.release(rid)

    async def test_learns_characters_per_token(self):
        class FourCharsPerToken(SlotBackend):
            async def generate(self, value):
                result = await super().generate(value)
                result["token_usage"] = {"prompt_tokens": len(value["prompt"]) // 4}
                return result

        backend = FourCharsPerToken()
        scheduler = await self.make(backend, slots=1, hold_s=0, kv_budget=10_000)
        first = asyncio.gather(scheduler.submit(sized("A", 1, 400)), self._finish_when_started(backend, "A-1"))
        self.assertEqual((await first)[0]["kv_estimate"], 134)  # 400 / 3 before any response
        second = asyncio.gather(scheduler.submit(sized("A", 2, 400)), self._finish_when_started(backend, "A-2"))
        self.assertEqual((await second)[0]["kv_estimate"], 100)  # 400 / 4 learned

    async def test_without_budget_nothing_is_erased(self):
        backend = TokenBackend()
        scheduler = await self.make(backend, slots=1, hold_s=0)
        for step in (1, 2):
            await asyncio.gather(
                scheduler.submit(sized(f"agent{step}", 1, 30_000)),
                self._finish_when_started(backend, f"agent{step}-1"),
            )
        self.assertEqual(self.erased, [])


if __name__ == "__main__":
    unittest.main()
