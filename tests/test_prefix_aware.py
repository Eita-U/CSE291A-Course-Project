
"""Unit tests for the Phase 2 Prefix-aware Scheduler.

These tests use a mock backend, not the real llama.cpp server.
They verify scheduling behavior, not actual KV cache performance.
"""

import asyncio
import unittest

from scheduler.prefix_aware import PrefixAwareScheduler
from scheduler.fifo import FIFOScheduler


class RecordingBackend:
    def __init__(self):
        self.order = []
        self.gate = asyncio.Event()

    async def generate(self, request):
        self.order.append(request["request_id"])

        # Keep A1 running so the other requests can enter the queue.
        if request["request_id"] == "A1":
            await self.gate.wait()

        return {
            "response": "ok",
            "token_usage": {"completion_tokens": 1},
        }


def request(name, prompt):
    return {
        "request_id": name,
        "task_id": name,
        "step_id": 0,
        "prompt": prompt,
    }


class PrefixPolicyTests(unittest.IsolatedAsyncioTestCase):

    # Test 1: Prefix-aware reordering
    async def test_reorders_only_queued_requests(self):
        backend = RecordingBackend()
        scheduler = PrefixAwareScheduler(
            backend,
            concurrency=1,
            lookahead=4,
            history_size=1,
            max_wait_s=999,
            min_shared_chars=20,
        )
        await scheduler.start()

        prefix_a = "A" * 150
        prefix_b = "B" * 150

        tasks = [
            asyncio.create_task(
                scheduler.submit(request(name, prompt))
            )
            for name, prompt in [
                ("A1", prefix_a + " one"),
                ("B1", prefix_b + " one"),
                ("A2", prefix_a + " two"),
                ("B2", prefix_b + " two"),
            ]
        ]

        await asyncio.sleep(0.01)
        backend.gate.set()

        results = await asyncio.gather(*tasks)
        await scheduler.shutdown()

        self.assertEqual(
            backend.order,
            ["A1", "A2", "B1", "B2"],
        )
        self.assertTrue(
            all(r["status"] == "success" for r in results)
        )
        self.assertEqual(len(scheduler.policy_decisions), 4)

    # Test 2: Basic aging behavior
    async def test_aging_selects_waiting_first(self):
        backend = RecordingBackend()
        scheduler = PrefixAwareScheduler(
            backend,
            concurrency=1,
            max_wait_s=1e-6,
        )
        await scheduler.start()

        tasks = [
            asyncio.create_task(
                scheduler.submit(request(name, "p" * 80))
            )
            for name in ["A1", "B1", "A2"]
        ]

        await asyncio.sleep(0.01)
        backend.gate.set()

        await asyncio.gather(*tasks)
        await scheduler.shutdown()

        self.assertEqual(
            backend.order,
            ["A1", "B1", "A2"],
        )

    # Test 3: Original FIFO baseline
    async def test_fifo_interface(self):
        backend = RecordingBackend()
        scheduler = FIFOScheduler(
            backend,
            concurrency=1,
        )
        await scheduler.start()

        tasks = [
            asyncio.create_task(
                scheduler.submit(request(name, "p" * 80))
            )
            for name in ["A1", "B1", "A2"]
        ]

        await asyncio.sleep(0.01)
        backend.gate.set()

        await asyncio.gather(*tasks)
        await scheduler.shutdown()

        self.assertEqual(
            backend.order,
            ["A1", "B1", "A2"],
        )

    # Test 4: Aging overrides stronger prefix similarity
    async def test_aging_overrides_stronger_prefix(self):
        backend = RecordingBackend()
        scheduler = PrefixAwareScheduler(
            backend,
            concurrency=1,
            lookahead=4,
            history_size=2,
            min_shared_chars=20,
            max_wait_s=0.05,
        )
        await scheduler.start()

        t1 = asyncio.create_task(
            scheduler.submit(
                request("A1", "A" * 100 + " first")
            )
        )
        await asyncio.sleep(0.01)

        t2 = asyncio.create_task(
            scheduler.submit(
                request("B1", "B" * 100 + " old")
            )
        )

        # B1 becomes old enough to trigger aging.
        await asyncio.sleep(0.08)

        t3 = asyncio.create_task(
            scheduler.submit(
                request("A2", "A" * 100 + " new")
            )
        )
        await asyncio.sleep(0)

        backend.gate.set()

        results = await asyncio.gather(t1, t2, t3)
        await scheduler.shutdown()

        self.assertEqual(
            backend.order,
            ["A1", "B1", "A2"],
        )
        self.assertEqual(
            scheduler.policy_decisions[1]["reason"],
            "aging",
        )
        self.assertTrue(
            all(r["status"] == "success" for r in results)
        )

    # Test 5: No shared prefix -> FIFO fallback
    async def test_no_shared_prefix_falls_back_to_fifo(self):
        backend = RecordingBackend()
        scheduler = PrefixAwareScheduler(
            backend,
            concurrency=1,
            lookahead=4,
            history_size=2,
            min_shared_chars=20,
            max_wait_s=999,
        )
        await scheduler.start()

        tasks = [
            asyncio.create_task(
                scheduler.submit(request(name, prompt))
            )
            for name, prompt in [
                ("A1", "A" * 100),
                ("B1", "B" * 100),
                ("C1", "C" * 100),
            ]
        ]

        await asyncio.sleep(0.01)
        backend.gate.set()

        await asyncio.gather(*tasks)
        await scheduler.shutdown()

        self.assertEqual(
            backend.order,
            ["A1", "B1", "C1"],
        )
        self.assertEqual(
            [x["reason"] for x in scheduler.policy_decisions],
            ["fifo_fallback"] * 3,
        )

    # Test 6: New scheduler response compatibility
    async def test_new_scheduler_response_contract(self):
        backend = RecordingBackend()
        backend.gate.set()

        scheduler = PrefixAwareScheduler(
            backend,
            concurrency=1,
        )

        async with scheduler:
            result = await scheduler.submit(
                request("A1", "test prompt")
            )

        self.assertEqual(result["status"], "success")
        self.assertEqual(result["request_id"], "A1")
        self.assertEqual(result["task_id"], "A1")
        self.assertEqual(result["step_id"], 0)
        self.assertEqual(result["response"], "ok")

        self.assertEqual(
            result["token_usage"]["completion_tokens"],
            1,
        )
        self.assertIn(
            "queue_time_ms",
            result["timing_metadata"],
        )
        self.assertIn(
            "api_time_ms",
            result["timing_metadata"],
        )
        self.assertEqual(
            len(scheduler.policy_decisions),
            1,
        )

    # Test 7: Lookahead = 1 preserves FIFO order
    async def test_lookahead_one_keeps_fifo(self):
        backend = RecordingBackend()
        scheduler = PrefixAwareScheduler(
            backend,
            concurrency=1,
            lookahead=1,
            history_size=1,
            min_shared_chars=20,
            max_wait_s=999,
        )
        await scheduler.start()

        tasks = [
            asyncio.create_task(
                scheduler.submit(request(name, prompt))
            )
            for name, prompt in [
                ("A1", "A" * 100 + " first"),
                ("B1", "B" * 100 + " first"),
                ("A2", "A" * 100 + " second"),
            ]
        ]

        await asyncio.sleep(0.01)
        backend.gate.set()

        await asyncio.gather(*tasks)
        await scheduler.shutdown()

        self.assertEqual(
            backend.order,
            ["A1", "B1", "A2"],
        )

        self.assertTrue(
            all(
                d["selected_queued_index"] == 0
                for d in scheduler.policy_decisions
            )
        )


if __name__ == "__main__":
    unittest.main()
