"""Experimental prefix-aware dispatch for Phase 2 (prototype, not a cache manager).

Keeps the Phase 1 request/backend contract and worker implementation. Reorders a
bounded lookahead of *already-queued* requests using a cheap text approximation
of cache affinity to recently dispatched requests. No preemption, no llama.cpp
cache state or eviction control. Verify actual cache hits on the GPU server.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections import deque
from typing import Any

from .fifo import FIFOScheduler, LLMBackend, _Pending


def _serialize_prompt(request: Any) -> str:
    """Stable text approximation; NOT llama.cpp token IDs or chat-template bytes."""
    if request.prompt is not None:
        return request.prompt
    # Serialize messages one at a time: shared earlier turns remain a prefix even
    # when a later request appends another message to its history.
    return "\n".join(json.dumps(msg, ensure_ascii=False, sort_keys=True,
                                separators=(",", ":")) for msg in request.messages)


def _common_prefix_chars(a: str, b: str) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


class _PrefixAffinityQueue(asyncio.Queue[_Pending | None]):
    """Custom queue selection while retaining asyncio.Queue join/task_done rules."""

    def __init__(self, *, lookahead: int, history_size: int,
                 max_wait_s: float, min_shared_chars: int):
        super().__init__()
        self.lookahead = lookahead
        self.history: deque[str] = deque(maxlen=history_size)
        self.max_wait_s = max_wait_s
        self.min_shared_chars = min_shared_chars
        self.decisions: list[dict[str, Any]] = []

    def _get(self) -> _Pending | None:
        started = time.perf_counter()
        candidates = list(self._queue)[:self.lookahead]
        # Shutdown sentinels are only added once the queue is drained.
        if not candidates or candidates[0] is None:
            return self._queue.popleft()

        now = time.perf_counter()
        aged = [(i, item) for i, item in enumerate(candidates)
                if item is not None and now - item.queued_at >= self.max_wait_s]
        if aged:
            # Hard aging bound for next dispatch opportunity, not a latency SLA.
            chosen = min(aged, key=lambda pair: (pair[1].queued_at, pair[0]))[0]
            reason = "aging"
            similarity = 0
        else:
            scored = []
            for i, item in enumerate(candidates):
                if item is None:
                    continue
                prompt = _serialize_prompt(item.request)
                score = max((_common_prefix_chars(prompt, previous)
                             for previous in self.history), default=0)
                if score < self.min_shared_chars:
                    score = 0
                scored.append((score, -i, i))
            similarity, _, chosen = max(scored)
            reason = "prefix" if similarity > 0 else "fifo_fallback"

        item = self._queue[chosen]
        del self._queue[chosen]
        if item is not None:
            self.history.append(_serialize_prompt(item.request))
            self.decisions.append({
                "request_id": item.request.request_id,
                "selected_queued_index": chosen,
                "reason": reason,
                "common_prefix_chars": similarity,
                "decision_overhead_ms": (time.perf_counter() - started) * 1000,
            })
        return item


class PrefixAwareScheduler(FIFOScheduler):
    """Drop-in Phase 1 scheduler variant; same submit/start/shutdown contract.

    The ordering heuristic approximates recently dispatched (not necessarily
    resident) prefixes. It intentionally does not claim to control retention.
    """

    def __init__(self, backend: LLMBackend, concurrency: int = 1,
                 request_timeout_s: float | None = 60.0, *,
                 lookahead: int = 8, history_size: int = 2,
                 max_wait_s: float = 10.0, min_shared_chars: int = 64):
        super().__init__(backend, concurrency, request_timeout_s)
        if any(type(v) is not int or v < 1 for v in (lookahead, history_size)):
            raise ValueError("lookahead and history_size must be positive integers")
        if max_wait_s <= 0 or min_shared_chars < 0:
            raise ValueError("max_wait_s must be >0 and min_shared_chars >=0")
        self._queue = _PrefixAffinityQueue(
            lookahead=lookahead, history_size=history_size,
            max_wait_s=max_wait_s, min_shared_chars=min_shared_chars,
        )

    @property
    def policy_decisions(self) -> list[dict[str, Any]]:
        return list(self._queue.decisions)
