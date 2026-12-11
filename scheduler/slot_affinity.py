"""Slot-affinity dispatch: keep each agent's context in the same llama.cpp slot.

llama.cpp reuses a prompt prefix only while it is still in a slot. With more
agents than slots, FIFO hands a freed slot to whichever request is next, which
overwrites the previous agent's context. This scheduler instead:

1. Pins every request to a server slot with ``id_slot`` and remembers which
   agent (task_id) each slot holds.
2. Sends a waiting request to its agent's slot when that slot is free.
3. After a request finishes, holds its slot for ``hold_s`` seconds so the
   agent's next step, which arrives after a tool wait, finds its context.
4. Gives a slot to an agent without one only by evicting an empty slot first,
   then the least recently used one, never a held slot.
5. Bounds unfairness: a request skipped ``max_skips`` times (a younger
   request dispatched first, or a slot held while it waited) takes the next
   free slot, held or not.

``slots`` must equal the server's ``--parallel``; slot i maps to id_slot i.

With ``kv_budget`` (for llama.cpp's shared KV pool, ``--kv-unified``), the
scheduler also tracks the tokens each slot holds and admits a request only if
the pool stays within the budget:

6. A request's size is estimated from its text length (characters per token
   learned from earlier responses) plus ``max_tokens``.
7. To make room, idle contexts are erased through ``evict(slot_index)``, least
   recently used first and never a held slot. If a request still does not fit,
   smaller requests behind it may go first; each such bypass counts as a skip,
   and a request at the skip limit blocks the queue until it fits.
"""

import asyncio
import math
from dataclasses import dataclass, field
from time import perf_counter as _perf
from typing import Any, Awaitable, Callable
from collections import deque

from .fifo import LLMBackend, _build_response, _Pending, _utc_now, _validate_result
from .schemas import InferenceRequest, InferenceResponse, RequestStatus
from .ready import choose_continuation_candidate
from .prefix_aware import _serialize_prompt, choose_prefix_candidate


@dataclass
class _Slot:
    index: int
    busy: bool = False
    owner: str | None = None  # task whose context the slot holds
    last_used: float = 0.0
    hold_until: float = 0.0   # reserved for the owner's next step until then
    charged: set[str] = field(default_factory=set)  # requests already skipped by this hold
    tokens: int = 0           # KV tokens held, or reserved while busy


@dataclass
class _Waiting:
    item: _Pending
    skips: int = 0
    chars: int = 0


class SlotAffinityScheduler:
    """Single-event-loop, single-use scheduler with the FIFOScheduler interface.

    Results add ``slot_id``, ``slot_hit`` (sent to the slot already holding its
    agent's context), ``skips``, ``decision_us`` (time spent choosing it) and,
    with a budget, ``kv_estimate`` to the FIFO response fields. ``stats`` counts
    erased and overwritten contexts; ``decision_us`` lists every dispatch
    decision's time, including ones that dispatched nothing.
    """

    def __init__(
        self, backend: LLMBackend, slots: int = 1,
        request_timeout_s: float | None = 60.0,
        hold_s: float = 2.0, max_skips: int = 3,
        kv_budget: int | None = None,
        evict: Callable[[int], Awaitable[Any]] | None = None,
        ready_priority: bool = False,
        prefix_priority: bool = False,
    ) -> None:
        if type(slots) is not int or slots < 1:
            raise ValueError("slots must be a positive integer")
        if request_timeout_s is not None and (
            isinstance(request_timeout_s, bool)
            or not isinstance(request_timeout_s, (int, float))
            or not math.isfinite(request_timeout_s)
            or request_timeout_s <= 0
        ):
            raise ValueError("request_timeout_s must be positive and finite, or None")
        if (
            isinstance(hold_s, bool) or not isinstance(hold_s, (int, float))
            or not math.isfinite(hold_s) or hold_s < 0
        ):
            raise ValueError("hold_s must be a non-negative finite number")
        if type(max_skips) is not int or max_skips < 1:
            raise ValueError("max_skips must be a positive integer")
        if kv_budget is not None and (type(kv_budget) is not int or kv_budget < 1):
            raise ValueError("kv_budget must be a positive integer or None")
        self.backend = backend
        self.request_timeout_s = request_timeout_s
        self.hold_s = float(hold_s)
        self.max_skips = max_skips
        self.kv_budget = kv_budget
        self._evict = evict
        self._chars_per_token: float | None = None  # learned; None until a response
        self.stats = {"evictions": 0, "overwrites": 0}
        # Wall time of every dispatch decision, in microseconds. Erase calls run
        # later in _run, so this is the policy's own cost, not network time.
        self.decision_us: list[float] = []
        self._slots = [_Slot(i) for i in range(slots)]
        self._waiting: list[_Waiting] = []
        self._pending: dict[str, _Pending] = {}
        self._running: dict[int, asyncio.Task[None]] = {}
        self._timers: set[asyncio.TimerHandle] = set()
        self._idle = asyncio.Event()
        self._idle.set()
        self._closing = False
        self._aborting = False
        self._shutdown_task: asyncio.Task[None] | None = None
        self._loop: asyncio.AbstractEventLoop | None = None

        if ready_priority and prefix_priority:
            raise ValueError("Choose either Ready-step or Prefix-aware priority")

        self.ready_priority = ready_priority
        self._successful_tasks: set[str] = set()
        self._continuation_burst = 0
        self.policy_decisions: list[dict[str, Any]] = []

        self.prefix_priority = prefix_priority
        self._prefix_history: deque[str] = deque(maxlen=2)

    @property
    def concurrency(self) -> int:
        return len(self._slots)

    def _check_loop(self) -> None:
        loop = asyncio.get_running_loop()
        if self._loop is not None and self._loop is not loop:
            raise RuntimeError("Scheduler must be used on its original event loop")
        self._loop = loop

    async def start(self) -> None:
        self._check_loop()
        if self._closing:
            raise RuntimeError("Scheduler is shutting down or closed")

    async def submit(
        self, request: InferenceRequest | dict[str, Any],
    ) -> InferenceResponse:
        parsed = InferenceRequest.parse(request)
        await self.start()
        if parsed.request_id in self._pending:
            raise ValueError(f"Duplicate outstanding request_id: {parsed.request_id}")
        item = _Pending(
            parsed, asyncio.get_running_loop().create_future(),
            _perf(), _utc_now(),
        )
        self._pending[parsed.request_id] = item
        self._waiting.append(_Waiting(item, chars=_text_chars(parsed)))
        self._idle.clear()
        self._dispatch()
        return await asyncio.shield(item.future)

    def get_status(self, request_id: str) -> str | None:
        """Return queued/running for outstanding work; completed records are returned to callers."""
        item = self._pending.get(request_id)
        return None if item is None else ("queued" if item.dispatched_at is None else "running")

    # Dispatch policy. Times are event-loop time so hold timers and checks agree.

    def _home(self, entry: _Waiting) -> _Slot | None:
        """The free slot holding this request's agent context, if any."""
        task_id = entry.item.request.task_id
        return next(
            (s for s in self._slots if s.owner == task_id and not s.busy), None,
        )

    def _victim(self, free: list[_Slot], now: float, allow_held: bool) -> _Slot | None:
        """Free slot to overwrite: empty first, then least recently used."""
        candidates = [s for s in free if allow_held or s.hold_until <= now]
        if not candidates:
            return None
        return min(candidates, key=lambda s: (s.owner is not None, s.last_used))

    def _estimate(self, entry: _Waiting) -> int:
        """KV tokens the request will occupy: prompt estimate plus max_tokens."""
        chars_per_token = self._chars_per_token or 3.0  # conservative before any response
        max_tokens = entry.item.request.generation_settings.get("max_tokens") or 0
        return math.ceil(entry.chars / chars_per_token) + int(max_tokens)

    def _fits(
        self, entry: _Waiting, slot: _Slot, now: float, allow_held: bool,
    ) -> list[_Slot] | None:
        """Idle slots to erase so the request fits the budget, or None if it can't."""
        if self.kv_budget is None:
            return []
        excess = (
            sum(s.tokens for s in self._slots) - slot.tokens
            + self._estimate(entry) - self.kv_budget
        )
        if excess <= 0:
            return []
        # With nothing running, nothing will free memory, so held contexts may
        # go too; a request too large even for an empty pool runs anyway.
        idle_pool = not any(s.busy for s in self._slots)
        evictable = sorted(
            (s for s in self._slots
             if s is not slot and not s.busy and s.tokens > 0 and self._evict is not None
             and (allow_held or idle_pool or s.hold_until <= now)),
            key=lambda s: (s.hold_until > now, s.last_used),
        )
        chosen = []
        for s in evictable:
            chosen.append(s)
            excess -= s.tokens
            if excess <= 0:
                return chosen
        return chosen if idle_pool else None

    def _ready_candidate(self) -> tuple[int, str]:
        first_new = None
        first_continuation = None

        for index, entry in enumerate(self._waiting):
            task_id = entry.item.request.task_id
            if task_id in self._successful_tasks:
                if first_continuation is None:
                    first_continuation = index

            elif first_new is None:
                first_new = index

            if first_new is not None and first_continuation is not None:
                break

        return choose_continuation_candidate(
            first_new=first_new,
            first_continuation=first_continuation,
            head_wait_s=_perf() - self._waiting[0].item.queued_at,
            burst=self._continuation_burst,
            max_burst=3,
            max_wait_s=30.0,
        )

    def _choose_preferred(self, free: list[_Slot], now: float,) -> tuple[int, _Slot, list[_Slot]] | None:
        if self.prefix_priority:
            preferred, reason, similarity = choose_prefix_candidate(
                candidates=[entry.item for entry in self._waiting[:8]],
                history=self._prefix_history,
                now=_perf(),
                max_wait_s=10.0,
                min_shared_chars=64,
            )
            policy_log = {
                "prefix_reason": reason,
                "preferred_common_prefix_chars": similarity,
            }
            preferred_reason = "prefix_candidate"
        else:
            preferred, reason = self._ready_candidate()
            policy_log = {"ready_reason": reason}
            preferred_reason = "ready_candidate"
        preferred_request_id = self._waiting[preferred].item.request.request_id
        candidates = [preferred]
        candidates.extend(index for index in range(len(self._waiting)) if index != preferred)

        preferred_blocked_by = None

        for index in candidates:
            entry = self._waiting[index]
            slot = self._home(entry) or self._victim(free, now, allow_held=False)
            if slot is None:
                if index == preferred:
                    preferred_blocked_by = "no_eligible_slot"
                continue

            evictions = self._fits(entry, slot, now, allow_held=False)
            if evictions is None:
                if index == preferred:
                    preferred_blocked_by = "kv_budget"
                continue

            self.policy_decisions.append({
                "preferred_request_id": preferred_request_id,
                "selected_request_id": entry.item.request.request_id,
                **policy_log,
                "selection_reason": (preferred_reason  if index == preferred else "fifo_fallback"),
                "preferred_blocked_by": preferred_blocked_by,
                "slot_id": slot.index,
                "planned_eviction_slots": [other.index for other in evictions],
            })

            return index, slot, evictions

        return None

    def _choose(self, free: list[_Slot], now: float) -> tuple[int, _Slot, list[_Slot]] | None:
        for i, entry in enumerate(self._waiting):
            if entry.skips >= self.max_skips:
                slot = self._home(entry) or self._victim(free, now, allow_held=True)
                evictions = self._fits(entry, slot, now, allow_held=True)
                # At the limit, it goes next or nothing does.
                return None if evictions is None else (i, slot, evictions)
        if self.ready_priority or self.prefix_priority:
            return self._choose_preferred(free, now)
        homeless = []
        for i, entry in enumerate(self._waiting):
            home = self._home(entry)
            if home is None:
                homeless.append(i)
                continue
            evictions = self._fits(entry, home, now, allow_held=False)
            if evictions is not None:
                return i, home, evictions
        for i in homeless:
            slot = self._victim(free, now, allow_held=False)
            if slot is None:
                return None
            evictions = self._fits(self._waiting[i], slot, now, allow_held=False)
            if evictions is not None:
                return i, slot, evictions
        return None

    def _dispatch(self) -> None:
        if self._aborting:
            return
        now = asyncio.get_running_loop().time()
        while self._waiting:
            free = [s for s in self._slots if not s.busy]
            if not free:
                break
            started = _perf()
            choice = self._choose(free, now)
            decision_us = (_perf() - started) * 1e6
            self.decision_us.append(decision_us)
            if choice is None:
                # Nothing can go now. Each held free slot skips the request next
                # in line once; at the limit it takes a held slot.
                head = self._waiting[0]
                rid = head.item.request.request_id
                charged = False
                for slot in free:
                    if slot.hold_until > now and rid not in slot.charged:
                        slot.charged.add(rid)
                        head.skips += 1
                        charged = True
                if charged and head.skips >= self.max_skips:
                    continue
                break
            index, slot, evictions = choice
            entry = self._waiting.pop(index)
            
            if self.ready_priority:
                task_id = entry.item.request.task_id
                if task_id not in self._successful_tasks:
                    self._continuation_burst = 0
                elif any(waiting.item.request.task_id not in self._successful_tasks for waiting in self._waiting):
                    self._continuation_burst += 1

            if self.prefix_priority:
                self._prefix_history.append(_serialize_prompt(entry.item.request))

            for older in self._waiting[:index]:
                older.skips += 1
            self._launch(entry, slot, evictions, decision_us)

    def _launch(
        self, entry: _Waiting, slot: _Slot, evictions: list[_Slot], decision_us: float = 0.0,
    ) -> None:
        item = entry.item
        task_id = item.request.task_id
        hit = slot.owner == task_id
        if not hit and slot.tokens > 0:
            self.stats["overwrites"] += 1
        for other in self._slots:
            if other is not slot and other.owner == task_id:
                other.owner = None  # stale copy; the agent's context moves to slot
        for other in evictions:
            other.owner, other.tokens = None, 0
            self.stats["evictions"] += 1
        estimate = self._estimate(entry)
        slot.busy, slot.owner, slot.hold_until = True, task_id, 0.0
        slot.tokens = estimate
        item.worker_id = slot.index + 1
        item.dispatched_at, item.dispatched_utc = _perf(), _utc_now()
        self._running[slot.index] = asyncio.create_task(
            self._run(entry, slot, hit, [s.index for s in evictions], estimate, decision_us),
            name=f"slot-{slot.index}",
        )

    def _release(self, slot: _Slot, hold: bool) -> None:
        loop = asyncio.get_running_loop()
        now = loop.time()
        slot.busy, slot.last_used = False, now
        self._running.pop(slot.index, None)
        if hold and self.hold_s > 0 and not self._closing:
            slot.hold_until = now + self.hold_s
            slot.charged.clear()
            self._timers = {t for t in self._timers if t.when() > now}
            self._timers.add(loop.call_later(self.hold_s, self._dispatch))
        self._dispatch()
        if not self._waiting and not self._running:
            self._idle.set()

    # Execution

    async def _run(
        self, entry: _Waiting, slot: _Slot, hit: bool, evict: list[int], estimate: int,
        decision_us: float = 0.0,
    ) -> None:
        item = entry.item
        request = item.request.to_dict()
        request["generation_settings"]["id_slot"] = slot.index
        extra = {
            "slot_id": slot.index, "slot_hit": hit, "skips": entry.skips,
            "decision_us": decision_us,
        }
        if self.kv_budget is not None:
            extra["kv_estimate"] = estimate
        status: RequestStatus = "failed"
        usage: dict[str, int] = {}
        try:
            for index in evict:
                await self._evict(index)
            async with asyncio.timeout(self.request_timeout_s):
                result = await self.backend.generate(request)
            usage = _validate_result(result)
        except TimeoutError as exc:
            status = "timeout"
            self._finish(item, "timeout", error=str(exc) or "Backend request timed out", extra=extra)
        except asyncio.CancelledError:
            if self._aborting:
                self._finish(item, "cancelled", error="Scheduler aborted", extra=extra)
                raise
            self._finish(item, "failed", error="Backend cancelled the request", extra=extra)
        except Exception as exc:
            self._finish(item, "failed", error=f"{type(exc).__name__}: {exc}", extra=extra)
        else:
            status = "success"
            self._finish(
                item, "success", result["response"], usage,
                result.get("backend_timings", {}), extra=extra,
            )
        finally:
            if status == "success" and "prompt_tokens" in usage:
                slot.tokens = usage["prompt_tokens"] + usage.get("completion_tokens", 0)
                if usage["prompt_tokens"] > 0:
                    observed = entry.chars / usage["prompt_tokens"]
                    # Keep the smallest ratio seen so estimates err on the large side.
                    self._chars_per_token = min(self._chars_per_token or observed, observed)
            elif status == "failed":
                slot.owner, slot.tokens = None, 0
            # On timeout the server may still be working; keep the reservation.
            if not self._aborting:
                # An agent whose step failed stops, so only hold after success.
                self._release(slot, hold=status == "success")

    def _finish(
        self, item: _Pending, status: RequestStatus, response: str | None = None,
        token_usage: dict[str, int] | None = None, backend_timings: dict[str, Any] | None = None,
        error: str | None = None, extra: dict[str, Any] | None = None,
    ) -> None:
        result = _build_response(item, status, response, token_usage, backend_timings, error)
        result.update(extra or {"slot_id": None, "slot_hit": False, "skips": 0})
        self._pending.pop(item.request.request_id, None)
        if self.ready_priority and status == "success":
            self._successful_tasks.add(item.request.task_id)
        if not item.future.done():
            item.future.set_result(result)

    async def shutdown(self, *, graceful: bool = True) -> None:
        """Reject new work and drain, or abort with explicit cancelled results.

        Idempotent. The first shutdown call selects the mode. Cleanup continues
        if a caller waiting for shutdown is itself cancelled.
        """
        self._check_loop()
        if self._shutdown_task is None:
            self._closing = True
            self._aborting = not graceful
            self._shutdown_task = asyncio.create_task(self._shutdown(graceful))
        await asyncio.shield(self._shutdown_task)

    async def _shutdown(self, graceful: bool) -> None:
        if graceful:
            # Holds would only delay draining; let waiting work take any slot.
            for slot in self._slots:
                slot.hold_until = 0.0
            self._dispatch()
            await self._idle.wait()
        else:
            running = list(self._running.values())
            for task in running:
                task.cancel()
            for entry in self._waiting:
                self._finish(entry.item, "cancelled", error="Scheduler aborted before dispatch")
            self._waiting.clear()
            await asyncio.gather(*running, return_exceptions=True)
            self._running.clear()
        for timer in self._timers:
            timer.cancel()
        self._timers.clear()

    async def __aenter__(self) -> "SlotAffinityScheduler":
        await self.start()
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.shutdown(graceful=exc_type is None)


def _text_chars(request: InferenceRequest) -> int:
    """Characters of prompt text, with a little extra per message for the chat template."""
    if request.prompt is not None:
        return len(request.prompt)
    return sum(len(str(m.get("content") or "")) + 16 for m in request.messages or [])
