"""Task-scoped ready-step priority with FIFO controlled task release.

No memory estimator, HTTP transport, cache manipulation, or adaptive concurrency.
The Phase 1 worker pool still owns inference, timing, errors, and shutdown.
"""

import asyncio
import math
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any

from .fifo import FIFOScheduler, _Pending, _utc_now
from .schemas import InferenceRequest


@dataclass
class TaskAdmission:
    task_id: str
    arrival_time: str
    admitted_time: str | None = None
    admission_wait_ms: float = 0.0
    successful_steps: int = 0
    final_step_id: int | None = None

def choose_continuation_candidate(first_new: int | None , first_continuation: int | None, head_wait_s, burst, max_burst, max_wait_s) -> tuple[int, str]:
    if first_continuation is None:
        return 0, "fifo"

    burst_due = (
        first_new is not None
        and max_burst is not None
        and burst >= max_burst
    )

    if (
        (first_new == 0 or burst_due)
        and max_wait_s is not None
        and head_wait_s >= max_wait_s
    ):
        return 0, "aged_fifo"

    if first_new is not None and burst_due:
        return first_new, "new_task_turn"

    return first_continuation, "continuation"


class _ReadyQueue(asyncio.Queue):
    """Choose at worker pull time; never prefill another backend FIFO queue."""

    def __init__(self, owner):
        super().__init__()
        self.owner = owner
        self.burst = 0
        self.head_skips = 0

    def _get(self):
        started = time.perf_counter()
        owner = self.owner
        # Sentinels are only inserted after graceful draining.
        if self._queue[0] is None or owner._aborting:
            return self._queue.popleft()
        first = self._queue[0]
        reason = "fifo"
        index = 0
        first_new = first_continuation = None
        for i, pending in enumerate(self._queue):
            if owner._is_continuation(pending):
                if first_continuation is None:
                    first_continuation = i
            elif first_new is None:
                first_new = i
            if first_new is not None and first_continuation is not None:
                break
        competing = first_new is not None and first_continuation is not None
        opportunity = competing and first_new == 0
        burst_due = (competing and owner.max_continuation_burst is not None
                     and self.burst >= owner.max_continuation_burst)
        final_opportunity = False
        if owner.prioritize_final_steps:
            # An unknown head may itself finish a task. Preserve its turn.
            if owner._finishes_task(first) is False:
                for i, pending in enumerate(self._queue):
                    if owner._finishes_task(pending) is True:
                        final_opportunity = True
                        if (owner.max_ready_wait_s is not None
                                and started - first.queued_at >= owner.max_ready_wait_s):
                            reason = "aged_fifo"
                        elif owner.max_head_skips is not None and self.head_skips >= owner.max_head_skips:
                            reason = "head_skip_limit"
                        else:
                            index, reason = i, "final_step"
                        break
        # elif owner.prioritize_continuations and first_continuation is not None:
        #     if ((opportunity or burst_due) and owner.max_ready_wait_s is not None
        #             and started - first.queued_at >= owner.max_ready_wait_s):
        #         reason = "aged_fifo"
        #     elif burst_due:
        #         index, reason = first_new, "new_task_turn"
        #     else:
        #         index, reason = first_continuation, "continuation"
        elif owner.prioritize_continuations:
            index, reason = choose_continuation_candidate(first_new=first_new, first_continuation=first_continuation, head_wait_s=started - first.queued_at, burst=self.burst, max_burst=owner.max_continuation_burst, max_wait_s=owner.max_ready_wait_s,)
        item = self._queue[index]
        del self._queue[index]
        if owner.max_head_skips is not None:
            self.head_skips = self.head_skips + 1 if index else 0
        continuation = owner._is_continuation(item)
        if not continuation:
            self.burst = 0
        elif competing:
            self.burst += 1
        owner._event("dispatch", item.request.task_id,
                     request_id=item.request.request_id, step_id=item.request.step_id,
                     continuation=continuation, reason=reason,
                     fifo_head_request_id=first.request.request_id, queue_depth=len(self._queue) + 1,
                     priority_opportunity=opportunity, overtake=opportunity and continuation,
                     final_priority_opportunity=final_opportunity,
                     final_priority_overtake=reason == "final_step",
                     final_step=owner._finishes_task(item),
                     ready_wait_ms=(time.perf_counter() - item.queued_at) * 1000,
                     decision_ms=(time.perf_counter() - started) * 1000)
        return item


class ReadyStepScheduler(FIFOScheduler):
    """Use ``async with scheduler.task_scope(task_id)`` around every agent.

    Only submit a step once its dependencies/tools have finished. One step per
    task may be outstanding. Continuation means a previous successful request,
    independent of step numbering. Tool waits hold a task admission but no worker.
    New tasks are admitted FIFO; admission never drops a task. K can be None for
    priority-only experiments. Set prioritize_continuations=False for cap-only.
    A None burst or aging threshold disables that guard independently. Only
    continuation dispatches with a waiting first step spend the burst allowance.
    Final-step priority uses an optional final_step_id supplied by the task runner.
    It preserves FIFO among finishing steps and gives an unknown queue head its turn.
    max_head_skips limits how many finishing steps can bypass the same FIFO head.

    Aging/burst protection bounds overtaking at dispatch opportunities, not wall
    time (a running inference is not preempted). Task admission can still wait for
    long-lived admitted tasks. Owners must finish/join agents before shutdown.
    """

    def __init__(self, backend, concurrency=1, request_timeout_s=60.0, *,
                 max_active_tasks: int | None = 4,
                 prioritize_continuations: bool = True,
                 prioritize_final_steps: bool = False,
                 max_continuation_burst: int | None = 3,
                 max_ready_wait_s: float | None = 1.0, max_head_skips: int | None = None):
        super().__init__(backend, concurrency, request_timeout_s)
        for name, value in (("max_active_tasks", max_active_tasks),
                            ("max_continuation_burst", max_continuation_burst),
                            ("max_head_skips", max_head_skips)):
            if value is None:
                continue
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if max_ready_wait_s is not None and (isinstance(max_ready_wait_s, bool)
                or not isinstance(max_ready_wait_s, (int, float))
                or not math.isfinite(max_ready_wait_s) or max_ready_wait_s <= 0):
            raise ValueError("max_ready_wait_s must be positive and finite")
        if type(prioritize_continuations) is not bool:
            raise ValueError("prioritize_continuations must be boolean")
        if type(prioritize_final_steps) is not bool:
            raise ValueError("prioritize_final_steps must be boolean")
        if prioritize_final_steps and prioritize_continuations:
            raise ValueError("Choose continuation or final-step priority")
        self.max_active_tasks = max_active_tasks
        self.prioritize_continuations = prioritize_continuations
        self.prioritize_final_steps = prioritize_final_steps
        self.max_continuation_burst = max_continuation_burst
        self.max_ready_wait_s = max_ready_wait_s
        if max_head_skips is not None and not prioritize_final_steps:
            raise ValueError("max_head_skips requires final-step priority")
        self.max_head_skips = max_head_skips
        self._queue = _ReadyQueue(self)
        self._active_tasks: dict[str, TaskAdmission] = {}
        self._task_waiters: dict[str, tuple[TaskAdmission, float, asyncio.Future]] = {}
        self._seen_tasks: set[str] = set()
        self._inflight_tasks: set[str] = set()
        self._scope_cleanups: set[asyncio.Task] = set()
        self.events: list[dict[str, Any]] = []

    @property
    def active_task_count(self):
        return len(self._active_tasks)

    def _event(self, event, task_id, **fields):
        self.events.append(dict(event=event, task_id=task_id, utc_time=_utc_now(),
                                monotonic_s=time.perf_counter(),
                                active_tasks=self.active_task_count,
                                waiting_tasks=len(self._task_waiters), **fields))

    def _is_continuation(self, item):
        return self._active_tasks[item.request.task_id].successful_steps > 0

    def _finishes_task(self, item):
        final = self._active_tasks[item.request.task_id].final_step_id
        return None if final is None else item.request.step_id == final

    def _release_waiters(self):
        while (not self._closing and self._task_waiters and
               (self.max_active_tasks is None or
                self.active_task_count < self.max_active_tasks)):
            task_id = next(iter(self._task_waiters))
            admission, arrived, future = self._task_waiters.pop(task_id)
            admission.admitted_time = _utc_now()
            admission.admission_wait_ms = (time.perf_counter() - arrived) * 1000
            self._active_tasks[task_id] = admission
            self._event("task_admitted", task_id,
                        admission_wait_ms=admission.admission_wait_ms)
            future.set_result(admission)

    @asynccontextmanager
    async def task_scope(self, task_id: str, *, final_step_id: int | None = None):
        await self.start()
        if not isinstance(task_id, str) or not task_id.strip():
            raise ValueError("task_id must be a non-empty string")
        if task_id in self._seen_tasks:
            raise ValueError("task_id must be unique for the scheduler lifetime")
        if final_step_id is not None and (type(final_step_id) is not int or final_step_id < 0):
            raise ValueError("final_step_id must be a non-negative integer")
        self._seen_tasks.add(task_id)
        admission = TaskAdmission(task_id, _utc_now(), final_step_id=final_step_id)
        future = asyncio.get_running_loop().create_future()
        self._task_waiters[task_id] = (admission, time.perf_counter(), future)
        self._event("task_arrival", task_id)
        self._release_waiters()
        if not future.done():
            self._event("task_admission_blocked", task_id)
        try:
            yield await asyncio.shield(future)
        finally:
            waiter = self._task_waiters.pop(task_id, None)
            if waiter is not None:
                waiter[2].cancel()
                self._event("task_admission_cancelled", task_id)
            if task_id in self._active_tasks:
                # Cleanup survives repeated cancellation of the owning agent.
                cleanup = asyncio.create_task(self._release_task(task_id))
                self._scope_cleanups.add(cleanup)
                cleanup.add_done_callback(self._scope_cleanups.discard)
                await asyncio.shield(cleanup)

    async def _release_task(self, task_id):
        # Cancelling a submit waiter leaves accepted inference running, so hold
        # its task admission until inference reaches a terminal outcome.
        outstanding = [p.future for p in self._pending.values()
                       if p.request.task_id == task_id]
        if outstanding:
            await asyncio.gather(*outstanding)
        self._active_tasks.pop(task_id)
        self._event("task_released", task_id)
        self._release_waiters()

    async def submit(self, request):
        parsed = InferenceRequest.parse(request)
        await self.start()
        if parsed.task_id not in self._active_tasks:
            raise ValueError("submit requires an admitted task_scope")
        if parsed.task_id in self._inflight_tasks:
            raise ValueError("Only one outstanding step per task is allowed")
        if parsed.request_id in self._pending:
            raise ValueError(f"Duplicate outstanding request_id: {parsed.request_id}")
        self._inflight_tasks.add(parsed.task_id)
        self._event("step_ready", parsed.task_id, request_id=parsed.request_id,
                    step_id=parsed.step_id, continuation=(
                        self._active_tasks[parsed.task_id].successful_steps > 0))
        return await super().submit(parsed)

    def _finish(self, item: _Pending, status, response=None, token_usage=None,
                backend_timings=None, error=None):
        task_id = item.request.task_id
        if status == "success":
            self._active_tasks[task_id].successful_steps += 1
        self._inflight_tasks.discard(task_id)
        self._event("step_finished", task_id, request_id=item.request.request_id,
                    status=status)
        super()._finish(item, status, response, token_usage, backend_timings, error)

    async def shutdown(self, *, graceful=True):
        self._check_loop()
        # Refuse unadmitted work explicitly; never leave its callers hanging.
        for task_id, (_, _, future) in list(self._task_waiters.items()):
            future.set_exception(RuntimeError("Scheduler shutting down before admission"))
            self._event("task_admission_closed", task_id)
        self._task_waiters.clear()
        await super().shutdown(graceful=graceful)
        if self._scope_cleanups:
            await asyncio.shield(asyncio.gather(*self._scope_cleanups))
