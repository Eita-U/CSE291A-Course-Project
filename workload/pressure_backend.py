"""Mock inference server for admission benchmarks.

The semaphore is the fixed server slot count. Requests past that wait inside
`generate`, which is the same place llama.cpp parks deferred work, so the wait
shows up in API time and in the decode timings the controller reads. KV
occupancy counts only requests that currently hold a slot. Raising scheduler
concurrency does not add slots; that is the whole point of comparing admission
policies against one frozen server.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from typing import Any

from scheduler.metrics import MetricsSnapshot


@dataclass(frozen=True)
class PressureModel:
    """Service-time and memory shape of one simulated server configuration."""

    slots: int = 2
    capacity_tokens: int = 4096
    base_delay_s: float = 0.004
    per_prompt_token_s: float = 0.0002
    per_completion_token_s: float = 0.003
    kv_penalty_start: float = 0.80
    kv_penalty_gain: float = 0.0

    def __post_init__(self) -> None:
        if type(self.slots) is not int or self.slots < 1:
            raise ValueError("slots must be a positive integer")
        if type(self.capacity_tokens) is not int or self.capacity_tokens < 1:
            raise ValueError("capacity_tokens must be a positive integer")
        for name in (
            "base_delay_s",
            "per_prompt_token_s",
            "per_completion_token_s",
            "kv_penalty_start",
            "kv_penalty_gain",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
                raise ValueError(f"{name} must be a non-negative number")
        if self.kv_penalty_start > 1:
            raise ValueError("kv_penalty_start must be <= 1")


class PressureMockBackend:
    """Local backend whose latency grows past the slot count and past KV headroom."""

    def __init__(self, model: PressureModel | None = None) -> None:
        self.model = model if model is not None else PressureModel()
        self._slots = asyncio.Semaphore(self.model.slots)
        self._resident = 0
        self._arrived = 0
        self._tokens = 0
        self.peak_usage_ratio = 0.0
        self.peak_resident = 0
        self.peak_arrived = 0

    @property
    def usage_ratio(self) -> float:
        return min(1.0, self._tokens / self.model.capacity_tokens)

    @property
    def deferred(self) -> int:
        return max(0, self._arrived - self.model.slots)

    def snapshot(self) -> MetricsSnapshot:
        return MetricsSnapshot(
            kv_cache_usage_ratio=self.usage_ratio,
            kv_cache_tokens=float(self._tokens),
            kv_cache_tokens_max=float(self.model.capacity_tokens),
            requests_processing=float(self._resident),
            requests_deferred=float(self.deferred),
        )

    def metrics_source(self) -> Any:
        backend = self

        class _Source:
            async def read(self) -> MetricsSnapshot:
                return backend.snapshot()

        return _Source()

    def _note(self) -> None:
        self.peak_usage_ratio = max(self.peak_usage_ratio, self.usage_ratio)
        self.peak_resident = max(self.peak_resident, self._resident)
        self.peak_arrived = max(self.peak_arrived, self._arrived)

    def _sizes(self, request: dict[str, Any]) -> tuple[int, int]:
        prompt = request.get("prompt")
        if isinstance(prompt, str) and prompt.strip():
            prompt_tokens = max(1, len(prompt.split()))
        else:
            prompt_tokens = 1
        settings = request.get("generation_settings") or {}
        raw = settings.get("max_tokens", 8)
        try:
            completion = int(raw)
        except (TypeError, ValueError):
            completion = 8
        return prompt_tokens, max(1, completion)

    def _kv_multiplier(self) -> float:
        over = self.usage_ratio - self.model.kv_penalty_start
        if over <= 0 or self.model.kv_penalty_gain <= 0:
            return 1.0
        return 1.0 + self.model.kv_penalty_gain * over

    async def generate(self, request: dict[str, Any]) -> dict[str, Any]:
        prompt_tokens, completion = self._sizes(request)
        reservation = prompt_tokens + completion
        self._arrived += 1
        self._note()
        started = time.perf_counter()
        decode_s = 0.0
        prefill_s = 0.0
        try:
            async with self._slots:
                waited_s = time.perf_counter() - started
                self._resident += 1
                self._tokens += reservation
                self._note()
                try:
                    multiplier = self._kv_multiplier()
                    decode_s = self.model.per_completion_token_s * completion * multiplier
                    prefill_s = self.model.per_prompt_token_s * prompt_tokens * multiplier
                    await asyncio.sleep(self.model.base_delay_s + prefill_s + decode_s)
                finally:
                    self._tokens -= reservation
                    self._resident -= 1
                    self._note()
        finally:
            self._arrived -= 1
            self._note()
        predicted_ms = max((waited_s + decode_s) * 1000.0, 1e-6)
        return {
            "response": " ".join(f"tok{i}" for i in range(min(completion, 32))),
            "token_usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion,
            },
            "backend_timings": {
                "prompt_n": prompt_tokens,
                "prompt_ms": prefill_s * 1000.0,
                "predicted_n": completion,
                "predicted_ms": predicted_ms,
                "predicted_per_token_ms": predicted_ms / completion,
                "predicted_per_second": completion / (predicted_ms / 1000.0),
            },
        }
