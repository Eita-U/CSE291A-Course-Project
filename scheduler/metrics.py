"""KV-cache and llama.cpp /metrics snapshots for the FIFO client.

Live reads use llama-server's Prometheus `/metrics` text (see
`inference_setup/kv_cache_metrics.md`). Tests and the mock benchmark inject
snapshots without opening a socket. Parsing is stdlib-only.
"""

from __future__ import annotations

import asyncio
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Callable


_METRIC_NAMES = (
    "kv_cache_usage_ratio",
    "kv_cache_tokens",
    "kv_cache_tokens_max",
    "requests_processing",
    "requests_deferred",
    "parallel_live",
)


@dataclass(frozen=True)
class MetricsSnapshot:
    """One sample of the signals the admission controller knows how to read."""

    kv_cache_usage_ratio: float | None = None
    kv_cache_tokens: float | None = None
    kv_cache_tokens_max: float | None = None
    requests_processing: float | None = None
    requests_deferred: float | None = None
    parallel_live: float | None = None

    def usage_ratio(self) -> float | None:
        if self.kv_cache_usage_ratio is not None:
            return self.kv_cache_usage_ratio
        tokens = self.kv_cache_tokens
        capacity = self.kv_cache_tokens_max
        if tokens is None or capacity is None or capacity <= 0:
            return None
        return tokens / capacity


def parse_llamacpp_metrics(text: str) -> MetricsSnapshot:
    """Parse `llamacpp:` lines from a llama-server `/metrics` body.

    Unknown lines are ignored. A missing metric stays None so the controller
    can run on latency alone when the KV patch is not loaded.
    """
    found: dict[str, float] = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        if not line.startswith("llamacpp:"):
            continue
        body = line[len("llamacpp:"):]
        name, sep, raw = body.partition(" ")
        if "{" in name:
            name = name.split("{", 1)[0]
        if sep != " " or name not in _METRIC_NAMES:
            continue
        try:
            found[name] = float(raw.strip())
        except ValueError:
            continue
    return MetricsSnapshot(
        kv_cache_usage_ratio=found.get("kv_cache_usage_ratio"),
        kv_cache_tokens=found.get("kv_cache_tokens"),
        kv_cache_tokens_max=found.get("kv_cache_tokens_max"),
        requests_processing=found.get("requests_processing"),
        requests_deferred=found.get("requests_deferred"),
        parallel_live=found.get("parallel_live"),
    )


class ManualMetricsSource:
    """In-process snapshot the benchmark, tests, or a replay script can update."""

    def __init__(self, snapshot: MetricsSnapshot | None = None) -> None:
        self.snapshot = snapshot if snapshot is not None else MetricsSnapshot()

    async def read(self) -> MetricsSnapshot | None:
        return self.snapshot


class CallableMetricsSource:
    """Adapt a zero-argument provider. The provider may be sync or async."""

    def __init__(self, provider: Callable[[], MetricsSnapshot | None]) -> None:
        self._provider = provider

    async def read(self) -> MetricsSnapshot | None:
        value = self._provider()
        if asyncio.iscoroutine(value):
            return await value
        return value


class LlamaCppMetricsSource:
    """Poll `GET {base_url}/metrics` without adding a required HTTP dependency.

    Failures return None and set `last_error`. The controller then holds the
    KV term out of the decision and keeps using decode-latency feedback.

    The default timeout is 5 seconds. A tunneled llama-server often takes
    longer than a second to return `/metrics`, and a shorter timeout looks
    exactly like a missing KV patch.
    """

    def __init__(self, base_url: str, timeout_s: float = 5.0) -> None:
        if not base_url.startswith(("http://", "https://")):
            raise ValueError("base_url must be an http:// or https:// URL")
        if isinstance(timeout_s, bool) or not isinstance(timeout_s, (int, float)) or timeout_s <= 0:
            raise ValueError("timeout_s must be positive")
        self._url = base_url.rstrip("/") + "/metrics"
        self._timeout_s = float(timeout_s)
        self.last_error: str | None = None

    async def read(self) -> MetricsSnapshot | None:
        try:
            text = await asyncio.to_thread(self._fetch)
        except (OSError, urllib.error.URLError, TimeoutError, ValueError) as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"
            return None
        self.last_error = None
        return parse_llamacpp_metrics(text)

    def _fetch(self) -> str:
        with urllib.request.urlopen(self._url, timeout=self._timeout_s) as response:
            return response.read().decode("utf-8", errors="replace")
