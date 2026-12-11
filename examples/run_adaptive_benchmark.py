"""FIFO client for the server-side adaptive concurrency comparison.

Pass one of --server-eval, --server-parallel, --server-caps, or --server-burst.
The adaptive llama-server decides how many slots accept work. Restart it before
each workload so concurrency starts at 1.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

from workload.adaptive_benchmark import (
    LIVE_CTX_SIZE,
    LIVE_PARALLEL,
    LIVE_SLOT_TOKENS,
    AdaptiveBenchConfig,
    run_server_caps,
    run_server_eval,
    run_server_parallel,
    server_burst_jobs,
)


DEFAULT_ENDPOINT = "http://127.0.0.1:8080/v1/chat/completions"


def _base_url(endpoint: str) -> str:
    parts = urlsplit(endpoint)
    return urlunsplit((parts.scheme, parts.netloc, "", "", "")).rstrip("/")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="FIFO client for server-side adaptive concurrency")
    parser.add_argument("--out", type=Path, default=Path("results/adaptive"))
    parser.add_argument("--quick", action="store_true", help="Shorter arrival traces")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--fifo", default="1,2,4", help="Fixed FIFO concurrencies, comma-separated")
    parser.add_argument("--min-limit", type=int, default=1)
    parser.add_argument("--max-limit", type=int, default=None, help="Adaptive ceiling; default is max(--fifo)")
    parser.add_argument("--initial-limit", type=int, default=None)
    parser.add_argument("--cooldown", type=float, default=None, help="Seconds after a change before the next increase")
    parser.add_argument("--interval", type=float, default=None, help="Control-loop period in seconds")
    parser.add_argument("--patience", type=int, default=None, help="Consecutive healthy intervals required to increase")
    parser.add_argument("--low-kv", type=float, default=None)
    parser.add_argument("--high-kv", type=float, default=None)
    parser.add_argument("--critical-kv", type=float, default=None)
    parser.add_argument("--requests", type=int, default=None, help="Override every scenario's request count")
    parser.add_argument("--scenarios", default=None, help="Comma-separated scenario names")
    parser.add_argument("--timeout", type=float, default=None)
    parser.add_argument(
        "--live",
        action="store_true",
        help=(
            "Prompts and rates for one llama-server with "
            f"PARALLEL={LIVE_PARALLEL} CTX_SIZE={LIVE_CTX_SIZE} "
            f"({LIVE_SLOT_TOKENS} tokens per slot). Implied by --backend qwen."
        ),
    )
    parser.add_argument("--backend", choices=("mock", "qwen"), default="mock")
    parser.add_argument("--endpoint", default=DEFAULT_ENDPOINT)
    parser.add_argument("--metrics-url", default=None, help="llama-server origin, default derived from --endpoint")
    parser.add_argument("--model", default=None)
    parser.add_argument("--api-style", choices=("openai", "llama_cpp"), default="openai")
    parser.add_argument("--backend-timeout", type=float, default=180.0)
    parser.add_argument("--allow-think", action="store_true")
    parser.add_argument(
        "--server-parallel",
        action="store_true",
        help=(
            "Client stays at --max-limit and records llamacpp:parallel_live. "
            "Use the adaptive llama-server binary. Does not run the client admission controller."
        ),
    )
    parser.add_argument(
        "--server-caps",
        action="store_true",
        help=(
            "On a freshly started adaptive server, measure short arrivals at 1 slot, "
            "then the 256-token load at client caps 1, 2, and 4, then the short arrivals again."
        ),
    )
    parser.add_argument(
        "--server-burst",
        action="store_true",
        help=(
            "On a freshly started adaptive server, send 32-token arrivals at 6/s "
            "while the client releases the slot ceiling. The gauge must start at 1."
        ),
    )
    parser.add_argument(
        "--server-eval",
        action="store_true",
        help=(
            "FIFO at --max-limit against the server that is already up. "
            "Workloads: dev_saturated, quiet, burst, agent_mix. "
            "Use the original llama-server for a fixed slot count, or pass "
            "--expect-adaptive for the adaptive binary."
        ),
    )
    parser.add_argument(
        "--expect-adaptive",
        action="store_true",
        help="Require llamacpp:parallel_live to be 1 before --server-eval.",
    )
    return parser.parse_args(argv)


def _levels(text: str) -> tuple[int, ...]:
    levels = tuple(int(part) for part in text.split(",") if part.strip())
    if not levels or any(level < 1 for level in levels):
        raise SystemExit("--fifo must be a comma-separated list of positive integers")
    return levels


def _config(args: argparse.Namespace) -> AdaptiveBenchConfig:
    levels = _levels(args.fifo)
    max_limit = args.max_limit if args.max_limit is not None else max(levels)
    names = tuple(part.strip() for part in args.scenarios.split(",") if part.strip()) if args.scenarios else None
    if args.server_parallel and names is None:
        names = ("live_server",)
    live = args.live or args.backend == "qwen"
    if live and max_limit != LIVE_PARALLEL and not args.server_eval:
        print(
            f"Warning: adaptive ceiling is {max_limit}, but the live server shape is "
            f"PARALLEL={LIVE_PARALLEL}. Extra admission waits inside llama.cpp; "
            f"a lower ceiling cannot use every slot.",
            file=sys.stderr,
        )
    timeout = args.timeout
    if timeout is None:
        timeout = 180.0 if args.backend == "qwen" else 60.0
    cooldown = args.cooldown
    interval = args.interval
    patience = args.patience
    if live:
        # Live decode is seconds, not the mock's tens of milliseconds.
        # Thresholds match four 960-word prompts on an 8192-token cache.
        if cooldown is None:
            cooldown = 2.0
        if interval is None:
            interval = 0.5
        if patience is None:
            patience = 2
    return AdaptiveBenchConfig(
        out_dir=args.out,
        quick=args.quick,
        seed=args.seed,
        fifo_levels=levels,
        min_limit=args.min_limit,
        max_limit=max_limit,
        initial_limit=args.initial_limit,
        cooldown_s=cooldown,
        control_interval_s=interval,
        increase_patience=patience,
        scenario_names=names,
        n_requests=args.requests,
        request_timeout_s=timeout,
        backend_label=args.backend,
        scenario_profile="live" if live else "mock",
        low_kv=0.45 if live and args.low_kv is None else args.low_kv,
        high_kv=0.70 if live and args.high_kv is None else args.high_kv,
        critical_kv=0.90 if live and args.critical_kv is None else args.critical_kv,
    )


class _PromptSuffixBackend:
    def __init__(self, inner: Any, suffix: str) -> None:
        self._inner = inner
        self._suffix = suffix

    async def generate(self, request: dict[str, Any]) -> dict[str, Any]:
        copied = dict(request)
        prompt = str(copied.get("prompt") or "")
        if self._suffix and self._suffix not in prompt:
            copied["prompt"] = f"{prompt} {self._suffix}".strip()
        return await self._inner.generate(copied)

    async def aclose(self) -> None:
        closer = getattr(self._inner, "aclose", None)
        if callable(closer):
            result = closer()
            if asyncio.iscoroutine(result):
                await result


def _qwen_factories(args: argparse.Namespace, metrics_origin: str) -> tuple[Any, Any]:
    from scheduler.metrics import LlamaCppMetricsSource
    from scheduler.qwen_backend import QwenHTTPBackend

    def backend_factory(scenario: Any) -> Any:
        del scenario
        backend: Any = QwenHTTPBackend(
            args.endpoint,
            api_style=args.api_style,
            model=args.model,
            timeout_s=args.backend_timeout,
        )
        if not args.allow_think:
            backend = _PromptSuffixBackend(backend, "/no_think")
        return backend

    source = LlamaCppMetricsSource(metrics_origin)

    def metrics_factory(backend: Any, scenario: Any) -> Any:
        del backend, scenario
        return source

    return backend_factory, metrics_factory


def _print_server_eval_banner(max_limit: int, adaptive: bool) -> None:
    if adaptive:
        which = (
            "Adaptive binary, and parallel_live must be 1. Restart before every workload.\n"
            "  LLAMA_SERVER_BIN=llama.cpp-adaptive/build/bin/llama-server \\\n"
            f"    PORT=8080 CTX_SIZE={LIVE_CTX_SIZE} PARALLEL={LIVE_PARALLEL} GPU_LAYERS=99 KV_UNIFIED=1 \\\n"
            "    bash inference_setup/start_server.sh"
        )
    else:
        which = (
            "Original llama-server, not the adaptive binary. "
            f"Client concurrency is {max_limit}. "
            f"Match the server slot count to {max_limit}."
        )
    print(
        "Fixed-concurrency comparison. The client is FIFO and does not change its concurrency.\n"
        f"{which}\n"
        "dev_saturated selects the baseline. quiet, burst, and agent_mix are the held-out loads.\n"
        "Do not pass --quick.",
        file=sys.stderr,
    )


def _print_server_burst_banner() -> None:
    print(
        "This run needs a freshly started adaptive server, with parallel_live at 1.\n"
        "The client releases 4 requests. Arrivals are 32 tokens at 6/s, which one slot cannot finish.\n"
        "Restart first if a previous run left the gauge above 1:\n"
        "  LLAMA_SERVER_BIN=llama.cpp-adaptive/build/bin/llama-server \\\n"
        f"    PORT=8080 CTX_SIZE={LIVE_CTX_SIZE} PARALLEL={LIVE_PARALLEL} GPU_LAYERS=99 KV_UNIFIED=1 \\\n"
        "    bash inference_setup/start_server.sh\n"
        "Do not pass --quick.",
        file=sys.stderr,
    )


def _print_server_caps_banner() -> None:
    print(
        "This run needs a freshly started adaptive server, with parallel_live at 1.\n"
        "It keeps that process for every row and never closes slots between them:\n"
        "  short arrivals at client cap 1, 256-token arrivals at caps 1, 2, and 4,\n"
        "  then the same short arrivals at client cap 4.\n"
        "Restart first if a previous run left the gauge above 1:\n"
        "  LLAMA_SERVER_BIN=llama.cpp-adaptive/build/bin/llama-server \\\n"
        f"    PORT=8080 CTX_SIZE={LIVE_CTX_SIZE} PARALLEL={LIVE_PARALLEL} GPU_LAYERS=99 KV_UNIFIED=1 \\\n"
        "    bash inference_setup/start_server.sh\n"
        "Do not pass --quick.",
        file=sys.stderr,
    )


def _print_server_parallel_banner(max_limit: int) -> None:
    print(
        "This run keeps the client at one concurrency and records the server's live slot count.\n"
        "It plays three loads in one process: short prompts that fit in one slot, "
        "then 256-token arrivals at 1.2/s, then the short prompts again after that queue drains.\n"
        "Do not pass --quick. The short trace can end before the slot count finishes climbing.\n"
        "Stop any llama-server first, then start the adaptive binary, not the original one:\n"
        "  LLAMA_SERVER_BIN=llama.cpp-adaptive/build/bin/llama-server \\\n"
        f"    PORT=8080 CTX_SIZE={LIVE_CTX_SIZE} PARALLEL={max_limit} GPU_LAYERS=99 KV_UNIFIED=1 \\\n"
        "    bash inference_setup/start_server.sh\n"
        f"PARALLEL={max_limit} is the ceiling. The process starts accepting work on 1 slot.\n"
        "Start the monitor on the GPU host before the client:\n"
        "  MONITOR_INTERVAL=0.5 MONITOR_OUTPUT=gpu_system_metrics.csv \\\n"
        "    python inference_setup/monitor.py",
        file=sys.stderr,
    )


def _print_live_banner(args: argparse.Namespace) -> None:
    if args.server_parallel:
        return
    names = {part.strip() for part in (args.scenarios or "").split(",") if part.strip()}
    if names == {"live_knee"}:
        print(
            "One llama-server for FIFO 1, FIFO 2, FIFO 4, and adaptive. Stop the old process first.\n"
            "  PORT=8080 CTX_SIZE=4096 PARALLEL=2 GPU_LAYERS=99 \\\n"
            "    bash inference_setup/start_server.sh\n"
            "That is the Phase 1 shape: 2048 tokens per slot and 2 slots. "
            "The client still admits up to 4, so the extra requests wait inside llama.cpp.\n"
            "Start the monitor before the benchmark and leave it up:\n"
            "  MONITOR_INTERVAL=0.5 MONITOR_OUTPUT=gpu_system_metrics.csv \\\n"
            "    python inference_setup/monitor.py",
            file=sys.stderr,
        )
        return
    print(
        "One llama-server for every FIFO row and the adaptive row. Stop the old process first.\n"
        f"  PORT=8080 CTX_SIZE={LIVE_CTX_SIZE} PARALLEL={LIVE_PARALLEL} GPU_LAYERS=99 \\\n"
        "    bash inference_setup/start_server.sh\n"
        f"That is {LIVE_SLOT_TOKENS} tokens per slot, same window as Phase 1, and "
        f"{LIVE_PARALLEL} slots so admission can search above the old knee of 2.\n"
        "Start the monitor before the benchmark and leave it up:\n"
        "  MONITOR_INTERVAL=0.5 MONITOR_OUTPUT=gpu_system_metrics.csv \\\n"
        "    python inference_setup/monitor.py",
        file=sys.stderr,
    )
    if "live_knee" in names:
        print(
            "live_knee needs PARALLEL=2 CTX_SIZE=4096. Run it by itself, not in this mix.",
            file=sys.stderr,
        )


async def _main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    modes = [args.server_caps, args.server_parallel, args.server_burst, args.server_eval]
    if sum(bool(mode) for mode in modes) > 1:
        raise SystemExit("Use only one of --server-caps, --server-parallel, --server-burst, or --server-eval")
    if args.expect_adaptive and not args.server_eval:
        raise SystemExit("--expect-adaptive is only valid with --server-eval")
    config = _config(args)
    if args.server_eval:
        _print_server_eval_banner(config.max_limit, args.expect_adaptive)
    elif args.server_burst:
        _print_server_burst_banner()
    elif args.server_caps:
        _print_server_caps_banner()
    elif args.server_parallel:
        _print_server_parallel_banner(config.max_limit)
    elif config.scenario_profile == "live":
        _print_live_banner(args)
    backend_factory = None
    metrics_factory = None
    if args.backend == "qwen":
        origin = args.metrics_url or _base_url(args.endpoint)
        backend_factory, metrics_factory = _qwen_factories(args, origin)
        source = metrics_factory(None, None)
        probe = await source.read()
        if probe is None:
            detail = getattr(source, "last_error", None) or "request failed"
            print(
                f"Warning: could not read {origin}/metrics ({detail}). "
                "Adaptive admission will use decode latency only.",
                file=sys.stderr,
            )
        elif probe.usage_ratio() is None:
            print(
                f"Warning: {origin}/metrics has no kv_cache_usage_ratio. "
                "Adaptive admission will use decode latency only. "
                "Rebuild llama-server with llama-kv-metrics.patch if this is unexpected.",
                file=sys.stderr,
            )
        else:
            print(
                f"KV metrics at {origin}/metrics, usage_ratio={probe.usage_ratio():.3f}. "
                "Leave this llama-server process running for every policy.",
                file=sys.stderr,
            )
        live_now = None if probe is None else getattr(probe, "parallel_live", None)
        server_mode = args.server_parallel or args.server_caps or args.server_burst
        if args.server_eval and args.expect_adaptive:
            if live_now is None:
                raise SystemExit(
                    f"{origin}/metrics has no llamacpp:parallel_live. "
                    "Start the adaptive binary before this run."
                )
            if live_now > 1.01:
                raise SystemExit(
                    f"parallel_live is {live_now:g}. Restart the adaptive server so this workload starts at 1."
                )
        elif args.server_eval and live_now is not None:
            raise SystemExit(
                f"{origin}/metrics publishes parallel_live={live_now:g}. "
                "A fixed baseline has to be the original llama-server, which does not adapt."
            )
        if server_mode and live_now is None:
            print(
                f"Warning: {origin}/metrics has no llamacpp:parallel_live. "
                "This process is not the adaptive server binary.",
                file=sys.stderr,
            )
        elif server_mode:
            print(
                f"Server parallel_live={live_now:g} at {origin}/metrics.",
                file=sys.stderr,
            )
        if (args.server_caps or args.server_burst) and live_now is not None and live_now > 1.01:
            raise SystemExit(
                f"parallel_live is {live_now:g}. Restart the adaptive server first. "
                "The gauge stays open after a burst, so this run would not start at one slot."
            )
    cap_jobs = server_burst_jobs(config.quick) if args.server_burst else None
    if args.server_caps or args.server_burst:
        runner = run_server_caps
    elif args.server_parallel:
        runner = run_server_parallel
    elif args.server_eval:
        runner = run_server_eval
    else:
        raise SystemExit(
            "Pass --server-eval, --server-parallel, --server-caps, or --server-burst."
        )
    report = await runner(
        config,
        backend_factory=backend_factory,
        metrics_factory=metrics_factory,
        **({"jobs": cap_jobs} if cap_jobs is not None else {}),
    )
    print(report["table"])
    print(f"\nWrote {config.out_dir.resolve() / 'comparison.json'}")
    print(f"Wrote {config.out_dir.resolve() / 'summary.csv'}")


if __name__ == "__main__":
    asyncio.run(_main())
