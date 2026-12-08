"""Run a REAL Qwen/llama.cpp FIFO-vs-prefix candidate experiment.

This script sends requests to an actual llama-server via QwenHTTPBackend.
It does NOT mock inference. To compare cleanly, restart llama-server
between separate --policy fifo and --policy prefix runs (clears cached state).
The independent requests form a deliberately prefix-rich stress test,
not a full agent workload or final-project evaluation.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import statistics
import sys
import time
from pathlib import Path

import httpx

from scheduler.fifo import FIFOScheduler
from scheduler.prefix_aware import PrefixAwareScheduler
from scheduler.qwen_backend import QwenHTTPBackend

METRIC_KEYS = (
    "prompt_tokens_total", "prompt_tokens_cached_total",
    "kv_cache_tokens", "kv_cache_usage_ratio", "prompt_cache_bytes",
    "prompt_cache_evictions_total", "prompt_cache_loads_total",
)


def parse_metrics(body: str) -> dict[str, float]:
    result = {}
    for line in body.splitlines():
        if not line.startswith("llamacpp:"):
            continue
        pieces = line.split()
        if len(pieces) != 2:
            continue
        name = pieces[0].split(":", 1)[1]
        if name in METRIC_KEYS:
            try:
                result[name] = float(pieces[1])
            except ValueError:
                pass
    return result


async def get_metrics(client: httpx.AsyncClient, base: str) -> dict[str, float]:
    try:
        response = await client.get(base + "/metrics", timeout=5)
        response.raise_for_status()
        return parse_metrics(response.text)
    except (httpx.HTTPError, ValueError):
        return {}


def build_requests(trial_tag: str) -> list[dict]:
    # 3 distinct, stable prefixes; 3 independent questions per prefix.
    # Interleaved arrival order gives the policy a meaningful choice.
    subject = {
        "A": "Python programming and debugging",
        "B": "world history and historical evidence",
        "C": "basic statistics and probability",
    }
    questions = [
        "Explain one common mistake made by beginners.",
        "Give a concrete example and explain its significance.",
        "Summarize one useful principle in two sentences.",
    ]
    result = []
    for i, question in enumerate(questions, 1):
        for group, topic in subject.items():
            # Different from the *first* characters so group A/B/C do not
            # accidentally share a huge common prefix.
            system = (
                f"Run {trial_tag}: You are an assistant specialized in {topic}. "
                + (f"Focus on {topic}. Give precise explanations, "
                   "avoid unsupported claims, and use concrete examples. ") * 9
            )
            result.append({
                "request_id": f"{group}{i}", "task_id": f"{group}{i}",
                "step_id": 0,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": question},
                ],
                "generation_settings": {"temperature": 0, "max_tokens": 64},
            })
    return result


def percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    vals = sorted(values)
    idx = (len(vals) - 1) * p
    low = int(idx)
    high = min(low + 1, len(vals) - 1)
    return vals[low] + (vals[high] - vals[low]) * (idx - low)


async def run(args: argparse.Namespace) -> int:
    base = args.server.rstrip("/")
    async with httpx.AsyncClient(timeout=10) as client:
        try:
            health = await client.get(base + "/health")
            health.raise_for_status()
            models_response = await client.get(base + "/v1/models")
            models_response.raise_for_status()
            model_id = models_response.json()["data"][0]["id"]
        except Exception as exc:
            print(f"ERROR: No usable REAL llama.cpp Qwen server at {base}")
            print(f"Cause: {type(exc).__name__}: {exc}")
            print("Run on the EC2 GPU host, or open an SSH tunnel to its port 8080.")
            print("No inference was performed. No performance result was produced.")
            return 2

        print(f"REAL inference: model={model_id} server={base} policy={args.policy}")
        before = await get_metrics(client, base)
        if not {"prompt_tokens_cached_total", "prompt_tokens_total"} <= before.keys():
            print("WARNING: /metrics lacks cache counters. Cache-hit result will be unavailable.")

        requests = build_requests(args.trial_tag)
        backend = QwenHTTPBackend(
            base + "/v1/chat/completions", api_style="openai",
            model=model_id, timeout_s=args.timeout,
        )
        if args.policy == "fifo":
            scheduler = FIFOScheduler(
                backend, concurrency=args.concurrency,
                request_timeout_s=args.timeout,
            )
        else:
            scheduler = PrefixAwareScheduler(
                backend, concurrency=args.concurrency,
                request_timeout_s=args.timeout,
                lookahead=len(requests), history_size=2,
                max_wait_s=999, min_shared_chars=64,
            )

        peak_kv = before.get("kv_cache_usage_ratio")
        peak_cpu_cache_bytes = before.get("prompt_cache_bytes")
        monitor_active = True

        async def monitor() -> None:
            nonlocal peak_kv, peak_cpu_cache_bytes
            while monitor_active:
                readings = await get_metrics(client, base)
                if "kv_cache_usage_ratio" in readings:
                    peak_kv = max(peak_kv or 0, readings["kv_cache_usage_ratio"])
                if "prompt_cache_bytes" in readings:
                    peak_cpu_cache_bytes = max(
                        peak_cpu_cache_bytes or 0, readings["prompt_cache_bytes"]
                    )
                await asyncio.sleep(0.4)

        started = time.perf_counter()
        monitoring = asyncio.create_task(monitor())
        try:
            async with scheduler:
                # Release all nine independent requests concurrently, in the
                # same interleaved arrival order for both policies.
                pending = [asyncio.create_task(scheduler.submit(r)) for r in requests]
                results = await asyncio.gather(*pending)
        finally:
            monitor_active = False
            await monitoring
            await backend.aclose()

        wall_s = time.perf_counter() - started
        after = await get_metrics(client, base)

    success = [r for r in results if r["status"] == "success"]
    totals = [r["timing_metadata"]["total_time_ms"] for r in success]
    order = [
        r["request_id"] for r in sorted(
            results, key=lambda r: r["timing_metadata"]["execution_start_time"] or "~"
        )
    ]
    hits = (after["prompt_tokens_cached_total"] - before["prompt_tokens_cached_total"]
            if "prompt_tokens_cached_total" in before and "prompt_tokens_cached_total" in after else None)
    misses = (after["prompt_tokens_total"] - before["prompt_tokens_total"]
              if "prompt_tokens_total" in before and "prompt_tokens_total" in after else None)
    hit_rate = (hits / (hits + misses)
                if hits is not None and misses is not None and hits + misses > 0 else None)
    summary = {
        "policy": args.policy,
        "server": base,
        "model": model_id,
        "concurrency": args.concurrency,
        "requests": len(results),
        "completed": len(success),
        "failed_or_timed_out": len(results) - len(success),
        "wall_s": wall_s,
        "throughput_requests_per_s": len(success) / wall_s,
        "p50_completion_ms": percentile(totals, 0.5),
        "p95_completion_ms": percentile(totals, 0.95),
        "cache_hit_ratio": hit_rate,
        "cached_prompt_tokens": hits,
        "computed_prompt_tokens": misses,
        "peak_gpu_kv_usage_ratio": peak_kv,
        "peak_cpu_prompt_cache_bytes": peak_cpu_cache_bytes,
        "total_output_tokens": sum(r["token_usage"].get("completion_tokens", 0) for r in success),
        "execution_order": order,
    }
    per_request = [
        {
            "request_id": r["request_id"], "status": r["status"],
            "error": r["error"], "token_usage": r["token_usage"],
            "timing_metadata": r["timing_metadata"],
            "backend_timings": r["backend_timings"],
            "output_chars": len(r["response"] or ""),
            "output_sha256": hashlib.sha256((r["response"] or "").encode()).hexdigest(),
        }
        for r in results
    ]
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({
        "summary": summary,
        "request_results": per_request,
        "policy_decisions": getattr(scheduler, "policy_decisions", []),
        "metrics_before": before,
        "metrics_after": after,
        "experiment_note": "One independent 9-request batch; restart server between policies. Not a final workload study.",
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Saved raw results: {output}")
    if len(success) != len(results):
        print("WARNING: Some REAL model requests failed; inspect raw results.")
        return 1
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Real Qwen prefix-aware vs FIFO experiment")
    parser.add_argument("--server", default="http://127.0.0.1:8080")
    parser.add_argument("--policy", choices=["fifo", "prefix"], required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=240)
    parser.add_argument("--trial-tag", required=True)
    args = parser.parse_args()
    sys.exit(asyncio.run(run(args)))


if __name__ == "__main__":
    main()


