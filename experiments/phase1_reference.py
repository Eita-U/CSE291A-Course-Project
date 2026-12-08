"""Reproduce two original Phase 1 FIFO suites and their warmup at C=2."""

import argparse
import asyncio
import os
from pathlib import Path
import socket

from examples.run_microbenchmarks import qwen_backend_factory
from experiments.ready_campaign import model_server, write
from experiments.ready_round2 import environment
from workload import benchmarks as bench


async def run(args):
    args.out.mkdir(parents=True, exist_ok=False)
    write(args.out / "environment.json", environment(args))
    async with model_server(args, args.out) as (_, _, base):
        endpoint = base + "/v1/chat/completions"
        config = bench.BenchConfig(out_dir=args.out, backend_label="qwen", endpoint=endpoint,
                                   request_timeout_s=180, warmup_enabled=True)
        factory = qwen_backend_factory(endpoint=endpoint, api_style="openai", model=None,
                                       timeout_s=180, disable_think=True)
        names = {"isolated_steps", "isolated_tool_delay"}
        plans = [bench._warmup_plan(config), *(p for p in bench.plan_suites(config) if p.name in names)]
        for plan in plans:
            suite, workload = await bench._run_suite(
                plan, seed=config.seed, backend_factory=factory,
                request_timeout_s=config.request_timeout_s, run_id=args.out.name, trial_id=1,
                backend_label=config.backend_label, endpoint=endpoint, hostname=socket.gethostname(),
                pid=os.getpid(), boundary_path=args.out / "suite_boundary_events.jsonl")
            bench._write_suite_files(args.out, suite)
            write(args.out / f"{plan.name}.workload.json", workload)
            print(plan.name, len(suite["tasks"]), len(suite["requests"]), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.set_defaults(backend="qwen", slots=2, total_context=4096, server_warmups=0)
    parser.add_argument("--server-bin", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--port", type=int, default=18084)
    parser.add_argument("--out", type=Path, required=True)
    asyncio.run(run(parser.parse_args()))


if __name__ == "__main__":
    main()
