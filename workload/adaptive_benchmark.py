"""FIFO client workloads for the server-side adaptive concurrency comparison.

The client releases a fixed number of requests. The adaptive llama-server
decides how many slots accept work. These helpers do not resize `FIFOScheduler`.
"""

from __future__ import annotations

import asyncio
import csv
import datetime as dt
import json
import math
import random
import re
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from scheduler import FIFOScheduler
from scheduler.metrics import MetricsSnapshot

from .definitions import build_prompt
from .pressure_backend import PressureMockBackend, PressureModel


BackendBuilder = Callable[["Scenario"], Any]
MetricsBuilder = Callable[[Any, "Scenario"], Any]


@dataclass(frozen=True)
class JobClass:
    name: str
    weight: float
    prompt_tokens: int
    max_tokens: int


@dataclass(frozen=True)
class ArrivalPhase:
    """One load inside a server-parallel run. The next phase starts after this one drains."""

    name: str
    arrival_rate_rps: float
    n_requests: int
    job: JobClass
    purpose: str
    # Seconds of silence before the first arrival. The clock still starts at
    # the beginning of that silence, so the server can observe an idle gap.
    lead_s: float = 0.0


@dataclass(frozen=True)
class Scenario:
    name: str
    description: str
    expected_benefit: str
    arrival_rate_rps: float
    n_requests: int
    classes: tuple[JobClass, ...]
    model: PressureModel
    seed: int
    note: str
    phases: tuple[ArrivalPhase, ...] = ()


@dataclass(frozen=True)
class AdaptiveBenchConfig:
    out_dir: Path
    quick: bool = False
    seed: int = 0
    fifo_levels: tuple[int, ...] = (1, 2, 4)
    min_limit: int = 1
    max_limit: int = 4
    initial_limit: int | None = None
    cooldown_s: float | None = None
    control_interval_s: float | None = None
    increase_patience: int | None = None
    window_size: int | None = None
    min_samples: int | None = None
    scenario_names: tuple[str, ...] | None = None
    n_requests: int | None = None
    request_timeout_s: float = 60.0
    backend_label: str = "mock"
    scenario_profile: str = "mock"
    low_kv: float | None = None
    high_kv: float | None = None
    critical_kv: float | None = None
    latency_ok_factor: float | None = None
    latency_degrade_factor: float | None = None


def _job(name: str, weight: float, prompt_tokens: int, max_tokens: int) -> JobClass:
    return JobClass(name, weight, prompt_tokens, max_tokens)


def default_scenarios(quick: bool = False) -> tuple[Scenario, ...]:
    """Development workloads for threshold checks. Delays are mock time, not GPU time.

    `slots` is the frozen server. Adaptive `max_limit` should be at least the
    largest FIFO level so the controller is allowed to reach every fixed point
    the comparison uses. Quick mode shortens the arrival trace; it uses the
    same thresholds and the same server shape.
    """
    n = (lambda full, short: short if quick else full)
    decode = PressureModel(
        slots=2,
        capacity_tokens=200_000,
        per_prompt_token_s=0.0002,
        per_completion_token_s=0.0035,
        base_delay_s=0.004,
        kv_penalty_gain=0.0,
    )
    kv = PressureModel(
        slots=2,
        capacity_tokens=300,
        per_prompt_token_s=0.00015,
        per_completion_token_s=0.0025,
        base_delay_s=0.004,
        kv_penalty_start=0.75,
        kv_penalty_gain=6.0,
    )
    light = PressureModel(
        slots=8,
        capacity_tokens=200_000,
        per_prompt_token_s=0.0001,
        per_completion_token_s=0.004,
        base_delay_s=0.003,
        kv_penalty_gain=0.0,
    )
    return (
        Scenario(
            name="decode_contention",
            description="Uniform medium outputs. Two server slots; extra admission waits in the server.",
            expected_benefit="high",
            arrival_rate_rps=28.0,
            n_requests=n(36, 18),
            classes=(_job("medium", 1.0, 16, 16),),
            model=decode,
            seed=11,
            note="Latency and deferred-request signals should pull the limit toward 2. KV stays low.",
        ),
        Scenario(
            name="kv_heavy",
            description="Long prompts on a small KV. Two resident requests exhaust token capacity.",
            expected_benefit="high",
            arrival_rate_rps=18.0,
            n_requests=n(28, 14),
            classes=(_job("long", 1.0, 160, 24),),
            model=kv,
            seed=17,
            note=(
                "One resident long request is already above low_kv, so the limit should stay "
                "at the floor. Two residents fill the cache and slow decode; fixed concurrency "
                "above 1 pays that cost."
            ),
        ),
        Scenario(
            name="mixed_pressure",
            description="Half short and half long requests on a two-slot server with a modest KV.",
            expected_benefit="high",
            arrival_rate_rps=22.0,
            n_requests=n(32, 16),
            classes=(
                _job("short", 1.0, 16, 8),
                _job("long", 1.0, 140, 20),
            ),
            model=PressureModel(
                slots=2,
                capacity_tokens=520,
                per_prompt_token_s=0.00015,
                per_completion_token_s=0.003,
                base_delay_s=0.004,
                kv_penalty_start=0.72,
                kv_penalty_gain=4.0,
            ),
            seed=23,
            note="Mix of prefill size and decode length. A single fixed concurrency is a compromise.",
        ),
        Scenario(
            name="light_headroom",
            description="Short requests, eight slots, KV nearly empty. The ceiling is safe.",
            expected_benefit="low",
            arrival_rate_rps=45.0,
            n_requests=n(48, 24),
            classes=(_job("tiny", 1.0, 8, 8),),
            model=light,
            seed=29,
            note=(
                "Adaptation should climb to max_limit and then hold. Throughput versus FIFO at "
                "that ceiling is mostly the cost of starting from min_limit."
            ),
        ),
        Scenario(
            name="arrival_bound",
            description="Arrivals slower than one slot. Every admission limit drains the queue.",
            expected_benefit="low",
            arrival_rate_rps=8.0 if not quick else 12.0,
            n_requests=n(8, 6),
            classes=(_job("tiny", 1.0, 8, 8),),
            model=light,
            seed=31,
            note="Throughput should match across FIFO and adaptive. The limit may drift up on small bursts.",
        ),
    )


# One llama-server process for the whole live comparison.
# CTX_SIZE / PARALLEL = 2048, the same per-slot window as the Phase 1 server.
LIVE_PARALLEL = 4
LIVE_CTX_SIZE = 8192
LIVE_SLOT_TOKENS = LIVE_CTX_SIZE // LIVE_PARALLEL
# Phase 1's 32-word filler bills about 1.57–1.67 tokenizer tokens per word on
# this server. A repeated single word does not: it is one token and a prefix
# hit, so KV stays at whatever the first request left behind. 1050 filler
# words measured 1648 tokens, under the 2048-token slot. One resident is
# ~0.20, two ~0.40 (under low 0.45), three ~0.60 (hold), four ~0.80 (above
# high 0.70, under critical 0.90).
_LIVE_LONG_WORDS = 1050
_LIVE_SHORT_WORDS = 64
_LIVE_DECODE_TOKENS = 32
# Phase 1 billed about 2.6 s of API time for 256 completion tokens. At 1.2
# arrivals/s that is more work than one slot can finish, so the limit has a
# standing queue to climb through.
_LIVE_SATURATED_TOKENS = 256
_LIVE_SATURATED_RATE = 1.2
# Phase 1 shape. Two slots of 2048, and 256-token decode at concurrency 2 took
# about 2.6 s, so two slots finish about 0.7 req/s and one slot about 0.4.
# Admitting a third request waits inside llama.cpp (requests_deferred).
KNEE_PARALLEL = 2
KNEE_CTX_SIZE = 4096
KNEE_SLOT_TOKENS = KNEE_CTX_SIZE // KNEE_PARALLEL
_KNEE_RATE = 0.55
_KNEE_TOKENS = 256


def live_scenarios(quick: bool = False) -> tuple[Scenario, ...]:
    """Workloads sized for PARALLEL=4 and CTX_SIZE=8192. Do not restart the server.

    Prompt classes are whitespace words, not tokenizer tokens. Arrival rates
    are near the Phase 1 Qwen rates (about one request per second), not the
    mock's tens of requests per second. The pressure-model delays are unused
    when the backend is the live server; slots and capacity record the server
    the prompts were written for.
    """
    n = (lambda full, short: short if quick else full)
    shape = PressureModel(
        slots=LIVE_PARALLEL,
        capacity_tokens=LIVE_CTX_SIZE,
        base_delay_s=0.001,
        per_prompt_token_s=0.0,
        per_completion_token_s=0.0,
        kv_penalty_start=0.70,
        kv_penalty_gain=0.0,
    )
    short = _job("short", 1.0, _LIVE_SHORT_WORDS, _LIVE_DECODE_TOKENS)
    long = _job("long", 1.0, _LIVE_LONG_WORDS, _LIVE_DECODE_TOKENS)
    saturated = _job("saturated", 1.0, _LIVE_SHORT_WORDS, _LIVE_SATURATED_TOKENS)
    return (
        Scenario(
            name="live_decode",
            description="Short unique prompts. KV stays low; decode latency is the only signal.",
            expected_benefit="high",
            arrival_rate_rps=1.5,
            n_requests=n(28, 16),
            classes=(short,),
            model=shape,
            seed=41,
            note=(
                "A quick run at 32 completion tokens saw decode stay near 8.5 ms/token "
                "from limit 1 through 3, so a longer trace can climb to 4 without a latency decrease. "
                "Read a decrease here only if per-token time actually crosses the degrade factor."
            ),
        ),
        Scenario(
            name="live_kv",
            description="1050-word unique prompts. Two residents stay under low KV; four cross high KV.",
            expected_benefit="high",
            arrival_rate_rps=1.5,
            n_requests=n(16, 10),
            classes=(long,),
            model=shape,
            seed=43,
            note=(
                "Prompts differ from the first word, so idle slots keep distinct contexts. "
                "Arrival is high enough to leave a queue; 0.7 rps did not."
            ),
        ),
        Scenario(
            name="live_mixed",
            description="Half short and half 1050-word unique prompts on the same four-slot server.",
            expected_benefit="high",
            arrival_rate_rps=1.5,
            n_requests=n(20, 12),
            classes=(short, long),
            model=shape,
            seed=47,
            note="No single fixed concurrency is best for both classes. The limit should move with the mix.",
        ),
        Scenario(
            name="live_arrival",
            description="Short prompts arriving slower than one slot.",
            expected_benefit="low",
            arrival_rate_rps=0.2,
            n_requests=n(8, 6),
            classes=(short,),
            model=shape,
            seed=53,
            note="Throughput should match FIFO at every level. The limit may step up on a burst and then sit.",
        ),
        Scenario(
            name="live_saturated",
            description="64-word prompts and 256 completion tokens, arriving faster than one slot.",
            expected_benefit="high",
            arrival_rate_rps=_LIVE_SATURATED_RATE,
            n_requests=n(24, 12),
            classes=(saturated,),
            model=shape,
            seed=59,
            note=(
                "Phase 1 took about 2.6 s of server time for 256 tokens. "
                "FIFO 1 should fall behind the arrival rate. The limit should keep "
                "climbing while a queue remains and decode stays under the degrade factor."
            ),
        ),
    )


def knee_scenarios(quick: bool = False) -> tuple[Scenario, ...]:
    """One live workload where the useful limit is below the admission ceiling.

    Not part of the default live list. The server for this row is two slots
    (`PARALLEL=2`, `CTX_SIZE=4096`). The client still compares FIFO 1, 2, and 4.
    """
    n = (lambda full, short: short if quick else full)
    shape = PressureModel(
        slots=KNEE_PARALLEL,
        capacity_tokens=KNEE_CTX_SIZE,
        base_delay_s=0.001,
        per_prompt_token_s=0.0,
        per_completion_token_s=0.0,
        kv_penalty_start=0.70,
        kv_penalty_gain=0.0,
    )
    return (
        Scenario(
            name="live_knee",
            description="256-token decode on a 2-slot server, with admission allowed up to 4.",
            expected_benefit="high",
            arrival_rate_rps=_KNEE_RATE,
            n_requests=n(30, 12),
            classes=(_job("knee", 1.0, _LIVE_SHORT_WORDS, _KNEE_TOKENS),),
            model=shape,
            seed=61,
            note=(
                "Arrival is 0.55 req/s. One slot of ~2.3 s finishes about 0.4 req/s, so FIFO 1 "
                "queues. Two slots at the Phase 1 time of ~2.6 s finish about 0.7 req/s, so FIFO 2 "
                "keeps up. FIFO 4 has no third slot; the extra requests sit in llama.cpp and "
                "requests_deferred pulls the limit back to 2."
            ),
        ),
    )


# One slot of 32-token decode finishes in well under a second, so 0.4 arrivals/s
# does not leave a request deferred for the server's increase patience. The load
# phase is the 256-token rate that one slot cannot finish. Forty arrivals span
# about 33 s, which covers a climb from 1 to 4 even if a latency cut sends the
# limit back down and it has to climb again.
_SERVER_QUIET_RATE = 0.4
_SERVER_LOAD_REQUESTS = 40
_SERVER_QUIET_REQUESTS = 12
_SERVER_RELEASE_REQUESTS = 8


def server_scenarios(quick: bool = False) -> tuple[Scenario, ...]:
    """One client concurrency, three loads, for the adaptive llama-server binary.

    Not part of the default live list. The client must stay at the slot ceiling.
    The server starts at one live slot. Quiet arrivals fit in that slot. The load
    does not. Release repeats the quiet prompts after the load queue has drained.
    """
    n = (lambda full, short: short if quick else full)
    shape = PressureModel(
        slots=LIVE_PARALLEL,
        capacity_tokens=LIVE_CTX_SIZE,
        base_delay_s=0.001,
        per_prompt_token_s=0.0,
        per_completion_token_s=0.0,
        kv_penalty_start=0.70,
        kv_penalty_gain=0.0,
    )
    short = _job("short", 1.0, _LIVE_SHORT_WORDS, _LIVE_DECODE_TOKENS)
    saturated = _job("saturated", 1.0, _LIVE_SHORT_WORDS, _LIVE_SATURATED_TOKENS)
    phases = (
        ArrivalPhase(
            "quiet",
            _SERVER_QUIET_RATE,
            n(_SERVER_QUIET_REQUESTS, 4),
            short,
            "Arrivals fit in one slot. parallel_live should stay at 1.",
        ),
        ArrivalPhase(
            "load",
            _LIVE_SATURATED_RATE,
            n(_SERVER_LOAD_REQUESTS, 8),
            saturated,
            "256-token arrivals faster than one slot. parallel_live should rise.",
        ),
        ArrivalPhase(
            "release",
            _SERVER_QUIET_RATE,
            n(_SERVER_RELEASE_REQUESTS, 4),
            short,
            "Same short requests after the load queue has drained.",
        ),
    )
    return (
        Scenario(
            name="live_server",
            description="Quiet short prompts, then 256-token load, then the short prompts again.",
            expected_benefit="high",
            arrival_rate_rps=_LIVE_SATURATED_RATE,
            n_requests=sum(phase.n_requests for phase in phases),
            classes=(short, saturated),
            model=shape,
            seed=67,
            note=(
                "The client concurrency stays at the slot ceiling for every phase. "
                "Only the server's parallel_live gauge should move. "
                "Release starts after the load requests have finished, so an empty "
                "queue is visible separately from the climb."
            ),
            phases=phases,
        ),
    )


# Thirty-six 256-token arrivals leave a steady region after the gauge climbs.
# The short row is faster than one slot (about 3 req/s at ~0.32 s each) and
# slower than four, so cap 1 queues and cap 4 can keep up.
_SERVER_CAP_REQUESTS = 36
_SERVER_SHORT_RATE = 6.0
_SERVER_SHORT_REQUESTS = 24


@dataclass(frozen=True)
class ServerCapJob:
    name: str
    concurrency: int
    scenario: Scenario
    salt: str
    role: str


def server_cap_jobs(quick: bool = False) -> tuple[ServerCapJob, ...]:
    """Ascending client caps on one adaptive server process.

    The first two jobs run while the gauge is still 1. Later jobs are allowed
    to open slots and are not expected to close them. A process that is already
    above 1 slot makes the cap-1 rows unusable.
    """
    n = (lambda full, short: short if quick else full)
    shape = PressureModel(
        slots=LIVE_PARALLEL,
        capacity_tokens=LIVE_CTX_SIZE,
        base_delay_s=0.001,
        per_prompt_token_s=0.0,
        per_completion_token_s=0.0,
        kv_penalty_start=0.70,
        kv_penalty_gain=0.0,
    )
    saturated = Scenario(
        name="live_server_cap",
        description="256-token arrivals at 1.2/s, repeated at client caps 1, 2, and 4.",
        expected_benefit="high",
        arrival_rate_rps=_LIVE_SATURATED_RATE,
        n_requests=n(_SERVER_CAP_REQUESTS, 8),
        classes=(_job("saturated", 1.0, _LIVE_SHORT_WORDS, _LIVE_SATURATED_TOKENS),),
        model=shape,
        seed=71,
        note="Same arrival times at every cap. Prompt text changes with the cap so the CPU cache does not carry over.",
    )
    short = Scenario(
        name="live_server_short",
        description="32-token arrivals at 6/s, once at one client slot and once at four.",
        expected_benefit="high",
        arrival_rate_rps=_SERVER_SHORT_RATE,
        n_requests=n(_SERVER_SHORT_REQUESTS, 6),
        classes=(_job("short", 1.0, _LIVE_SHORT_WORDS, _LIVE_DECODE_TOKENS),),
        model=shape,
        seed=73,
        note="One slot cannot finish 6/s. Four open slots can. Measured at the two ends of the ladder.",
    )
    return (
        ServerCapJob("short_1", 1, short, "short_1", "Short arrivals before any slot has been opened."),
        ServerCapJob("cap_1", 1, saturated, "cap_1", "256-token arrivals with the client holding one request."),
        ServerCapJob("cap_2", 2, saturated, "cap_2", "The same 256-token arrivals with the client holding two."),
        ServerCapJob("cap_4", 4, saturated, "cap_4", "The same 256-token arrivals with the client holding four."),
        ServerCapJob("short_4", 4, short, "short_4", "The same short arrivals after the gauge has had a chance to reach 4."),
    )


# Ninety-six arrivals at 6/s span about 16 s, enough for a climb from 1 to 4
# and a steady stretch after it. One slot of these requests finishes about 3/s.
_SERVER_BURST_REQUESTS = 96


def server_burst_jobs(quick: bool = False) -> tuple[ServerCapJob, ...]:
    """32-token arrivals faster than one slot, with the client releasing the ceiling.

    The server must start at one live slot. Unlike the cap ladder's short_4 row,
    the extra slots are not already open.
    """
    n = (lambda full, short: short if quick else full)
    shape = PressureModel(
        slots=LIVE_PARALLEL,
        capacity_tokens=LIVE_CTX_SIZE,
        base_delay_s=0.001,
        per_prompt_token_s=0.0,
        per_completion_token_s=0.0,
        kv_penalty_start=0.70,
        kv_penalty_gain=0.0,
    )
    short = Scenario(
        name="live_server_burst",
        description="32-token arrivals at 6/s while the client releases four requests.",
        expected_benefit="high",
        arrival_rate_rps=_SERVER_SHORT_RATE,
        n_requests=n(_SERVER_BURST_REQUESTS, 12),
        classes=(_job("short", 1.0, _LIVE_SHORT_WORDS, _LIVE_DECODE_TOKENS),),
        model=shape,
        seed=79,
        note="Starts at one live slot. One slot cannot finish 6/s, so deferred work can open slots.",
    )
    return (
        ServerCapJob(
            "short_climb",
            LIVE_PARALLEL,
            short,
            "short_climb",
            "Short arrivals above the one-slot rate, client releasing the ceiling, gauge starting at 1.",
        ),
    )


# Development sweep and the held-out comparison use the same schedules.
# dev_saturated is only for choosing the fixed baseline. quiet, burst, and
# agent_mix are the evaluation workloads.
_EVAL_DEV_REQUESTS = 36
_EVAL_QUIET_REQUESTS = 16
_EVAL_QUIET_RATE = 0.4
_EVAL_BURST_REQUESTS = 96
_EVAL_AGENT_TASKS = 16
_EVAL_AGENT_RATE = 0.6
_EVAL_TOOL_DELAY_S = 1.0
_EVAL_NAMES = (
    "dev_saturated",
    "quiet",
    "burst",
    "agent_mix",
    "shared_mix",
    "overlap_mix",
    "scale_down",
    "quality",
)
# Default eval list stays the fixed-split comparison. shared_mix is opt-in.
_EVAL_DEFAULT = ("dev_saturated", "quiet", "burst", "agent_mix")
# One wide prompt is about 4700 tokens (3000 filler words at ~1.56 tokens/word)
# plus 64 generated. Two such budgets do not fit in an 8192-token shared pool.
# One does. The following short phase fits four ways.
_SHARED_WIDE_WORDS = 3000
_SHARED_WIDE_TOKENS = 64
_SHARED_WIDE_REQUESTS = 6
_SHARED_WIDE_RATE = 2.0
_SHARED_SHORT_REQUESTS = 24


def shared_mix_scenario(quick: bool = False) -> Scenario:
    """Wide prompts, then a short burst, on one process with one 8192-token pool.

    The wide prompts are admitted together. Under a shared pool, four of them
    do not fit and one of them does. The short phase is the load where four
    slots are faster than one.
    """
    n = (lambda full, short: short if quick else full)
    shape = PressureModel(
        slots=LIVE_PARALLEL,
        capacity_tokens=LIVE_CTX_SIZE,
        base_delay_s=0.001,
        per_prompt_token_s=0.0,
        per_completion_token_s=0.0,
        kv_penalty_start=0.70,
        kv_penalty_gain=0.0,
    )
    wide = _job("wide", 1.0, _SHARED_WIDE_WORDS if not quick else 32, _SHARED_WIDE_TOKENS)
    short = _job("short", 1.0, _LIVE_SHORT_WORDS, _LIVE_SATURATED_TOKENS)
    phases = (
        ArrivalPhase(
            "wide",
            _SHARED_WIDE_RATE,
            n(_SHARED_WIDE_REQUESTS, 2),
            wide,
            "Prompts whose budget fits in 8192 tokens once and not twice.",
        ),
        ArrivalPhase(
            "short",
            _LIVE_SATURATED_RATE,
            n(_SHARED_SHORT_REQUESTS, 4),
            short,
            "256-token arrivals at 1.2/s after the wide prompts have finished.",
        ),
    )
    return Scenario(
        name="shared_mix",
        description="Wide prompts that share one KV pool, then a 256-token burst.",
        expected_benefit="high",
        arrival_rate_rps=_SHARED_WIDE_RATE,
        n_requests=sum(phase.n_requests for phase in phases),
        classes=(wide, short),
        model=shape,
        seed=91,
        note="Requires --kv-unified and CTX_SIZE=8192. The next phase waits until this one drains.",
        phases=phases,
    )


def scale_down_scenario(quick: bool = False) -> Scenario:
    """A sustained 256-token burst, then a gap, then a slow 32-token arrival.

    The burst is fast enough to keep several slots busy after the controller
    has had time to reach the ceiling. The quiet phase begins with several
    seconds of no arrivals so a decrease rule can observe the idle server
    before the next request shows up.
    """
    n = (lambda full, short: short if quick else full)
    shape = PressureModel(
        slots=LIVE_PARALLEL,
        capacity_tokens=LIVE_CTX_SIZE,
        base_delay_s=0.001,
        per_prompt_token_s=0.0,
        per_completion_token_s=0.0,
        kv_penalty_start=0.70,
        kv_penalty_gain=0.0,
    )
    burst = _job("burst", 1.0, _LIVE_SHORT_WORDS, _LIVE_SATURATED_TOKENS)
    quiet = _job("quiet", 1.0, _LIVE_SHORT_WORDS, _LIVE_DECODE_TOKENS)
    lead_s = 2.0 if quick else 8.0
    phases = (
        ArrivalPhase(
            "burst",
            1.6,
            n(20, 6),
            burst,
            "256-token arrivals faster than one slot, held long enough to reach four slots.",
        ),
        ArrivalPhase(
            "quiet",
            0.30,
            n(10, 3),
            quiet,
            "32-token arrivals at 0.3/s after an idle gap.",
            lead_s,
        ),
    )
    return Scenario(
        name="scale_down",
        description="Sustained burst, then an idle gap, then a slow arrival.",
        expected_benefit="comparison",
        arrival_rate_rps=1.6,
        n_requests=sum(phase.n_requests for phase in phases),
        classes=(burst, quiet),
        model=shape,
        seed=101,
        note="The quiet phase lead is silence, not a request. Same trace for every policy.",
        phases=phases,
    )


_QUALITY_TASKS: tuple[dict[str, Any], ...] = (
    {
        "id": "add-48-27",
        "prompt": "Add 48 and 27. Reply with only the integer.",
        "max_tokens": 16,
        "kind": "integer",
        "value": 75,
    },
    {
        "id": "sub-90-17",
        "prompt": "Subtract 17 from 90. Reply with only the integer.",
        "max_tokens": 16,
        "kind": "integer",
        "value": 73,
    },
    {
        "id": "mul-13-6",
        "prompt": "Multiply 13 by 6. Reply with only the integer.",
        "max_tokens": 16,
        "kind": "integer",
        "value": 78,
    },
    {
        "id": "longer-word",
        "prompt": (
            "Which word has more letters, calendar or cup? "
            "Reply with only that word."
        ),
        "max_tokens": 16,
        "kind": "choice",
        "value": "calendar",
        "other": "cup",
    },
    {
        "id": "older-person",
        "prompt": (
            "Sam is 34 years old and Lee is 19. Who is older? "
            "Reply with only the name."
        ),
        "max_tokens": 16,
        "kind": "choice",
        "value": "sam",
        "other": "lee",
    },
    {
        "id": "compare-15-20",
        "prompt": "Is 15 greater than 20? Reply with only yes or no.",
        "max_tokens": 8,
        "kind": "choice",
        "value": "no",
        "other": "yes",
    },
    {
        "id": "invoice",
        "prompt": (
            "The shipment note says the invoice number is INV-4419 and the dock is B. "
            "Reply with only the invoice number."
        ),
        "max_tokens": 16,
        "kind": "contains",
        "value": "INV-4419",
    },
    {
        "id": "word-count",
        "prompt": (
            "How many words are in this sentence: red blue red green? "
            "Reply with only the integer."
        ),
        "max_tokens": 8,
        "kind": "integer",
        "value": 4,
    },
    {
        "id": "sort-integers",
        "prompt": (
            "Sort these integers into ascending order: 9, 2, 5, 2. "
            "Reply with the four numbers separated by commas and nothing else."
        ),
        "max_tokens": 24,
        "kind": "integers",
        "value": (2, 2, 5, 9),
    },
    {
        "id": "alpha-colors",
        "prompt": (
            "Put these words in alphabetical order: red, green, blue. "
            "Reply with the three words separated by commas and nothing else."
        ),
        "max_tokens": 24,
        "kind": "words",
        "value": ("blue", "green", "red"),
    },
    {
        "id": "json-person",
        "prompt": (
            "Extract the fields from this sentence: Priya Shah lives in Oslo. "
            'Reply with only a JSON object {"name": "...", "city": "..."}.'
        ),
        "max_tokens": 48,
        "kind": "json",
        "value": {"name": "priya shah", "city": "oslo"},
    },
    {
        "id": "json-sum",
        "prompt": (
            "Compute 19 + 23. "
            'Reply with only a JSON object {"sum": N} where N is the integer sum.'
        ),
        "max_tokens": 32,
        "kind": "json",
        "value": {"sum": 42},
    },
)


def quality_tasks() -> tuple[dict[str, Any], ...]:
    return _QUALITY_TASKS


def _quality_integers(text: str) -> list[int]:
    return [int(match) for match in re.findall(r"-?\d+", text)]


def _quality_words(text: str) -> list[str]:
    return re.findall(r"[A-Za-z]+", text.lower())


def score_quality_response(task: Mapping[str, Any], text: str) -> dict[str, Any]:
    """Score one completion against its validator. HTTP success is not a score."""
    raw = text or ""
    kind = str(task["kind"])
    expected = task["value"]
    correct = False
    detail = "unrecognized"
    if not raw.strip():
        detail = "empty"
    elif kind == "integer":
        found = _quality_integers(raw)
        correct = bool(found) and found[-1] == int(expected)
        detail = f"integers={found}"
    elif kind == "integers":
        found = _quality_integers(raw)
        correct = tuple(found) == tuple(expected)
        detail = f"integers={found}"
    elif kind == "words":
        found = _quality_words(raw)
        correct = tuple(found) == tuple(expected)
        detail = f"words={found}"
    elif kind == "choice":
        words = _quality_words(raw)
        wanted = str(expected).lower()
        other = str(task.get("other") or "").lower()
        correct = bool(words) and words[0] == wanted and wanted != other
        detail = f"first={words[0] if words else None}"
    elif kind == "contains":
        correct = str(expected).lower() in raw.lower()
        detail = "present" if correct else "missing"
    elif kind == "json":
        match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
        if match is None:
            detail = "no-object"
        else:
            try:
                parsed = json.loads(match.group(0))
            except json.JSONDecodeError:
                parsed = None
                detail = "invalid-json"
            if isinstance(parsed, dict):
                got = {
                    str(key).lower(): (
                        value.lower() if isinstance(value, str) else value
                    )
                    for key, value in parsed.items()
                }
                correct = all(
                    got.get(str(key).lower()) == value
                    for key, value in dict(expected).items()
                )
                detail = json.dumps(got, sort_keys=True)
    else:
        detail = f"unknown-kind={kind}"
    return {"id": task["id"], "kind": kind, "correct": correct, "detail": detail}


def quality_schedule() -> list[tuple[float, dict[str, Any]]]:
    """The same twelve prompts, released 50 ms apart, for every policy."""
    schedule: list[tuple[float, dict[str, Any]]] = []
    for index, task in enumerate(_QUALITY_TASKS):
        schedule.append((
            index * 0.05,
            {
                "request_id": f"quality-{task['id']}",
                "task_id": f"quality-{task['id']}",
                "step_id": 0,
                "prompt": task["prompt"],
                "generation_settings": {
                    "max_tokens": int(task["max_tokens"]),
                    "temperature": 0,
                },
            },
        ))
    return schedule


# One resident wide prompt stays in the pool while shorter prompts that fit
# beside it arrive, and while extra wide prompts that do not fit arrive.
# 3000 filler words are about 4700 tokens. The resident also asks for 512
# generated tokens, so two wide budgets do not fit in 8192 and a 64-word
# prompt plus 32 generated tokens does.
_OVERLAP_RESIDENT_TOKENS = 512
# Shorts go out first. One extra wide arrives only after those shorts have
# already been released, so it cannot occupy every client slot before they do.
_OVERLAP_EXTRA_TIMES = (1.2,)
_OVERLAP_SHORT_START = 0.2
_OVERLAP_SHORT_GAP = 0.45
_OVERLAP_SHORTS = 8


def overlap_mix_schedule(
    seed: int,
    prompt_salt: str = "",
) -> list[tuple[float, dict[str, Any]]]:
    """One resident wide prompt, extra wides that cannot join it, then shorts that can."""
    specs: list[tuple[float, str, int, int, int]] = [
        (0.0, "resident", 0, _SHARED_WIDE_WORDS, _OVERLAP_RESIDENT_TOKENS),
    ]
    for index, clock in enumerate(_OVERLAP_EXTRA_TIMES):
        specs.append((clock, "extra", index, _SHARED_WIDE_WORDS, _SHARED_WIDE_TOKENS))
    for index in range(_OVERLAP_SHORTS):
        specs.append((
            _OVERLAP_SHORT_START + index * _OVERLAP_SHORT_GAP,
            "short",
            index,
            _LIVE_SHORT_WORDS,
            _LIVE_DECODE_TOKENS,
        ))
    specs.sort(key=lambda item: (item[0], item[1] != "short"))
    schedule: list[tuple[float, dict[str, Any]]] = []
    for clock, kind, index, words, max_tokens in specs:
        prompt = build_prompt(
            f"Request overlap {kind} {prompt_salt} {index}.",
            words,
            rng=random.Random(f"{seed}:overlap:{prompt_salt}:{kind}:{index}"),
        )
        schedule.append((
            clock,
            {
                "request_id": f"overlap-{kind}-{index}",
                "task_id": f"overlap-{kind}-task-{index}",
                "step_id": 0,
                "prompt": prompt,
                "generation_settings": {
                    "max_tokens": max_tokens,
                    "temperature": 0,
                    # Hold the resident for the full generation. A natural stop
                    # would free the pool before the shorts arrive.
                    **({"ignore_eos": True} if kind == "resident" else {}),
                },
            },
        ))
    return schedule


def _execution_interval(item: Mapping[str, Any]) -> tuple[dt.datetime, dt.datetime] | None:
    timing = item.get("timing_metadata") or {}
    start = timing.get("execution_start_time")
    finish = timing.get("execution_finish_time")
    if not start or not finish or item.get("status") != "success":
        return None
    return dt.datetime.fromisoformat(start), dt.datetime.fromisoformat(finish)


def _intervals_overlap(
    left: tuple[dt.datetime, dt.datetime],
    right: tuple[dt.datetime, dt.datetime],
) -> bool:
    return left[0] < right[1] and right[0] < left[1]


async def _run_overlap(
    *,
    scheduler_factory: Callable[[Any], Any],
    backend: Any,
    metrics: Any,
    seed: int,
    prompt_salt: str,
    parallel_trace: list[tuple[float, float]],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Replay the overlap schedule and split results by resident, extra, and short."""
    samples: list[float] = []
    stop = asyncio.Event()
    origin = time.perf_counter()
    started_at_utc = dt.datetime.now(dt.timezone.utc).isoformat()
    sampler = asyncio.create_task(
        _sample_kv(backend, metrics, stop, samples, parallel_trace, origin)
    )
    schedule = overlap_mix_schedule(seed, prompt_salt)
    arrivals = {request["request_id"]: clock for clock, request in schedule}
    try:
        scheduler = scheduler_factory(backend)
        async with scheduler:
            results, _wall = await _replay(scheduler, schedule)
    finally:
        stop.set()
        await sampler
    by_kind: dict[str, list[dict[str, Any]]] = {"resident": [], "extra": [], "short": []}
    for item in results:
        kind = str(item.get("request_id") or "").split("-")[1]
        by_kind[kind].append(item)
    resident_interval = None
    if by_kind["resident"]:
        resident_interval = _execution_interval(by_kind["resident"][0])
    phase_rows: list[dict[str, Any]] = []
    requested = {
        "resident": _OVERLAP_RESIDENT_TOKENS,
        "extra": _SHARED_WIDE_TOKENS,
        "short": _LIVE_DECODE_TOKENS,
    }
    words = {
        "resident": _SHARED_WIDE_WORDS,
        "extra": _SHARED_WIDE_WORDS,
        "short": _LIVE_SHORT_WORDS,
    }
    for kind in ("resident", "extra", "short"):
        group = by_kind[kind]
        if not group:
            continue
        finish = max(arrivals[item["request_id"]] for item in group)
        for item in group:
            timing = item.get("timing_metadata") or {}
            finish = max(finish, arrivals[item["request_id"]] + float(timing.get("total_time_ms") or 0) / 1000)
        start = min(arrivals[item["request_id"]] for item in group)
        summary = _summarize_results(group, max(finish - start, 1e-9))
        window = slice_parallel_trace(parallel_trace, start, finish)
        prompt_counts = [
            float((item.get("token_usage") or {}).get("prompt_tokens"))
            for item in group
            if item.get("status") == "success"
            and (item.get("token_usage") or {}).get("prompt_tokens") is not None
        ]
        overlaps = 0
        finished_before = 0
        if resident_interval is not None and kind != "resident":
            for item in group:
                interval = _execution_interval(item)
                if interval is None:
                    continue
                if _intervals_overlap(interval, resident_interval):
                    overlaps += 1
                if interval[1] < resident_interval[1]:
                    finished_before += 1
        phase_rows.append({
            "name": kind,
            "purpose": {
                "resident": "One wide prompt that occupies the pool for the whole generation.",
                "extra": "Wide prompts that arrive while the resident is running and do not fit beside it.",
                "short": "Short prompts that arrive while the resident is running and do fit beside it.",
            }[kind],
            "arrival_rate_rps": None,
            "n_requests": len(group),
            "max_tokens": requested[kind],
            "prompt_words": words[kind],
            "prompt_tokens_p50": _percentile(prompt_counts, 0.50),
            "t_start_s": round(start, 3),
            "t_end_s": round(finish, 3),
            "api_overlap_resident": overlaps,
            "finished_before_resident": finished_before,
            "output_check": output_check(group, [requested[kind]] * len(group)),
            **summary,
            "parallel": summarize_parallel_trace(window),
        })
    peak_kv = max(samples) if samples else None
    mean_kv = (sum(samples) / len(samples)) if samples else None
    overall = summarize_parallel_trace(parallel_trace)
    run = {
        "policy": "fifo",
        "policy_name": "server",
        "concurrency": None,
        "started_at_utc": started_at_utc,
        "completed": len(results),
        "successes": sum(1 for item in results if item.get("status") == "success"),
        "failures": sum(1 for item in results if item.get("status") != "success"),
        "wall_s": phase_rows[-1]["t_end_s"] if phase_rows else 0.0,
        "throughput_rps": None,
        "goodput_tokens_per_s": None,
        "latency_p50_ms": None,
        "latency_p95_ms": None,
        "api_p50_ms": None,
        "api_p95_ms": None,
        "queue_p50_ms": None,
        "failure_summary": "; ".join(
            row["failure_summary"] for row in phase_rows if row["failure_summary"]
        ),
        "peak_kv_usage_ratio": peak_kv,
        "mean_kv_usage_ratio": mean_kv,
        "initial_limit": overall["initial"],
        "final_limit": overall["final"],
        "mean_limit": overall["mean"],
        "increases": overall["increases"],
        "decreases": overall["decreases"],
        "server_parallel": overall,
        "server_parallel_trace": [
            {"t_s": round(t_s, 3), "parallel_live": value} for t_s, value in parallel_trace
        ],
        "reading": (
            "Resident is one wide prompt. Extra wides do not fit beside it. "
            "Shorts do. api_overlap_resident counts successes whose server interval "
            "overlaps the resident's."
        ),
    }
    return run, phase_rows


def server_eval_open_jobs(quick: bool = False) -> tuple[ServerCapJob, ...]:
    """Open-loop rows for the fixed-server comparison.

    `concurrency` is a placeholder. The runner replaces it with the client
    concurrency of the process under test.
    """
    n = (lambda full, short: short if quick else full)
    shape = PressureModel(
        slots=LIVE_PARALLEL,
        capacity_tokens=LIVE_CTX_SIZE,
        base_delay_s=0.001,
        per_prompt_token_s=0.0,
        per_completion_token_s=0.0,
        kv_penalty_start=0.70,
        kv_penalty_gain=0.0,
    )

    def scenario(name: str, description: str, rate: float, requests: int, tokens: int, seed: int) -> Scenario:
        return Scenario(
            name=name,
            description=description,
            expected_benefit="comparison",
            arrival_rate_rps=rate,
            n_requests=requests,
            classes=(_job(name, 1.0, _LIVE_SHORT_WORDS, tokens),),
            model=shape,
            seed=seed,
            note="Same arrivals at every fixed slot count and on the adaptive server. Prompt salt changes the text.",
        )

    return (
        ServerCapJob(
            "dev_saturated",
            1,
            scenario(
                "dev_saturated",
                "Development workload: 256-token arrivals at 1.2/s.",
                _LIVE_SATURATED_RATE,
                n(_EVAL_DEV_REQUESTS, 8),
                _LIVE_SATURATED_TOKENS,
                81,
            ),
            "dev_saturated",
            "Select the fixed baseline from this row. Do not treat it as a held-out result.",
        ),
        ServerCapJob(
            "quiet",
            1,
            scenario(
                "quiet",
                "32-token arrivals at 0.4/s, slower than one slot.",
                _EVAL_QUIET_RATE,
                n(_EVAL_QUIET_REQUESTS, 4),
                _LIVE_DECODE_TOKENS,
                83,
            ),
            "quiet",
            "Little-benefit load, and the API-time check for control overhead.",
        ),
        ServerCapJob(
            "burst",
            1,
            scenario(
                "burst",
                "32-token arrivals at 6/s.",
                _SERVER_SHORT_RATE,
                n(_EVAL_BURST_REQUESTS, 12),
                _LIVE_DECODE_TOKENS,
                85,
            ),
            "burst",
            "Held-out rate above one slot. Adaptive may climb and then decrease.",
        ),
    )


def build_agent_tasks(
    *,
    n_tasks: int,
    rate: float,
    seed: int,
    salt: str,
    prompt_words: int = _LIVE_SHORT_WORDS,
) -> list[dict[str, Any]]:
    """Two-step tasks. Even indexes are short output, odd indexes are long.

    Arrival times and classes depend only on `seed`. `salt` changes prompt text.
    """
    if n_tasks < 1:
        raise ValueError("n_tasks must be positive")
    if rate <= 0:
        raise ValueError("rate must be positive")
    rng = random.Random(seed)
    clock = 0.0
    tasks: list[dict[str, Any]] = []
    for index in range(n_tasks):
        if index:
            clock += rng.expovariate(rate)
        kind = "short" if index % 2 == 0 else "long"
        max_tokens = _LIVE_DECODE_TOKENS if kind == "short" else _LIVE_SATURATED_TOKENS
        prompts = []
        for step in range(2):
            prompts.append(build_prompt(
                f"Task {salt} {index} step {step}.",
                prompt_words,
                rng=random.Random(f"{seed}:{salt}:{index}:{step}"),
            ))
        tasks.append({
            "arrival_s": clock,
            "job_class": kind,
            "max_tokens": max_tokens,
            "task_id": f"agent-{index}",
            "prompts": prompts,
        })
    return tasks


def select_fixed_baseline(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Choose the fixed slot count from the development sweep.

    Highest throughput wins. Among rows within 5% of that throughput, the
    lower tail latency wins. If those tails are also within 5%, the smaller
    slot count wins.
    """
    usable = [
        row for row in rows
        if int(row.get("failures") or 0) == 0 and row.get("throughput_rps") is not None
    ]
    if not usable:
        raise ValueError("no successful fixed-concurrency rows")
    best_rate = max(float(row["throughput_rps"]) for row in usable)
    near = [row for row in usable if float(row["throughput_rps"]) >= 0.95 * best_rate]
    best_tail = min(float(row.get("latency_p95_ms") if row.get("latency_p95_ms") is not None else math.inf) for row in near)
    nearer = [
        row for row in near
        if float(row.get("latency_p95_ms") if row.get("latency_p95_ms") is not None else math.inf) <= best_tail * 1.05
    ]
    chosen = min(nearer, key=lambda row: int(row["concurrency"]))
    return {
        "concurrency": int(chosen["concurrency"]),
        "throughput_rps": float(chosen["throughput_rps"]),
        "latency_p95_ms": None if chosen.get("latency_p95_ms") is None else float(chosen["latency_p95_ms"]),
        "rule": "Highest throughput. Within 5%, lower tail latency. Within 5% again, fewer slots.",
    }


def output_check(results: Sequence[Mapping[str, Any]], requested: Sequence[int]) -> dict[str, Any]:
    """Count successes whose completion is shorter than the requested cap."""
    short = 0
    unknown = 0
    got_values: list[float] = []
    for item, asked in zip(results, requested):
        if item.get("status") != "success":
            continue
        usage = item.get("token_usage") or {}
        if "completion_tokens" not in usage:
            unknown += 1
            continue
        got = int(usage["completion_tokens"])
        got_values.append(float(got))
        if got < int(asked):
            short += 1
    return {
        "checked": len(got_values),
        "short_outputs": short,
        "unknown_token_counts": unknown,
        "completion_tokens_p50": _percentile(got_values, 0.50),
        "requested_max_tokens_min": min(requested) if requested else None,
        "requested_max_tokens_max": max(requested) if requested else None,
    }


def select_scenarios(
    config: AdaptiveBenchConfig,
    scenarios: Sequence[Scenario] | None = None,
) -> tuple[Scenario, ...]:
    if scenarios is not None:
        chosen = tuple(scenarios)
    elif config.scenario_profile == "live":
        chosen = live_scenarios(config.quick)
        if config.scenario_names:
            known = {item.name for item in chosen}
            extra = knee_scenarios(config.quick) + server_scenarios(config.quick)
            chosen = chosen + tuple(item for item in extra if item.name not in known)
    elif config.scenario_profile == "mock":
        chosen = default_scenarios(config.quick)
    else:
        raise ValueError("scenario_profile must be 'mock' or 'live'")
    if config.n_requests is not None:
        if type(config.n_requests) is not int or config.n_requests < 1:
            raise ValueError("n_requests must be a positive integer")
        chosen = tuple(
            Scenario(
                name=item.name,
                description=item.description,
                expected_benefit=item.expected_benefit,
                arrival_rate_rps=item.arrival_rate_rps,
                n_requests=config.n_requests,
                classes=item.classes,
                model=item.model,
                seed=item.seed,
                note=item.note,
                phases=item.phases,
            )
            for item in chosen
        )
    if config.scenario_names:
        wanted = set(config.scenario_names)
        known = {item.name for item in chosen}
        missing = wanted - known
        if missing:
            raise ValueError(f"Unknown scenarios {sorted(missing)}; known: {sorted(known)}")
        chosen = tuple(item for item in chosen if item.name in wanted)
    if not chosen:
        raise ValueError("No scenarios selected")
    return chosen


def _pick_class(rng: random.Random, classes: Sequence[JobClass]) -> JobClass:
    total = sum(item.weight for item in classes)
    if total <= 0:
        raise ValueError("Job class weights must sum to a positive number")
    draw = rng.random() * total
    acc = 0.0
    for item in classes:
        acc += item.weight
        if draw <= acc:
            return item
    return classes[-1]


def build_schedule(
    scenario: Scenario,
    seed: int,
    prompt_salt: str = "",
) -> list[tuple[float, dict[str, Any]]]:
    """One open-loop arrival trace.

    Arrival times and class draws depend only on `seed`. `prompt_salt` changes
    the text, so each policy evaluates its own prompts instead of loading the
    previous policy's CPU prompt cache.
    """
    rng = random.Random(seed)
    if scenario.arrival_rate_rps <= 0:
        raise ValueError("arrival_rate_rps must be positive")
    schedule: list[tuple[float, dict[str, Any]]] = []
    clock = 0.0
    for index in range(scenario.n_requests):
        if index:
            clock += rng.expovariate(scenario.arrival_rate_rps)
        job = _pick_class(rng, scenario.classes)
        prompt = build_prompt(
            f"Request {scenario.name} {prompt_salt} {index}.",
            job.prompt_tokens,
            rng=random.Random(f"{seed}:{scenario.seed}:{prompt_salt}:{index}"),
        )
        schedule.append((
            clock,
            {
                "request_id": f"{scenario.name}-{index}",
                "task_id": f"{scenario.name}-task-{index}",
                "step_id": 0,
                "prompt": prompt,
                "generation_settings": {"max_tokens": job.max_tokens, "temperature": 0},
            },
        ))
    return schedule


def build_phase_schedule(
    scenario: Scenario,
    phase: ArrivalPhase,
    seed: int,
    prompt_salt: str,
    index_offset: int,
) -> list[tuple[float, dict[str, Any]]]:
    """Open-loop arrivals for one phase. The clock starts at the first request."""
    if phase.arrival_rate_rps <= 0:
        raise ValueError("arrival_rate_rps must be positive")
    rng = random.Random(f"{seed}:{scenario.seed}:{prompt_salt}:{phase.name}")
    schedule: list[tuple[float, dict[str, Any]]] = []
    clock = float(phase.lead_s)
    if clock < 0:
        raise ValueError("lead_s must be non-negative")
    for index in range(phase.n_requests):
        if index:
            clock += rng.expovariate(phase.arrival_rate_rps)
        absolute = index_offset + index
        prompt = build_prompt(
            f"Request {scenario.name} {phase.name} {prompt_salt} {absolute}.",
            phase.job.prompt_tokens,
            rng=random.Random(f"{seed}:{scenario.seed}:{prompt_salt}:{phase.name}:{absolute}"),
        )
        schedule.append((
            clock,
            {
                "request_id": f"{scenario.name}-{phase.name}-{absolute}",
                "task_id": f"{scenario.name}-{phase.name}-task-{absolute}",
                "step_id": 0,
                "prompt": prompt,
                "generation_settings": {"max_tokens": phase.job.max_tokens, "temperature": 0},
            },
        ))
    return schedule


def _percentile(values: Sequence[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    rank = (len(ordered) - 1) * fraction
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return float(ordered[low])
    weight = rank - low
    return float(ordered[low] * (1 - weight) + ordered[high] * weight)


def _summarize_results(results: Sequence[Mapping[str, Any]], wall_s: float) -> dict[str, Any]:
    successes = [item for item in results if item.get("status") == "success"]
    totals = [float(item["timing_metadata"]["total_time_ms"]) for item in successes]
    apis = [float(item["timing_metadata"]["api_time_ms"]) for item in successes]
    queues = [float(item["timing_metadata"]["queue_time_ms"]) for item in successes]
    tokens = 0
    for item in successes:
        usage = item.get("token_usage") or {}
        tokens += int(usage.get("completion_tokens") or 0)
    wall = wall_s if wall_s > 0 else 1e-9
    return {
        "completed": len(results),
        "successes": len(successes),
        "failures": len(results) - len(successes),
        "wall_s": wall_s,
        "throughput_rps": len(successes) / wall,
        "goodput_tokens_per_s": tokens / wall,
        "latency_p50_ms": _percentile(totals, 0.50),
        "latency_p95_ms": _percentile(totals, 0.95),
        "api_p50_ms": _percentile(apis, 0.50),
        "api_p95_ms": _percentile(apis, 0.95),
        "queue_p50_ms": _percentile(queues, 0.50),
        "queue_p95_ms": _percentile(queues, 0.95),
        "failure_summary": _failure_summary(results),
    }


def _compact_record(item: Mapping[str, Any]) -> dict[str, Any]:
    timing = item.get("timing_metadata") or {}
    usage = item.get("token_usage") or {}
    return {
        "request_id": item.get("request_id"),
        "task_id": item.get("task_id"),
        "status": item.get("status"),
        "error": item.get("error"),
        "total_time_ms": timing.get("total_time_ms"),
        "api_time_ms": timing.get("api_time_ms"),
        "queue_time_ms": timing.get("queue_time_ms"),
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
    }


def _failure_summary(results: Sequence[Mapping[str, Any]]) -> str:
    counts: Counter[str] = Counter()
    for item in results:
        status = str(item.get("status") or "unknown")
        if status == "success":
            continue
        error = item.get("error")
        label = status if not error else f"{status}: {error}"
        counts[str(label)[:180]] += 1
    return "; ".join(f"{name} x{count}" for name, count in counts.most_common())


async def _replay(scheduler: Any, schedule: Sequence[tuple[float, dict[str, Any]]]) -> tuple[list[dict[str, Any]], float]:
    start = time.perf_counter()
    tasks: list[asyncio.Task[dict[str, Any]]] = []
    for offset, request in schedule:
        delay = start + offset - time.perf_counter()
        if delay > 0:
            await asyncio.sleep(delay)
        tasks.append(asyncio.create_task(scheduler.submit(dict(request))))
    results = await asyncio.gather(*tasks)
    return list(results), time.perf_counter() - start


async def _sample_kv(
    backend: Any,
    source: Any,
    stop: asyncio.Event,
    samples: list[float],
    parallel_trace: list[tuple[float, float]] | None = None,
    origin: float | None = None,
) -> None:
    started = time.perf_counter() if origin is None else origin
    while not stop.is_set():
        ratio: float | None = None
        live: float | None = None
        try:
            snap = None
            if source is not None:
                snap = await source.read()
            elif hasattr(backend, "snapshot"):
                snap = backend.snapshot()
            if isinstance(snap, MetricsSnapshot):
                ratio = snap.usage_ratio()
                live = snap.parallel_live
        except Exception:
            ratio = None
            live = None
        if ratio is not None and math.isfinite(ratio):
            samples.append(ratio)
        if parallel_trace is not None and live is not None and math.isfinite(live):
            parallel_trace.append((time.perf_counter() - started, float(live)))
        try:
            await asyncio.wait_for(stop.wait(), timeout=0.5)
        except TimeoutError:
            continue


async def _close_backend(backend: Any) -> None:
    closer = getattr(backend, "aclose", None)
    if not callable(closer):
        return
    result = closer()
    if asyncio.iscoroutine(result):
        await result


def _mock_backend(scenario: Scenario) -> PressureMockBackend:
    return PressureMockBackend(scenario.model)


def _mock_metrics(backend: Any, scenario: Scenario) -> Any:
    del scenario
    if hasattr(backend, "metrics_source"):
        return backend.metrics_source()
    return None


async def _execute(
    *,
    policy_name: str,
    scheduler_factory: Callable[[Any], Any],
    backend: Any,
    metrics: Any,
    schedule: Sequence[tuple[float, dict[str, Any]]],
    fixed_concurrency: int | None,
    parallel_trace: list[tuple[float, float]] | None = None,
) -> dict[str, Any]:
    samples: list[float] = []
    stop = asyncio.Event()
    started_at_utc = dt.datetime.now(dt.timezone.utc).isoformat()
    sampler = asyncio.create_task(_sample_kv(backend, metrics, stop, samples, parallel_trace))
    try:
        scheduler = scheduler_factory(backend)
        async with scheduler:
            results, wall = await _replay(scheduler, schedule)
    finally:
        stop.set()
        await sampler
    summary = _summarize_results(results, wall)
    peak_kv = max(samples) if samples else getattr(backend, "peak_usage_ratio", None)
    mean_kv = (sum(samples) / len(samples)) if samples else None
    if peak_kv is None:
        peak_kv = getattr(backend, "peak_usage_ratio", None)
    return {
        "policy": "fifo",
        "policy_name": policy_name,
        "concurrency": fixed_concurrency,
        "started_at_utc": started_at_utc,
        **summary,
        "peak_kv_usage_ratio": peak_kv,
        "mean_kv_usage_ratio": mean_kv,
        "peak_resident": getattr(backend, "peak_resident", None),
        "peak_arrived": getattr(backend, "peak_arrived", None),
        "initial_limit": fixed_concurrency,
        "final_limit": fixed_concurrency,
        "min_limit_observed": fixed_concurrency,
        "max_limit_observed": fixed_concurrency,
        "mean_limit": fixed_concurrency,
        "increases": 0,
        "decreases": 0,
        "holds": 0,
        "limit_trace": [],
    }


def _write_csv(path: Path, report: Mapping[str, Any]) -> None:
    fields = [
        "scenario", "expected_benefit", "policy_name", "concurrency",
        "throughput_rps", "goodput_tokens_per_s", "latency_p50_ms", "latency_p95_ms",
        "api_p50_ms", "api_p95_ms", "queue_p50_ms", "queue_p95_ms", "peak_kv_usage_ratio",
        "mean_kv_usage_ratio", "final_limit", "mean_limit", "increases", "decreases",
        "successes", "failures", "failure_summary", "wall_s", "started_at_utc",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for scenario in report["scenarios"]:
            for run in scenario["runs"]:
                writer.writerow({
                    "scenario": scenario["name"],
                    "expected_benefit": scenario["expected_benefit"],
                    **{key: run.get(key) for key in fields if key not in {"scenario", "expected_benefit"}},
                })


def _jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    raise TypeError(f"Not JSON serializable: {type(value)!r}")


def summarize_parallel_trace(samples: Sequence[tuple[float, float]]) -> dict[str, Any]:
    """Collapse a `parallel_live` series to the steps that change the slot count."""
    if not samples:
        return {
            "samples": 0,
            "initial": None,
            "final": None,
            "min": None,
            "max": None,
            "mean": None,
            "increases": 0,
            "decreases": 0,
            "changes": [],
        }
    values = [float(value) for _, value in samples]
    changes: list[dict[str, Any]] = [{
        "t_s": round(float(samples[0][0]), 3),
        "parallel_live": values[0],
    }]
    increases = 0
    decreases = 0
    for (t_s, value), previous in zip(samples[1:], values):
        current = float(value)
        if current == previous:
            continue
        if current > previous:
            increases += 1
        else:
            decreases += 1
        changes.append({"t_s": round(float(t_s), 3), "parallel_live": current})
    return {
        "samples": len(samples),
        "initial": values[0],
        "final": values[-1],
        "min": min(values),
        "max": max(values),
        "mean": sum(values) / len(values),
        "increases": increases,
        "decreases": decreases,
        "changes": changes,
    }


def slice_parallel_trace(
    samples: Sequence[tuple[float, float]],
    t_start: float,
    t_end: float,
) -> list[tuple[float, float]]:
    """Samples inside [t_start, t_end], preceded by the value already in effect."""
    held: float | None = None
    window: list[tuple[float, float]] = []
    for t_s, value in samples:
        if t_s < t_start:
            held = float(value)
        elif t_s <= t_end:
            window.append((float(t_s), float(value)))
    if held is None:
        return window
    return [(t_start, held), *window]


def parallel_occupancy(
    samples: Sequence[tuple[float, float]],
    t_start: float,
    t_end: float,
) -> dict[float, float]:
    """Seconds spent at each parallel_live value, holding the last sample forward."""
    window = slice_parallel_trace(samples, t_start, t_end)
    if t_end <= t_start or not window:
        return {}
    edges = list(window)
    if edges[-1][0] < t_end:
        edges.append((t_end, edges[-1][1]))
    spent: dict[float, float] = {}
    for (left, value), (right, _) in zip(edges, edges[1:]):
        spent[value] = spent.get(value, 0.0) + max(0.0, right - left)
    return spent


def _seconds_after(started_at_utc: str, stamp: str) -> float:
    start = dt.datetime.fromisoformat(started_at_utc)
    moment = dt.datetime.fromisoformat(stamp)
    return (moment - start).total_seconds()


def service_by_slot(
    results: Sequence[Mapping[str, Any]],
    samples: Sequence[tuple[float, float]],
    t_start: float,
    t_end: float,
    started_at_utc: str,
) -> list[dict[str, Any]]:
    """Completion rate by the gauge value at finish time.

    A request that spans a slot change is counted at the value when it finished.
    """
    spent = parallel_occupancy(samples, t_start, t_end)
    counts: Counter[float] = Counter()
    for item in results:
        if item.get("status") != "success":
            continue
        timing = item.get("timing_metadata") or {}
        stamp = timing.get("execution_finish_time")
        if not stamp:
            continue
        offset = _seconds_after(started_at_utc, str(stamp))
        if offset < t_start or offset > t_end:
            continue
        level: float | None = None
        for t_s, value in samples:
            if t_s <= offset:
                level = float(value)
            else:
                break
        if level is not None:
            counts[level] += 1
    rows = []
    for level in sorted(set(spent) | set(counts)):
        seconds = spent.get(level, 0.0)
        done = counts.get(level, 0)
        rows.append({
            "parallel_live": level,
            "seconds": round(seconds, 3),
            "completions": done,
            "completions_per_s": (done / seconds) if seconds > 0 else None,
        })
    return rows


def describe_server_phases(phases: Sequence[Mapping[str, Any]]) -> str:
    """Say what the slot trace did in each phase. Empty when the gauge was missing."""
    by_name = {str(phase["name"]): phase for phase in phases}
    lines: list[str] = []
    quiet = by_name.get("quiet")
    load = by_name.get("load")
    release = by_name.get("release")

    def slots_of(phase: Mapping[str, Any]) -> Mapping[str, Any] | None:
        slots = phase.get("parallel")
        if not isinstance(slots, Mapping) or not slots.get("samples"):
            return None
        return slots

    quiet_slots = slots_of(quiet) if quiet else None
    load_slots = slots_of(load) if load else None
    release_slots = slots_of(release) if release else None
    if quiet_slots is not None:
        if float(quiet_slots["max"]) <= 1:
            lines.append("Quiet arrivals stayed on 1 slot.")
        else:
            lines.append(
                f"Quiet arrivals opened slots, reaching {float(quiet_slots['max']):g}."
            )
    if load_slots is not None:
        initial = float(load_slots["initial"])
        final = float(load_slots["final"])
        if final > initial:
            lines.append(
                f"The 256-token load moved parallel_live from {initial:g} to {final:g}."
            )
        else:
            lines.append(f"The 256-token load left parallel_live at {final:g}.")
    if release_slots is not None and load_slots is not None:
        if (
            int(release_slots["decreases"]) == 0
            and float(release_slots["final"]) == float(load_slots["final"])
            and float(release_slots["final"]) > 1
        ):
            lines.append(
                "After that queue drained, the server kept those slots. "
                "It closes slots on decode latency, not on an empty queue."
            )
        elif int(release_slots["decreases"]) > 0:
            lines.append(
                f"After that queue drained, parallel_live moved to {float(release_slots['final']):g}."
            )
    quiet_api = quiet.get("api_p50_ms") if quiet else None
    release_api = release.get("api_p50_ms") if release else None
    if quiet_api is not None and release_api is not None and quiet_slots and release_slots:
        lines.append(
            f"Short-request API p50 was {float(quiet_api):.0f} ms while the limit was "
            f"{float(quiet_slots['max']):g}, and {float(release_api):.0f} ms in the release phase "
            f"at {float(release_slots['final']):g}."
        )
    if not lines:
        return "No parallel_live samples. The process did not publish the server gauge."
    return " ".join(lines)


async def _run_phases(
    *,
    scenario: Scenario,
    scheduler_factory: Callable[[Any], Any],
    backend: Any,
    metrics: Any,
    seed: int,
    prompt_salt: str,
    parallel_trace: list[tuple[float, float]],
    keep_records: bool = False,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    samples: list[float] = []
    stop = asyncio.Event()
    origin = time.perf_counter()
    started_at_utc = dt.datetime.now(dt.timezone.utc).isoformat()
    sampler = asyncio.create_task(
        _sample_kv(backend, metrics, stop, samples, parallel_trace, origin)
    )
    phase_rows: list[dict[str, Any]] = []
    try:
        scheduler = scheduler_factory(backend)
        async with scheduler:
            offset = 0
            for phase in scenario.phases:
                t_start = time.perf_counter() - origin
                schedule = build_phase_schedule(scenario, phase, seed, prompt_salt, offset)
                results, _wall = await _replay(scheduler, schedule)
                t_end = time.perf_counter() - origin
                offset += phase.n_requests
                summary = _summarize_results(results, t_end - t_start)
                window = slice_parallel_trace(parallel_trace, t_start, t_end)
                slots = summarize_parallel_trace(window)
                prompt_counts = [
                    float((item.get("token_usage") or {}).get("prompt_tokens"))
                    for item in results
                    if item.get("status") == "success"
                    and (item.get("token_usage") or {}).get("prompt_tokens") is not None
                ]
                phase_rows.append({
                    "name": phase.name,
                    "purpose": phase.purpose,
                    "arrival_rate_rps": phase.arrival_rate_rps,
                    "n_requests": phase.n_requests,
                    "max_tokens": phase.job.max_tokens,
                    "prompt_words": phase.job.prompt_tokens,
                    "prompt_tokens_p50": _percentile(prompt_counts, 0.50),
                    "t_start_s": round(t_start, 3),
                    "t_end_s": round(t_end, 3),
                    "output_check": output_check(
                        results, [phase.job.max_tokens] * len(results),
                    ),
                    **summary,
                    "parallel": slots,
                    "service_by_slot": service_by_slot(
                        results, parallel_trace, t_start, t_end, started_at_utc,
                    ),
                    **({"records": [_compact_record(item) for item in results]} if keep_records else {}),
                })
    finally:
        stop.set()
        await sampler
    peak_kv = max(samples) if samples else None
    mean_kv = (sum(samples) / len(samples)) if samples else None
    overall = summarize_parallel_trace(parallel_trace)
    run = {
        "policy": "fifo",
        "policy_name": "server",
        "concurrency": None,
        "started_at_utc": started_at_utc,
        "completed": sum(int(row["completed"]) for row in phase_rows),
        "successes": sum(int(row["successes"]) for row in phase_rows),
        "failures": sum(int(row["failures"]) for row in phase_rows),
        "wall_s": phase_rows[-1]["t_end_s"] if phase_rows else 0.0,
        "throughput_rps": None,
        "goodput_tokens_per_s": None,
        "latency_p50_ms": None,
        "latency_p95_ms": None,
        "api_p50_ms": None,
        "api_p95_ms": None,
        "queue_p50_ms": None,
        "failure_summary": "; ".join(
            row["failure_summary"] for row in phase_rows if row["failure_summary"]
        ),
        "peak_kv_usage_ratio": peak_kv,
        "mean_kv_usage_ratio": mean_kv,
        "initial_limit": overall["initial"],
        "final_limit": overall["final"],
        "mean_limit": overall["mean"],
        "increases": overall["increases"],
        "decreases": overall["decreases"],
        "server_parallel": overall,
        "server_parallel_trace": [
            {"t_s": round(t_s, 3), "parallel_live": value} for t_s, value in parallel_trace
        ],
        "reading": describe_server_phases(phase_rows),
    }
    return run, phase_rows


async def run_server_parallel(
    config: AdaptiveBenchConfig,
    *,
    backend_factory: Callable[[Scenario], Any] | None = None,
    metrics_factory: Callable[[Any, Scenario], Any] | None = None,
) -> dict[str, Any]:
    """Drive the server at one fixed client concurrency and record `parallel_live`.

    The client does not run its own admission controller. It releases
    `max_limit` requests at a time, which is the server's slot ceiling, and
    the server decides how many of those slots accept work.
    """
    if config.max_limit < 1:
        raise ValueError("max_limit must be the server slot ceiling")
    selected = select_scenarios(config)
    rows = []
    for scenario in selected:
        backend = (backend_factory or _mock_backend)(scenario)
        metrics = (metrics_factory or _mock_metrics)(backend, scenario)
        trace: list[tuple[float, float]] = []

        def factory(bound_backend: Any) -> FIFOScheduler:
            return FIFOScheduler(
                bound_backend,
                concurrency=config.max_limit,
                request_timeout_s=config.request_timeout_s,
            )

        phases: list[dict[str, Any]] = []
        try:
            if scenario.phases:
                run, phases = await _run_phases(
                    scenario=scenario,
                    scheduler_factory=factory,
                    backend=backend,
                    metrics=metrics,
                    seed=config.seed + scenario.seed,
                    prompt_salt="server_parallel",
                    parallel_trace=trace,
                )
                run["concurrency"] = config.max_limit
                summary = run["server_parallel"]
            else:
                run = await _execute(
                    policy_name="server",
                    scheduler_factory=factory,
                    backend=backend,
                    metrics=metrics,
                    schedule=build_schedule(
                        scenario,
                        config.seed + scenario.seed,
                        prompt_salt="server_parallel",
                    ),
                    fixed_concurrency=config.max_limit,
                    parallel_trace=trace,
                )
                summary = summarize_parallel_trace(trace)
                run["initial_limit"] = summary["initial"]
                run["final_limit"] = summary["final"]
                run["mean_limit"] = summary["mean"]
                run["increases"] = summary["increases"]
                run["decreases"] = summary["decreases"]
                run["server_parallel"] = summary
                run["server_parallel_trace"] = [
                    {"t_s": round(t_s, 3), "parallel_live": value} for t_s, value in trace
                ]
        finally:
            await _close_backend(backend)
        rows.append({
            "name": scenario.name,
            "description": scenario.description,
            "arrival_rate_rps": scenario.arrival_rate_rps,
            "n_requests": scenario.n_requests,
            "note": scenario.note,
            "client_concurrency": config.max_limit,
            "run": run,
            "server_parallel": summary,
            "phases": phases,
            "reading": run.get("reading"),
        })
    lines = [
        f"{'scenario':<22} {'client':>6} {'req/s':>8} {'api50':>8} {'api95':>8} "
        f"{'slots':>12} {'+/-':>7}",
        "-" * 76,
    ]
    readings: list[str] = []
    for row in rows:
        if row["phases"]:
            for phase in row["phases"]:
                slots = phase["parallel"]
                slot_text = "missing" if slots["samples"] == 0 else (
                    f"{slots['initial']:g}->{slots['final']:g}"
                )
                rate = phase.get("throughput_rps") or 0
                lines.append(
                    f"{row['name'] + '/' + phase['name']:<22} {config.max_limit:>6} "
                    f"{rate:>8.2f} "
                    f"{(phase.get('api_p50_ms') or 0):>8.1f} "
                    f"{(phase.get('api_p95_ms') or 0):>8.1f} "
                    f"{slot_text:>12} "
                    f"{slots['increases']}/{slots['decreases']:>4}"
                )
            if row.get("reading"):
                readings.append(f"{row['name']}: {row['reading']}")
            continue
        run = row["run"]
        slots = row["server_parallel"]
        slot_text = "missing" if slots["samples"] == 0 else (
            f"{slots['initial']:g}->{slots['final']:g}"
        )
        lines.append(
            f"{row['name']:<22} {config.max_limit:>6} "
            f"{(run.get('throughput_rps') or 0):>8.2f} "
            f"{(run.get('api_p50_ms') or 0):>8.1f} "
            f"{(run.get('api_p95_ms') or 0):>8.1f} "
            f"{slot_text:>12} "
            f"{slots['increases']}/{slots['decreases']:>4}"
        )
    if readings:
        lines.extend(["", *readings])
    report = {
        "kind": "server_parallel",
        "backend_label": config.backend_label,
        "client_concurrency": config.max_limit,
        "client_admission": "fixed",
        "scenarios": rows,
        "table": "\n".join(lines),
        "how_to_read": (
            "The client releases max_limit requests at a time and does not change that. "
            "slots is the server's parallel_live gauge at the start and end of the row. "
            "live_server runs quiet, then load, then release, and the next phase waits "
            "until the previous phase's requests have finished. "
            "missing means /metrics did not publish llamacpp:parallel_live."
        ),
    }
    out = config.out_dir
    out.mkdir(parents=True, exist_ok=True)
    (out / "comparison.json").write_text(
        json.dumps(report, indent=2, default=_jsonable),
        encoding="utf-8",
    )
    csv_scenarios = []
    for row in rows:
        if row["phases"]:
            csv_scenarios.append({
                "name": row["name"],
                "expected_benefit": "server",
                "runs": [{
                    "policy_name": phase["name"],
                    "concurrency": config.max_limit,
                    "throughput_rps": phase["throughput_rps"],
                    "goodput_tokens_per_s": phase["goodput_tokens_per_s"],
                    "latency_p50_ms": phase["latency_p50_ms"],
                    "latency_p95_ms": phase["latency_p95_ms"],
                    "api_p50_ms": phase["api_p50_ms"],
                    "api_p95_ms": phase["api_p95_ms"],
                    "queue_p50_ms": phase["queue_p50_ms"],
                    "final_limit": phase["parallel"]["final"],
                    "mean_limit": phase["parallel"]["mean"],
                    "increases": phase["parallel"]["increases"],
                    "decreases": phase["parallel"]["decreases"],
                    "successes": phase["successes"],
                    "failures": phase["failures"],
                    "failure_summary": phase["failure_summary"],
                    "wall_s": phase["wall_s"],
                    "started_at_utc": row["run"]["started_at_utc"],
                } for phase in row["phases"]],
            })
        else:
            csv_scenarios.append({
                "name": row["name"],
                "expected_benefit": "server",
                "runs": [row["run"]],
            })
    _write_csv(out / "summary.csv", {"scenarios": csv_scenarios})
    return report


def steady_after_settle(
    results: Sequence[Mapping[str, Any]],
    samples: Sequence[tuple[float, float]],
    cap: int,
    started_at_utc: str,
    t_end: float,
) -> dict[str, Any]:
    """Stats for requests that started once parallel_live had reached `cap`.

    Requests still in flight from the climb are left out, so a short climb does
    not set the steady latency. When the gauge is already at the cap, the
    window is the whole run.
    """
    empty: dict[str, Any] = {
        "settled": False,
        "t_settle_s": None,
        "requests": 0,
        "throughput_rps": None,
        "goodput_tokens_per_s": None,
        "api_p50_ms": None,
        "api_p95_ms": None,
        "queue_p50_ms": None,
        "latency_p50_ms": None,
        "latency_p95_ms": None,
        "successes": 0,
        "parallel_min": None,
        "parallel_max": None,
    }
    if not samples:
        return empty
    if float(samples[0][1]) + 1e-6 >= cap:
        t_settle = 0.0
    else:
        t_settle = None
        for t_s, value in samples:
            if float(value) + 1e-6 >= cap:
                t_settle = float(t_s)
                break
    if t_settle is None:
        return empty
    chosen = []
    for item in results:
        if item.get("status") != "success":
            continue
        timing = item.get("timing_metadata") or {}
        stamp = timing.get("execution_start_time")
        if not stamp:
            continue
        if _seconds_after(started_at_utc, str(stamp)) + 1e-6 >= t_settle:
            chosen.append(item)
    summary = _summarize_results(chosen, max(t_end - t_settle, 1e-9))
    held = [float(value) for t_s, value in samples if t_s + 1e-9 >= t_settle]
    return {
        "settled": True,
        "t_settle_s": round(t_settle, 3),
        "requests": len(chosen),
        "throughput_rps": summary["throughput_rps"],
        "goodput_tokens_per_s": summary["goodput_tokens_per_s"],
        "api_p50_ms": summary["api_p50_ms"],
        "api_p95_ms": summary["api_p95_ms"],
        "queue_p50_ms": summary["queue_p50_ms"],
        "latency_p50_ms": summary["latency_p50_ms"],
        "latency_p95_ms": summary["latency_p95_ms"],
        "successes": summary["successes"],
        "parallel_min": min(held) if held else None,
        "parallel_max": max(held) if held else None,
    }


def describe_server_caps(rows: Sequence[Mapping[str, Any]]) -> str:
    """One paragraph a report can quote from the cap ladder."""
    by_name = {str(row["name"]): row for row in rows}
    parts: list[str] = []
    for name in ("cap_1", "cap_2", "cap_4"):
        row = by_name.get(name)
        if row is None:
            continue
        steady = row.get("steady") or {}
        slots = row.get("server_parallel") or {}
        if not steady.get("settled"):
            parts.append(f"{name} never reached its client cap.")
            continue
        rate = steady.get("throughput_rps")
        api = steady.get("api_p50_ms")
        held = ""
        if steady.get("parallel_min") is not None and float(steady["parallel_min"]) + 1e-6 < row["client_concurrency"]:
            held = f" The gauge later fell to {float(steady['parallel_min']):g}."
        if rate is None or api is None:
            parts.append(f"{name} reached the cap with no finished requests in the steady window.")
            continue
        parts.append(
            f"{name} settled at {float(slots.get('final') or 0):g} and finished "
            f"{float(rate):.2f} req/s with API p50 {float(api):.0f} ms.{held}"
        )
    low = (by_name.get("cap_1") or {}).get("steady") or {}
    high = (by_name.get("cap_4") or {}).get("steady") or {}
    if low.get("api_p50_ms") and high.get("api_p50_ms"):
        parts.append(
            f"Cap 4 API p50 is {float(high['api_p50_ms']) / float(low['api_p50_ms']):.2f}× cap 1."
        )
    short_low = (by_name.get("short_1") or {}).get("steady") or {}
    short_high = (by_name.get("short_4") or {}).get("steady") or {}
    if short_low.get("throughput_rps") is not None and short_high.get("throughput_rps") is not None:
        parts.append(
            f"Short arrivals at 6/s finished {float(short_low['throughput_rps']):.2f} req/s "
            f"on one slot (API p50 {float(short_low['api_p50_ms'] or 0):.0f} ms) and "
            f"{float(short_high['throughput_rps']):.2f} req/s with the gauge at "
            f"{float(((by_name.get('short_4') or {}).get('server_parallel') or {}).get('final') or 0):g} "
            f"(API p50 {float(short_high['api_p50_ms'] or 0):.0f} ms)."
        )
    climb = by_name.get("short_climb")
    if climb is not None:
        slots = climb.get("server_parallel") or {}
        window = climb.get("steady") or {}
        if not window.get("settled"):
            window = climb.get("steady_at_final") or window
        initial = slots.get("initial")
        final = slots.get("final")
        if initial is None or final is None:
            parts.append("short_climb did not publish parallel_live.")
        else:
            rate = window.get("throughput_rps")
            api = window.get("api_p50_ms")
            total = window.get("latency_p50_ms")
            detail = ""
            if rate is not None and api is not None and total is not None:
                detail = (
                    f" Steady throughput {float(rate):.2f} req/s, API p50 {float(api):.0f} ms, "
                    f"total p50 {float(total):.0f} ms."
                )
            parts.append(
                f"short_climb moved parallel_live from {float(initial):g} to {float(final):g} "
                f"({int(slots.get('increases') or 0)} increases, {int(slots.get('decreases') or 0)} decreases)."
                f"{detail}"
            )
    if not parts:
        return "No cap rows recorded a parallel_live sample."
    return " ".join(parts)


async def _run_cap_job(
    *,
    job: ServerCapJob,
    scheduler_factory: Callable[[Any], Any],
    backend: Any,
    metrics: Any,
    seed: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    samples: list[float] = []
    trace: list[tuple[float, float]] = []
    stop = asyncio.Event()
    origin = time.perf_counter()
    started_at_utc = dt.datetime.now(dt.timezone.utc).isoformat()
    sampler = asyncio.create_task(
        _sample_kv(backend, metrics, stop, samples, trace, origin)
    )
    try:
        scheduler = scheduler_factory(backend)
        async with scheduler:
            t_start = time.perf_counter() - origin
            schedule = build_schedule(job.scenario, seed, prompt_salt=job.salt)
            results, _wall = await _replay(scheduler, schedule)
            t_end = time.perf_counter() - origin
    finally:
        stop.set()
        await sampler
    summary = _summarize_results(results, t_end - t_start)
    slots = summarize_parallel_trace(trace)
    steady = steady_after_settle(results, trace, job.concurrency, started_at_utc, t_end)
    steady_at_final = None
    final = slots["final"]
    if (
        not steady["settled"]
        and final is not None
        and int(final) >= 1
        and int(final) < job.concurrency
    ):
        steady_at_final = steady_after_settle(
            results, trace, int(final), started_at_utc, t_end,
        )
    run = {
        "name": job.name,
        "role": job.role,
        "client_concurrency": job.concurrency,
        "arrival_rate_rps": job.scenario.arrival_rate_rps,
        "n_requests": job.scenario.n_requests,
        "max_tokens": job.scenario.classes[0].max_tokens,
        "started_at_utc": started_at_utc,
        "t_end_s": round(t_end, 3),
        "policy_name": job.name,
        "concurrency": job.concurrency,
        **summary,
        "peak_kv_usage_ratio": max(samples) if samples else None,
        "mean_kv_usage_ratio": (sum(samples) / len(samples)) if samples else None,
        "initial_limit": slots["initial"],
        "final_limit": slots["final"],
        "mean_limit": slots["mean"],
        "increases": slots["increases"],
        "decreases": slots["decreases"],
        "server_parallel": slots,
        "server_parallel_trace": [
            {"t_s": round(t_s, 3), "parallel_live": value} for t_s, value in trace
        ],
        "steady": steady,
        "steady_at_final": steady_at_final,
    }
    return run, results


async def run_server_caps(
    config: AdaptiveBenchConfig,
    *,
    backend_factory: Callable[[Scenario], Any] | None = None,
    metrics_factory: Callable[[Any, Scenario], Any] | None = None,
    jobs: Sequence[ServerCapJob] | None = None,
) -> dict[str, Any]:
    """Same server process, client caps in ascending order, steady window after the gauge settles.

    Requires parallel_live to start at 1. The gauge is not closed between rows.
    """
    jobs = tuple(jobs) if jobs is not None else server_cap_jobs(config.quick)
    rows: list[dict[str, Any]] = []
    fresh_start: bool | None = None
    for job in jobs:
        backend = (backend_factory or _mock_backend)(job.scenario)
        metrics = (metrics_factory or _mock_metrics)(backend, job.scenario)

        def factory(bound_backend: Any, concurrency: int = job.concurrency) -> FIFOScheduler:
            return FIFOScheduler(
                bound_backend,
                concurrency=concurrency,
                request_timeout_s=config.request_timeout_s,
            )

        try:
            run, _results = await _run_cap_job(
                job=job,
                scheduler_factory=factory,
                backend=backend,
                metrics=metrics,
                seed=config.seed + job.scenario.seed,
            )
        finally:
            await _close_backend(backend)
        if fresh_start is None:
            initial = run["server_parallel"]["initial"]
            fresh_start = None if initial is None else float(initial) <= 1.0 + 1e-6
        rows.append(run)
    lines = [
        f"{'job':<10} {'client':>6} {'full/s':>8} {'steady/s':>8} {'api50':>8} "
        f"{'api95':>8} {'slots':>12} {'settle':>8}",
        "-" * 78,
    ]
    for row in rows:
        slots = row["server_parallel"]
        steady = row["steady"]
        slot_text = "missing" if slots["samples"] == 0 else (
            f"{slots['initial']:g}->{slots['final']:g}"
        )
        settle = "no" if not steady["settled"] else f"{steady['t_settle_s']:.1f}s"
        lines.append(
            f"{row['name']:<10} {row['client_concurrency']:>6} "
            f"{(row.get('throughput_rps') or 0):>8.2f} "
            f"{(steady.get('throughput_rps') or 0):>8.2f} "
            f"{(steady.get('api_p50_ms') or 0):>8.1f} "
            f"{(steady.get('api_p95_ms') or 0):>8.1f} "
            f"{slot_text:>12} {settle:>8}"
        )
    reading = describe_server_caps(rows)
    if fresh_start is False:
        reading = (
            "The gauge was already above 1 at the first sample, so short_1 and cap_1 "
            "are not single-slot measurements. " + reading
        )
    lines.extend(["", reading])
    report = {
        "kind": "server_caps",
        "backend_label": config.backend_label,
        "client_admission": "fixed_caps_ascending",
        "fresh_start": fresh_start,
        "jobs": rows,
        "reading": reading,
        "table": "\n".join(lines),
        "how_to_read": (
            "Rows run in order on one process, and the gauge is not reset between them. "
            "full/s counts every success over the whole row. "
            "steady/s and the API percentiles count only requests whose execution started "
            "after parallel_live first reached the client cap. "
            "settle is that time. missing means the binary did not publish parallel_live. "
            "A fresh server is required: the previous changing-load run leaves the gauge at 4."
        ),
    }
    out = config.out_dir
    out.mkdir(parents=True, exist_ok=True)
    (out / "comparison.json").write_text(
        json.dumps(report, indent=2, default=_jsonable),
        encoding="utf-8",
    )
    _write_csv(out / "summary.csv", {
        "scenarios": [{
            "name": row["name"],
            "expected_benefit": "server",
            "runs": [{
                **row,
                "throughput_rps": row["steady"]["throughput_rps"] if row["steady"]["settled"] else row["throughput_rps"],
                "api_p50_ms": row["steady"]["api_p50_ms"],
                "api_p95_ms": row["steady"]["api_p95_ms"],
                "queue_p50_ms": row["steady"]["queue_p50_ms"],
                "latency_p50_ms": row["steady"]["latency_p50_ms"],
                "latency_p95_ms": row["steady"]["latency_p95_ms"],
                "goodput_tokens_per_s": row["steady"]["goodput_tokens_per_s"],
                "final_limit": row["server_parallel"]["final"],
                "mean_limit": row["server_parallel"]["mean"],
                "increases": row["server_parallel"]["increases"],
                "decreases": row["server_parallel"]["decreases"],
            }],
        } for row in rows],
    })
    return report


def _csv_run(row: Mapping[str, Any]) -> dict[str, Any]:
    """Copy the fields `_write_csv` knows about."""
    return {
        "policy_name": row.get("policy_name"),
        "concurrency": row.get("concurrency"),
        "throughput_rps": row.get("throughput_rps"),
        "goodput_tokens_per_s": row.get("goodput_tokens_per_s"),
        "latency_p50_ms": row.get("latency_p50_ms"),
        "latency_p95_ms": row.get("latency_p95_ms"),
        "api_p50_ms": row.get("api_p50_ms"),
        "api_p95_ms": row.get("api_p95_ms"),
        "queue_p50_ms": row.get("queue_p50_ms"),
        "queue_p95_ms": row.get("queue_p95_ms"),
        "peak_kv_usage_ratio": row.get("peak_kv_usage_ratio"),
        "mean_kv_usage_ratio": row.get("mean_kv_usage_ratio"),
        "final_limit": row.get("final_limit"),
        "mean_limit": row.get("mean_limit"),
        "increases": row.get("increases"),
        "decreases": row.get("decreases"),
        "successes": row.get("successes"),
        "failures": row.get("failures"),
        "failure_summary": row.get("failure_summary"),
        "wall_s": row.get("wall_s"),
        "started_at_utc": row.get("started_at_utc"),
    }


async def _replay_agent_tasks(
    scheduler: Any,
    tasks: Sequence[Mapping[str, Any]],
    tool_delay_s: float,
    salt: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[int], float]:
    """Arrive each task on schedule. Step 2 waits until step 1 finishes and the tool delay elapses."""
    start = time.perf_counter()

    async def one(task: Mapping[str, Any]) -> dict[str, Any]:
        delay = start + float(task["arrival_s"]) - time.perf_counter()
        if delay > 0:
            await asyncio.sleep(delay)
        began = time.perf_counter()
        steps: list[dict[str, Any]] = []
        for step, prompt in enumerate(task["prompts"]):
            if step:
                await asyncio.sleep(tool_delay_s)
            result = await scheduler.submit({
                "request_id": f"{salt}-{task['task_id']}-step-{step}",
                "task_id": str(task["task_id"]),
                "step_id": step,
                "prompt": prompt,
                "generation_settings": {"max_tokens": task["max_tokens"], "temperature": 0},
            })
            steps.append(result)
        finished = time.perf_counter()
        return {
            "task_id": task["task_id"],
            "job_class": task["job_class"],
            "max_tokens": task["max_tokens"],
            "task_total_ms": (finished - began) * 1000,
            "tool_delay_ms": tool_delay_s * 1000,
            "steps": steps,
        }

    records = list(await asyncio.gather(*(one(task) for task in tasks)))
    wall = time.perf_counter() - start
    flat: list[dict[str, Any]] = []
    requested: list[int] = []
    for record in records:
        for step in record["steps"]:
            flat.append(step)
            requested.append(int(record["max_tokens"]))
    return records, flat, requested, wall


def _subset_row(
    name: str,
    results: Sequence[Mapping[str, Any]],
    wall_s: float,
    *,
    concurrency: int,
    started_at_utc: str,
    peak_kv: float | None,
) -> dict[str, Any]:
    summary = _summarize_results(results, wall_s)
    return {
        "name": name,
        "policy_name": name,
        "concurrency": concurrency,
        "started_at_utc": started_at_utc,
        **summary,
        "peak_kv_usage_ratio": peak_kv,
        "initial_limit": None,
        "final_limit": None,
        "mean_limit": None,
        "increases": 0,
        "decreases": 0,
    }


def _task_row(
    name: str,
    records: Sequence[Mapping[str, Any]],
    wall_s: float,
    *,
    concurrency: int,
    started_at_utc: str,
) -> dict[str, Any]:
    complete = []
    service: list[float] = []
    queued: list[float] = []
    failed = 0
    for record in records:
        steps = list(record["steps"])
        if any(step.get("status") != "success" for step in steps):
            failed += 1
            continue
        complete.append(float(record["task_total_ms"]))
        service.append(sum(float(step["timing_metadata"]["api_time_ms"]) for step in steps))
        queued.append(sum(float(step["timing_metadata"]["queue_time_ms"]) for step in steps))
    return {
        "name": name,
        "policy_name": name,
        "concurrency": concurrency,
        "started_at_utc": started_at_utc,
        "wall_s": wall_s,
        "successes": len(complete),
        "failures": failed,
        "failure_summary": "",
        "throughput_rps": len(complete) / wall_s if wall_s > 0 else None,
        "goodput_tokens_per_s": None,
        "latency_p50_ms": _percentile(complete, 0.50),
        "latency_p95_ms": _percentile(complete, 0.95),
        "api_p50_ms": _percentile(service, 0.50),
        "api_p95_ms": _percentile(service, 0.95),
        "queue_p50_ms": _percentile(queued, 0.50),
        "peak_kv_usage_ratio": None,
        "mean_kv_usage_ratio": None,
        "initial_limit": None,
        "final_limit": None,
        "mean_limit": None,
        "increases": 0,
        "decreases": 0,
        "task_total_includes_tool_delay_s": _EVAL_TOOL_DELAY_S,
    }


async def _run_eval_open_job(
    *,
    job: ServerCapJob,
    scheduler_factory: Callable[[Any], Any],
    backend: Any,
    metrics: Any,
    seed: int,
) -> dict[str, Any]:
    run, results = await _run_cap_job(
        job=job,
        scheduler_factory=scheduler_factory,
        backend=backend,
        metrics=metrics,
        seed=seed,
    )
    schedule = build_schedule(job.scenario, seed, prompt_salt=job.salt)
    requested = [int(item["generation_settings"]["max_tokens"]) for _offset, item in schedule]
    run["output_check"] = output_check(results, requested)
    run["comparison_window"] = "full_run"
    return run


async def _run_eval_agent_job(
    *,
    concurrency: int,
    scheduler_factory: Callable[[Any], Any],
    backend: Any,
    metrics: Any,
    seed: int,
    quick: bool,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    n_tasks = 4 if quick else _EVAL_AGENT_TASKS
    salt = "agent_mix"
    tasks = build_agent_tasks(
        n_tasks=n_tasks,
        rate=_EVAL_AGENT_RATE,
        seed=seed,
        salt=salt,
    )
    samples: list[float] = []
    trace: list[tuple[float, float]] = []
    stop = asyncio.Event()
    started_at_utc = dt.datetime.now(dt.timezone.utc).isoformat()
    sampler = asyncio.create_task(_sample_kv(backend, metrics, stop, samples, trace))
    try:
        scheduler = scheduler_factory(backend)
        async with scheduler:
            records, flat, requested, wall = await _replay_agent_tasks(
                scheduler, tasks, _EVAL_TOOL_DELAY_S, salt,
            )
    finally:
        stop.set()
        await sampler
    summary = _summarize_results(flat, wall)
    slots = summarize_parallel_trace(trace)
    peak = max(samples) if samples else None
    classes: dict[str, dict[str, Any]] = {}
    task_rows: list[dict[str, Any]] = []
    for kind in ("short", "long"):
        chosen = [
            step
            for record in records
            if record["job_class"] == kind
            for step in record["steps"]
        ]
        classes[kind] = _subset_row(
            f"agent_mix_{kind}",
            chosen,
            wall,
            concurrency=concurrency,
            started_at_utc=started_at_utc,
            peak_kv=peak,
        )
        task_rows.append(_task_row(
            f"agent_mix_{kind}_task",
            [record for record in records if record["job_class"] == kind],
            wall,
            concurrency=concurrency,
            started_at_utc=started_at_utc,
        ))
    run = {
        "name": "agent_mix",
        "role": (
            "Half the tasks generate 32 tokens and half generate 256. "
            f"Each task has two steps with a {_EVAL_TOOL_DELAY_S:.0f}s tool delay between them. "
            "Task latency includes that delay. API time does not."
        ),
        "client_concurrency": concurrency,
        "arrival_rate_rps": _EVAL_AGENT_RATE,
        "n_requests": n_tasks * 2,
        "n_tasks": n_tasks,
        "max_tokens": None,
        "tool_delay_s": _EVAL_TOOL_DELAY_S,
        "started_at_utc": started_at_utc,
        "policy_name": "agent_mix",
        "concurrency": concurrency,
        **summary,
        "peak_kv_usage_ratio": peak,
        "mean_kv_usage_ratio": (sum(samples) / len(samples)) if samples else None,
        "initial_limit": slots["initial"],
        "final_limit": slots["final"],
        "mean_limit": slots["mean"],
        "increases": slots["increases"],
        "decreases": slots["decreases"],
        "server_parallel": slots,
        "server_parallel_trace": [
            {"t_s": round(t_s, 3), "parallel_live": value} for t_s, value in trace
        ],
        "output_check": output_check(flat, requested),
        "classes": classes,
        "tasks": task_rows,
        "comparison_window": "full_run",
    }
    extra = [classes["short"], classes["long"], *task_rows]
    return run, extra


async def _run_quality(
    *,
    scheduler_factory: Callable[[Any], Any],
    backend: Any,
    metrics: Any,
    parallel_trace: list[tuple[float, float]],
) -> dict[str, Any]:
    """Twelve fixed prompts with validators. The text is identical for every policy."""
    samples: list[float] = []
    stop = asyncio.Event()
    origin = time.perf_counter()
    started_at_utc = dt.datetime.now(dt.timezone.utc).isoformat()
    sampler = asyncio.create_task(
        _sample_kv(backend, metrics, stop, samples, parallel_trace, origin)
    )
    schedule = quality_schedule()
    try:
        scheduler = scheduler_factory(backend)
        async with scheduler:
            results, wall = await _replay(scheduler, schedule)
    finally:
        stop.set()
        await sampler
    by_id = {
        str(item.get("request_id") or ""): item
        for item in results
    }
    scored: list[dict[str, Any]] = []
    for task in _QUALITY_TASKS:
        item = by_id.get(f"quality-{task['id']}", {})
        response = item.get("response") if isinstance(item.get("response"), str) else ""
        verdict = score_quality_response(task, response)
        timing = item.get("timing_metadata") or {}
        usage = item.get("token_usage") or {}
        scored.append({
            **verdict,
            "status": item.get("status"),
            "error": item.get("error"),
            "response": response,
            "prompt": task["prompt"],
            "max_tokens": task["max_tokens"],
            "total_time_ms": timing.get("total_time_ms"),
            "api_time_ms": timing.get("api_time_ms"),
            "queue_time_ms": timing.get("queue_time_ms"),
            "completion_tokens": usage.get("completion_tokens"),
            "prompt_tokens": usage.get("prompt_tokens"),
        })
    summary = _summarize_results(results, wall)
    correct = sum(1 for row in scored if row["correct"])
    invalid = sum(1 for row in scored if row["status"] == "success" and not row["correct"])
    slots = summarize_parallel_trace(parallel_trace)
    return {
        "policy": "fifo",
        "policy_name": "server",
        "name": "quality",
        "started_at_utc": started_at_utc,
        "n_tasks": len(_QUALITY_TASKS),
        "correct": correct,
        "incorrect": invalid,
        "quality_rate": correct / len(_QUALITY_TASKS) if _QUALITY_TASKS else None,
        "peak_kv_usage_ratio": max(samples) if samples else None,
        "mean_kv_usage_ratio": (sum(samples) / len(samples)) if samples else None,
        "server_parallel": slots,
        "initial_limit": slots["initial"],
        "final_limit": slots["final"],
        "increases": slots["increases"],
        "decreases": slots["decreases"],
        "records": scored,
        "output_check": output_check(
            results, [int(task["max_tokens"]) for task in _QUALITY_TASKS],
        ),
        **summary,
    }


async def run_server_eval(
    config: AdaptiveBenchConfig,
    *,
    backend_factory: Callable[[Scenario], Any] | None = None,
    metrics_factory: Callable[[Any, Scenario], Any] | None = None,
) -> dict[str, Any]:
    """FIFO at one client concurrency against the server that is already running.

    The original server is the fixed baseline. The adaptive binary is the policy.
    Each invocation is one process: restart between slot counts, and restart the
    adaptive binary between workloads so each one begins at concurrency 1.
    """
    if config.max_limit < 1:
        raise ValueError("max_limit must be the client concurrency")
    wanted = config.scenario_names if config.scenario_names else _EVAL_DEFAULT
    unknown = [name for name in wanted if name not in _EVAL_NAMES]
    if unknown:
        raise ValueError(f"unknown eval workload: {', '.join(unknown)}")
    open_jobs = {job.name: job for job in server_eval_open_jobs(config.quick)}
    rows: list[dict[str, Any]] = []
    csv_rows: list[dict[str, Any]] = []
    for name in wanted:
        if name in {"shared_mix", "overlap_mix"}:
            scenario = shared_mix_scenario(config.quick)
        elif name == "scale_down":
            scenario = scale_down_scenario(config.quick)
        elif name == "quality":
            scenario = scale_down_scenario(config.quick)
        elif name == "agent_mix":
            scenario = open_jobs["quiet"].scenario
        else:
            scenario = open_jobs[name].scenario
        backend = (backend_factory or _mock_backend)(scenario)
        metrics = (metrics_factory or _mock_metrics)(backend, scenario)

        def factory(bound_backend: Any, concurrency: int = config.max_limit) -> FIFOScheduler:
            return FIFOScheduler(
                bound_backend,
                concurrency=concurrency,
                request_timeout_s=config.request_timeout_s,
            )

        try:
            if name == "overlap_mix":
                trace = []
                run, phases = await _run_overlap(
                    scheduler_factory=factory,
                    backend=backend,
                    metrics=metrics,
                    seed=config.seed + 97,
                    prompt_salt="overlap",
                    parallel_trace=trace,
                )
                run["name"] = "overlap_mix"
                run["concurrency"] = config.max_limit
                run["phases"] = phases
                extra = []
                for phase in phases:
                    extra.append({
                        "name": f"overlap_mix-{phase['name']}",
                        "policy_name": "server",
                        "concurrency": config.max_limit,
                        **phase,
                    })
            elif name == "scale_down":
                scenario = scale_down_scenario(config.quick)
                trace = []
                run, phases = await _run_phases(
                    scenario=scenario,
                    scheduler_factory=factory,
                    backend=backend,
                    metrics=metrics,
                    seed=config.seed + scenario.seed,
                    prompt_salt="scale",
                    parallel_trace=trace,
                    keep_records=True,
                )
                run["name"] = "scale_down"
                run["concurrency"] = config.max_limit
                run["phases"] = phases
                extra = []
                for phase in phases:
                    extra.append({
                        "name": f"scale_down-{phase['name']}",
                        "policy_name": "server",
                        "concurrency": config.max_limit,
                        **phase,
                    })
            elif name == "quality":
                trace = []
                run = await _run_quality(
                    scheduler_factory=factory,
                    backend=backend,
                    metrics=metrics,
                    parallel_trace=trace,
                )
                run["concurrency"] = config.max_limit
                extra = []
            elif name == "shared_mix":
                scenario = shared_mix_scenario(config.quick)
                trace: list[tuple[float, float]] = []
                run, phases = await _run_phases(
                    scenario=scenario,
                    scheduler_factory=factory,
                    backend=backend,
                    metrics=metrics,
                    seed=config.seed + scenario.seed,
                    prompt_salt="shared",
                    parallel_trace=trace,
                )
                run["name"] = "shared_mix"
                run["concurrency"] = config.max_limit
                run["phases"] = phases
                extra = []
                for phase in phases:
                    row = {
                        "name": f"shared_mix-{phase['name']}",
                        "policy_name": "server",
                        "concurrency": config.max_limit,
                        **phase,
                    }
                    extra.append(row)
            elif name == "agent_mix":
                run, extra = await _run_eval_agent_job(
                    concurrency=config.max_limit,
                    scheduler_factory=factory,
                    backend=backend,
                    metrics=metrics,
                    seed=config.seed + 91,
                    quick=config.quick,
                )
            else:
                job = open_jobs[name]
                job = ServerCapJob(
                    job.name,
                    config.max_limit,
                    job.scenario,
                    job.salt,
                    job.role,
                )
                run = await _run_eval_open_job(
                    job=job,
                    scheduler_factory=factory,
                    backend=backend,
                    metrics=metrics,
                    seed=config.seed + job.scenario.seed,
                )
                extra = []
        finally:
            await _close_backend(backend)
        rows.append(run)
        csv_rows.append(run)
        csv_rows.extend(extra)
    lines = [
        f"{'job':<22} {'client':>6} {'req/s':>8} {'p50':>8} {'p95':>8} "
        f"{'api50':>8} {'api95':>8} {'slots':>12} {'ok':>4}",
        "-" * 96,
    ]
    for row in rows:
        slots = row.get("server_parallel") or {}
        if not slots or slots.get("samples", 0) == 0:
            slot_text = "fixed"
        else:
            slot_text = f"{slots['initial']:g}->{slots['final']:g}"
        if not row.get("phases"):
            lines.append(
                f"{row['name']:<22} {row['concurrency']:>6} "
                f"{(row.get('throughput_rps') or 0):>8.2f} "
                f"{(row.get('latency_p50_ms') or 0):>8.0f} "
                f"{(row.get('latency_p95_ms') or 0):>8.0f} "
                f"{(row.get('api_p50_ms') or 0):>8.0f} "
                f"{(row.get('api_p95_ms') or 0):>8.0f} "
                f"{slot_text:>12} "
                f"{row.get('successes', 0):>4}"
            )
            check = row.get("output_check") or {}
            if check:
                lines.append(
                    f"{'':<22} short_outputs={check.get('short_outputs')} "
                    f"completion_p50={check.get('completion_tokens_p50')} "
                    f"requested={check.get('requested_max_tokens_min')}..{check.get('requested_max_tokens_max')}"
                )
            if row.get("quality_rate") is not None:
                lines.append(
                    f"{'':<22} correct={row.get('correct')}/{row.get('n_tasks')} "
                    f"incorrect={row.get('incorrect')}"
                )
        for phase in row.get("phases") or []:
            slots = phase.get("parallel") or {}
            if not slots or slots.get("samples", 0) == 0:
                slot_text = "fixed"
            else:
                slot_text = f"{slots['initial']:g}->{slots['final']:g}"
            check = phase.get("output_check") or {}
            lines.append(
                f"{row['name'] + '/' + phase['name']:<22} {row['concurrency']:>6} "
                f"{(phase.get('throughput_rps') or 0):>8.2f} "
                f"{(phase.get('latency_p50_ms') or 0):>8.0f} "
                f"{(phase.get('latency_p95_ms') or 0):>8.0f} "
                f"{(phase.get('api_p50_ms') or 0):>8.0f} "
                f"{(phase.get('api_p95_ms') or 0):>8.0f} "
                f"{slot_text:>12} "
                f"{phase.get('successes', 0):>4}"
            )
            overlap = phase.get("api_overlap_resident")
            before = phase.get("finished_before_resident")
            overlap_text = ""
            if overlap is not None:
                overlap_text = f" overlap_resident={overlap} finished_before_resident={before}"
            lines.append(
                f"{'':<22} failures={phase.get('failures')} "
                f"prompt_tokens_p50={phase.get('prompt_tokens_p50')} "
                f"short_outputs={check.get('short_outputs')} "
                f"completion_p50={check.get('completion_tokens_p50')}"
                f"{overlap_text}"
            )
        for task in row.get("tasks") or []:
            lines.append(
                f"{task['name']:<22} {task['concurrency']:>6} "
                f"{(task.get('throughput_rps') or 0):>8.2f} "
                f"{(task.get('latency_p50_ms') or 0):>8.0f} "
                f"{(task.get('latency_p95_ms') or 0):>8.0f} "
                f"{(task.get('api_p50_ms') or 0):>8.0f} "
                f"{(task.get('api_p95_ms') or 0):>8.0f} "
                f"{'task':>12} "
                f"{task.get('successes', 0):>4}"
            )
    report = {
        "kind": "server_eval",
        "backend_label": config.backend_label,
        "client_admission": "fifo_fixed",
        "client_concurrency": config.max_limit,
        "jobs": rows,
        "table": "\n".join(lines),
        "how_to_read": (
            "Client concurrency is fixed for the whole run. "
            "On the original server that concurrency is the slot count, and slots reads 'fixed'. "
            "On the adaptive server, slots is parallel_live at the start and end. "
            "Restart the adaptive server before every workload so the count starts at 1. "
            "p50 and p95 are total completion time, including client queue. "
            "agent task rows include the 1s tool delay in p50/p95 and exclude it from API time. "
            "short_outputs counts successes that stopped before the requested max_tokens."
        ),
    }
    out = config.out_dir
    out.mkdir(parents=True, exist_ok=True)
    (out / "comparison.json").write_text(
        json.dumps(report, indent=2, default=_jsonable),
        encoding="utf-8",
    )
    _write_csv(out / "summary.csv", {
        "scenarios": [{
            "name": row["name"],
            "expected_benefit": "comparison",
            "runs": [_csv_run(row)],
        } for row in csv_rows],
    })
    return report
