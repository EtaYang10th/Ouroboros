"""Pick a shard count and per-shard concurrency by measuring, not guessing.

The wrong shape is costly in three different directions, and all three have now
been hit for real on this deployment:

  * Too few shards leaves the harness GIL-bound. One process was pinned at 100%
    of one core out of 256, generating 5.2 tok/s per stream while the same
    endpoint served an outside client at 61 tok/s.
  * Too many in-flight REQUESTS overloads the endpoint. Probed directly: 512
    concurrent requests were served with zero failures, 1024 produced 377.
  * Too many PROCESSES kills the machine. This is the one that bit hardest: a
    64-shard plan took a dev box down twice. Two mistakes compounded there, and
    both are the reason this module measures instead of reading the obvious API:

      1. It sized memory on the ~0.09GB STARTUP footprint. The runtime figure,
         once a shard has loaded its dataset and has tasks in flight, is ~4.1GB —
         so 64 shards needed ~262GB, not ~6GB.
      2. It trusted the numbers the HOST advertises. Inside this container
         `os.cpu_count()` and `sched_getaffinity` both report 256 cores and
         `free` shows 2TB, while the cgroup allows 8 cores (cfs_quota 800000 /
         period 100000) and 32GB. Every visible number was ~30x too large, and
         nothing about exceeding them fails gracefully: the OOM killer takes the
         process group, and the CFS throttle makes the box unusable for whoever
         is sitting at it.

    So both `usable_cores` and `available_memory_gb` deliberately ignore what the
    host advertises whenever a cgroup states a smaller limit.

So the shape is bounded from several directions at once and the binding
constraint differs per endpoint, per box, and per moment (the box is shared):

    total in-flight requests = shards x max_parallel_tasks x max_parallel_subtasks
    total resident memory    = shards x per-shard RSS
    total cores in use       ~ shards

`probe_endpoint` measures where THIS endpoint stops scaling. `available_memory_gb`
and `usable_cores` measure what the box can actually spare RIGHT NOW, honouring a
cgroup limit when there is one. `recommend` takes the smallest of the resulting
caps, each computed against `_RESOURCE_HEADROOM` of what is FREE rather than of
what exists, so a run never claims the whole machine. `plan` is the one call a
caller needs.

The probe costs a small number of real completions (a few thousand tokens) and
about a minute. That is deliberately paid once per run rather than inferred from
a hardcoded table, because the same code has to serve a shared gateway endpoint,
a rate-limited vendor endpoint, and a local vLLM server, whose scaling curves
have nothing in common.
"""

from __future__ import annotations

import asyncio
import logging
import os
import statistics
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

# Prompt for the probe: short, deterministic in length, and never cached in a way
# that would flatter the measurement. Output is capped low so the probe is cheap
# and dominated by scheduling rather than by one long generation.
_PROBE_PROMPT = (
    "List the first 12 prime numbers, separated by commas. Then stop."
)
_PROBE_MAX_TOKENS = 96

# Concurrency levels the probe walks, stopping early once throughput stops
# improving so a small endpoint is never hammered with the top level.
#
# The ladder MUST reach past where a healthy endpoint saturates, or its own top
# rung gets mistaken for the ceiling. That is not hypothetical: a ladder ending at
# 48 reported "saturated at 48" on the seed-2.0-lite gateway and provisioned 1
# concurrent task per shard. Measured on that same endpoint afterwards:
#
#     conc   16    48    96   192   320   512
#     agg   416  1515  3587  6978  9668 13196 tok/s   (zero failures throughout)
#
# Latency was FLAT across the whole range (9.6s at 16, 5.8s at 512), i.e. it never
# saturated at all -- a shared gateway sized for many tenants behaves nothing like
# a single-tenant vLLM box. 1024 is therefore where the ladder stops asking, and
# it stops for a real reason (no gain, or errors) rather than for lack of rungs.
_PROBE_LEVELS: tuple[int, ...] = (8, 32, 96, 256, 512, 1024)

# Aggregate throughput must improve by at least this factor to justify the next
# level. Below it the endpoint is saturating and more concurrency only adds
# latency.
_SCALING_EPSILON = 1.25


@dataclass
class ProbeResult:
    """What one concurrency level actually delivered."""

    concurrency: int
    ok: int
    failed: int
    median_latency_s: float
    per_stream_tps: float
    aggregate_tps: float


@dataclass
class Plan:
    """The chosen run shape, with the evidence that produced it."""

    shards: int
    parallel_tasks: int
    subtasks_per_task: int
    cores: int
    saturation_concurrency: Optional[int] = None
    probes: list[ProbeResult] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)
    available_gb: Optional[float] = None
    projected_gb: float = 0.0

    @property
    def in_flight(self) -> int:
        return self.shards * self.parallel_tasks * self.subtasks_per_task

    def explain(self) -> str:
        lines = [
            f"autoscale plan: shards={self.shards} "
            f"max_parallel_tasks={self.parallel_tasks} "
            f"(x{self.subtasks_per_task} subtasks => ~{self.in_flight} in-flight requests)"
        ]
        if self.available_gb is not None:
            lines.append(
                f"  resources: ~{self.projected_gb:.0f}GB projected of "
                f"{self.available_gb:.0f}GB available, "
                f"{self.shards} of {self.cores} cores"
            )
        for p in self.probes:
            lines.append(
                f"  probe conc={p.concurrency:3d}: {p.per_stream_tps:6.1f} tok/s per stream, "
                f"{p.aggregate_tps:8.1f} tok/s aggregate, "
                f"median {p.median_latency_s:5.1f}s"
                + (f", {p.failed} failed" if p.failed else "")
            )
        for r in self.reasons:
            lines.append(f"  - {r}")
        return "\n".join(lines)


def usable_cores() -> int:
    """CPU cores this process may actually CONSUME, honouring a cgroup quota.

    Three different numbers exist on a containerised box and only the smallest is
    real. Measured here: `os.cpu_count()` and `sched_getaffinity` both report 256
    (the HOST's cores, visible but not ours), while `cpu.cfs_quota_us / period` is
    800000/100000 = 8 cores of actual CPU time. Planning against 256 is how a run
    drove the load average to 43 on an 8-core budget: the scheduler throttles us,
    everything queues, and the box becomes unusable for the person on it.

    The CFS quota therefore wins whenever it is set. Affinity is the fallback,
    since a taskset genuinely does restrict which cores we may touch.
    """
    quota_cores: Optional[float] = None

    # cgroup v2: "<quota> <period>", or "max <period>" when unlimited.
    try:
        raw = Path("/sys/fs/cgroup/cpu.max").read_text().split()
        if len(raw) == 2 and raw[0] != "max":
            quota_cores = int(raw[0]) / int(raw[1])
    except (OSError, ValueError, ZeroDivisionError):
        pass

    # cgroup v1: quota of -1 means unlimited.
    if quota_cores is None:
        try:
            quota = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us").read_text().strip())
            period = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us").read_text().strip())
            if quota > 0 and period > 0:
                quota_cores = quota / period
        except (OSError, ValueError, ZeroDivisionError):
            pass

    try:
        visible = len(os.sched_getaffinity(0))
    except AttributeError:
        visible = os.cpu_count() or 1

    if quota_cores is not None:
        return max(1, min(visible, int(quota_cores)))
    return max(1, visible)


def available_memory_gb() -> Optional[float]:
    """Memory actually AVAILABLE right now, in GB, or None if unknowable.

    `MemAvailable` rather than `MemTotal`: the box is shared, and a run must size
    itself against what is free, not against what exists. Under a cgroup memory
    limit (a container) the limit wins, since the kernel will OOM-kill us at that
    boundary regardless of what the host has spare.

    None means "could not determine", which callers must treat as a reason to
    stay conservative rather than to assume plenty.
    """
    host_available: Optional[float] = None
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                host_available = int(line.split()[1]) / (1024 ** 2)
                break
    except (OSError, ValueError, IndexError):
        pass

    # cgroup v2, then v1. A container's limit is the real ceiling.
    for limit_path, usage_path in (
        ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory.current"),
        ("/sys/fs/cgroup/memory/memory.limit_in_bytes",
         "/sys/fs/cgroup/memory/memory.usage_in_bytes"),
    ):
        try:
            raw = Path(limit_path).read_text().strip()
            if raw in ("max", ""):
                continue
            limit = int(raw)
            # A "limit" of ~2^63 means unlimited, expressed as a huge number.
            if limit <= 0 or limit >= 2 ** 62:
                continue
            used = int(Path(usage_path).read_text().strip())
            cgroup_available = max(0.0, (limit - used) / (1024 ** 3))
            return (cgroup_available if host_available is None
                    else min(host_available, cgroup_available))
        except (OSError, ValueError):
            continue

    return host_available


async def _one_call(model: str, api_key: str, api_base: str,
                    timeout: float) -> tuple[Optional[float], int, Optional[str]]:
    """Single probe completion -> (elapsed_s, completion_tokens, error)."""
    import litellm

    started = time.perf_counter()
    try:
        response = await litellm.acompletion(
            model=model,
            api_key=api_key,
            api_base=api_base,
            messages=[{"role": "user", "content": _PROBE_PROMPT}],
            max_tokens=_PROBE_MAX_TOKENS,
            timeout=timeout,
        )
    except Exception as e:  # noqa: BLE001
        return None, 0, f"{type(e).__name__}: {e}"[:200]
    elapsed = time.perf_counter() - started
    tokens = 0
    usage = getattr(response, "usage", None)
    if usage is not None:
        tokens = int(getattr(usage, "completion_tokens", 0) or 0)
    return elapsed, tokens, None


async def probe_endpoint(
    *,
    levels: tuple[int, ...] = _PROBE_LEVELS,
    timeout: float = 180.0,
) -> list[ProbeResult]:
    """Measure aggregate throughput at rising concurrency until it flattens.

    Resolves the model/key/base_url the SAME way the run will (through the
    settings singleton, after any patch overrides have been applied), so the
    probe measures the endpoint the run is about to use rather than a default.

    Returns [] when the endpoint cannot be probed at all; callers then fall back
    to the core-count heuristic instead of failing -- an unmeasurable endpoint is
    a reason to be conservative, not a reason to refuse to run.
    """
    from ouroboros.core.config import get_settings

    settings = get_settings()
    llm = settings.llm
    provider = (getattr(llm, "provider", "") or "").strip()
    model = (getattr(llm, "default_model", "") or "").strip()
    if not model:
        logger.warning("autoscale: no default_model configured; skipping probe.")
        return []
    # litellm wants provider-qualified names for non-OpenAI routes; the config's
    # provider field is already the resolved one (a patch may have rewritten it).
    qualified = f"{provider}/{model}" if provider and "/" not in model else model

    api_key = os.environ.get(getattr(llm, "api_key_env", "") or "", "")
    api_base = os.environ.get(getattr(llm, "base_url_env", "") or "", "")
    if not api_key:
        logger.warning("autoscale: no API key in the configured env var; skipping probe.")
        return []

    results: list[ProbeResult] = []
    for level in levels:
        started = time.perf_counter()
        calls = await asyncio.gather(
            *[_one_call(qualified, api_key, api_base, timeout) for _ in range(level)]
        )
        wall = max(time.perf_counter() - started, 1e-6)
        good = [(e, t) for e, t, err in calls if e is not None and t > 0]
        errors = [err for _, _, err in calls if err]
        if not good:
            logger.warning(
                f"autoscale: probe at concurrency {level} produced no usable "
                f"result ({errors[:1]}); stopping probe."
            )
            break
        latencies = [e for e, _ in good]
        tokens = sum(t for _, t in good)
        result = ProbeResult(
            concurrency=level,
            ok=len(good),
            failed=len(errors),
            median_latency_s=statistics.median(latencies),
            per_stream_tps=statistics.median([t / e for e, t in good]),
            aggregate_tps=tokens / wall,
        )
        results.append(result)
        logger.info(
            f"autoscale probe conc={level}: per-stream {result.per_stream_tps:.1f} tok/s, "
            f"aggregate {result.aggregate_tps:.1f} tok/s, "
            f"median {result.median_latency_s:.1f}s"
            + (f", {result.failed} failed" if result.failed else "")
        )

        # Any failure means we are already past what the endpoint tolerates.
        if result.failed:
            logger.info("autoscale: errors appeared; treating this level as the ceiling.")
            break
        # Stop once more concurrency stops buying throughput.
        if len(results) >= 2:
            gain = result.aggregate_tps / max(results[-2].aggregate_tps, 1e-6)
            if gain < _SCALING_EPSILON:
                logger.info(
                    f"autoscale: aggregate throughput gained only {gain:.2f}x from "
                    f"conc={results[-2].concurrency} to {level}; endpoint is saturating."
                )
                break
    return results


def saturation_point(probes: list[ProbeResult]) -> Optional[int]:
    """Highest probed concurrency that still scaled, i.e. the usable ceiling.

    'Scaled' means it beat the previous level's aggregate throughput by
    `_SCALING_EPSILON` and produced no errors. When even the first level errors
    there is no usable point and the caller should stay conservative.
    """
    if not probes:
        return None
    best = probes[0].concurrency if not probes[0].failed else None
    for previous, current in zip(probes, probes[1:]):
        if current.failed:
            break
        if current.aggregate_tps / max(previous.aggregate_tps, 1e-6) >= _SCALING_EPSILON:
            best = current.concurrency
        else:
            break
    return best


# Hard ceiling on shard count, on top of the cores/memory/budget limits below.
# Each shard is a full interpreter with its own dataset copy and Qdrant pool, so
# past some point the marginal process costs more than the GIL it buys.
_MAX_SHARDS = 64

# Fraction of the box a run may occupy. NOT a tuning knob -- a safety margin.
# Sizing a run at 100% of cores and memory took a 2TB / 256-core dev box down
# twice: 64 shards x ~4.1GB resident is ~262GB, and the OOM killer plus a load
# average equal to the core count makes the machine unusable for the person
# sitting at it. Everything below is sized against 80% of what is FREE, not of
# what exists, so a box already busy with someone else's work stays usable.
_RESOURCE_HEADROOM = 0.80

# Resident memory ONE shard needs, measured rather than assumed. Startup is only
# ~0.09GB (interpreter + patch + the embedding model, whose weights are ~80MB);
# the rest arrives once the dataset is loaded and tasks are in flight, and the
# observed steady state of a heavy shard was ~4.1GB RSS. Budgeting on the
# startup figure is exactly the mistake that overcommitted the box by ~45x, so
# this is the RUNTIME number and it is deliberately pessimistic.
_SHARD_RSS_GB = 4.5

# Concurrent tasks ONE shard may run. Sharding exists because a single process
# collapses under width (42 tok/s at 3 in-flight tasks vs 5.2 at 128), so a plan
# that hands one shard a large width has simply moved the bottleneck rather than
# removed it. 8 leaves headroom above the 4 that measured healthy end-to-end
# while staying far from where the collapse was observed.
_MAX_SHARD_WIDTH = 8


def recommend(
    *,
    cores: int,
    subtasks_per_task: int,
    configured_parallel: int,
    probes: Optional[list[ProbeResult]] = None,
    max_shards: int = _MAX_SHARDS,
    available_gb: Optional[float] = None,
    headroom: float = _RESOURCE_HEADROOM,
    shard_rss_gb: float = _SHARD_RSS_GB,
) -> Plan:
    """Turn measurements into a (shards, per-shard parallelism) pair.

    Shape of the reasoning:

    1. The request budget comes from the probe when we have one, else from the
       configured single-process value (which an operator already tuned) -- never
       from an invented constant.
    2. Shards are capped by THREE independent limits, and the smallest wins:
       cores (owning another GIL is the entire point, so more shards than cores
       cannot help), MEMORY (each shard is a full interpreter holding its own
       dataset; ignoring this took the dev box down twice), and the request
       budget. Cores and memory are both taken at `headroom` of what is FREE, so
       the run leaves the machine usable for whoever else is on it.
    3. Per-shard parallelism is the budget divided among the shards, floored at 1
       so a small budget produces fewer shards rather than zero-width ones.
    """
    reasons: list[str] = []
    probes = probes or []
    ceiling = saturation_point(probes)

    if ceiling is not None:
        request_budget = ceiling
        reasons.append(
            f"request budget {request_budget} from the endpoint probe "
            f"(highest concurrency that still scaled)"
        )
        if probes and ceiling == probes[-1].concurrency and not probes[-1].failed:
            # The ladder ran out before the endpoint did, so this budget is a
            # FLOOR on its real capacity. Worth saying out loud: the resulting
            # plan is deliberately under-provisioned, not measured-optimal.
            reasons.append(
                f"the probe ladder topped out at {ceiling} while throughput was "
                "still climbing, so the real ceiling is higher and this plan is "
                "conservative"
            )
    else:
        request_budget = max(1, configured_parallel) * max(1, subtasks_per_task)
        reasons.append(
            f"endpoint could not be probed; falling back to the configured "
            f"max_parallel_tasks ({configured_parallel}) x subtasks "
            f"({subtasks_per_task}) = {request_budget} in-flight requests"
        )

    # Requests -> tasks. `subtasks_per_task` is a per-task fan-out CAP, not a
    # steady-state multiplier: a task only reaches it while a plan layer happens
    # to hold that many independent subtasks, and most of a task's life is one
    # request at a time. Dividing by the full cap therefore under-provisions by
    # roughly that factor, which is how a 48-request budget once became 1
    # concurrent task per shard. Use the square root as the expected in-flight
    # width instead: it grows with the cap without pretending every task sits at
    # its ceiling. `in_flight` still reports the WORST case against the cap, so
    # the headroom being relied on stays visible.
    expected_width = max(1.0, float(max(1, subtasks_per_task)) ** 0.5)
    task_budget = max(1, int(request_budget / expected_width))

    # Leave the box usable: never plan against 100% of cores or memory.
    core_cap = max(1, int(cores * headroom))

    if available_gb is None:
        # Unknown memory is a reason to be timid, not to assume plenty. One shard
        # is the only count guaranteed not to be worse than the status quo.
        memory_cap = 1
        reasons.append(
            "available memory could not be determined; limiting to 1 shard "
            "rather than risking an overcommit"
        )
    else:
        memory_cap = max(1, int((available_gb * headroom) / max(shard_rss_gb, 0.1)))

    shards = max(1, min(max_shards, core_cap, memory_cap, task_budget))

    binding = min(max_shards, core_cap, memory_cap, task_budget)
    if binding == memory_cap and available_gb is not None:
        reasons.append(
            f"shards capped at {memory_cap} by MEMORY: {available_gb:.0f}GB available "
            f"x {headroom:.0%} headroom / {shard_rss_gb:.1f}GB per shard "
            "(measured runtime RSS, not startup)"
        )
    if binding == core_cap:
        reasons.append(
            f"shards capped at {core_cap} by cores ({cores} x {headroom:.0%} headroom)"
        )
    if binding == max_shards:
        reasons.append(
            f"shards capped at the {max_shards}-process hard ceiling"
        )

    # Per-shard width is ALSO capped, not just the shard count. Handing one
    # process 59 concurrent tasks recreates the exact GIL saturation sharding
    # exists to escape: the measured collapse from 42 tok/s to 5.2 tok/s happened
    # inside a single process at high width, and it is the width -- not the task
    # count -- that causes it. `_MAX_SHARD_WIDTH` is where a shard was still
    # healthy in the end-to-end test (4 tasks x 3 subtasks = 12 in-flight per
    # process gave 44.6 tok/s).
    unbounded = max(1, task_budget // shards)
    parallel = min(unbounded, _MAX_SHARD_WIDTH)
    if parallel < unbounded:
        reasons.append(
            f"per-shard width capped at {_MAX_SHARD_WIDTH} (budget allowed "
            f"{unbounded}): a wide single process is GIL-bound, which is the "
            "problem sharding exists to solve"
        )
    reasons.append(
        f"{task_budget} concurrent task(s) of budget split across {shards} shard(s) "
        f"=> max_parallel_tasks={parallel} each"
    )

    if shards == 1:
        reasons.append(
            "one shard: the budget does not justify a second process, so this "
            "behaves exactly as an unsharded run"
        )

    return Plan(
        shards=shards,
        parallel_tasks=parallel,
        subtasks_per_task=max(1, subtasks_per_task),
        cores=cores,
        saturation_concurrency=ceiling,
        probes=probes,
        reasons=reasons,
        available_gb=available_gb,
        projected_gb=shards * shard_rss_gb,
    )


async def plan(*, probe: bool = True, max_shards: int = _MAX_SHARDS) -> Plan:
    """Measure the endpoint (optionally) and return the recommended run shape.

    Reads `max_parallel_tasks` / `max_parallel_subtasks` from the live settings,
    so it must be called AFTER patch config overrides have been applied -- a
    patch that raises the parallelism is expressing something about its workload
    and the plan should respect it.
    """
    from ouroboros.core.config import get_settings

    runtime = get_settings().runtime
    probes = await probe_endpoint() if probe else []
    result = recommend(
        cores=usable_cores(),
        subtasks_per_task=int(getattr(runtime, "max_parallel_subtasks", 1) or 1),
        configured_parallel=int(getattr(runtime, "max_parallel_tasks", 1) or 1),
        probes=probes,
        max_shards=max_shards,
        available_gb=available_memory_gb(),
    )
    logger.info(result.explain())
    return result
