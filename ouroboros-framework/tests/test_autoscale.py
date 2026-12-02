"""The autoscaler's decision rules.

The probe itself talks to a live endpoint and is not unit-testable, so these
tests drive `recommend` with synthetic ProbeResults. What matters is that the
recommendation respects BOTH ceilings — cores (the GIL problem it exists to
solve) and the endpoint's measured saturation (the problem it must not create) —
and that an unmeasurable endpoint makes it conservative rather than reckless.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ouroboros.core.autoscale import (  # noqa: E402
    _MAX_SHARD_WIDTH,
    _RESOURCE_HEADROOM,
    _SHARD_RSS_GB,
    ProbeResult,
    available_memory_gb,
    recommend,
    saturation_point,
    usable_cores,
)

# The probe curve actually measured on this deployment's endpoint.
_MEASURED = [(8, 110), (32, 765), (96, 2372), (256, 7245), (512, 11520)]


def _measured_probes() -> list[ProbeResult]:
    return [
        ProbeResult(concurrency=c, ok=c, failed=0, median_latency_s=6.0,
                    per_stream_tps=a / c, aggregate_tps=a)
        for c, a in _MEASURED
    ]


def _probe(concurrency: int, aggregate: float, *, failed: int = 0) -> ProbeResult:
    return ProbeResult(
        concurrency=concurrency,
        ok=concurrency - failed,
        failed=failed,
        median_latency_s=20.0,
        per_stream_tps=aggregate / max(concurrency, 1),
        aggregate_tps=aggregate,
    )


# ── saturation detection ────────────────────────────────────────────────────
def test_saturation_is_the_last_level_that_still_scaled():
    """Throughput doubling then flattening: the knee is where it flattened."""
    probes = [_probe(2, 100), _probe(8, 400), _probe(24, 1200), _probe(48, 1250)]
    # 24 -> 48 gained only 1.04x, so 24 is the usable ceiling.
    assert saturation_point(probes) == 24


def test_ladder_topping_out_while_still_scaling_is_flagged_as_conservative():
    """The bug this caught in a live run: the top rung mistaken for the ceiling.

    Throughput was still climbing at the last probed level, so the budget is a
    floor on real capacity. The plan must still be usable, but it has to SAY it
    is under-provisioned rather than presenting itself as measured-optimal.
    """
    probes = [_probe(2, 85), _probe(8, 175), _probe(24, 824), _probe(48, 1403)]
    assert saturation_point(probes) == 48
    plan = recommend(cores=256, subtasks_per_task=3,
                     configured_parallel=128, probes=probes)
    assert any("still climbing" in r for r in plan.reasons)


def test_errors_end_the_scaling_search():
    """Any failure means we are already past what the endpoint tolerates."""
    probes = [_probe(2, 100), _probe(8, 400), _probe(24, 500, failed=3)]
    assert saturation_point(probes) == 8


def test_no_probes_means_no_measured_ceiling():
    assert saturation_point([]) is None


def test_first_level_failing_yields_no_usable_point():
    assert saturation_point([_probe(2, 10, failed=2)]) is None


# ── turning measurements into a plan ────────────────────────────────────────
def test_plan_scales_with_the_measured_budget_not_a_fraction_of_it():
    """A large measured ceiling must produce a correspondingly large plan.

    The regression: dividing the request budget by the full `subtasks_per_task`
    fan-out CAP treated every task as permanently at its ceiling, so a 512-request
    budget collapsed to a handful of concurrent tasks. The cap is a worst case, not
    a steady state. Given memory to work with, the plan must use the budget.
    """
    probes = [_probe(8, 200), _probe(32, 1000), _probe(96, 3587),
              _probe(256, 8500), _probe(512, 13196)]
    plan = recommend(cores=256, subtasks_per_task=3, configured_parallel=128,
                     probes=probes, available_gb=512.0)
    concurrent_tasks = plan.shards * plan.parallel_tasks
    assert concurrent_tasks >= 128, (
        f"a 512-request budget produced only {concurrent_tasks} concurrent tasks"
    )
    assert plan.shards > 1, "a large budget must use more than one process"


def test_plan_stays_within_a_small_measured_ceiling():
    """A genuinely small endpoint must not be over-provisioned."""
    probes = [_probe(8, 400), _probe(32, 420)]
    plan = recommend(cores=256, subtasks_per_task=3, configured_parallel=8, probes=probes)
    # 8 -> 32 gained only 1.05x, so 8 requests is the real ceiling.
    assert plan.saturation_concurrency == 8
    assert plan.shards * plan.parallel_tasks <= 8


def test_shards_are_capped_by_usable_cores():
    """More shards than cores cannot help: the point is owning another GIL.

    Memory is given generously so that CORES are provably the binding limit.
    """
    probes = [_probe(2, 100), _probe(8, 400), _probe(24, 1200), _probe(48, 3000)]
    plan = recommend(cores=4, subtasks_per_task=1, configured_parallel=8,
                     probes=probes, available_gb=512.0)
    assert plan.shards <= 4
    assert any("cores" in r for r in plan.reasons)


def test_shards_are_capped_by_the_hard_process_ceiling():
    """With cores, memory and budget all ample, the hard ceiling still binds."""
    probes = [_probe(2, 100), _probe(8, 400), _probe(24, 1200), _probe(48, 3000)]
    plan = recommend(cores=256, subtasks_per_task=1, configured_parallel=8,
                     probes=probes, max_shards=6, available_gb=512.0)
    assert plan.shards == 6
    assert any("hard ceiling" in r for r in plan.reasons)


def test_ladder_reaches_past_where_a_shared_gateway_saturates():
    """The measured failure: a ladder too short to find the real ceiling.

    This endpoint took 512 concurrent requests with zero failures and flat
    latency, so a ladder whose top rung is below that reports the rung instead of
    the endpoint. Guarding the constant keeps the earlier under-provisioning from
    quietly returning.
    """
    from ouroboros.core.autoscale import _PROBE_LEVELS

    assert max(_PROBE_LEVELS) >= 512, (
        "probe ladder cannot reach the measured capacity of this deployment"
    )
    assert list(_PROBE_LEVELS) == sorted(_PROBE_LEVELS), "ladder must ascend"


def test_unprobed_endpoint_falls_back_to_the_configured_parallelism():
    """An unmeasurable endpoint is a reason to be conservative, not to guess big.

    The fallback budget is what an operator already tuned for one process, so the
    plan redistributes that same load across processes rather than inventing more.
    """
    plan = recommend(cores=256, subtasks_per_task=3, configured_parallel=8, probes=[])
    assert plan.saturation_concurrency is None
    assert plan.shards * plan.parallel_tasks <= 8 * 3, (
        "unprobed plan exceeded the configured request budget"
    )
    assert any("could not be probed" in r for r in plan.reasons)


def test_tiny_budget_produces_one_shard_not_zero_width_shards():
    """Fewer shards is correct when the budget cannot fill more."""
    probes = [_probe(2, 100)]
    plan = recommend(cores=64, subtasks_per_task=3, configured_parallel=1, probes=probes)
    assert plan.shards == 1
    assert plan.parallel_tasks >= 1


def test_parallel_tasks_is_never_zero():
    """A zero-width shard would run nothing and hang the run."""
    probes = [_probe(2, 50)]
    for cores in (1, 8, 256):
        plan = recommend(cores=cores, subtasks_per_task=8,
                         configured_parallel=1, probes=probes)
        assert plan.parallel_tasks >= 1
        assert plan.shards >= 1


def test_single_shard_plan_says_so_explicitly():
    plan = recommend(cores=1, subtasks_per_task=1, configured_parallel=4, probes=[])
    assert plan.shards == 1
    assert any("one shard" in r for r in plan.reasons)


def test_explain_reports_the_shape_and_the_evidence():
    """The plan has to be auditable: what it chose AND what it measured."""
    probes = [_probe(2, 100), _probe(8, 400)]
    text = recommend(cores=32, subtasks_per_task=2,
                     configured_parallel=8, probes=probes).explain()
    assert "shards=" in text and "max_parallel_tasks=" in text
    assert "probe conc=" in text
    assert "in-flight" in text


def test_usable_cores_is_positive_and_bounded_by_the_machine():
    cores = usable_cores()
    assert cores >= 1
    import os
    assert cores <= (os.cpu_count() or 1)


def test_usable_cores_respects_a_cgroup_cpu_quota():
    """The host's core count is a mirage inside a container.

    Measured on this box: cpu_count and sched_getaffinity both say 256, while the
    CFS quota allows 8 cores. Planning against 256 drove the load average to 43 on
    an 8-core budget. If a quota is present, the answer must honour it.
    """
    quota_cores = None
    try:
        quota_s, period_s = Path("/sys/fs/cgroup/cpu.max").read_text().split()
        if quota_s != "max":
            quota_cores = max(1, int(float(quota_s) / float(period_s)))
    except (OSError, ValueError):
        try:
            quota = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us").read_text().strip())
            period = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us").read_text().strip())
            if quota > 0 and period > 0:
                quota_cores = max(1, int(quota / period))
        except (OSError, ValueError):
            pass

    if quota_cores is None:
        pytest.skip("no cgroup CPU quota on this platform")
    assert usable_cores() <= quota_cores, (
        f"reported {usable_cores()} cores against a {quota_cores}-core quota"
    )


def test_available_memory_respects_a_cgroup_memory_limit():
    """Same mirage for memory: the host had 2TB free, the container cap was 32GB.

    64 shards x ~4.1GB is ~262GB — under the host's free memory, and 8x the
    container's ceiling, which is why the OOM killer took the box down.
    """
    limit_gb = None
    for limit_path in ("/sys/fs/cgroup/memory.max",
                       "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        try:
            raw = Path(limit_path).read_text().strip()
            if raw in ("max", ""):
                continue
            value = int(raw)
            if 0 < value < 2 ** 62:
                limit_gb = value / (1024 ** 3)
                break
        except (OSError, ValueError):
            continue

    if limit_gb is None:
        pytest.skip("no cgroup memory limit on this platform")
    available = available_memory_gb()
    assert available is not None
    assert available <= limit_gb, (
        f"reported {available:.0f}GB available against a {limit_gb:.0f}GB cap"
    )


def test_plan_fits_the_container_not_the_host():
    """End to end on the REAL box: the plan must fit what the cgroup allows."""
    cores, available = usable_cores(), available_memory_gb()
    if available is None:
        pytest.skip("cannot read available memory")
    plan = recommend(cores=cores, subtasks_per_task=3, configured_parallel=128,
                     probes=_measured_probes(), available_gb=available)
    assert plan.projected_gb <= available * _RESOURCE_HEADROOM + _SHARD_RSS_GB
    assert plan.shards <= max(1, int(cores * _RESOURCE_HEADROOM)) or plan.shards == 1
    assert plan.parallel_tasks <= _MAX_SHARD_WIDTH


# ── resource limits: the regression that took the dev box down twice ─────────
def test_memory_caps_the_shard_count_even_when_cores_and_budget_allow_more():
    """THE incident: 64 shards x ~4.1GB exhausted a 256-core box's memory.

    Cores (256) and the request budget (512) would both permit many shards; only
    memory must not. A plan that ignores it is the bug, so this pins the shape at
    a realistic small amount of free memory.
    """
    plan = recommend(cores=256, subtasks_per_task=3, configured_parallel=128,
                     probes=_measured_probes(), available_gb=31.0)
    assert plan.shards <= 6, f"planned {plan.shards} shards into 31GB"
    assert plan.projected_gb <= 31.0 * _RESOURCE_HEADROOM + _SHARD_RSS_GB
    assert any("MEMORY" in r for r in plan.reasons)


def test_plan_never_claims_the_whole_machine():
    """80% headroom on BOTH cores and memory, so the box stays usable."""
    for available in (16.0, 64.0, 256.0, 2048.0):
        plan = recommend(cores=256, subtasks_per_task=3, configured_parallel=128,
                         probes=_measured_probes(), available_gb=available)
        assert plan.projected_gb <= available * _RESOURCE_HEADROOM + _SHARD_RSS_GB, (
            f"projected {plan.projected_gb}GB of {available}GB available"
        )
        assert plan.shards <= int(256 * _RESOURCE_HEADROOM), (
            f"planned {plan.shards} shards on 256 cores"
        )


def test_unknown_memory_falls_back_to_a_single_shard():
    """Unmeasurable memory must mean timid, not 'assume plenty'."""
    plan = recommend(cores=256, subtasks_per_task=3, configured_parallel=128,
                     probes=_measured_probes(), available_gb=None)
    assert plan.shards == 1
    assert any("could not be determined" in r for r in plan.reasons)


def test_per_shard_width_is_capped_so_sharding_does_not_recreate_the_gil_wall():
    """A 5-shard plan once got width 59, i.e. the same saturated single process.

    Splitting the budget by shard count alone lets a memory-constrained plan hand
    each surviving process a huge width, which is the very condition (128-wide
    process at 5.2 tok/s) that sharding was built to escape.
    """
    plan = recommend(cores=256, subtasks_per_task=3, configured_parallel=128,
                     probes=_measured_probes(), available_gb=31.0)
    assert plan.parallel_tasks <= _MAX_SHARD_WIDTH, (
        f"one shard was given {plan.parallel_tasks} concurrent tasks"
    )
    assert any("GIL-bound" in r for r in plan.reasons)


def test_tiny_memory_still_yields_a_runnable_plan():
    """Less memory than one shard needs must degrade to 1, not to 0."""
    plan = recommend(cores=8, subtasks_per_task=3, configured_parallel=8,
                     probes=_measured_probes(), available_gb=0.5)
    assert plan.shards == 1
    assert plan.parallel_tasks >= 1


def test_available_memory_is_measured_and_plausible():
    """The reading must be a real number below the machine's total."""
    available = available_memory_gb()
    if available is None:
        pytest.skip("no /proc/meminfo on this platform")
    assert available > 0
    total = int(
        [l for l in Path("/proc/meminfo").read_text().splitlines()
         if l.startswith("MemTotal:")][0].split()[1]
    ) / (1024 ** 2)
    assert available <= total, "available memory exceeded total"


def test_memory_honours_a_cgroup_limit_over_the_host_total():
    """In a container the cgroup limit is the real ceiling, not the host's RAM.

    Measured on this box: the host shows ~2TB and MemAvailable ~1.28TB, while the
    container's memory.limit_in_bytes is 32GB. Planning against the host figure
    would overcommit by ~40x and get the run OOM-killed.
    """
    v1_limit = Path("/sys/fs/cgroup/memory/memory.limit_in_bytes")
    v2_limit = Path("/sys/fs/cgroup/memory.max")
    limit_bytes = None
    for path in (v2_limit, v1_limit):
        try:
            raw = path.read_text().strip()
        except OSError:
            continue
        if raw in ("max", ""):
            continue
        value = int(raw)
        if 0 < value < 2 ** 62:
            limit_bytes = value
            break
    if limit_bytes is None:
        pytest.skip("not running under a cgroup memory limit")

    available = available_memory_gb()
    assert available is not None
    assert available <= limit_bytes / (1024 ** 3) + 1, (
        f"reported {available:.0f}GB available above the "
        f"{limit_bytes / (1024 ** 3):.0f}GB cgroup limit"
    )


def test_cores_honour_a_cfs_quota_over_visible_host_cores():
    """A CPU quota is the real budget; visible host cores are not.

    Measured here: affinity reports 256 cores while the CFS quota is 8. Planning
    against 256 drove the load average to 43 on an 8-core budget.
    """
    quota_cores = None
    try:
        raw = Path("/sys/fs/cgroup/cpu.max").read_text().split()
        if len(raw) == 2 and raw[0] != "max":
            quota_cores = int(raw[0]) / int(raw[1])
    except (OSError, ValueError):
        pass
    if quota_cores is None:
        try:
            quota = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us").read_text().strip())
            period = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us").read_text().strip())
            if quota > 0 and period > 0:
                quota_cores = quota / period
        except (OSError, ValueError):
            pass
    if quota_cores is None:
        pytest.skip("not running under a CFS CPU quota")

    assert usable_cores() <= max(1, int(quota_cores)), (
        f"usable_cores() reported {usable_cores()} above the "
        f"{quota_cores:.0f}-core quota"
    )


def test_plan_fits_inside_this_actual_container():
    """End-to-end guard: whatever this box is, the plan must fit inside it.

    This is the test that would have caught the incident: it asserts the shape
    against the machine's REAL limits rather than against a scenario.
    """
    available = available_memory_gb()
    if available is None:
        pytest.skip("cannot determine available memory")
    plan = recommend(cores=usable_cores(), subtasks_per_task=3,
                     configured_parallel=128, probes=_measured_probes(),
                     available_gb=available)
    assert plan.projected_gb <= available * _RESOURCE_HEADROOM + _SHARD_RSS_GB, (
        f"plan projects {plan.projected_gb:.0f}GB into {available:.0f}GB available"
    )
    assert plan.shards <= max(1, int(usable_cores() * _RESOURCE_HEADROOM)), (
        f"plan uses {plan.shards} shards on {usable_cores()} usable cores"
    )
