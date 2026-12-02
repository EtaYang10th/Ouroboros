import pytest

from patch.skills_patch import resource_guard
from patch.skills_patch.resource_guard import MemorySample, read_memory


def test_cached_files_do_not_trigger_working_set_stop():
    sample = MemorySample(80, 100, 85, 40, 3, 0)
    assert sample.working_set_bytes == 40
    assert sample.stop_reason(0) == ""


@pytest.mark.parametrize("sample,reason", [
    (MemorySample(80, 100, 80, 5, 60, 0), "noncache_memory_pressure"),
    (MemorySample(90, 100, 90, 60, 3, 0), "total_memory_pressure"),
    (MemorySample(20, 100, 20, 5, 3, 1), "oom_or_allocation_failure"),
])
def test_memory_stop_conditions(sample, reason):
    assert sample.stop_reason(0) == reason


def test_observed_active_file_cache_does_not_stop_run():
    sample = MemorySample(
        205179662336, 274877906944, 206777597952, 11651874816, 1591828480, 0,
        cache_bytes=177036828672, active_file_bytes=165383897088,
        mapped_file_bytes=1909383168, writeback_bytes=8110080,
        kernel_bytes=26543345664,
    )
    assert sample.working_set_bytes * 100 >= sample.limit_bytes * 70
    assert sample.pressure_bytes == 30060326912
    assert sample.stop_reason(0) == ""


@pytest.mark.parametrize("excluded", [
    {"shmem_bytes": 60}, {"mapped_file_bytes": 60}, {"dirty_bytes": 60},
    {"writeback_bytes": 60}, {"unevictable_bytes": 60},
])
def test_nonclean_cache_remains_in_pressure_estimate(excluded):
    sample = MemorySample(80, 100, 80, 5, 3, 0, cache_bytes=60, **excluded)
    assert sample.clean_file_cache_bytes == 0
    assert sample.stop_reason(0) == "noncache_memory_pressure"


def test_overlapping_cache_exclusions_do_not_reduce_pressure():
    sample = MemorySample(
        80, 100, 80, 5, 3, 0, cache_bytes=60, shmem_bytes=30,
        mapped_file_bytes=30, dirty_bytes=30,
    )
    assert sample.clean_file_cache_bytes == 0
    assert sample.pressure_bytes == 80


def test_total_memory_emergency_guard_still_applies_to_clean_cache():
    sample = MemorySample(90, 100, 90, 5, 3, 0, cache_bytes=80, active_file_bytes=75)
    assert sample.pressure_bytes == 10
    assert sample.stop_reason(0) == "total_memory_pressure"
    assert sample.stop_reason(0, total_stop_percent=98) == ""


def test_total_memory_guard_uses_configured_threshold():
    sample = MemorySample(98, 100, 98, 5, 3, 0, cache_bytes=80)
    assert sample.stop_reason(0, total_stop_percent=98) == "total_memory_pressure"


def test_preexisting_allocation_failures_are_not_a_new_failure():
    sample = MemorySample(80, 100, 80, 5, 3, 2, cache_bytes=60)
    assert sample.stop_reason(2) == ""
    assert sample.stop_reason(1) == "oom_or_allocation_failure"


def test_v1_uses_hierarchical_inactive_file(tmp_path):
    root = tmp_path / "memory"
    root.mkdir()
    for name, value in {
        "memory.limit_in_bytes": "1000",
        "memory.usage_in_bytes": "800",
        "memory.max_usage_in_bytes": "850",
        "memory.failcnt": "2",
        "memory.kmem.usage_in_bytes": "150",
        "memory.stat": (
            "inactive_file 100\ntotal_inactive_file 400\nrss 20\ntotal_rss 50\n"
            "cache 100\ntotal_cache 600\nactive_file 0\ntotal_active_file 200\n"
            "total_shmem 20\ntotal_mapped_file 30\ntotal_dirty 40\n"
            "total_writeback 10\ntotal_unevictable 5\n"
        ),
    }.items():
        (root / name).write_text(value)
    sample = read_memory(tmp_path)
    assert sample.working_set_bytes == 400
    assert sample.rss_bytes == 50
    assert sample.failures == 2
    assert sample.cache_bytes == 600
    assert sample.active_file_bytes == 200
    assert sample.clean_file_cache_bytes == 495
    assert sample.pressure_bytes == 305
    assert sample.kernel_bytes == 150
    assert sample.psi_scope == "unavailable"
    assert sample.stop_reason(2) == ""


def test_v2_detects_allocation_failure_without_oom_kill(tmp_path):
    for name, value in {
        "memory.max": "1000",
        "memory.current": "800",
        "memory.stat": "inactive_file 400\nanon 50\n",
        "memory.events": "low 0\nhigh 2\nmax 1\noom 0\noom_kill 0\n",
    }.items():
        (tmp_path / name).write_text(value)
    sample = read_memory(tmp_path)
    assert sample.working_set_bytes == 400
    assert sample.peak_bytes == 800
    assert sample.stop_reason(0) == "oom_or_allocation_failure"


def test_v2_cache_accounting_and_cgroup_scoped_psi(tmp_path):
    for name, value in {
        "memory.max": "1000",
        "memory.current": "800",
        "memory.stat": (
            "inactive_file 50\nactive_file 550\nanon 50\nfile 600\nkernel 150\n"
            "shmem 20\nfile_mapped 30\nfile_dirty 40\nfile_writeback 10\nunevictable 5\n"
        ),
        "memory.events": "max 0\noom 0\noom_kill 0\n",
        "memory.pressure": "some avg10=1.25 avg60=0.00 avg300=0.00 total=10\nfull avg10=0.25 avg60=0.00 avg300=0.00 total=1\n",
    }.items():
        (tmp_path / name).write_text(value)
    sample = read_memory(tmp_path)
    assert sample.working_set_bytes == 750
    assert sample.clean_file_cache_bytes == 495
    assert sample.pressure_bytes == 305
    assert sample.kernel_bytes == 150
    assert sample.stop_reason(0) == ""
    assert sample.psi_scope == "cgroup"
    assert sample.psi_some_avg10 == 1.25
    assert sample.psi_full_avg10 == 0.25


def test_shell_output_uses_shared_stop_reason(monkeypatch, capsys):
    sample = MemorySample(80, 100, 80, 5, 3, 2, cache_bytes=60)
    monkeypatch.setattr(resource_guard, "read_memory", lambda: sample)
    monkeypatch.setattr("sys.argv", ["resource_guard.py", "--shell", "--baseline-failures", "2"])
    resource_guard.main()
    output = dict(line.split("=", 1) for line in capsys.readouterr().out.splitlines())
    assert output["STOP_REASON"] == ""
    assert output["PRESSURE_BYTES"] == "20"
    assert output["WORKING_BYTES"] == "75"
    assert output["PSI_SCOPE"] == "unavailable"


def test_shell_output_accepts_total_stop_override(monkeypatch, capsys):
    sample = MemorySample(90, 100, 90, 5, 3, 0, cache_bytes=80)
    monkeypatch.setattr(resource_guard, "read_memory", lambda: sample)
    monkeypatch.setattr("sys.argv", ["resource_guard.py", "--shell", "--total-stop-percent", "98"])
    resource_guard.main()
    output = dict(line.split("=", 1) for line in capsys.readouterr().out.splitlines())
    assert output["STOP_REASON"] == ""
