"""Cgroup memory accounting shared by the SkillsBench launcher and monitor."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class MemorySample:
    total_bytes: int
    limit_bytes: int
    peak_bytes: int
    inactive_file_bytes: int
    rss_bytes: int
    failures: int
    cache_bytes: int | None = None
    active_file_bytes: int = 0
    shmem_bytes: int = 0
    mapped_file_bytes: int = 0
    dirty_bytes: int = 0
    writeback_bytes: int = 0
    unevictable_bytes: int = 0
    kernel_bytes: int | None = None
    psi_some_avg10: float | None = None
    psi_full_avg10: float | None = None

    @property
    def working_set_bytes(self) -> int:
        # cAdvisor's diagnostic includes active file cache; it is not live RSS.
        return max(0, self.total_bytes - self.inactive_file_bytes)

    @property
    def clean_file_cache_bytes(self) -> int:
        cache = self.inactive_file_bytes if self.cache_bytes is None else self.cache_bytes
        # These categories can overlap. Subtracting all is intentionally conservative.
        exclusions = (self.shmem_bytes + self.mapped_file_bytes + self.dirty_bytes
                      + self.writeback_bytes + self.unevictable_bytes)
        return max(0, min(cache, self.total_bytes) - exclusions)

    @property
    def pressure_bytes(self) -> int:
        # Clean active file pages are also reclaimable; retained pages and kernel
        # allocations stay in this estimate. The total-memory guard remains separate.
        return max(0, self.total_bytes - self.clean_file_cache_bytes)

    @property
    def psi_scope(self) -> str:
        return "cgroup" if self.psi_some_avg10 is not None else "unavailable"

    def stop_reason(self, baseline_failures: int, total_stop_percent: int = 90) -> str:
        if self.failures > baseline_failures:
            return "oom_or_allocation_failure"
        if self.pressure_bytes * 100 >= self.limit_bytes * 70:
            return "noncache_memory_pressure"
        if self.total_bytes * 100 >= self.limit_bytes * total_stop_percent:
            return "total_memory_pressure"
        return ""


def _counters(path: Path) -> dict[str, int]:
    return {key: int(value) for key, value in
            (line.split() for line in path.read_text().splitlines())}


def _cgroup_psi(path: Path) -> tuple[float | None, float | None]:
    if not path.is_file():
        return None, None
    try:
        values = {}
        for line in path.read_text().splitlines():
            kind, *fields = line.split()
            values[kind] = float(dict(field.split("=", 1) for field in fields)["avg10"])
        return values.get("some"), values.get("full")
    except (OSError, ValueError, KeyError):
        return None, None


def read_memory(root: Path = Path("/sys/fs/cgroup")) -> MemorySample:
    v1 = root / "memory"
    if (v1 / "memory.limit_in_bytes").is_file():
        limit = int((v1 / "memory.limit_in_bytes").read_text())
        used = int((v1 / "memory.usage_in_bytes").read_text())
        stats = _counters(v1 / "memory.stat")
        def stat(key: str, default: int | None = 0) -> int | None:
            return stats.get(f"total_{key}", stats.get(key, default))

        inactive = stat("inactive_file")
        rss = stat("rss")
        cache = stat("cache", None)
        active = stat("active_file")
        shmem = stat("shmem")
        mapped = stat("mapped_file")
        dirty = stat("dirty")
        writeback = stat("writeback")
        unevictable = stat("unevictable")
        kernel_path = v1 / "memory.kmem.usage_in_bytes"
        kernel = int(kernel_path.read_text()) if kernel_path.is_file() else None
        failures = int((v1 / "memory.failcnt").read_text())
        peak_path = v1 / "memory.max_usage_in_bytes"
        psi_path = v1 / "memory.pressure"
    else:
        limit = int((root / "memory.max").read_text())
        used = int((root / "memory.current").read_text())
        stats = _counters(root / "memory.stat")
        inactive = stats.get("inactive_file", 0)
        rss = stats.get("anon", 0)
        cache = stats.get("file")
        active = stats.get("active_file", 0)
        shmem = stats.get("shmem", 0)
        mapped = stats.get("file_mapped", 0)
        dirty = stats.get("file_dirty", 0)
        writeback = stats.get("file_writeback", 0)
        unevictable = stats.get("unevictable", 0)
        kernel = stats.get("kernel")
        events = _counters(root / "memory.events")
        failures = sum(events.get(key, 0) for key in ("max", "oom", "oom_kill"))
        peak_path = root / "memory.peak"
        psi_path = root / "memory.pressure"
    if not 0 < limit < 2**62:
        raise ValueError("SkillsBench requires a finite cgroup memory limit")
    peak = int(peak_path.read_text()) if peak_path.is_file() else used
    psi_some, psi_full = _cgroup_psi(psi_path)
    return MemorySample(
        used, limit, peak, min(inactive, used), rss, failures,
        cache_bytes=cache, active_file_bytes=active, shmem_bytes=shmem,
        mapped_file_bytes=mapped, dirty_bytes=dirty, writeback_bytes=writeback,
        unevictable_bytes=unevictable, kernel_bytes=kernel,
        psi_some_avg10=psi_some, psi_full_avg10=psi_full,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shell", action="store_true")
    parser.add_argument("--baseline-failures", type=int, default=0)
    parser.add_argument("--total-stop-percent", type=int, default=90)
    args = parser.parse_args()
    if not 70 <= args.total_stop_percent <= 100:
        parser.error("--total-stop-percent must be between 70 and 100")
    sample = read_memory()
    if args.shell:
        for name, value in (
            ("USED_BYTES", sample.total_bytes),
            ("LIMIT_BYTES", sample.limit_bytes),
            ("WORKING_BYTES", sample.working_set_bytes),
            ("PRESSURE_BYTES", sample.pressure_bytes),
            ("INACTIVE_BYTES", sample.inactive_file_bytes),
            ("RSS_BYTES", sample.rss_bytes),
            ("CACHE_BYTES", sample.cache_bytes if sample.cache_bytes is not None else 0),
            ("CACHE_AVAILABLE", int(sample.cache_bytes is not None)),
            ("CLEAN_FILE_CACHE_BYTES", sample.clean_file_cache_bytes),
            ("ACTIVE_FILE_BYTES", sample.active_file_bytes),
            ("SHMEM_BYTES", sample.shmem_bytes),
            ("MAPPED_FILE_BYTES", sample.mapped_file_bytes),
            ("DIRTY_BYTES", sample.dirty_bytes),
            ("WRITEBACK_BYTES", sample.writeback_bytes),
            ("UNEVICTABLE_BYTES", sample.unevictable_bytes),
            ("KERNEL_BYTES", sample.kernel_bytes if sample.kernel_bytes is not None else 0),
            ("KERNEL_AVAILABLE", int(sample.kernel_bytes is not None)),
            ("PSI_SCOPE", sample.psi_scope),
            ("CGROUP_PSI_SOME_AVG10", sample.psi_some_avg10 if sample.psi_some_avg10 is not None else -1),
            ("CGROUP_PSI_FULL_AVG10", sample.psi_full_avg10 if sample.psi_full_avg10 is not None else -1),
            ("FAILURES", sample.failures),
            ("STOP_REASON", sample.stop_reason(args.baseline_failures, args.total_stop_percent)),
        ):
            print(f"{name}={value}")
    else:
        print(json.dumps({
            **asdict(sample), "working_set_bytes": sample.working_set_bytes,
            "clean_file_cache_bytes": sample.clean_file_cache_bytes,
            "pressure_bytes": sample.pressure_bytes, "psi_scope": sample.psi_scope,
            "stop_reason": sample.stop_reason(args.baseline_failures, args.total_stop_percent),
        }))


if __name__ == "__main__":
    main()
