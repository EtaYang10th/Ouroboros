"""Cross-process durability of the asset stores.

The existing asset-write tests (tests/test_asset_writes.py) all run in ONE
process and one event loop, so they pass regardless of whether a write is a
merge or a full-table overwrite. That blind spot is what let the lifelong
``run_bash`` seed tool get silently erased from registry.json. These tests spawn
REAL processes, which is the only way to reproduce it.
"""

from __future__ import annotations

import multiprocessing as mp
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ouroboros.core.store_file import (  # noqa: E402
    atomic_write_json,
    lock_path_for,
    merge_write_mapping,
    read_json,
)
from ouroboros.evolution.tool_registry import ToolEntry, ToolRegistry, ToolSource  # noqa: E402


def _entry(name: str) -> ToolEntry:
    return ToolEntry(
        id=f"seed_{name}",
        name=name,
        description=f"tool {name}",
        source=ToolSource.USER,
        provenance="base",
        code_path=f"/tmp/{name}.py",
    )


def _child_register(data_dir: str, names: list[str], barrier) -> None:
    """Load a registry (stale snapshot), wait for the sibling, then register."""
    reg = ToolRegistry(data_dir=data_dir)
    barrier.wait(timeout=30)  # guarantee both processes hold a pre-write view
    for name in names:
        reg.register(_entry(name))
    reg.flush()


def _read_names(data_dir: Path) -> set[str]:
    data = read_json(data_dir / "registry.json", default={})
    return {t["name"] for t in data.get("tools", []) if isinstance(t, dict)}


def test_concurrent_processes_do_not_overwrite_each_others_tools(tmp_path):
    """The regression that erased run_bash: two writers, both must survive."""
    data_dir = tmp_path / "tools"
    seed = ToolRegistry(data_dir=str(data_dir))
    seed.register(_entry("run_sql"))
    seed.flush()

    ctx = mp.get_context("spawn")
    barrier = ctx.Barrier(2)
    procs = [
        ctx.Process(target=_child_register, args=(str(data_dir), [f"p{i}_a", f"p{i}_b"], barrier))
        for i in range(2)
    ]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=60)
        assert p.exitcode == 0, f"child failed with exit code {p.exitcode}"

    names = _read_names(data_dir)
    # The pre-existing seed tool must not be collateral damage...
    assert "run_sql" in names, "concurrent write erased a pre-existing seed tool"
    # ...and neither writer may lose its registrations to the other.
    for expected in ("p0_a", "p0_b", "p1_a", "p1_b"):
        assert expected in names, f"{expected} was overwritten by the sibling process"


def test_seed_tool_survives_a_stale_writer():
    """Precise shape of the run_bash loss: a stale process writes after a seed."""
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        data_dir = Path(td) / "tools"
        # P1 boots and takes its in-memory snapshot (no run_bash yet).
        stale = ToolRegistry(data_dir=str(data_dir))
        stale.register(_entry("python_executor"))
        stale.flush()

        # P2 (SeedRegistrar) registers the patch seed tool.
        fresh = ToolRegistry(data_dir=str(data_dir))
        fresh.register(_entry("run_bash"))
        fresh.flush()

        # P1, still holding the stale snapshot, records usage and flushes. Before
        # the fix this rewrote the whole table and run_bash vanished.
        stale.record_usage("python_executor", True)
        stale.flush()

        assert "run_bash" in _read_names(data_dir), (
            "a stale writer erased the seed tool registered by another process"
        )


def test_unregister_is_explicit_and_survives_merge(tmp_path):
    """Deletion must still work — merge semantics must not make it a no-op."""
    data_dir = tmp_path / "tools"
    reg = ToolRegistry(data_dir=str(data_dir))
    reg.register(_entry("keep_me"))
    reg.register(_entry("drop_me"))
    reg.flush()
    assert reg.unregister("drop_me") is True
    reg.flush()

    names = _read_names(data_dir)
    assert "keep_me" in names
    assert "drop_me" not in names, "explicit unregister did not reach disk"


def test_refresh_from_disk_adopts_sibling_writes_without_losing_local(tmp_path):
    data_dir = tmp_path / "tools"
    a = ToolRegistry(data_dir=str(data_dir))
    b = ToolRegistry(data_dir=str(data_dir))

    b.register(_entry("from_sibling"))
    b.flush()
    a.register(_entry("from_local"))  # local, may still be buffered

    adopted = a.refresh_from_disk()
    assert adopted >= 1
    assert a.get("from_sibling") is not None, "did not adopt the sibling's tool"
    assert a.get("from_local") is not None, "refresh clobbered a local change"


def _read_field(data_dir: Path, name: str, field: str) -> int:
    data = read_json(data_dir / "registry.json", default={})
    for t in data.get("tools", []):
        if isinstance(t, dict) and t.get("name") == name:
            return int(t.get(field, 0))
    raise AssertionError(f"{name} missing from registry.json")


def _read_usage(data_dir: Path, name: str) -> int:
    return _read_field(data_dir, name, "usage_count")


def test_readonly_usage_never_reaches_disk_via_a_later_write(tmp_path):
    """A read-only run must not persist RAW USAGE counters.

    Suppressing only the count-triggered flush was not enough: the dirty mark
    stayed, so the NEXT unrelated write (registering any tool) persisted the
    counters anyway. A marker write is now such a "later write", so the
    suppression has to hold against it too.
    """
    data_dir = tmp_path / "tools"
    reg = ToolRegistry(data_dir=str(data_dir))
    reg.register(_entry("t1"))
    reg.flush()
    assert _read_usage(data_dir, "t1") == 0

    reg.set_usage_readonly(True)
    for _ in range(5):
        reg.record_usage("t1", True)
    reg.record_contribution("t1", "useful", frozen=True)
    assert reg.get("t1").usage_count == 5  # in-memory prior still accumulates

    # Any later legitimate write must not smuggle the counters out with it.
    reg.register(_entry("unrelated"))
    reg.flush()

    assert _read_usage(data_dir, "t1") == 0, "read-only run persisted usage counters"
    assert "unrelated" in _read_names(data_dir)


def test_readonly_still_persists_contribution_markers(tmp_path):
    """Frozen is "no evolution", NOT "byte-identical".

    The Judge's contribution markers are supervision evidence, so a frozen run
    records them (plus the frozen_* mirror) even though the raw usage counters
    beside them stay suppressed.
    """
    data_dir = tmp_path / "tools"
    reg = ToolRegistry(data_dir=str(data_dir))
    reg.register(_entry("t1"))
    reg.flush()

    reg.set_usage_readonly(True)
    reg.record_usage("t1", True)
    reg.record_contribution("t1", "useful", frozen=True)
    reg.record_contribution("t1", "harmful", frozen=True)
    reg.discard_pending_usage()  # what run_eval does at every task boundary
    reg.flush()

    assert _read_field(data_dir, "t1", "useful_count") == 1
    assert _read_field(data_dir, "t1", "frozen_useful_count") == 1
    assert _read_field(data_dir, "t1", "harmful_count") == 1
    assert _read_field(data_dir, "t1", "frozen_harmful_count") == 1
    assert _read_usage(data_dir, "t1") == 0, "marker write carried usage out with it"


def test_discard_pending_usage_keeps_marker_dirty_marks(tmp_path):
    """discard_pending_usage drops usage marks only, never marker marks."""
    data_dir = tmp_path / "tools"
    reg = ToolRegistry(data_dir=str(data_dir))
    reg.register(_entry("t1"))
    reg.flush()

    reg.record_usage("t1", True)
    reg.record_contribution("t1", "useful")
    reg.discard_pending_usage()
    reg.flush()

    assert _read_field(data_dir, "t1", "useful_count") == 1
    # Writes carry counter deltas, so the discarded usage stays discarded.
    assert _read_usage(data_dir, "t1") == 0


def test_discard_pending_usage_clears_the_dirty_marks_too(tmp_path):
    """Discarding the buffer must also drop the marks those counters created."""
    data_dir = tmp_path / "tools"
    reg = ToolRegistry(data_dir=str(data_dir))
    reg.register(_entry("t1"))
    reg.flush()

    reg.record_usage("t1", True)
    reg.discard_pending_usage()
    reg.flush()
    assert _read_usage(data_dir, "t1") == 0

    # A real metadata change is NOT usage-only and must still persist.
    reg.register(_entry("t2"))
    reg.record_usage("t2", True)
    reg.discard_pending_usage()
    reg.flush()
    assert "t2" in _read_names(data_dir)


def test_usage_still_persists_when_not_readonly(tmp_path):
    """The suppression must be conditional — a normal run still records."""
    data_dir = tmp_path / "tools"
    reg = ToolRegistry(data_dir=str(data_dir))
    reg.register(_entry("t1"))
    reg.record_usage("t1", True)
    reg.record_usage("t1", False)
    reg.flush()
    assert _read_usage(data_dir, "t1") == 2


def test_lock_file_lives_off_the_data_filesystem(tmp_path):
    """Lock files must not sit next to the data file.

    ``.sea/`` is on a network mount where flock returns ENOSYS, so the lock has
    to be derived into local-disk space instead.
    """
    target = tmp_path / "registry.json"
    lock = lock_path_for(target)
    assert lock.parent != target.parent
    assert lock.suffix == ".lock"
    # Same file reached via a different spelling maps to the same lock.
    assert lock_path_for(str(target)) == lock_path_for(tmp_path / "." / "registry.json")


def test_lock_path_normalises_symlinked_paths(tmp_path):
    """A symlinked route to the same data file must yield the SAME lock.

    ``.sea/`` is reachable through ``OURO_DATA_ROOT`` and lives on a network
    mount, so one symlink anywhere on the path used to give two writers two
    different locks — mutual exclusion silently gone, with flock still
    reporting success (so ``_warn_degraded`` never fires either).
    """
    real = tmp_path / "real"
    real.mkdir()
    (tmp_path / "link").symlink_to(real)

    # Before the data file exists (first write of a fresh .sea/)...
    assert lock_path_for(real / "registry.json") == lock_path_for(
        tmp_path / "link" / "registry.json"
    )
    # ...and after it exists.
    (real / "registry.json").write_text("{}")
    assert lock_path_for(real / "registry.json") == lock_path_for(
        tmp_path / "link" / "registry.json"
    )
    # Distinct files still get distinct locks.
    assert lock_path_for(real / "registry.json") != lock_path_for(real / "other.json")


def test_lock_path_is_stable_for_a_file_that_does_not_exist_yet(tmp_path):
    """Repeated calls agree even when nothing on the tail of the path exists."""
    missing = tmp_path / "no" / "such" / "dir" / "registry.json"
    assert len({lock_path_for(missing) for _ in range(5)}) == 1


def test_atomic_write_leaves_no_partial_file_and_no_temp_residue(tmp_path):
    target = tmp_path / "state.json"
    atomic_write_json(target, {"a": 1})
    assert read_json(target) == {"a": 1}
    atomic_write_json(target, {"a": 2, "b": [1, 2, 3]})
    assert read_json(target) == {"a": 2, "b": [1, 2, 3]}
    leftovers = [p.name for p in tmp_path.iterdir() if p.name.startswith(".state.json.")]
    assert leftovers == [], f"temp files left behind: {leftovers}"


def test_read_json_tolerates_corruption(tmp_path):
    target = tmp_path / "broken.json"
    target.write_text('{"tools": [')  # truncated mid-write
    assert read_json(target, default={"tools": []}) == {"tools": []}


def test_merge_write_mapping_preserves_untouched_records(tmp_path):
    target = tmp_path / "registry.json"
    atomic_write_json(target, {"tools": [{"name": "a", "v": 1}, {"name": "b", "v": 1}]})
    merge_write_mapping(
        target,
        upserts={"b": {"name": "b", "v": 2}, "c": {"name": "c", "v": 1}},
        deletions={"a"},
        container_key="tools",
        id_key="name",
    )
    data = read_json(target)
    got = {t["name"]: t["v"] for t in data["tools"]}
    assert got == {"b": 2, "c": 1}


def test_merge_write_mapping_keeps_sibling_top_level_keys(tmp_path):
    """Unrelated top-level keys in the document must not be dropped."""
    target = tmp_path / "registry.json"
    atomic_write_json(target, {"tools": [], "schema_version": 3})
    merge_write_mapping(
        target,
        upserts={"a": {"name": "a"}},
        container_key="tools",
        id_key="name",
    )
    data = read_json(target)
    assert data["schema_version"] == 3
    assert [t["name"] for t in data["tools"]] == ["a"]


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
