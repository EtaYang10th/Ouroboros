"""Cross-process correctness of sharded eval runs.

The dangerous part of sharding is not the task split, it is the state that used
to be safe only because there was one process. Two things are load-bearing and
both are tested here with REAL processes, since a single-process test passes
whether or not the locking works:

  * the completed-task counter must total the work of every shard, and each
    multiple of a sweep interval must be claimed by exactly ONE shard. One of
    those sweeps bulk-deletes assets, so a duplicated claim is destructive.
  * per-shard metrics CSVs must merge without losing rows.
"""

from __future__ import annotations

import csv
import multiprocessing as mp
import sys
from collections import Counter
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ouroboros.core import sharding  # noqa: E402
from ouroboros.core.store_file import read_json  # noqa: E402


# ── shard identity / slicing ────────────────────────────────────────────────
def test_unsharded_identity_is_a_no_op():
    """count == 1 must behave exactly like the pre-sharding harness."""
    shard = sharding.ShardIdentity()
    assert not shard.enabled
    assert shard.suffix == ""
    items = list(range(10))
    assert sharding.select_shard(items, shard) == items
    base = Path("/tmp/results/eval.csv")
    assert sharding.shard_csv_path(base, shard) == base


def test_shards_partition_the_task_list_exactly():
    """Every item in exactly one shard: no duplicate work, no dropped task."""
    items = [f"item{i}" for i in range(97)]  # deliberately not divisible
    count = 4
    slices = [
        sharding.select_shard(items, sharding.ShardIdentity(index=i, count=count))
        for i in range(count)
    ]
    seen = Counter(x for s in slices for x in s)
    assert set(seen) == set(items), "a task was dropped or invented"
    assert set(seen.values()) == {1}, "a task was assigned to more than one shard"
    # Stride, not blocks: sizes differ by at most one even when uneven.
    assert max(len(s) for s in slices) - min(len(s) for s in slices) <= 1


def test_shard_identity_round_trips_through_the_environment(monkeypatch):
    """The parent hands identity to children via env; it must survive intact."""
    original = sharding.ShardIdentity(index=2, count=5, run_id="abc123")
    for key, value in original.env().items():
        monkeypatch.setenv(key, value)
    assert sharding.ShardIdentity.from_env() == original


def test_out_of_range_env_shard_index_is_clamped(monkeypatch):
    """A bad env pair must not silently produce an empty or aliased stride."""
    monkeypatch.setenv(sharding.ENV_SHARD_COUNT, "4")
    monkeypatch.setenv(sharding.ENV_SHARD_INDEX, "9")
    assert sharding.ShardIdentity.from_env().index == 3


# ── the completed counter: the destructive-bug guard ─────────────────────────
def _child_bump(path: str, n: int, intervals: dict, out) -> None:
    """Bump the shared counter n times, reporting every sweep this shard claimed."""
    claims = []
    for _ in range(n):
        result = sharding.bump_completed(Path(path), intervals)
        for kind in sorted(result.claimed):
            claims.append((kind, result.count))
    out.extend(claims)


def test_counter_totals_across_processes_and_claims_are_exclusive(tmp_path):
    """4 processes x 25 bumps = 100, and each interval multiple fires ONCE.

    Without the cross-process read-increment-write, each child kept a private
    tally: the file ended at 25 instead of 100, and every child independently
    hit `% 10 == 0` at its own 10th task, so the sweep ran 4x per multiple.
    """
    path = tmp_path / "sweep_state.json"
    intervals = {"governance": 10, "bucket": 25}
    procs_count, per_proc = 4, 25

    ctx = mp.get_context("spawn")
    with ctx.Manager() as manager:
        buckets = [manager.list() for _ in range(procs_count)]
        procs = [
            ctx.Process(target=_child_bump,
                        args=(str(path), per_proc, intervals, buckets[i]))
            for i in range(procs_count)
        ]
        for p in procs:
            p.start()
        for p in procs:
            p.join(timeout=120)
            assert p.exitcode == 0, f"child failed with exit code {p.exitcode}"
        claims = [tuple(c) for b in buckets for c in b]

    total = procs_count * per_proc
    assert sharding.load_completed_count(path) == total, (
        "the persisted counter lost increments: shards are not sharing it"
    )

    governance = sorted(count for kind, count in claims if kind == "governance")
    bucket = sorted(count for kind, count in claims if kind == "bucket")
    assert governance == [10, 20, 30, 40, 50, 60, 70, 80, 90, 100], (
        f"governance claims were duplicated or missed: {governance}"
    )
    assert bucket == [25, 50, 75, 100], (
        f"bucket sweep (a BULK DELETE) was claimed more than once: {bucket}"
    )


def test_counter_continues_from_an_existing_value(tmp_path):
    """The counter accumulates across runs, so a resume must not restart it."""
    path = tmp_path / "sweep_state.json"
    path.write_text('{"completed_count": 2528}')
    result = sharding.bump_completed(path, {"governance": 50})
    assert result.count == 2529
    assert not result.any, "2529 is not a multiple of 50; nothing should fire"
    assert read_json(path)["completed_count"] == 2529


def test_frozen_sweep_is_skipped_but_still_counted(tmp_path):
    """A config-frozen sweep must not fire, yet the task still counts.

    Counting it matters: the cadence is shared with the other sweeps, so
    swallowing the increment would slide governance off its interval too.
    """
    path = tmp_path / "sweep_state.json"
    intervals = {"merge": 2, "governance": 2}
    sharding.bump_completed(path, intervals, skip=("merge",))
    result = sharding.bump_completed(path, intervals, skip=("merge",))
    assert result.count == 2
    assert "governance" in result
    assert "merge" not in result


def test_unknown_sweep_kind_is_ignored_not_fired(tmp_path):
    """A typo'd key must never be treated as a real sweep."""
    path = tmp_path / "sweep_state.json"
    result = sharding.bump_completed(path, {"govrenance": 1})
    assert result.count == 1
    assert not result.any


def test_unreadable_counter_file_does_not_raise(tmp_path):
    """A corrupt counter delays a sweep; it must not fail the task."""
    path = tmp_path / "sweep_state.json"
    path.write_text("{ this is not json")
    assert sharding.load_completed_count(path) == 0
    result = sharding.bump_completed(path, {"governance": 1})
    assert result.count == 1


# ── metrics CSV merge ───────────────────────────────────────────────────────
def _write_shard_csv(path: Path, rows: list[dict], header: list[str]) -> None:
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=header)
        writer.writeheader()
        writer.writerows(rows)


def test_merge_shard_csvs_keeps_every_row_and_one_header(tmp_path):
    """The overwrite bug: shards must not lose each other's rows."""
    base = tmp_path / "eval.csv"
    header = ["item_id", "success", "tokens"]
    for index in range(3):
        _write_shard_csv(
            base.with_name(f"eval.shard{index}.csv"),
            [{"item_id": f"i{index}_{r}", "success": "True", "tokens": "100"}
             for r in range(4)],
            header,
        )

    merged = sharding.merge_shard_csvs(base, 3)
    assert merged == base
    rows = list(csv.DictReader(base.open()))
    assert len(rows) == 12, "merge dropped rows"
    assert {r["item_id"] for r in rows} == {
        f"i{i}_{r}" for i in range(3) for r in range(4)
    }
    # Header must appear exactly once, not once per part.
    assert base.read_text().count("item_id,success,tokens") == 1
    # Parts are provenance and are kept by default.
    assert base.with_name("eval.shard0.csv").is_file()


def test_merge_tolerates_a_shard_that_produced_nothing(tmp_path):
    """A crashed shard must not block the surviving shards' rows."""
    base = tmp_path / "eval.csv"
    header = ["item_id", "success"]
    _write_shard_csv(base.with_name("eval.shard0.csv"),
                     [{"item_id": "a", "success": "True"}], header)
    # shard1 never wrote a file at all.
    merged = sharding.merge_shard_csvs(base, 2)
    assert merged == base
    assert len(list(csv.DictReader(base.open()))) == 1


def test_merge_returns_none_when_no_shard_wrote(tmp_path):
    assert sharding.merge_shard_csvs(tmp_path / "eval.csv", 4) is None


def test_shard_csv_paths_are_distinct_per_shard():
    base = Path("/tmp/results/lifelong/eval.csv")
    paths = {
        sharding.shard_csv_path(base, sharding.ShardIdentity(index=i, count=3))
        for i in range(3)
    }
    assert len(paths) == 3, "two shards would write the same CSV"
    assert all(p.name.startswith("eval.shard") for p in paths)
