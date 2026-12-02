"""Tests for the AppWorld environment-server lease pool.

The pool exists because AppWorld can hold exactly one world per server process
(freezegun mocks the clock process-wide), while Ouroboros runs tasks concurrently
and executes each tool call in a fresh subprocess. Every test here guards a way
that arrangement can break, and each failure mode is silent rather than loud:

- two tasks on one server: both worlds corrupt, both scores meaningless
- a task that cannot find its own world: its second tool call resets its progress
- a dead task's slot never reclaimed: the run deadlocks with slots to spare
- a FINISHED task's slot never released: the same deadlock, without a single crash
- an unlockable pool: the first failure mode, at scale

No server is started: leases are files, so the whole thing is testable without
one. Ports are throwaway numbers.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

_FW = str(Path(__file__).resolve().parents[3])
if _FW not in sys.path:
    sys.path.insert(0, _FW)

from patch.appworld_patch import env_pool  # noqa: E402

_TOOL_PATH = (
    Path(_FW) / "patch" / "appworld_patch" / "base_SOP" / "tools" / "run_appworld_code.py"
)


@pytest.fixture()
def pool(tmp_path, monkeypatch):
    """A two-slot pool in tmp_path. Two is enough to test exhaustion."""
    monkeypatch.setenv(env_pool.SLOT_DIR_ENV, str(tmp_path / "slots"))
    monkeypatch.setenv(env_pool.PORTS_ENV, "19001 19002")
    return env_pool


@pytest.fixture()
def tool(pool):
    """The seed tool, loaded BY PATH exactly as the runtime's runner loads it.

    It reaches the pool through its own by-path import, so the two modules are
    distinct objects sharing state through the lease files ``pool`` points at —
    which is also the production arrangement (every call is a new subprocess).
    """
    spec = importlib.util.spec_from_file_location("appworld_tool_pool_test", _TOOL_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_a_task_keeps_the_slot_it_was_given(pool):
    """The lease IS the memory: a tool call re-reads it instead of re-claiming.

    Every call runs in a new subprocess, so if a second call did not find the
    first's lease it would initialize a fresh world and silently discard
    everything the agent had done.
    """
    first = pool.acquire("aaa111_1", "run1")
    assert first is not None

    assert pool.acquire("aaa111_1", "run1")["port"] == first["port"]
    assert pool.find_lease("aaa111_1", "run1")["port"] == first["port"]
    assert first["url"].endswith(str(first["port"]))


def test_two_tasks_never_share_a_server(pool):
    """One world per server process, so two live tasks must land on two ports."""
    a = pool.acquire("aaa111_1", "run1")
    b = pool.acquire("bbb222_1", "run1")

    assert a is not None and b is not None
    assert a["port"] != b["port"]


def test_a_full_pool_refuses_rather_than_overbooking(pool):
    """None is a legitimate answer and the tool reports it as "no environment".

    Handing out an already-leased server would corrupt two tasks at once, which
    is strictly worse than one task reporting that it could not run.
    """
    pool.acquire("aaa111_1", "run1")
    pool.acquire("bbb222_1", "run1")

    assert pool.acquire("ccc333_1", "run1") is None


def test_a_released_slot_is_reusable(pool):
    pool.acquire("aaa111_1", "run1")
    port = pool.acquire("bbb222_1", "run1")["port"]

    assert pool.release("bbb222_1", "run1") is True
    assert pool.find_lease("bbb222_1", "run1") is None
    assert pool.acquire("ccc333_1", "run1")["port"] == port


def test_release_is_idempotent(pool):
    """Called from a `finally`; a second call must not raise or mis-report."""
    pool.acquire("aaa111_1", "run1")

    assert pool.release("aaa111_1", "run1") is True
    assert pool.release("aaa111_1", "run1") is False
    assert pool.release("never-existed", "run1") is False


def test_two_runs_of_one_task_are_different_leases(pool):
    """A re-run must not attach to the previous run's world.

    Its state is whatever the earlier attempt left behind, so grading it would
    report the old run's work as the new one's.
    """
    a = pool.acquire("aaa111_1", "run1")
    b = pool.acquire("aaa111_1", "run2")

    assert a["port"] != b["port"]
    assert pool.find_lease("aaa111_1", "run2")["port"] == b["port"]


def test_a_dead_holders_slot_is_reclaimed_but_a_live_ones_is_not(pool, monkeypatch):
    """The condition is BOTH stale AND dead — a slow task must keep its world.

    An LLM turn plus API round trips can leave a live task quiet for minutes; if
    staleness alone were enough, its environment would be handed away mid-episode.
    """
    stale = pool.acquire("dead_1", "old")
    live = pool.acquire("alive_1", "old")
    assert pool.acquire("new_1", "now") is None, "pool must start full"

    # Age both leases past the staleness window...
    monkeypatch.setattr(pool, "_LEASE_STALE_S", -1.0)
    # ...but only one holder is gone.
    dead_pid = int(stale["pid"])
    monkeypatch.setattr(
        pool, "_pid_alive", lambda pid: int(pid) != dead_pid
    )

    claimed = pool.acquire("new_1", "now")
    assert claimed is not None, "a dead holder's slot must be reclaimable"
    assert claimed["port"] == stale["port"]
    assert pool.find_lease("alive_1", "old")["port"] == live["port"]


def test_a_free_slot_is_preferred_over_reclaiming(pool, monkeypatch):
    """Reclaiming is a last resort: it displaces a lease that MIGHT still matter."""
    stale = pool.acquire("dead_1", "old")
    monkeypatch.setattr(pool, "_LEASE_STALE_S", -1.0)
    monkeypatch.setattr(pool, "_pid_alive", lambda pid: False)

    claimed = pool.acquire("new_1", "now")

    assert claimed["port"] != stale["port"], "took a reclaimable slot over a free one"
    assert pool.find_lease("dead_1", "old") is not None


def test_a_half_written_lease_is_not_a_claim(pool):
    """An atomic write makes this unreachable in practice; treated as free anyway.

    Reading a truncated lease as a valid claim would strand the slot forever,
    while treating it as free costs nothing: /initialize resets the world.
    """
    pool.acquire("aaa111_1", "run1")
    victim = next(
        p for p in pool.pool_ports() if (pool.slot_dir() / f"slot_{p}.json").is_file()
    )
    (pool.slot_dir() / f"slot_{victim}.json").write_text("{not json", encoding="utf-8")

    assert pool.find_lease("aaa111_1", "run1") is None
    assert pool.acquire("bbb222_1", "run2")["port"] == victim


def test_a_lease_without_an_item_id_is_not_a_claim(pool):
    """Same reasoning, for a structurally valid but meaningless record."""
    pool.slot_dir().mkdir(parents=True, exist_ok=True)
    port = pool.pool_ports()[0]
    (pool.slot_dir() / f"slot_{port}.json").write_text(
        json.dumps({"port": port, "item_id": "", "pid": 1}), encoding="utf-8"
    )

    assert pool.acquire("aaa111_1", "run1")["port"] == port


def test_clearing_leases_is_scopeable_to_one_run(pool):
    """Run start drops a previous run's leases without touching a concurrent one."""
    pool.acquire("aaa111_1", "old_run")
    pool.acquire("bbb222_1", "new_run")

    assert pool.clear_leases("old_run") == 1
    assert pool.find_lease("aaa111_1", "old_run") is None
    assert pool.find_lease("bbb222_1", "new_run") is not None
    assert pool.clear_leases() == 1


def test_a_filesystem_without_flock_is_refused_loudly(pool, monkeypatch):
    """THE safety property. An unlockable pool double-books slots.

    Measured on this deployment: flock raises ENOSYS under the network mount and
    works under /tmp, which is why the default slot dir is local. Proceeding
    unlocked would let two subprocesses claim the last slot and quietly corrupt
    two tasks, so refusing is correct even though it fails the run.
    """
    def _enosys(*_args, **_kwargs):
        raise OSError(38, "Function not implemented")

    monkeypatch.setattr(env_pool.fcntl, "flock", _enosys)

    with pytest.raises(env_pool.PoolLockUnavailable, match="file locking"):
        pool.acquire("aaa111_1", "run1")
    # release() is called from the task boundary's `finally`, so it degrades
    # instead: raising there would fail the teardown of everything else too.
    assert pool.release("aaa111_1", "run1") is False


def test_ports_and_host_are_overridable(pool, monkeypatch):
    """So an operator can move the pool without editing the patch."""
    monkeypatch.setenv(env_pool.PORTS_ENV, "20001,20002 20003")
    monkeypatch.setenv(env_pool.HOST_ENV, "10.0.0.5")

    assert pool.pool_ports() == (20001, 20002, 20003)
    assert pool.server_url(20001) == "http://10.0.0.5:20001"

    # A malformed override falls back rather than serving an empty pool, which
    # would look like "every server is down".
    monkeypatch.setenv(env_pool.PORTS_ENV, "not-a-port")
    assert pool.pool_ports() == pool.DEFAULT_PORTS


def test_the_task_end_hook_frees_the_slot_for_the_next_item(pool, tool):
    """THE fix for the deadlock: the hook is the only per-task reclaim path.

    Without it a slot is only recoverable once the lease is an hour stale AND its
    holder is dead, so the first N tasks pin the whole pool and every later task
    reports "no environment available" while every server sits idle.
    """
    held = pool.acquire("aaa111_1", "run1")
    pool.acquire("bbb222_1", "run1")
    assert pool.acquire("ccc333_1", "run1") is None, "pool must start full"

    tool.cleanup_workspace({"item_id": "aaa111_1", "run_id": "run1"})

    assert pool.find_lease("aaa111_1", "run1") is None
    assert pool.acquire("ccc333_1", "run1")["port"] == held["port"]


def test_the_task_end_hook_without_an_item_id_is_a_silent_no_op(pool, tool):
    """It runs in the task boundary's `finally`, on whatever context survived.

    Raising there would turn a missing context field into a failure of the
    teardown for every OTHER tool as well, and there is no lease to name anyway.
    """
    pool.acquire("aaa111_1", "run1")

    tool.cleanup_workspace({})
    tool.cleanup_workspace({"run_id": "run1"})
    tool.cleanup_workspace(None)

    assert pool.find_lease("aaa111_1", "run1") is not None


def test_the_default_slot_dir_is_on_local_disk():
    """Pins the fix for the ENOSYS constraint above.

    Moving this back under results/ (the natural-looking home) would restore the
    double-booking race, and nothing else in the pool would report it.
    """
    assert str(env_pool._DEFAULT_SLOT_DIR).startswith("/tmp/")

