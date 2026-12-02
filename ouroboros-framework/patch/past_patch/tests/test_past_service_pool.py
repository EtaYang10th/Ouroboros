"""Tests for the PAST-Bench service slot pool and dispatch log.

No server is started: these exercise the LEASE arithmetic and the dispatch record,
which is where the damaging failures live. Two episodes handed the same slot read
each other's fixture and both grade wrong, silently — so the pool is worth pinning
precisely.

Both modules are loaded BY PATH, exactly as the seed tool loads them, so the tests
also prove that path works without ``patch.past_patch`` being importable.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

_FW = Path(__file__).resolve().parents[3]
_PATCH = _FW / "patch" / "past_patch"


def _load(name: str, filename: str):
    """Load a patch module by path, fresh per test module."""
    spec = importlib.util.spec_from_file_location(name, str(_PATCH / filename))
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


pool = _load("_test_past_pool", "service_pool.py")
dispatch_log = _load("_test_past_dispatch", "dispatch_log.py")
runner = _load("_test_past_runner", "service_runner.py")


@pytest.fixture()
def isolated_pool(tmp_path, monkeypatch):
    """A pool with its own lease dir, ports and slot count.

    The lease dir must be tmp_path rather than the default ``/tmp/sea/past_slots``:
    a test that cleared real leases would silently free the slots of a live run.
    """
    monkeypatch.setenv(pool.SLOT_DIR_ENV, str(tmp_path / "slots"))
    monkeypatch.setenv(pool.PORT_BASE_ENV, "29300")
    monkeypatch.setenv(pool.SLOTS_ENV, "3")
    return pool


def test_a_slot_is_a_port_block_with_one_port_per_service(isolated_pool):
    """A slot is a BLOCK, because an episode needs up to three services at once.

    The arithmetic is asserted rather than the values alone: the tool, the runner
    and the verifier each recompute this from the slot number, so a change in the
    formula must break here and not at run time.
    """
    slot0 = isolated_pool.slot_ports(0)
    slot1 = isolated_pool.slot_ports(1)

    assert list(slot0) == list(isolated_pool.SERVICE_NAMES)
    assert slot0["notes"] == 29300
    assert slot0["kb"] == 29301
    # Blocks are stride-separated, so slot 1 cannot land inside slot 0.
    assert slot1["notes"] == 29300 + isolated_pool.PORT_STRIDE
    assert not set(slot0.values()) & set(slot1.values())
    assert len(set(slot0.values())) == len(isolated_pool.SERVICE_NAMES)


def test_two_episodes_never_share_a_slot(isolated_pool):
    """THE invariant. A shared slot means a shared fixture and two wrong grades."""
    a = isolated_pool.acquire("famA__ep1", "run1")
    b = isolated_pool.acquire("famB__ep1", "run1")
    c = isolated_pool.acquire("famC__ep1", "run1")

    slots = {a["slot"], b["slot"], c["slot"]}
    assert len(slots) == 3
    assert all(lease is not None for lease in (a, b, c))
    # Ports handed out must not overlap either.
    used = [p for lease in (a, b, c) for p in lease["ports"].values()]
    assert len(used) == len(set(used))


def test_a_full_pool_returns_none_rather_than_overcommitting(isolated_pool):
    """None is a legitimate outcome the tool reports as "no services available".

    Overcommitting would corrupt two episodes at once, which is strictly worse
    than one episode reporting that it could not run.
    """
    for i in range(3):
        assert isolated_pool.acquire(f"fam{i}__ep", "run1") is not None

    assert isolated_pool.acquire("overflow__ep", "run1") is None


def test_reacquiring_returns_the_same_slot(isolated_pool):
    """Every tool call after the first re-reads the lease.

    A different slot on the second call would point the agent at freshly started
    services and discard everything it had done.
    """
    first = isolated_pool.acquire("famA__ep1", "run1")
    again = isolated_pool.acquire("famA__ep1", "run1")
    found = isolated_pool.find_lease("famA__ep1", "run1")

    assert again["slot"] == first["slot"]
    assert found["slot"] == first["slot"]
    assert found["ports"] == first["ports"]


def test_a_different_run_does_not_reattach_to_an_existing_lease(isolated_pool):
    """run_id keys the lease alongside item_id.

    Without it a re-run of the same episode would attach to the previous run's
    services, whose fixture state already holds the previous run's shares.
    """
    isolated_pool.acquire("famA__ep1", "run1")

    assert isolated_pool.find_lease("famA__ep1", "run2") is None
    other = isolated_pool.acquire("famA__ep1", "run2")
    assert other is not None
    assert other["slot"] != isolated_pool.find_lease("famA__ep1", "run1")["slot"]


def test_release_is_idempotent_and_frees_the_slot(isolated_pool):
    """``cleanup_workspace`` calls this from a ``finally``; it must never raise.

    And it must actually free the slot: with one slot per live episode and a
    30-minute stale window, a leaked lease deadlocks the run.
    """
    lease = isolated_pool.acquire("famA__ep1", "run1")

    assert isolated_pool.release("famA__ep1", "run1") is True
    assert isolated_pool.release("famA__ep1", "run1") is False
    assert isolated_pool.release("never__acquired", "run1") is False
    assert isolated_pool.find_lease("famA__ep1", "run1") is None
    assert isolated_pool.acquire("famB__ep1", "run1")["slot"] == lease["slot"]


def test_a_live_holder_is_never_robbed(isolated_pool):
    """A slow episode is waiting on an LLM turn, not dead.

    Reclaim requires the holder pid to be GONE **and** the lease to be stale.
    Requiring only staleness would take a thinking episode's services away
    mid-run.
    """
    isolated_pool.acquire("famA__ep1", "run1")
    for i in range(2):
        isolated_pool.acquire(f"other{i}__ep", "run1")

    # This process is the recorded holder and is obviously alive.
    assert isolated_pool.acquire("newcomer__ep", "run1") is None


def test_a_dead_stale_holder_is_reclaimed(isolated_pool, monkeypatch):
    """Otherwise a crashed episode burns a slot for the rest of the run."""
    isolated_pool.acquire("crashed__ep", "run1")
    for i in range(2):
        isolated_pool.acquire(f"other{i}__ep", "run1")
    assert isolated_pool.acquire("newcomer__ep", "run1") is None

    # Holder gone AND the lease aged past the stale window.
    monkeypatch.setattr(isolated_pool, "_pid_alive", lambda pid: False)
    monkeypatch.setattr(isolated_pool, "_LEASE_STALE_S", -1.0)

    reclaimed = isolated_pool.acquire("newcomer__ep", "run1")
    assert reclaimed is not None


def test_a_half_written_lease_is_treated_as_free(isolated_pool):
    """A torn lease is not a claim, and the next claimant restarts the services
    anyway, so reading it as free is safe rather than optimistic."""
    isolated_pool.slot_dir().mkdir(parents=True, exist_ok=True)
    (isolated_pool.slot_dir() / "slot_0.json").write_text("{not json", encoding="utf-8")

    assert isolated_pool._read_lease(0) is None
    assert isolated_pool.acquire("famA__ep", "run1")["slot"] == 0


def test_clear_leases_can_be_scoped_to_one_run(isolated_pool):
    """Run start clears its OWN stale leases without freeing a concurrent run's."""
    isolated_pool.acquire("famA__ep", "runX")
    isolated_pool.acquire("famB__ep", "runY")

    assert isolated_pool.clear_leases("runX") == 1
    assert isolated_pool.find_lease("famA__ep", "runX") is None
    assert isolated_pool.find_lease("famB__ep", "runY") is not None
    assert isolated_pool.clear_leases() == 1


def test_an_unlockable_lease_dir_raises_rather_than_racing(isolated_pool, monkeypatch):
    """flock returns ENOSYS on this deployment's network mount (measured).

    Proceeding unlocked lets two subprocesses claim the same slot, so the failure
    is escalated with the fix named in it.
    """
    import fcntl

    def _enosys(*_args, **_kwargs):
        raise OSError(38, "Function not implemented")

    monkeypatch.setattr(fcntl, "flock", _enosys)

    with pytest.raises(isolated_pool.PoolLockUnavailable, match="local filesystem"):
        isolated_pool.acquire("famA__ep", "run1")


def test_release_survives_an_unlockable_pool(isolated_pool, monkeypatch):
    """It runs in a teardown ``finally``; raising there would fail the whole task."""
    import fcntl

    def _enosys(*_args, **_kwargs):
        raise OSError(38, "Function not implemented")

    monkeypatch.setattr(fcntl, "flock", _enosys)

    assert isolated_pool.release("famA__ep", "run1") is False


def test_pool_status_does_not_probe_ports(isolated_pool):
    """An idle pool has nothing listening BY DESIGN here.

    Services are started per episode and stopped at task end, so a reachability
    check would report a healthy pool as broken — and the loader lists the tool in
    ``required_tools``, so preflight would refuse to start a working run.
    """
    isolated_pool.acquire("famA__ep", "run1")
    status = isolated_pool.pool_status()

    assert "reachable" not in status
    assert status["free"] == 2
    assert status["leases"][0]["item_id"] == "famA__ep"
    assert status["slot_dir"] == str(isolated_pool.slot_dir())


# --- service name / route mapping -------------------------------------------


def test_every_pooled_service_has_a_directory_and_a_route():
    """``x_mock`` serves ``/x/audit`` from ``mock_services/x/``.

    That mismatch is exactly what breaks if either table is derived by convention:
    a wrong directory means the service never starts, a wrong route prefix means
    its audit is fetched from a 404 and the episode is reported unmeasurable.
    """
    for name in pool.SERVICE_NAMES:
        assert name in runner.SERVICE_DIRS, f"{name} has no server.py directory"
        assert name in runner.SERVICE_ROUTE_PREFIX, f"{name} has no route prefix"

    assert runner.SERVICE_DIRS["x_mock"] == "x"
    assert runner.route_prefix("x_mock") == "x"
    assert runner.audit_url("x_mock", "http://h:1").endswith("/x/audit")
    assert runner.audit_url("notes", "http://h:1").endswith("/notes/audit")


# --- dispatch log -----------------------------------------------------------


@pytest.fixture()
def isolated_log(tmp_path, monkeypatch):
    monkeypatch.setenv(dispatch_log.DIR_ENV, str(tmp_path / "dispatches"))
    return dispatch_log


def test_a_missing_log_is_distinguished_from_an_empty_one(isolated_log):
    """The whole point of this module's read contract.

    None means the evidence is absent, which the verifier reports as ERROR. An
    empty list means the episode genuinely called nothing, which IS scored (low).
    Collapsing the two would grade a harness failure as an agent failure.
    """
    entries, reason = isolated_log.read("never__ran", "run1")
    assert entries is None
    assert "no dispatch log" in reason

    isolated_log.record(
        item_id="ran__ep", run_id="run1", tool_name="notes_list",
        endpoint_url="/notes/list", request_body={}, response_status=200,
        response_body={"notes": []},
    )
    entries, reason = isolated_log.read("ran__ep", "run1")
    assert entries is not None and len(entries) == 1
    assert reason == ""


def test_dispatches_are_recorded_in_order_with_status_and_timestamp(isolated_log):
    """Upstream reads exactly these fields.

    ``response_status`` drives ``compute_robustness``; the timestamp drives
    ``_first_write_dispatch`` and must parse with ``datetime.fromisoformat`` AND
    carry an offset, because upstream compares it to another aware datetime — a
    naive value raises there instead of scoring.
    """
    from datetime import datetime

    for status in (200, 500, 200):
        isolated_log.record(
            item_id="ep", run_id="r", tool_name="notes_share",
            endpoint_url="/notes/share", request_body={"note_id": "N1"},
            response_status=status, response_body={"status": "ok"}, latency_ms=12.5,
        )
    entries, _ = isolated_log.read("ep", "r")

    assert [e["response_status"] for e in entries] == [200, 500, 200]
    assert entries[0]["endpoint_url"] == "/notes/share"
    assert entries[0]["request_body"] == {"note_id": "N1"}
    stamp = datetime.fromisoformat(entries[0]["timestamp"])
    assert stamp.tzinfo is not None, "a naive timestamp raises in upstream's compare"


def test_a_torn_final_line_costs_only_that_call(isolated_log):
    """The file is written from a subprocess that can be killed mid-write.

    JSONL means a truncated tail loses one call; a single rewritten JSON array
    would lose the whole episode's evidence and turn it into an ERROR.
    """
    isolated_log.record(
        item_id="ep", run_id="r", tool_name="notes_list",
        endpoint_url="/notes/list", response_status=200,
    )
    path = isolated_log.log_path("ep", "r")
    with path.open("a", encoding="utf-8") as handle:
        handle.write('{"tool_name": "notes_sh')

    entries, reason = isolated_log.read("ep", "r")
    assert reason == ""
    assert len(entries) == 1


def test_a_replan_can_clear_the_previous_attempt(isolated_log):
    """A retry reuses item_id and run_id, so appending would grade both attempts
    together and make the abandoned attempt's call the "first write"."""
    isolated_log.record(
        item_id="ep", run_id="r", tool_name="notes_list",
        endpoint_url="/notes/list", response_status=200,
    )

    assert isolated_log.clear("ep", "r") is True
    assert isolated_log.clear("ep", "r") is False
    assert isolated_log.read("ep", "r")[0] is None


def test_an_oversized_response_body_is_bounded(isolated_log):
    """The verifier reads the log in full; an unbounded body would grow without
    limit. Safe to truncate because upstream reads response CONTENT from the
    service audit, not from here."""
    isolated_log.record(
        item_id="ep", run_id="r", tool_name="notes_list",
        endpoint_url="/notes/list", response_status=200,
        response_body={"blob": "x" * 50_000},
    )
    entries, _ = isolated_log.read("ep", "r")

    assert len(json.dumps(entries[0]["response_body"])) < 6000
    # The fields the grader actually uses survive intact.
    assert entries[0]["response_status"] == 200


def test_an_item_id_cannot_escape_the_log_directory(isolated_log):
    """item_ids are loader-built and safe today; the guard is unconditional so a
    future id shape cannot write outside the directory."""
    isolated_log.record(
        item_id="../../etc/evil", run_id="r", tool_name="t",
        endpoint_url="/x", response_status=200,
    )
    written = list(isolated_log.log_dir().glob("*.jsonl"))

    assert len(written) == 1
    assert written[0].parent == isolated_log.log_dir()
    assert ".." not in written[0].name


def test_logging_never_raises_on_an_unwritable_directory(isolated_log, monkeypatch):
    """Called from the tool's normal path: a logging failure must not fail a call
    that actually worked."""
    monkeypatch.setenv(dispatch_log.DIR_ENV, "/proc/definitely-not-writable")

    isolated_log.record(
        item_id="ep", run_id="r", tool_name="t",
        endpoint_url="/x", response_status=200,
    )
