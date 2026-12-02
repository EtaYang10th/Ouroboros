"""The snapshot must not stall the shared event loop, at any concurrency.

Two costs used to be paid on EVERY record_* call, synchronously, on the one event
loop that every concurrent task shares:

* ``generate()`` called ``MemoryVault.export_snapshot()``, a full-collection
  Qdrant scroll — measured 6.6s at 2157 memories. Its generation-keyed cache did
  not help, because the vault is a shared singleton: any one task's memory write
  invalidates it for all of them.
* ``save()`` serialized and fsynced the whole snapshot, which reached 2.5MB
  mostly BECAUSE of those embedded memory payloads. A 273-step task did it 273
  times.

Both are pure observability. These tests pin the fixes so a future edit cannot
quietly reintroduce a per-step full scroll.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from ouroboros.observe.state_snapshot import StateSnapshot


class _VaultSpy:
    """Stands in for MemoryVault, counting which read the snapshot chose."""

    def __init__(self, total: int = 3):
        self.export_calls = 0
        self.count_calls = 0
        self._total = total

    def export_snapshot(self) -> list[dict]:
        self.export_calls += 1
        return [{"id": f"m{i}", "content": "x" * 300} for i in range(self._total)]

    def count(self) -> int:
        self.count_calls += 1
        return self._total


def _snapshot(tmp_path: Path, vault=None, interval: str | None = "0") -> StateSnapshot:
    if interval is not None:
        import os

        os.environ["OURO_SNAPSHOT_MIN_INTERVAL"] = interval
    snap = StateSnapshot(
        output_dir=str(tmp_path),
        task_file="tasks/t.json",
        index_path=str(tmp_path / "ouroboros_index.json"),
    )
    snap.set_dataset("unit")
    if vault is not None:
        snap.bind_components(memory_vault=vault)
    snap.start_task("task-1", "q", context={"item_id": "t"})
    return snap


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    monkeypatch.delenv("OURO_SNAPSHOT_MIN_INTERVAL", raising=False)
    yield
    monkeypatch.delenv("OURO_SNAPSHOT_MIN_INTERVAL", raising=False)


def test_saving_never_scrolls_the_memory_pool(tmp_path):
    """The 6.6s event-loop stall: a save must read the COUNT, never the payloads."""
    vault = _VaultSpy()
    snap = _snapshot(tmp_path, vault)
    for i in range(25):
        snap.record_step({"step_type": "tool_call", "content": f"s{i}"})

    assert vault.export_calls == 0, (
        "export_snapshot() is a full-collection Qdrant scroll on the event loop; "
        "the snapshot must use count() instead"
    )
    assert vault.count_calls > 0


def test_the_snapshot_file_carries_no_memory_payloads(tmp_path):
    """Payload embedding is what grew the per-step write to 2.5MB."""
    vault = _VaultSpy()
    snap = _snapshot(tmp_path, vault)
    snap.save()

    state = json.loads((tmp_path / "tasks" / "t.json").read_text(encoding="utf-8"))
    assert state.get("memories") == []
    # The count still reaches the dashboard, which is all it reads from here.
    assert state["stats"]["memories"]["total"] == 3


def test_bursty_writes_are_coalesced(tmp_path):
    """A 273-step task must not perform 273 serialize+fsync cycles."""
    snap = _snapshot(tmp_path, _VaultSpy(), interval="3600")
    target = tmp_path / "tasks" / "t.json"
    # start_task forces one write, so the file exists; count writes after it.
    writes = []
    original = snap.save

    def _counting(*a, **kw):
        writes.append(1)
        return original(*a, **kw)

    snap.save = _counting  # type: ignore[method-assign]
    for i in range(50):
        snap.record_step({"step_type": "tool_call", "content": f"s{i}"})

    assert writes == [], "writes inside the throttle window must be dropped"
    assert target.exists(), "start_task must still have published the task"


@pytest.mark.asyncio
async def test_a_coalesced_write_lands_even_if_no_further_call_arrives(tmp_path):
    """The stale-dashboard bug: record_* calls cluster and are then followed by a
    minute-long LLM await. A dropped write with nothing after it must still be
    flushed by a timer, or the dashboard shows the previous state for that whole
    minute (measured: 0 steps and status 'planning' after 5 steps were recorded).
    """
    import asyncio

    snap = _snapshot(tmp_path, _VaultSpy(), interval="0.2")
    target = tmp_path / "tasks" / "t.json"
    for i in range(5):
        snap.record_step({"step_type": "tool_call", "content": f"s{i}"})
    snap.set_status("executing subtask 3/5")

    # Immediately after the burst the write is still coalesced away.
    assert len(json.loads(target.read_text())["live_trajectory"]) < 5

    await asyncio.sleep(0.45)  # no further record_* call, only the timer

    state = json.loads(target.read_text())
    assert len(state["live_trajectory"]) == 5, "the coalesced write never landed"
    assert state["status"] == "executing subtask 3/5"


@pytest.mark.asyncio
async def test_a_landed_write_disarms_the_pending_flush(tmp_path):
    """A forced write supersedes the timer; it must not fire a second time."""
    import asyncio

    snap = _snapshot(tmp_path, _VaultSpy(), interval="0.2")
    snap.record_step({"step_type": "tool_call", "content": "s"})
    snap.end_task(outcome="success", duration=1.0)

    writes = []
    original = snap.save
    snap.save = lambda *a, **kw: (writes.append(1), original(*a, **kw))[1]  # type: ignore[method-assign]
    await asyncio.sleep(0.45)
    assert writes == [], "the timer fired despite a newer write having landed"


def test_terminal_state_is_written_even_inside_the_throttle_window(tmp_path):
    """Coalescing may drop intermediate writes but never the final one."""
    snap = _snapshot(tmp_path, _VaultSpy(), interval="3600")
    snap.record_step({"step_type": "tool_call", "content": "mid"})
    snap.record_final_answer("the answer")
    snap.end_task(outcome="success", duration=1.0)

    state = json.loads((tmp_path / "tasks" / "t.json").read_text(encoding="utf-8"))
    assert state["status"] == "done (success)"
    assert state["final_answer"] == "the answer"
    # The dropped intermediate write is superseded: each save writes CURRENT
    # state, so the step is present in the terminal snapshot anyway.
    assert any(s.get("content") == "mid" for s in state["live_trajectory"])


def test_throttle_can_be_disabled(tmp_path):
    """interval=0 restores write-on-every-call for anyone who needs it."""
    snap = _snapshot(tmp_path, _VaultSpy(), interval="0")
    writes = []
    original = snap.save
    snap.save = lambda *a, **kw: (writes.append(1), original(*a, **kw))[1]  # type: ignore[method-assign]
    for i in range(5):
        snap.record_step({"step_type": "tool_call", "content": f"s{i}"})
    assert len(writes) == 5


def test_a_broken_interval_setting_does_not_break_a_run(tmp_path):
    snap = _snapshot(tmp_path, _VaultSpy(), interval="not-a-number")
    snap.record_step({"step_type": "tool_call", "content": "s"})
    assert (tmp_path / "tasks" / "t.json").exists()


def test_a_vault_that_cannot_be_counted_does_not_break_a_save(tmp_path):
    class _Broken:
        def count(self):
            raise RuntimeError("qdrant down")

    snap = _snapshot(tmp_path, _Broken())
    snap.save()
    assert (tmp_path / "tasks" / "t.json").exists()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
