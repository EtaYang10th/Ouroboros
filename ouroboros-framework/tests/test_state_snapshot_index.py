"""The shared task index must never lose rows it did not mean to touch.

Every concurrent task in a run upserts into ONE ouroboros_index.json. The old
implementation read it, and on ANY read error substituted `{}` and wrote that
back — erasing every other task's row, with the only trace a `logger.debug` that
the default INFO level does not print. It also published with `write_text`, so a
crash mid-write left a truncated JSON document.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from ouroboros.observe.state_snapshot import StateSnapshot


def _snapshot(tmp_path: Path, item_id: str) -> StateSnapshot:
    snap = StateSnapshot(
        output_dir=str(tmp_path),
        task_file=f"tasks/{item_id}.json",
        index_path=str(tmp_path / "ouroboros_index.json"),
    )
    snap.set_dataset("unit")
    snap.start_task(
        f"task-{item_id}", f"query for {item_id}", context={"item_id": item_id}
    )
    return snap


def _index(tmp_path: Path) -> dict:
    return json.loads((tmp_path / "ouroboros_index.json").read_text(encoding="utf-8"))


def _ids(tmp_path: Path) -> list[str]:
    return [t["item_id"] for t in _index(tmp_path)["tasks"]]


def test_rows_from_several_tasks_all_survive(tmp_path):
    for i in range(6):
        _snapshot(tmp_path, f"i{i}").save()
    assert sorted(_ids(tmp_path)) == [f"i{i}" for i in range(6)]


def test_a_task_upserts_its_own_row_without_duplicating(tmp_path):
    snap = _snapshot(tmp_path, "i0")
    snap.save()
    snap.save()
    _snapshot(tmp_path, "i1").save()
    assert sorted(_ids(tmp_path)) == ["i0", "i1"]


def test_a_corrupt_index_is_never_overwritten(tmp_path, caplog):
    caplog.set_level("WARNING")
    index = tmp_path / "ouroboros_index.json"
    index.write_text('{"tasks": [{"item_id": "old"}], TRUNCA', encoding="utf-8")
    before = index.read_text(encoding="utf-8")

    _snapshot(tmp_path, "new").save()

    assert index.read_text(encoding="utf-8") == before, (
        "an unparsable index must be left alone, not replaced by a one-row file"
    )
    assert "Task index NOT updated" in caplog.text


def test_an_index_of_the_wrong_shape_is_never_overwritten(tmp_path, caplog):
    caplog.set_level("WARNING")
    index = tmp_path / "ouroboros_index.json"
    index.write_text('["not", "an", "object"]', encoding="utf-8")
    before = index.read_text(encoding="utf-8")
    _snapshot(tmp_path, "new").save()
    assert index.read_text(encoding="utf-8") == before
    assert "Task index NOT updated" in caplog.text


def test_a_missing_index_is_created(tmp_path):
    assert not (tmp_path / "ouroboros_index.json").exists()
    _snapshot(tmp_path, "i0").save()
    assert _ids(tmp_path) == ["i0"]


def test_publish_is_atomic_so_a_failed_write_leaves_the_old_file_intact(
    tmp_path, monkeypatch, caplog
):
    """Interrupt the publish: the previous index must still be fully readable."""
    caplog.set_level("WARNING")
    _snapshot(tmp_path, "keep_me").save()
    good = (tmp_path / "ouroboros_index.json").read_text(encoding="utf-8")

    import ouroboros.core.store_file as sf

    def _boom(src, dst):
        raise OSError("simulated crash during publish")

    monkeypatch.setattr(sf.os, "replace", _boom)
    _snapshot(tmp_path, "lost").save()  # must not raise out of save()

    assert (tmp_path / "ouroboros_index.json").read_text(encoding="utf-8") == good
    assert json.loads(good)["tasks"][0]["item_id"] == "keep_me"
    # And no partial temp file is left behind next to it.
    leftovers = [p.name for p in tmp_path.iterdir()
                 if p.name.startswith(".ouroboros_index.json.")]
    assert leftovers == []


def test_the_failure_is_logged_at_warning_not_debug(tmp_path, caplog):
    """A silently vanishing dashboard row used to leave no trace at INFO."""
    caplog.set_level("WARNING")
    (tmp_path / "ouroboros_index.json").write_text("{{{", encoding="utf-8")
    _snapshot(tmp_path, "i0").save()
    assert any(r.levelname == "WARNING" for r in caplog.records)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
