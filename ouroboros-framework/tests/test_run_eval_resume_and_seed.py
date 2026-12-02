"""Reproducibility of the eval SELECTION, and correctness of --resume.

Two experiment-integrity bugs are pinned here.

`--limit N --random` used to shuffle through the global random state, so the same
command sampled a DIFFERENT N cases every invocation — two runs of one command
were not comparable and neither was reproducible after the fact.

`--resume` used to skip any item whose `<item_id>.json` existed. Since
_save_trajectory writes SUCCESS and FAILURE to the same filename, every failed
item was skipped forever: the exact set a re-run exists to repair could never be
re-run.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Optional

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import run_eval as re_mod  # noqa: E402

from ouroboros.core.schemas import Task  # noqa: E402
from ouroboros.dataloader.base import BaseDataLoader  # noqa: E402


class _Loader(BaseDataLoader):
    def load(self, limit: Optional[int] = None, random: bool = False) -> list[Task]:
        return self._apply_limit_and_random(list(self._all), limit, random)

    def __init__(self, tasks):
        super().__init__({})
        self._all = tasks


def _tasks(n):
    return [Task(query=f"q{i}", context={"item_id": f"i{i}"}) for i in range(n)]


# ── M4: seeded sampling ──────────────────────────────────────────────────────
def test_same_seed_samples_the_same_cases():
    a = _Loader(_tasks(50))
    b = _Loader(_tasks(50))
    a.set_sample_seed(1234)
    b.set_sample_seed(1234)
    left = [t.context["item_id"] for t in a.load(limit=5, random=True)]
    right = [t.context["item_id"] for t in b.load(limit=5, random=True)]
    assert left == right
    # And stable across repeated calls on the SAME loader (no state carried over).
    assert [t.context["item_id"] for t in a.load(limit=5, random=True)] == left


def test_different_seeds_sample_differently():
    a = _Loader(_tasks(50))
    b = _Loader(_tasks(50))
    a.set_sample_seed(0)
    b.set_sample_seed(99)
    assert ([t.context["item_id"] for t in a.load(limit=5, random=True)]
            != [t.context["item_id"] for t in b.load(limit=5, random=True)])


def test_default_seed_is_fixed_not_the_global_random_state():
    """No set_sample_seed() call must still be reproducible."""
    assert (_Loader(_tasks(30)).sample_seed
            == BaseDataLoader.DEFAULT_SAMPLE_SEED)
    first = [t.context["item_id"] for t in _Loader(_tasks(30)).load(limit=6, random=True)]
    second = [t.context["item_id"] for t in _Loader(_tasks(30)).load(limit=6, random=True)]
    assert first == second


def test_without_random_the_original_order_is_preserved():
    """The seeding must not sneak a shuffle into the default path."""
    loader = _Loader(_tasks(10))
    assert [t.context["item_id"] for t in loader.load()] == [f"i{i}" for i in range(10)]
    assert [t.context["item_id"] for t in loader.load(limit=3)] == ["i0", "i1", "i2"]
    loader.set_sample_seed(7)
    assert [t.context["item_id"] for t in loader.load(limit=3)] == ["i0", "i1", "i2"]


def test_seed_is_exposed_on_the_cli():
    parser_seed = [
        a for a in _cli_actions() if "--seed" in getattr(a, "option_strings", [])
    ]
    assert parser_seed, "--seed must be a run_eval CLI flag or the seed is unrecorded"
    assert parser_seed[0].default == re_mod.DEFAULT_SAMPLE_SEED


def _cli_actions():
    import argparse

    holder = {}
    real_parse = argparse.ArgumentParser.parse_args

    def _capture(self, *a, **k):
        holder["parser"] = self
        raise SystemExit(0)

    argparse.ArgumentParser.parse_args = _capture
    try:
        with pytest.raises(SystemExit):
            re_mod.main()
    finally:
        argparse.ArgumentParser.parse_args = real_parse
    return holder["parser"]._actions


# ── M5: resume must look at the outcome, not at file existence ────────────────
def _write(traj_dir: Path, stem: str, payload):
    traj_dir.mkdir(parents=True, exist_ok=True)
    path = traj_dir / f"{stem}.json"
    if isinstance(payload, str):
        path.write_text(payload, encoding="utf-8")
    else:
        path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_resume_skips_success_and_reruns_failure(tmp_path, caplog):
    caplog.set_level("INFO")
    tasks = _tasks(5)
    _write(tmp_path, "i0", {"outcome": "success"})
    _write(tmp_path, "i1", {"outcome": "failure"})
    _write(tmp_path, "i2", {"outcome": "partial"})
    _write(tmp_path, "i3", {"outcome": "SUCCESS"})  # case-insensitive
    # i4 has no file at all.
    remaining = re_mod._filter_resumable(tasks, tmp_path, "Resume")
    assert [t.context["item_id"] for t in remaining] == ["i1", "i2", "i4"]


def test_resume_ignores_a_trajectory_belonging_to_another_task(tmp_path, caplog):
    """The 8-char task.id stem can collide; the stored task_id is the real key."""
    caplog.set_level("WARNING")
    t = Task(query="q", context={})
    _write(tmp_path, t.id[:8], {"task_id": "some-other-task-id", "outcome": "success"})
    remaining = re_mod._filter_resumable([t], tmp_path, "Resume")
    assert remaining == [t], "a colliding stem must not mark our task as done"
    assert "collision" in caplog.text


def test_resume_accepts_a_matching_task_id(tmp_path):
    t = Task(query="q", context={})
    _write(tmp_path, t.id[:8], {"task_id": t.id, "outcome": "success"})
    assert re_mod._filter_resumable([t], tmp_path, "Resume") == []


def test_resume_honours_an_item_id_stem_despite_a_stale_task_id(tmp_path):
    """THE REGRESSION: `Task.id` is a fresh uuid4 on every load, so a stored one
    NEVER matches. Applying the collision guard to an item_id stem therefore
    rejected every existing trajectory. Measured on skills: "0/87 already
    succeeded", 81 trajectories refused, the 13 successes queued for a re-run.

    An item_id stem is the dataset's own key and cannot collide, so the stored
    task_id is irrelevant there -- only the outcome decides.
    """
    done = Task(query="q", context={"item_id": "citation-check"})
    todo = Task(query="q", context={"item_id": "lean4-proof"})
    _write(tmp_path, "citation-check",
           {"task_id": "8e94ba36-517d-48cb-b4c2-034d81c68bee", "outcome": "success"})
    _write(tmp_path, "lean4-proof",
           {"task_id": "1f8f44cc-d7b4-4391-b96c-cb4471ba7ef2", "outcome": "failure"})
    remaining = re_mod._filter_resumable([done, todo], tmp_path, "Resume")
    assert [t.context["item_id"] for t in remaining] == ["lean4-proof"]


def test_id_stem_detection_distinguishes_the_two_naming_schemes():
    assert re_mod._stem_is_task_id(Task(query="q", context={})) is True
    assert re_mod._stem_is_task_id(Task(query="q", context={"item_id": "x"})) is False


def test_resume_reruns_a_trajectory_with_no_outcome(tmp_path, caplog):
    """Legacy/odd files are re-run: missing a case is worse than repeating one."""
    caplog.set_level("WARNING")
    tasks = _tasks(3)
    _write(tmp_path, "i0", {"item_id": "i0", "query": "q"})  # no outcome key
    _write(tmp_path, "i1", {"outcome": ""})
    _write(tmp_path, "i2", {"outcome": "success"})
    remaining = re_mod._filter_resumable(tasks, tmp_path, "Resume")
    assert [t.context["item_id"] for t in remaining] == ["i0", "i1"]
    assert "no outcome" in caplog.text


def test_resume_reruns_a_corrupt_trajectory(tmp_path, caplog):
    caplog.set_level("WARNING")
    tasks = _tasks(2)
    _write(tmp_path, "i0", "{not json at all")
    _write(tmp_path, "i1", [1, 2, 3])  # valid json, wrong shape
    remaining = re_mod._filter_resumable(tasks, tmp_path, "Resume")
    assert [t.context["item_id"] for t in remaining] == ["i0", "i1"]
    assert "unreadable" in caplog.text


def test_resume_skips_nothing_when_the_dir_is_empty(tmp_path):
    tasks = _tasks(4)
    remaining = re_mod._filter_resumable(tasks, tmp_path / "absent", "Resume")
    assert len(remaining) == 4


# ── M5: the filename stem ────────────────────────────────────────────────────
def test_stem_prefers_item_id():
    t = Task(query="q", context={"item_id": "abc"})
    assert re_mod._trajectory_stem(t) == "abc"


def test_stem_falls_back_to_the_task_id_prefix():
    t = Task(query="q", context={})
    assert re_mod._trajectory_stem(t) == t.id[:re_mod._TASK_ID_STEM_LEN]


def test_two_tasks_sharing_an_8_char_prefix_are_not_confused(tmp_path):
    """The 8-hex stem is only 32 bits, so identity comes from task_id."""
    a, b = Task(query="a", context={}), Task(query="b", context={})
    a.id = "deadbeef" + "1" * 24
    b.id = "deadbeef" + "2" * 24
    assert re_mod._trajectory_stem(a) == re_mod._trajectory_stem(b)
    _write(tmp_path, re_mod._trajectory_stem(a),
           {"task_id": a.id, "outcome": "success"})
    remaining = re_mod._filter_resumable([a, b], tmp_path, "Resume")
    assert [t.id for t in remaining] == [b.id], (
        "b must still run: the file on disk is a's, not b's"
    )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
