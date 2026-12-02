"""run_eval must strip ground_truth on a `--frozen` run, and only then.

`--frozen` is the ONLY read-only switch: no dataset is split into train/test, so
there is no split name that could imply it. These tests exercise the real
run_eval() control flow up to (and including) the frozen-mode ground_truth
stripping, then abort with a sentinel BEFORE any LLM / embedding / Qdrant client
is built — so no model call and no cost. The Task objects are captured through
the loader seam, and run_eval mutates them in place, which is exactly what the
Judge would later see.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import run_eval as re_mod  # noqa: E402

from ouroboros.core.schemas import Task  # noqa: E402
from ouroboros.dataloader.base import BaseDataLoader  # noqa: E402


@pytest.fixture(autouse=True)
def _restore_global_settings():
    """run_eval activates the dataset's patch and deep-merges its
    config_overrides into the process-wide settings singleton. Undo both so a
    patch's switches (e.g. lifelong's verifier.enabled) never leak into later
    tests that read the global defaults."""
    from ouroboros.core import patch as _patch
    from ouroboros.core.config import reset_settings

    yield
    _patch.clear()
    reset_settings()


class _Sentinel(Exception):
    """Raised in place of client construction to stop the run early."""


class _FakeLoader(BaseDataLoader):
    def __init__(self, config, tasks):
        super().__init__(config)
        self._tasks = tasks

    def load(self, limit=None, random=False):
        return list(self._tasks)


def _run(monkeypatch, tmp_path, *, frozen: bool, traj_dirname=None):
    tasks = [
        Task(query="q", context={"item_id": "i1"}, ground_truth="LABEL"),
        Task(query="q", context={"item_id": "i2"}, ground_truth="LABEL"),
    ]
    loader = _FakeLoader({}, tasks)
    monkeypatch.setattr(re_mod, "get_dataloader", lambda name, *a, **k: loader)
    monkeypatch.setattr(re_mod, "get_data_root", lambda: tmp_path)

    def _boom(*a, **k):
        raise _Sentinel()

    # First client constructed after the frozen/GT logic (run_eval body order).
    monkeypatch.setattr(re_mod, "LLMClient", _boom)

    import asyncio
    with pytest.raises(_Sentinel):
        asyncio.run(re_mod.run_eval(
            "lifelong", frozen=frozen, traj_dirname_override=traj_dirname,
        ))
    return loader, tasks


def test_frozen_run_strips_ground_truth(monkeypatch, tmp_path):
    _, tasks = _run(monkeypatch, tmp_path, frozen=True)
    assert all(t.ground_truth is None for t in tasks)


def test_evolving_run_keeps_ground_truth(monkeypatch, tmp_path):
    _, tasks = _run(monkeypatch, tmp_path, frozen=False)
    assert all(t.ground_truth == "LABEL" for t in tasks)


def test_frozen_run_can_write_to_its_own_dir(monkeypatch, tmp_path, caplog):
    caplog.set_level("INFO")
    _run(monkeypatch, tmp_path, frozen=True, traj_dirname="trajectories_frozen")
    assert "trajectories_frozen" in caplog.text
