from __future__ import annotations

import json
import os
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ouroboros.core import task_workspace as tw
from patch.skills_patch import verify_skills as verify
from patch.skills_patch.base_SOP.tools import run_task_bash as tool


class _Sandbox:
    def __init__(self, cache_root):
        self._cache_root = cache_root

    @contextmanager
    def file_lock(self, _path):
        yield

    def cache_root(self):
        return self._cache_root


def _fixture(tmp_path, monkeypatch):
    cache = tmp_path / "cache"
    sandbox = _Sandbox(cache)
    te = SimpleNamespace(
        slug=lambda value: str(value),
        load_sandbox=lambda: sandbox,
        DEFAULT_WORKDIR="/root",
    )
    source = tmp_path / "live" / "skills-sandbox-r1"
    rootfs = source / "rootfs"
    (rootfs / "bin").mkdir(parents=True)
    (rootfs / "bin" / "bash").write_text("bash")
    os.link(rootfs / "bin" / "bash", rootfs / "bin" / "bash-copy")
    os.symlink("bash", rootfs / "bin" / "bash-link")
    tw.write_state(source / tw.STATE_FILE, {
        "version": tw.STATE_VERSION,
        "status": tw.STATUS_READY,
        "item_id": "demo",
        "run_id": "r1",
        "skill_mode": "with-skill",
        "workdir": "/root",
    })
    archive = tmp_path / "archive" / "r1" / "demo"
    monkeypatch.setattr(tool, "_load_taskenv", lambda: te)
    monkeypatch.setattr(tool, "_core", lambda: (tw, None))
    monkeypatch.setattr(tool, "archive_root", lambda _te, _item, _run: archive)
    monkeypatch.setattr(verify, "_SEA_CACHE", tmp_path / "cache")
    return sandbox, te, source, archive


def test_archives_final_workspace_and_verifier_resolves_it(tmp_path, monkeypatch):
    _, te, source, archive = _fixture(tmp_path, monkeypatch)

    archived = tool.archive_workspace(
        {"item_id": "demo", "run_id": "r1"}, workspace_root=source
    )

    assert archived is not None
    assert archived.name == "rootfs.tar"
    resolved = verify.archived_rootfs(te, tool, "demo", "r1")
    assert resolved is not None
    assert (resolved / "bin" / "bash").read_text() == "bash"
    assert (resolved / "bin" / "bash-copy").read_text() == "bash"
    assert (resolved / "bin" / "bash").stat().st_ino == (
        resolved / "bin" / "bash-copy"
    ).stat().st_ino
    assert (resolved / "bin" / "bash-link").is_symlink()
    assert os.readlink(resolved / "bin" / "bash-link") == "bash"
    metadata = json.loads((archive / "current.json").read_text())
    assert metadata["item_id"] == "demo"
    assert metadata["run_id"] == "r1"


def test_archive_rejects_workspace_from_another_run(tmp_path, monkeypatch):
    _, _, source, archive = _fixture(tmp_path, monkeypatch)
    tw.write_state(source / tw.STATE_FILE, {
        "status": tw.STATUS_READY,
        "item_id": "demo",
        "run_id": "other-run",
    })

    try:
        tool.archive_workspace(
            {"item_id": "demo", "run_id": "r1"}, workspace_root=source
        )
    except ValueError as exc:
        assert "identity/status mismatch" in str(exc)
    else:
        raise AssertionError("mismatched workspace was archived")
    assert not archive.exists()


def test_failed_replacement_keeps_previous_archive_addressable(tmp_path, monkeypatch):
    _, te, source, archive = _fixture(tmp_path, monkeypatch)
    first = tool.archive_workspace(
        {"item_id": "demo", "run_id": "r1"}, workspace_root=source
    )
    previous = json.loads((archive / "current.json").read_text())
    (source / "rootfs" / "bin" / "bash").write_text("updated")
    original_open = tool.tarfile.open

    def fail_write(name, mode="r", *args, **kwargs):
        if str(name).endswith("rootfs.tar") and mode == "w":
            raise OSError("copy failed")
        return original_open(name, mode=mode, *args, **kwargs)

    monkeypatch.setattr(tool.tarfile, "open", fail_write)

    try:
        tool.archive_workspace(
            {"item_id": "demo", "run_id": "r1"}, workspace_root=source
        )
    except OSError as exc:
        assert "copy failed" in str(exc)
    else:
        raise AssertionError("simulated copy failure was ignored")

    assert json.loads((archive / "current.json").read_text()) == previous
    assert first is not None
    resolved = verify.archived_rootfs(te, tool, "demo", "r1")
    assert resolved is not None and (resolved / "bin" / "bash").read_text() == "bash"


def test_archive_lookup_rejects_mismatched_state_or_run(tmp_path, monkeypatch):
    _, te, source, archive = _fixture(tmp_path, monkeypatch)
    archived = tool.archive_workspace(
        {"item_id": "demo", "run_id": "r1"}, workspace_root=source
    )
    assert archived is not None
    assert verify.archived_rootfs(te, tool, "demo", "other-run") is None

    state_path = archived.parent / "state.json"
    state = json.loads(state_path.read_text())
    state["run_id"] = "other-run"
    state_path.write_text(json.dumps(state))
    assert verify.archived_rootfs(te, tool, "demo", "r1") is None


def test_agent_rootfs_uses_archive_after_live_cache_disappears(tmp_path, monkeypatch):
    sandbox, te, source, archive = _fixture(tmp_path, monkeypatch)
    archived = tool.archive_workspace(
        {"item_id": "demo", "run_id": "r1"}, workspace_root=source
    )
    assert archived is not None

    resolved = verify.agent_rootfs(te, tool, "demo", "r1")

    assert resolved is not None
    assert (resolved / "bin" / "bash").read_text() == "bash"


def test_agent_rootfs_prefers_live_workspace_when_both_exist(tmp_path, monkeypatch):
    _, te, source, _ = _fixture(tmp_path, monkeypatch)
    archive_rootfs = tool.archive_workspace(
        {"item_id": "demo", "run_id": "r1"}, workspace_root=source
    )
    assert archive_rootfs is not None
    cache_rootfs = tmp_path / "cache" / "demo" / "skills-sandbox-r1" / "rootfs"
    cache_rootfs.parent.mkdir(parents=True)
    (cache_rootfs / "bin").parent.mkdir(parents=True)
    (cache_rootfs / "bin").mkdir()

    resolved = verify.agent_rootfs(te, tool, "demo", "r1")

    assert resolved == cache_rootfs


def test_executor_archives_at_task_close_and_keeps_close_best_effort(monkeypatch):
    from patch.skills_patch import executor as executor_module

    calls = []
    monkeypatch.setattr(
        executor_module.run_task_bash,
        "archive_workspace",
        lambda context: calls.append(context),
    )
    executor = object.__new__(executor_module.SkillsExecutor)
    executor._task_context = {"item_id": "demo", "run_id": "r1"}
    executor._synth_runner = None

    import asyncio
    asyncio.run(executor.aclose())

    assert calls == [{"item_id": "demo", "run_id": "r1"}]


def test_executor_close_continues_when_archiving_fails(monkeypatch):
    from patch.skills_patch import executor as executor_module

    def fail(_context):
        raise OSError("archive unavailable")

    monkeypatch.setattr(executor_module.run_task_bash, "archive_workspace", fail)
    executor = object.__new__(executor_module.SkillsExecutor)
    executor._task_context = {"item_id": "demo", "run_id": "r1"}
    executor._synth_runner = None

    import asyncio
    asyncio.run(executor.aclose())
