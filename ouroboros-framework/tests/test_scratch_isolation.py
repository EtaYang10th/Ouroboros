"""Scratch files and installed packages must not cross task runtimes."""

import sys
from unittest.mock import MagicMock, patch

import pytest

from ouroboros.core.sandbox import Sandbox
from ouroboros.core.schemas import Task
from ouroboros.runtime.worker import Worker
from ouroboros.runtime.builtin_tools import BuiltinTools


def test_identical_item_and_task_ids_do_not_share_worker_directories(tmp_path, monkeypatch):
    monkeypatch.setattr("ouroboros.core.sandbox._SANDBOX_CACHE_DIR", str(tmp_path))
    task = Task(id="same-id", query="solve", context={"item_id": "same-item"})
    paths = []
    for workspace_id in ("run-a", "run-b"):
        worker = object.__new__(Worker)
        worker._workspace_id = workspace_id
        worker._executor = MagicMock()
        paths.append(worker._setup_work_dir(task))
        worker._executor.set_work_dir.assert_called_once_with(paths[-1])
    assert paths[0] != paths[1]
    (paths[0] / "artifact").write_text("run-a")
    assert not (paths[1] / "artifact").exists()


def test_sandbox_packages_follow_task_directory(tmp_path, monkeypatch):
    monkeypatch.setattr(Sandbox, "_ensure_gpu_detection", classmethod(lambda cls: None))
    sandbox = Sandbox(work_dir=str(tmp_path / "first"))
    first_env = {}
    sandbox._apply_pip_isolation(first_env)
    sandbox.set_work_dir(tmp_path / "second")
    second_env = {}
    sandbox._apply_pip_isolation(second_env)
    assert first_env["PIP_TARGET"] != second_env["PIP_TARGET"]
    assert str(tmp_path / "first") not in second_env["PYTHONPATH"]


def test_standalone_sandboxes_do_not_share_scratch_or_packages(tmp_path, monkeypatch):
    monkeypatch.setattr("ouroboros.core.sandbox._SANDBOX_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(Sandbox, "_ensure_gpu_detection", classmethod(lambda cls: None))
    first, second = Sandbox(), Sandbox()
    assert first.work_dir != second.work_dir
    assert first.pkg_dir != second.pkg_dir


@pytest.mark.asyncio
async def test_subprocess_imports_its_own_task_packages(tmp_path, monkeypatch):
    monkeypatch.setattr(Sandbox, "_ensure_gpu_detection", classmethod(lambda cls: None))
    sandboxes = [Sandbox(work_dir=str(tmp_path / name), python_path=sys.executable)
                 for name in ("first", "second")]
    for name, sandbox in zip(("first", "second"), sandboxes):
        sandbox.pkg_dir.mkdir(parents=True)
        (sandbox.pkg_dir / "task_package.py").write_text(f"NAME = {name!r}")
    for name, sandbox in zip(("first", "second"), sandboxes):
        result = await sandbox.execute("from task_package import NAME; print(NAME)")
        assert result.success, result.stderr
        assert result.stdout.strip() == name


@pytest.mark.asyncio
async def test_pip_directory_failure_never_starts_pip_in_base_environment(tmp_path, monkeypatch):
    monkeypatch.setattr(Sandbox, "_ensure_gpu_detection", classmethod(lambda cls: None))
    sandbox = Sandbox(work_dir=str(tmp_path))
    sandbox.pkg_dir.write_text("directory is unavailable")
    tools = BuiltinTools(sandbox)
    with patch("ouroboros.runtime.builtin_tools.subprocess.run") as run:
        result = await tools._exec_pip_install({"package": "example"})
    assert not result.success
    assert "could not set up pip isolation" in result.output
    run.assert_not_called()
