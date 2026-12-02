"""Image paths must match the task shell without reading the host root."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from ouroboros.core import patch
from ouroboros.runtime.builtin_tools import BuiltinTools
from ouroboros.runtime.worker import Executor, Worker
from patch.skills_patch.executor import SkillsExecutor


@pytest.fixture
def executor(tmp_path, monkeypatch):
    monkeypatch.setenv("OURO_SANDBOX_CACHE_DIR", str(tmp_path / "cache"))
    scratch = tmp_path / "cache" / "image-task"
    scratch.mkdir(parents=True)
    executor = object.__new__(SkillsExecutor)
    executor._work_dir = scratch
    executor._task_context = {"item_id": "image-task", "run_id": "this-run", "work_dir": str(scratch)}
    executor._builtins = BuiltinTools(SimpleNamespace(work_dir=scratch))
    executor._synth_runner = None
    executor._registry = SimpleNamespace(list_all=lambda: [])
    return executor


def _workspace(executor, cwd="/root"):
    workspace = executor._work_dir / "skills-sandbox-this-run"
    rootfs = workspace / "rootfs"
    rootfs.mkdir(parents=True)
    (rootfs / cwd.lstrip("/")).mkdir(parents=True)
    (workspace / "state.json").write_text(json.dumps({
        "status": "ready", "item_id": "image-task", "run_id": "this-run", "workdir": cwd,
    }))
    return rootfs


def _image(path: Path, color="green"):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (12, 8), color).save(path)
    return path


@pytest.mark.asyncio
async def test_absolute_container_image_is_presented(executor):
    rootfs = _workspace(executor)
    _image(rootfs / "root/011.jpg")
    result = await executor.execute_tool("view_images", {"paths": ["/root/011.jpg"]})
    assert result.success, result.output
    assert result.image_data_urls[0].startswith("data:image/jpeg;base64,")


@pytest.mark.asyncio
async def test_relative_image_uses_declared_container_cwd(executor):
    rootfs = _workspace(executor, "/app/output")
    _image(rootfs / "app/output/plot.png")
    result = await executor.execute_tool("view_images", {"paths": "['plot.png']"})
    assert result.success, result.output


@pytest.mark.asyncio
async def test_workdir_marker_remains_usable_without_metadata(executor):
    rootfs = _workspace(executor, "/app/output")
    (rootfs.parent / "state.json").unlink()
    (rootfs / ".ouro_taskenv_workdir").write_text("/app/output")
    _image(rootfs / "app/output/plot.png")
    result = await executor.execute_tool("view_images", {"paths": ["plot.png"]})
    assert result.success, result.output


@pytest.mark.asyncio
async def test_cwd_and_workspace_are_read_from_shell_manifest(executor):
    rootfs = _workspace(executor, "/app/output")
    (rootfs.parent / "state.json").unlink()
    manifest = executor._work_dir.parent / "skills-runs/this-run/image-task.json"
    manifest.parent.mkdir(parents=True)
    manifest.write_text(json.dumps({
        "item_id": "image-task", "run_id": "this-run", "rootfs": str(rootfs), "workdir": "/app/output",
    }))
    _image(rootfs / "app/output/plot.png")
    result = await executor.execute_tool("view_images", {"paths": ["plot.png"]})
    assert result.success, result.output


@pytest.mark.asyncio
async def test_absolute_container_symlink_stays_in_rootfs(executor):
    rootfs = _workspace(executor)
    image = _image(rootfs / "root/actual.png")
    (rootfs / "root/alias.png").symlink_to("/root/actual.png")
    assert executor._image_path("/root/alias.png") == image
    result = await executor.execute_tool("view_images", {"paths": ["/root/alias.png"]})
    assert result.success, result.output


@pytest.mark.asyncio
async def test_double_slash_container_paths_cannot_select_host_root(executor):
    rootfs = _workspace(executor)
    image = _image(rootfs / "root/image.png")
    (rootfs / "root/alias.png").symlink_to("//root/image.png")
    assert executor._image_path("//root/image.png") == image
    assert executor._image_path("/root/alias.png") == image


@pytest.mark.asyncio
@pytest.mark.parametrize("escape", ["absolute-host", "relative-traversal", "input-traversal"])
async def test_rootfs_escape_never_reads_external_image(executor, tmp_path, escape):
    rootfs = _workspace(executor)
    outside = _image(tmp_path / "outside.png")
    alias = rootfs / "root/alias.png"
    if escape == "absolute-host":
        alias.symlink_to(outside)
        path = "/root/alias.png"
    elif escape == "relative-traversal":
        alias.symlink_to("../../../../outside.png")
        path = "/root/alias.png"
    else:
        path = "/../../../" + str(outside).lstrip("/")
    result = await executor.execute_tool("view_images", {"paths": [path]})
    assert not result.success
    assert not result.image_data_urls


@pytest.mark.asyncio
async def test_only_task_local_host_scratch_is_allowed(executor, tmp_path):
    crop = _image(executor._work_dir / "crop.png")
    good = await executor.execute_tool("view_images", {"paths": [str(crop)]})
    assert good.success, good.output
    outside = _image(tmp_path / "outside.png")
    (executor._work_dir / "escape.png").symlink_to(outside)
    denied = await executor.execute_tool("view_images", {"paths": [str(executor._work_dir / "escape.png")]})
    assert not denied.success
    assert "escapes the task working area" in denied.output


@pytest.mark.asyncio
async def test_another_runs_workspace_is_inaccessible_even_via_scratch_link(executor):
    image = _image(executor._work_dir / "skills-sandbox-other-run/rootfs/root/image.png")
    link = executor._work_dir / "shortcut.png"
    link.symlink_to(image)
    for path in [image, link]:
        result = await executor.execute_tool("view_images", {"paths": [str(path)]})
        assert not result.success
        assert "another run" in result.output


@pytest.mark.asyncio
async def test_rootfs_itself_cannot_redirect_to_another_run(executor):
    other_root = executor._work_dir / "skills-sandbox-other-run/rootfs"
    _image(other_root / "root/image.png")
    workspace = executor._work_dir / "skills-sandbox-this-run"
    workspace.mkdir()
    (workspace / "rootfs").symlink_to(other_root, target_is_directory=True)
    result = await executor.execute_tool("view_images", {"paths": ["/root/image.png"]})
    assert not result.success
    assert "outside its current run workspace" in result.output


@pytest.mark.asyncio
async def test_missing_workspace_returns_failure_without_creating_it(executor):
    result = await executor.execute_tool("view_images", {"paths": ["/root/011.jpg"]})
    assert not result.success
    assert "run_task_bash" in result.output
    assert not (executor._work_dir / "skills-sandbox-this-run").exists()


@pytest.mark.asyncio
async def test_invalid_path_does_not_discard_accessible_image(executor):
    rootfs = _workspace(executor)
    _image(rootfs / "root/good.png")
    result = await executor.execute_tool("view_images", {"paths": ["/root/good.png", "/root/missing.png"]})
    assert result.success, result.output
    assert "Skipped 1" in result.output


@pytest.mark.asyncio
async def test_non_image_tool_keeps_core_dispatch(executor, monkeypatch):
    seen = []

    async def dispatch(self, tool_name, tool_input, search_memory=None):
        seen.append((tool_name, tool_input, search_memory))
        return "core-result"

    monkeypatch.setattr(Executor, "execute_tool", dispatch)
    assert await executor.execute_tool("file_read", {"path": "/root/file"}) == "core-result"
    assert seen == [("file_read", {"path": "/root/file"}, None)]


def test_switching_patch_restores_core_executor(monkeypatch):
    seen = []

    def construct(self, **kwargs):
        seen.append(type(self))

    monkeypatch.setattr(Executor, "__init__", construct)
    try:
        patch.activate_patch("skills")
        assert isinstance(Worker._build_executor(object()), SkillsExecutor)
        patch.activate_patch("past")  # registers no Executor subclass
        assert type(Worker._build_executor(object())) is Executor
        assert seen == [SkillsExecutor, Executor]
    finally:
        patch.clear()
