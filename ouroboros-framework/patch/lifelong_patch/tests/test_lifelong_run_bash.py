"""Hermetic + sandbox-gated tests for the lifelong execution seed tool `run_bash`.

Two layers:
  1. Always-hermetic: metadata, and the graceful-degrade paths (missing script,
     missing item_id, sandbox unavailable) — no sandbox needed.
  2. Sandbox-gated (skipif sandbox/rootfs absent): real execution through the
     userns+chroot sandbox — init runs once, filesystem state persists across run_bash calls,
     a failing command reports non-zero exit, and injection works end-to-end via
     the Executor's task_context seam.

The evaluation_info (grading key) is never read by the tool; a test asserts the
tool ignores it even if present in context.
"""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from ouroboros.core.sandbox import Sandbox
from ouroboros.evolution.tool_registry import ToolEntry, ToolRegistry, ToolSource
from ouroboros.runtime.worker import Executor

_TOOL_DIR = (
    Path(__file__).resolve().parents[3]
    / "patch" / "lifelong_patch" / "base_SOP" / "tools"
)
_TOOL_PATH = _TOOL_DIR / "run_bash.py"


def _load_run_bash():
    spec = importlib.util.spec_from_file_location("run_bash_test", _TOOL_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _sandbox_unavailable_reason() -> str:
    # ensure_rootfs() can pull an image over the network, so don't probe at all
    # unless --run-sandbox: every test this guards carries the `sandbox` mark and
    # would be skipped regardless.
    if not os.environ.get("OURO_TESTS_RUN_SANDBOX"):
        return "sandbox tests are opt-in (--run-sandbox)"
    spec = importlib.util.spec_from_file_location("_sb_probe", _TOOL_DIR / "_sandbox.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if not mod.sandbox_available():
        return "unshare user+mount namespace probe failed"
    if mod.ensure_rootfs("ubuntu:24.04") is None:
        return "ubuntu:24.04 rootfs unavailable (cache missing and skopeo pull unavailable)"
    return ""


_sandbox_skip_reason = _sandbox_unavailable_reason()


def _needs_sandbox(fn):
    """Opt-in mark (`sandbox`) plus this box's capability check."""
    fn = pytest.mark.skipif(bool(_sandbox_skip_reason), reason=_sandbox_skip_reason)(fn)
    return pytest.mark.sandbox(fn)


# --------------------------------------------------------------------------
# 1. Always-hermetic: metadata + graceful degrade
# --------------------------------------------------------------------------
def test_meta_wellformed():
    mod = _load_run_bash()
    meta = mod.__TOOL_META__
    assert meta["name"] == "run_bash"
    assert meta["native"] is False
    assert "script" in meta["input_schema"]
    assert hasattr(mod, "run")


def test_meta_declares_the_workspace_hooks_it_implements():
    """The declaration is what makes the runtime serialize and sweep this tool.

    One persistent rootfs per task cannot take concurrent writers, and the core
    only asks a tool for its key when the tool says to (see
    ouroboros.runtime.tool_hooks). Dropping the flag would silently restore
    unserialized parallel writes into one workspace.
    """
    mod = _load_run_bash()
    assert mod.__TOOL_META__["workspace_scoped"] is True
    assert callable(mod.workspace_resource_key)
    assert callable(mod.cleanup_workspace)


@pytest.mark.parametrize(
    "kwargs,expected",
    [
        # Bad INPUT is the caller's error...
        pytest.param(
            {"script": "  ", "task_context": {"item_id": "os_interaction:0"}},
            ["Error:", "required"], id="empty-script",
        ),
        # ...while a missing ENV field degrades to env_missing so the agent can
        # tell "I asked wrong" from "the harness didn't give me a task".
        pytest.param(
            {"script": "ls", "task_context": {}},
            ["env_missing", "item_id"], id="missing-item-id",
        ),
    ],
)
def test_invalid_input_and_missing_env_are_distinguished(kwargs, expected):
    mod = _load_run_bash()
    out = mod.run(**kwargs)
    for token in expected:
        assert token in out


# --------------------------------------------------------------------------
# 1b. No reachable REAL sudo inside the rootfs.
#
# The shim exists so `sudo chown ...` stays inside fakeroot's ownership view,
# which is what os_interaction's ground truth inspects (`stat %U/%G`). The real
# sudo is setuid, so the kernel drops LD_PRELOAD and fakeroot stops intercepting.
# Keeping it as `sudo.real` "for debugging" left it callable by the agent, so the
# same correct answer could score differently depending on which sudo it used.
# --------------------------------------------------------------------------
def _load_sandbox_mod():
    spec = importlib.util.spec_from_file_location(
        "_sb_sudo_probe", _TOOL_DIR / "_sandbox.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_install_sudo_shim_deletes_the_setuid_binary(tmp_path):
    import stat

    sb = _load_sandbox_mod()
    # The shim drops privileges rather than delegating to a stashed real sudo.
    assert "sudo.real" not in sb._SUDO_SHIM
    assert 'exec "$@"' in sb._SUDO_SHIM

    root = tmp_path / "rootfs"
    (root / "usr/bin").mkdir(parents=True)
    sudo = root / "usr/bin/sudo"
    sudo.write_text("#!/bin/sh\necho real\n")
    sudo.chmod(0o4755)
    (root / "usr/bin/sudoedit").symlink_to("sudo")

    assert sb.install_sudo_shim(root) is True
    assert not (root / "usr/bin/sudo.real").exists()
    assert sudo.read_text() == sb._SUDO_SHIM
    assert not (sudo.stat().st_mode & stat.S_ISUID)
    # sudoedit is a symlink to sudo, so it follows the shim rather than escaping.
    assert (root / "usr/bin/sudoedit").resolve() == sudo.resolve()
    assert sb.install_sudo_shim(root) is True, "must be idempotent"


def test_a_legacy_cached_rootfs_is_purged_on_clone(tmp_path):
    """Caches built before this change still carry sudo.real."""
    sb = _load_sandbox_mod()
    base = tmp_path / "base"
    (base / "usr/bin").mkdir(parents=True)
    (base / "usr/bin/sudo").write_text(sb._SUDO_SHIM)
    (base / "usr/bin/sudo.real").write_text("#!/bin/sh\necho real\n")
    (base / "usr/bin/sudo.real").chmod(0o4755)

    with sb.Workspace(base, clone=True, root=tmp_path / "clone") as ws:
        assert not (ws.root / "usr/bin/sudo.real").exists()
        assert (ws.root / "usr/bin/sudo").read_text() == sb._SUDO_SHIM
    # The SHARED base cache must not be mutated under a concurrent reader.
    assert (base / "usr/bin/sudo.real").exists()


def test_sandbox_unavailable_degrades(monkeypatch):
    """When the sandbox is absent, the tool returns env_missing, never raises."""
    mod = _load_run_bash()
    # Force the loaded _sandbox to report unavailable regardless of the host.
    real_load = mod._load_sandbox

    def fake_load():
        sb = real_load()
        sb.sandbox_available = lambda: False
        return sb

    monkeypatch.setattr(mod, "_load_sandbox", fake_load)
    out = mod.run(script="ls", task_context={"item_id": "os_interaction:1"})
    assert "env_missing" in out


class _FakeWorkspace:
    init_runs = 0

    def __init__(self, base, clone=True, root=None):
        self.base = Path(base)
        self.clone = clone
        self.root = Path(root) if root else None

    def __enter__(self):
        shutil.copytree(self.base, self.root)
        return self

    @classmethod
    def attach(cls, root):
        return cls(root, clone=False, root=root)

    def run(self, script, timeout=120):
        if script == "INIT":
            type(self).init_runs += 1
            (self.root / "initialized").write_text("yes")
        return SimpleNamespace(exit_code=0, output="", timed_out=False)


def _fake_sandbox(cache_root: Path):
    base = cache_root / "_base"
    (base / "bin").mkdir(parents=True)
    return SimpleNamespace(
        cache_root=lambda: cache_root,
        file_lock=lambda path: __import__("contextlib").nullcontext(),
        ensure_os_rootfs=lambda: base,
        ensure_rootfs=lambda image: base,
        Workspace=_FakeWorkspace,
    )


def test_workspace_reattaches_from_disk_and_init_runs_once(tmp_path):
    mod1 = _load_run_bash()
    sb = _fake_sandbox(tmp_path / "cache")
    ctx = {"item_id": "task:one", "work_dir": str(tmp_path / "task-work")}
    _FakeWorkspace.init_runs = 0

    ws1, err1 = mod1._get_or_create_workspace(sb, "task:one", "INIT", ctx)
    assert err1 == ""
    (ws1.root / "persisted").write_text("value")

    # A fresh module represents the next short-lived synthesized-tool worker:
    # no Python object cache survives, only task_context/work_dir and disk state.
    mod2 = _load_run_bash()
    ws2, err2 = mod2._get_or_create_workspace(sb, "task:one", "INIT", ctx)
    assert err2 == ""
    assert ws2.root == Path(ctx["work_dir"]) / "lifelong-sandbox" / "rootfs"
    assert (ws2.root / "persisted").read_text() == "value"
    assert _FakeWorkspace.init_runs == 1


def test_partial_workspace_is_rebuilt_before_ready(tmp_path):
    mod = _load_run_bash()
    sb = _fake_sandbox(tmp_path / "cache")
    ctx = {"item_id": "partial", "work_dir": str(tmp_path / "task-work")}
    workspace = Path(ctx["work_dir"]) / "lifelong-sandbox"
    (workspace / "rootfs").mkdir(parents=True)
    (workspace / "rootfs" / "stale").write_text("partial")
    (workspace / "state.json").write_text(json.dumps({
        "status": "initializing", "item_id": "partial", "owner_pid": 999999,
    }))

    ws, err = mod._get_or_create_workspace(sb, "partial", "INIT", ctx)

    assert err == ""
    assert not (ws.root / "stale").exists()
    state = json.loads((workspace / "state.json").read_text())
    assert state["status"] == "ready"


def test_workspace_contract_resource_key_and_cleanup(tmp_path, monkeypatch):
    mod = _load_run_bash()
    sb = _fake_sandbox(tmp_path / "cache")
    ctx = {"item_id": "task:cleanup", "work_dir": str(tmp_path / "task-work")}
    monkeypatch.setattr(mod, "_load_sandbox", lambda: sb)
    workspace = Path(ctx["work_dir"]) / "lifelong-sandbox"
    (workspace / "rootfs").mkdir(parents=True)

    key = mod.workspace_resource_key(ctx)
    mod.cleanup_workspace(ctx)

    assert key == f"lifelong-sandbox:{workspace.resolve()}"
    assert not workspace.exists()
    assert (tmp_path / "cache" / "_base").exists()


# --------------------------------------------------------------------------
# 2. Sandbox-gated: real execution
# --------------------------------------------------------------------------
@_needs_sandbox
def test_init_runs_and_state_persists():
    """init runs once; a file it creates is visible to a later run_bash call,
    and a file created in one call persists into the next (upstream semantics)."""
    mod = _load_run_bash()
    ctx = {
        "item_id": "os_interaction:test_persist",
        "initialization_command_item": {"script": "mkdir -p /work && echo seeded > /work/init.txt"},
    }
    # First call: init already ran; verify the init file exists.
    out1 = mod.run(script="cat /work/init.txt", task_context=ctx)
    assert "exit code: 0" in out1
    assert "seeded" in out1
    # Create a new file in this call.
    out2 = mod.run(script="echo hello > /work/mine.txt && echo done", task_context=ctx)
    assert "exit code: 0" in out2 and "done" in out2
    # Next call sees the file from the previous call (persistent workspace).
    out3 = mod.run(script="cat /work/mine.txt", task_context=ctx)
    assert "hello" in out3


@_needs_sandbox
def test_failing_command_reports_nonzero():
    mod = _load_run_bash()
    ctx = {"item_id": "os_interaction:test_fail", "initialization_command_item": {"script": ""}}
    out = mod.run(script="cat /nonexistent_file_xyz", task_context=ctx)
    assert "exit code: 0" not in out
    assert "run_bash again" in out


@_needs_sandbox
def test_evaluation_info_is_never_used():
    """Even if evaluation_info is present, the tool ignores it (no leak)."""
    mod = _load_run_bash()
    ctx = {
        "item_id": "os_interaction:test_noleak",
        "initialization_command_item": {"script": ""},
        "evaluation_info": {"evaluation_command_item": {"script": "test -f /should_not_matter"}},
    }
    out = mod.run(script="echo ok", task_context=ctx)
    assert "exit code: 0" in out and "ok" in out
    assert "should_not_matter" not in out  # grading key never echoed


@_needs_sandbox
async def test_run_bash_end_to_end_via_executor(tmp_path):
    """The Executor injects task_context and run_bash runs real bash."""
    registry = ToolRegistry(data_dir=str(tmp_path / "tools"))
    sandbox = Sandbox(timeout=30, work_dir=str(tmp_path / "work"))
    ex = Executor(registry=registry, llm_client=MagicMock(), sandbox=sandbox)
    ex.set_work_dir(tmp_path / "work")
    registry.register(ToolEntry(
        id="seed_run_bash", name="run_bash", description="bash",
        source=ToolSource.USER, provenance="base",
        input_schema={"script": "str"}, code_path=str(_TOOL_PATH),
    ))
    ex.set_task_context({
        "item_id": "os_interaction:test_e2e",
        "initialization_command_item": {"script": "echo hi > /tmp/seed.txt"},
    })
    try:
        res = await ex.execute_tool("run_bash", {"script": "cat /tmp/seed.txt"})
        assert res.success is True
        assert "hi" in res.output
    finally:
        await ex.aclose()


async def test_executor_close_removes_task_workspace(tmp_path):
    """Task-finally close invokes run_bash's cleanup hook in the supervisor."""
    registry = ToolRegistry(data_dir=str(tmp_path / "tools"))
    sandbox = Sandbox(timeout=30, work_dir=str(tmp_path / "work"))
    ex = Executor(registry=registry, llm_client=MagicMock(), sandbox=sandbox)
    ex.set_work_dir(tmp_path / "work")
    registry.register(ToolEntry(
        id="seed_run_bash", name="run_bash", description="bash",
        source=ToolSource.USER, provenance="base",
        input_schema={"script": "str"}, code_path=str(_TOOL_PATH),
        # Read from the tool's OWN metadata, exactly as SeedRegistrar does: the
        # teardown only fires for a tool that declares itself workspace-scoped,
        # so a hand-built entry that hardcoded True would pass even if the
        # declaration were dropped from the tool.
        workspace_scoped=_load_run_bash().__TOOL_META__["workspace_scoped"],
    ))
    ex.set_task_context({"item_id": "os_interaction:test_cleanup"})
    workspace = tmp_path / "work" / "lifelong-sandbox"
    (workspace / "rootfs").mkdir(parents=True)

    # Start the lazy runner without requiring a usable user namespace/rootfs.
    await ex.execute_tool("run_bash", {"script": ""})
    await ex.aclose()

    assert not workspace.exists()
