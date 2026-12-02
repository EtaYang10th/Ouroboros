"""Framework-layer timeout guard for synthesized tools.

Synthesized (agent-authored) tools run in isolated call workers via
``Executor._exec_synthesized``. Before this runner, a synth tool that blocked
forever — e.g. ``subprocess.run(...)`` without a timeout, or a bare
``time.sleep``/spin — would freeze the single asyncio event loop and stall every
other concurrent task on it. The runner enforces
``worker.executor.synthesized_tool_timeout``; on expiry it returns a failure
ToolResult and kills the call worker's complete process group.

These tests are hermetic: no network, no LLM (a MagicMock client is enough
because the synthesized dispatch path never touches the model). Each writes a
tiny fake synth tool to disk, registers it, and drives it through the public
``execute_tool`` seam.
"""

from __future__ import annotations

import asyncio
import os
import time
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from ouroboros.core.sandbox import Sandbox
from ouroboros.evolution.tool_registry import ToolEntry, ToolRegistry, ToolSource
from ouroboros.runtime.worker import Executor

# --------------------------------------------------------------------------
# Fake synthesized tool bodies written to disk.
# --------------------------------------------------------------------------

# Blocks far longer than the (tiny) test timeout via a pure-python sleep. No
# child process, so it exercises the timeout path without residual cleanup.
_SLEEP_TOOL = '''\
"""Fake tool that blocks way past the timeout (no child process)."""
import time


def run(seconds: float = 4.0):
    time.sleep(seconds)
    return "should never be returned"
'''

# Returns quickly and normally — proves the guard is transparent on the happy
# path (existing semantics: success=True, output is str(result)).
_FAST_TOOL = '''\
"""Fake tool that returns immediately."""


def run(value: str = ""):
    return f"ok:{value}"
'''

_CONTEXT_TOOL = '''\
"""Echo worker-local cwd/temp context and a JSON-safe task context."""
import json
import os


def run(task_context=None):
    return json.dumps({
        "cwd": os.getcwd(),
        "tmp": os.environ.get("TMPDIR"),
        "context": task_context,
    }, sort_keys=True)
'''

# Spawns a long-lived CHILD process (a detached python sleep) and then blocks
# waiting on it WITHOUT a timeout — the exact shape of the real bug
# (subprocess.run without timeout). The child's pid is written to a file so the
# test can assert the framework reaped it after the timeout fired.
_CHILD_HANG_TOOL = '''\
"""Fake tool that forks a child and blocks on it forever (the real-bug shape)."""
import subprocess
import sys
from pathlib import Path

PID_FILE = Path.cwd() / "child_pid.txt"


def run(sleep_for: int = 120):
    proc = subprocess.Popen(
        [sys.executable, "-c", f"import time; time.sleep({sleep_for})"]
    )
    PID_FILE.write_text(str(proc.pid))
    # No timeout: this .wait() blocks until the child dies (or is killed).
    proc.wait()
    return "child finished"
'''


@pytest.fixture
def executor(tmp_path):
    registry = ToolRegistry(data_dir=str(tmp_path / "tools"))
    sandbox = Sandbox(timeout=30, work_dir=str(tmp_path / "work"))
    ex = Executor(registry=registry, llm_client=MagicMock(), sandbox=sandbox)
    ex.set_work_dir(tmp_path / "work")
    return ex


@pytest.fixture(autouse=True)
async def close_executor(request):
    """Ensure each test reaps its task-scoped supervisor."""
    yield
    ex = request.node.funcargs.get("executor")
    if ex is not None:
        await ex.aclose()


def _register(registry: ToolRegistry, tmp_path: Path, name: str, body: str) -> Path:
    """Write a synthesized tool to disk and register it. Returns its code_path."""
    code_path = tmp_path / f"{name}.py"
    code_path.write_text(body, encoding="utf-8")
    registry.register(ToolEntry(
        id=f"t_{name}",
        name=name,
        description="fake",
        source=ToolSource.SYNTHESIZED,
        input_schema={},
        code_path=str(code_path),
    ))
    return code_path


async def test_fast_tool_unchanged_on_happy_path(executor, tmp_path):
    """A quick-returning tool keeps its pre-guard semantics (success + output)."""
    _register(executor.tool_registry, tmp_path, "fast_tool", _FAST_TOOL)
    executor._synth_tool_timeout = 5

    res = await executor.execute_tool("fast_tool", {"value": "hi"})

    assert res.success is True
    assert res.output == "ok:hi"


@pytest.mark.parametrize("as_object", [False, True], ids=["dict", "object"])
@pytest.mark.parametrize("returned, expected_error", [
    (
        {"success": True, "entries": [], "error": "Directory not found: /app/workspace/dataset/img"},
        "Directory not found: /app/workspace/dataset/img",
    ),
    ({"errors": ["invalid parameter", "input missing"]}, "invalid parameter; input missing"),
    ({"errors": "input missing"}, "input missing"),
    ({"success": False}, "success=False"),
    ({"ok": False}, "ok=False"),
    ({"status": "error"}, "status=error"),
])
async def test_tool_self_reported_failure_reaches_executor(
    executor, tmp_path, returned, expected_error, as_object,
):
    body = (
        "from types import SimpleNamespace\n\n"
        f"def run():\n    result = {returned!r}\n"
        f"    return SimpleNamespace(**result) if {as_object!r} else result\n"
    )
    _register(executor.tool_registry, tmp_path, "reported_failure", body)

    res = await executor.execute_tool("reported_failure", {})

    assert res.success is False
    assert res.error == expected_error
    assert res.output


@pytest.mark.parametrize("as_object", [False, True], ids=["dict", "object"])
@pytest.mark.parametrize("returned", [
    {"feasible": False, "reason": "No feasible assignment", "errors": [], "error": ""},
    {"success": True, "ok": True, "status": "ok", "error": None},
    {"feasible": False, "issues": ["Insufficient stock"], "errors": [""]},
])
async def test_tool_business_result_is_not_execution_failure(
    executor, tmp_path, returned, as_object,
):
    body = (
        "from types import SimpleNamespace\n\n"
        f"def run():\n    result = {returned!r}\n"
        f"    return SimpleNamespace(**result) if {as_object!r} else result\n"
    )
    _register(executor.tool_registry, tmp_path, "business_result", body)

    res = await executor.execute_tool("business_result", {})

    assert res.success is True
    assert res.error == ""
    assert res.output


async def test_worker_cwd_env_and_json_context_are_isolated(executor, tmp_path):
    """Worker gets task cwd/temp while parent cwd/env remain byte-for-byte stable."""
    _register(executor.tool_registry, tmp_path, "context_tool", _CONTEXT_TOOL)
    executor.set_task_context({"nested": [1, {"ok": True}]})
    before_cwd = os.getcwd()
    before_env = {key: os.environ.get(key) for key in ("TMPDIR", "TEMP", "TMP")}

    res = await executor.execute_tool("context_tool", {})

    assert res.success is True
    assert f'"cwd": "{executor._work_dir}"' in res.output
    assert f'"tmp": "{executor._work_dir / ".tmp"}"' in res.output
    assert '"nested": [1, {"ok": true}]' in res.output
    assert os.getcwd() == before_cwd
    assert {key: os.environ.get(key) for key in before_env} == before_env


async def test_non_json_request_returns_clear_error(executor, tmp_path):
    """Non-JSON context is rejected before IPC instead of silently stringifying."""
    _register(executor.tool_registry, tmp_path, "json_error_tool", _FAST_TOOL)
    executor.set_task_context({"bad": object()})

    res = await executor.execute_tool("json_error_tool", {"value": "x"})

    assert res.success is False
    assert "not JSON serializable" in res.output


async def test_aclose_is_idempotent_and_reaps_supervisor(executor, tmp_path):
    """Task-finally cleanup stops the lazy supervisor and tolerates repeats."""
    psutil = pytest.importorskip("psutil")
    _register(executor.tool_registry, tmp_path, "close_tool", _FAST_TOOL)
    res = await executor.execute_tool("close_tool", {"value": "started"})
    assert res.success is True
    pid = executor._synth_runner.supervisor_pid
    assert pid and psutil.pid_exists(pid)

    await executor.aclose()
    await executor.aclose()

    deadline = time.monotonic() + 3
    while psutil.pid_exists(pid) and time.monotonic() < deadline:
        await asyncio.sleep(0.05)
    assert not psutil.pid_exists(pid)


async def test_blocking_tool_times_out_with_observation(executor, tmp_path):
    """A tool that blocks past the deadline returns a failure ToolResult."""
    _register(executor.tool_registry, tmp_path, "sleep_tool", _SLEEP_TOOL)
    executor._synth_tool_timeout = 1  # 1s deadline vs 30s sleep

    start = time.monotonic()
    res = await executor.execute_tool("sleep_tool", {"seconds": 4})
    elapsed = time.monotonic() - start

    # Returned promptly at the deadline, not after the full 30s sleep.
    assert elapsed < 10
    assert res.success is False
    # The observation names the tool, the timeout, and steers the agent to fix.
    assert "sleep_tool" in res.output
    assert "timeout" in res.output.lower()
    assert "1s" in res.output
    # Style parity with run_bash's timeout message.
    assert "did not finish within" in res.output


async def test_event_loop_not_frozen_during_blocking_tool(executor, tmp_path):
    """A blocking synth tool must NOT stall other coroutines on the same loop.

    This is the core regression: pre-guard, the synchronous run() froze the only
    event-loop thread and every other task with it. We run a blocking tool
    concurrently with a fast "heartbeat" coroutine and assert the heartbeat kept
    ticking WHILE the tool was still blocked.
    """
    _register(executor.tool_registry, tmp_path, "sleep_tool2", _SLEEP_TOOL)
    executor._synth_tool_timeout = 2

    ticks = 0

    async def heartbeat():
        nonlocal ticks
        # Should get many ticks during the 2s the tool is blocked.
        for _ in range(20):
            await asyncio.sleep(0.05)
            ticks += 1

    tool_coro = executor.execute_tool("sleep_tool2", {"seconds": 4})
    res, _ = await asyncio.gather(tool_coro, heartbeat())

    assert res.success is False
    # If the loop had been frozen by the sync run(), the heartbeat could not have
    # advanced. It completed all its ticks, proving the loop stayed live.
    assert ticks == 20


async def test_concurrent_fast_tools_progress_while_one_blocks(executor, tmp_path):
    """Other tasks' tools still complete while one task's tool is wedged."""
    _register(executor.tool_registry, tmp_path, "blocker", _SLEEP_TOOL)
    _register(executor.tool_registry, tmp_path, "quick", _FAST_TOOL)
    executor._synth_tool_timeout = 3

    async def run_blocker():
        return await executor.execute_tool("blocker", {"seconds": 4})

    async def run_quick():
        # Fires while the blocker is mid-flight; must not wait for the blocker.
        await asyncio.sleep(0.2)
        start = time.monotonic()
        r = await executor.execute_tool("quick", {"value": "z"})
        return r, time.monotonic() - start

    blocker_res, (quick_res, quick_elapsed) = await asyncio.gather(
        run_blocker(), run_quick()
    )

    assert blocker_res.success is False
    assert quick_res.success is True and quick_res.output == "ok:z"
    # Ordinary synthesized calls in one task do not serialize behind a blocker.
    assert quick_elapsed < 2


async def test_residual_child_process_is_reaped(executor, tmp_path):
    """On timeout the framework kills the child the tool forked and blocked on."""
    psutil = pytest.importorskip("psutil")
    _register(executor.tool_registry, tmp_path, "child_hang", _CHILD_HANG_TOOL)
    # The deadline must outlast fork + interpreter startup (so the child's pid is
    # published before the kill) while staying far below the child's own 120s
    # sleep. 4s clears startup on a loaded host; the test blocks for it, since
    # the timeout is the very thing under test.
    executor._synth_tool_timeout = 4

    res = await executor.execute_tool("child_hang", {"sleep_for": 120})
    assert res.success is False

    pid_file = executor._work_dir / "child_pid.txt"
    assert pid_file.exists(), "tool should have recorded its child pid"
    child_pid = int(pid_file.read_text().strip())

    # Give the reaper a moment to land the SIGKILL / zombie reap.
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        if not _pid_alive(psutil, child_pid):
            break
        await asyncio.sleep(0.1)

    assert not _pid_alive(psutil, child_pid), (
        f"child process {child_pid} spawned by the timed-out tool was not reaped"
    )


def _pid_alive(psutil, pid: int) -> bool:
    """True only if pid is a live, non-zombie process."""
    try:
        proc = psutil.Process(pid)
    except psutil.NoSuchProcess:
        return False
    try:
        return proc.status() != psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return False
