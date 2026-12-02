"""Task-end teardown is dispatched per DECLARING tool, not per tool name.

Dispatching on a hardcoded tool name would leak every other patch's per-task
resource, and the leak is silent: the tool works, the task scores, and the pool
behind it runs out (AppWorld's seed tool leases one environment server per task, so
its slots stay pinned while later tasks see "no environment available").

Two properties are pinned here, and both are about the LOOP rather than about any
one tool:

1. every tool that declares ``cleanup_workspace`` is torn down, exactly once;
2. one tool's teardown blowing up neither skips another tool's nor prevents the
   supervisor from being reaped.

The fake tools are written to real files with ``provenance="base"``, because
``tool_hooks.load_hook_module`` refuses anything else — a fake that skipped that
would make these tests pass without the hook ever loading.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from ouroboros.core.sandbox import Sandbox
from ouroboros.evolution.tool_registry import ToolEntry, ToolRegistry, ToolSource
from ouroboros.runtime.worker import Executor

#: A tool whose teardown leaves proof it ran, in a place the test can read. The
#: marker is named after the tool so two of these cannot be confused.
_TOOL = '''\
from pathlib import Path

__TOOL_META__ = {{"name": "{name}", "workspace_scoped": True}}


def workspace_resource_key(task_context):
    return "{name}:" + str(task_context.get("item_id", ""))


def cleanup_workspace(task_context):
    marker = Path(task_context["marker_dir"]) / "{name}.cleaned"
    marker.write_text(marker.name + "\\n" if not marker.exists() else "AGAIN\\n")


def run(**kwargs):
    return "ok"
'''

#: Declares the hook and always fails in it. A teardown CAN fail for real (a dead
#: server, a busy mount), and that must stay one tool's problem.
_RAISING_TOOL = '''\
__TOOL_META__ = {"name": "explodes", "workspace_scoped": True}


def cleanup_workspace(task_context):
    raise RuntimeError("teardown exploded")


def run(**kwargs):
    return "ok"
'''

#: Declares the serialization key and NO teardown: the shape of a tool whose
#: workspace IS its graded submission. It must not be dispatched at all.
_NO_TEARDOWN_TOOL = '''\
__TOOL_META__ = {"name": "keeper", "workspace_scoped": True}


def workspace_resource_key(task_context):
    return "keeper"


def run(**kwargs):
    return "ok"
'''


def _register(registry: ToolRegistry, tools_dir: Path, name: str, body: str) -> Path:
    """Write a seed tool to disk and register it the way SeedRegistrar would."""
    path = tools_dir / f"{name}.py"
    path.write_text(body, encoding="utf-8")
    registry.register(ToolEntry(
        id=f"seed_{name}", name=name, description=name,
        source=ToolSource.USER, provenance="base",
        input_schema={}, code_path=str(path),
        workspace_scoped=True,
    ))
    return path


@pytest.fixture()
def executor(tmp_path):
    """An Executor with an empty registry, pinned to a private work dir."""
    registry = ToolRegistry(data_dir=str(tmp_path / "tools"))
    ex = Executor(
        registry=registry,
        llm_client=MagicMock(),
        sandbox=Sandbox(timeout=30, work_dir=str(tmp_path / "work")),
    )
    ex.set_work_dir(tmp_path / "work")
    return ex


class _RecordingRunner:
    """A stand-in supervisor recording what aclose dispatched.

    ``fail_for`` names tools whose dispatch raises, which the real runner cannot
    be made to do -- it flattens a tool's exception into a result payload. The
    failure being *raised* is the harder case for the loop, so it is the one worth
    pinning.
    """

    def __init__(self, fail_for: tuple[str, ...] = ()) -> None:
        self.calls: list[tuple[str, str]] = []
        self.closed = 0
        self._fail_for = fail_for

    async def run(self, *, tool_name, code_path, tool_input, task_context,
                  resource_key=None, operation="call"):
        self.calls.append((tool_name, operation))
        if tool_name in self._fail_for:
            raise RuntimeError(f"{tool_name} dispatch failed")
        return {"output": "", "success": True, "error": ""}

    async def aclose(self) -> None:
        self.closed += 1


def _cleaned(runner: _RecordingRunner) -> list[str]:
    return sorted(name for name, op in runner.calls if op == "cleanup")


async def test_every_declaring_tool_is_torn_down_once(executor, tmp_path):
    """THE regression guard: the loop is over declarations, not over one name.

    Two tools each holding a per-task resource is the normal state of a run with
    more than one patch's seeds registered; under the old name check exactly one
    of them could ever be released.
    """
    tools_dir = tmp_path / "seeds"
    tools_dir.mkdir()
    markers = tmp_path / "markers"
    markers.mkdir()
    _register(executor.tool_registry, tools_dir, "alpha", _TOOL.format(name="alpha"))
    _register(executor.tool_registry, tools_dir, "beta", _TOOL.format(name="beta"))
    executor.set_task_context({"item_id": "i1", "marker_dir": str(markers)})

    # Real dispatch through the supervisor, so the subprocess path that actually
    # calls cleanup_workspace is the one under test.
    await executor.execute_tool("alpha", {})
    await executor.aclose()

    assert sorted(p.name for p in markers.iterdir()) == ["alpha.cleaned", "beta.cleaned"]
    assert [p.read_text().strip() for p in sorted(markers.iterdir())] == [
        "alpha.cleaned", "beta.cleaned",
    ], "a tool was torn down more than once"


async def test_a_tool_with_no_teardown_is_not_dispatched(executor, tmp_path):
    """Declaring a key is not declaring a teardown.

    A workspace that IS the graded submission must outlive its task, so an empty
    cleanup call for it is not harmless -- it would be a teardown this file's
    author never wrote.
    """
    tools_dir = tmp_path / "seeds"
    tools_dir.mkdir()
    _register(executor.tool_registry, tools_dir, "keeper", _NO_TEARDOWN_TOOL)
    _register(executor.tool_registry, tools_dir, "alpha", _TOOL.format(name="alpha"))
    executor.set_task_context({"item_id": "i1", "marker_dir": str(tmp_path)})
    runner = _RecordingRunner()
    executor._synth_runner = runner

    await executor.aclose()

    assert _cleaned(runner) == ["alpha"]


async def test_one_failing_teardown_blocks_neither_the_rest_nor_the_reap(
    executor, tmp_path,
):
    """aclose runs in the task boundary's `finally` and must not raise.

    A teardown that propagated would strand every LATER tool's resource and leave
    the synthesized-tool supervisor unreaped, turning one tool's bad day into a
    run-wide leak of both slots and processes.
    """
    tools_dir = tmp_path / "seeds"
    tools_dir.mkdir()
    for name in ("alpha", "explodes", "zeta"):
        body = _RAISING_TOOL if name == "explodes" else _TOOL.format(name=name)
        _register(executor.tool_registry, tools_dir, name, body)
    executor.set_task_context({"item_id": "i1", "marker_dir": str(tmp_path)})
    runner = _RecordingRunner(fail_for=("explodes",))
    executor._synth_runner = runner

    await executor.aclose()

    assert _cleaned(runner) == ["alpha", "explodes", "zeta"]
    assert runner.closed == 1


async def test_closing_twice_tears_down_once(executor, tmp_path):
    """The task boundary can be reached twice (a shielded cancel re-awaits it).

    Idempotence comes from handing the runner off in one swap, so the second call
    has nothing to dispatch through and returns.
    """
    tools_dir = tmp_path / "seeds"
    tools_dir.mkdir()
    _register(executor.tool_registry, tools_dir, "alpha", _TOOL.format(name="alpha"))
    executor.set_task_context({"item_id": "i1", "marker_dir": str(tmp_path)})
    runner = _RecordingRunner()
    executor._synth_runner = runner

    await executor.aclose()
    await executor.aclose()

    assert _cleaned(runner) == ["alpha"]
    assert runner.closed == 1


async def test_nothing_is_dispatched_when_no_tool_ever_ran(executor, tmp_path):
    """No supervisor means no tool call happened, so there is nothing to undo.

    Dispatching anyway would fork a subprocess purely to tear down a resource
    that was never acquired -- on every task that used no synthesized tool.
    """
    tools_dir = tmp_path / "seeds"
    tools_dir.mkdir()
    _register(executor.tool_registry, tools_dir, "alpha", _TOOL.format(name="alpha"))
    markers = tmp_path / "markers"
    markers.mkdir()
    executor.set_task_context({"item_id": "i1", "marker_dir": str(markers)})

    await executor.aclose()

    assert list(markers.iterdir()) == []
