"""Hermetic tests for the task_context injection seam.

The Executor forwards the current task's structured ``Task.context`` into a
synthesized tool's ``run()`` ONLY when that tool opts in by declaring a
``task_context`` parameter. This keeps the core task-agnostic: tools that do
not declare the parameter are invoked byte-for-byte as before.

These tests write two tiny fake synthesized tools to disk (one opting in, one
not), register them, set a task context on the Executor, and assert:
  (a) the opt-in tool receives the injected dict;
  (b) the plain tool runs unchanged (never sees the context);
  (c) with no context set, the opt-in tool receives an empty dict (never None
      unexpectedly / never crashes).

No network, no LLM: an Executor with a MagicMock client is enough because the
synthesized dispatch path never touches the model.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from ouroboros.core.sandbox import Sandbox
from ouroboros.evolution.tool_registry import ToolEntry, ToolRegistry, ToolSource
from ouroboros.runtime.worker import Executor

# --------------------------------------------------------------------------
# Fake synthesized tool bodies written to disk.
# --------------------------------------------------------------------------
_OPT_IN_TOOL = '''\
"""Fake tool that OPTS IN to task_context injection."""


def run(marker: str = "", task_context=None):
    ctx = task_context if task_context is not None else {}
    return f"marker={marker} table={ctx.get('table_info', 'MISSING')}"
'''

_PLAIN_TOOL = '''\
"""Fake tool that does NOT declare task_context (must be unaffected)."""


def run(marker: str = ""):
    return f"plain marker={marker}"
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
    """Reap each test's task-scoped synthesized-tool supervisor."""
    yield
    ex = request.node.funcargs.get("executor")
    if ex is not None:
        await ex.aclose()


def _register(registry: ToolRegistry, tmp_path: Path, name: str, body: str) -> None:
    """Write a synthesized tool to disk and register it with a code_path."""
    code_path = tmp_path / f"{name}.py"
    code_path.write_text(body, encoding="utf-8")
    registry.register(ToolEntry(
        id=f"t_{name}",
        name=name,
        description="fake",
        source=ToolSource.SYNTHESIZED,
        input_schema={"marker": "str - a marker"},
        code_path=str(code_path),
    ))


async def test_opt_in_tool_receives_task_context(executor, tmp_path):
    """A run() declaring task_context sees the dict set via set_task_context."""
    _register(executor.tool_registry, tmp_path, "ctx_tool", _OPT_IN_TOOL)
    executor.set_task_context({"table_info": {"name": "users"}})

    res = await executor.execute_tool("ctx_tool", {"marker": "hi"})

    assert res.success is True
    assert "marker=hi" in res.output
    # The injected context reached run() (not MISSING).
    assert "table={'name': 'users'}" in res.output


async def test_plain_tool_is_unaffected(executor, tmp_path):
    """A run() WITHOUT task_context is called exactly as before (no injection)."""
    _register(executor.tool_registry, tmp_path, "plain_tool", _PLAIN_TOOL)
    executor.set_task_context({"table_info": {"name": "users"}})

    # Would raise TypeError('unexpected keyword argument') if we injected blindly.
    res = await executor.execute_tool("plain_tool", {"marker": "hi"})

    assert res.success is True
    assert res.output == "plain marker=hi"


async def test_opt_in_tool_defaults_to_empty_when_unset(executor, tmp_path):
    """With no context set, the opt-in tool gets an empty dict, not a crash."""
    _register(executor.tool_registry, tmp_path, "ctx_tool2", _OPT_IN_TOOL)
    # No set_task_context() call: executor keeps its default {}.

    res = await executor.execute_tool("ctx_tool2", {"marker": "x"})

    assert res.success is True
    assert "table=MISSING" in res.output
