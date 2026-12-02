"""Hermetic tests for the lifelong execution seed tool `run_sql`.

Two layers:
  1. The tool's run() in isolation: SELECT returns rows, mutations report
     affected count + snapshot, bad SQL returns the DB error, missing table_info
     degrades gracefully.
  2. End-to-end through the Executor: register run_sql as a synthesized tool,
     set the task_context (as the Worker does per task), and confirm the
     injected table_info reaches the tool and drives a real SELECT.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from ouroboros.core.sandbox import Sandbox
from ouroboros.evolution.tool_registry import ToolEntry, ToolRegistry, ToolSource
from ouroboros.runtime.worker import Executor

_TOOL_PATH = (
    Path(__file__).resolve().parents[3]
    / "patch" / "lifelong_patch" / "base_SOP" / "tools" / "run_sql.py"
)

_TABLE_INFO = {
    "name": "payments",
    "column_info_list": [
        {"name": "id", "type": "INT"},
        {"name": "amount", "type": "INT"},
    ],
    "row_list": [[1, 100], [2, 250], [3, 100]],
}


def _load_run_sql():
    spec = importlib.util.spec_from_file_location("run_sql", _TOOL_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# --------------------------------------------------------------------------
# 1. Tool run() in isolation
# --------------------------------------------------------------------------
def test_meta_wellformed():
    mod = _load_run_sql()
    meta = mod.__TOOL_META__
    assert meta["name"] == "run_sql"
    assert meta["native"] is False  # synthesized: has run()
    assert "sql" in meta["input_schema"]
    assert hasattr(mod, "run")


@pytest.mark.parametrize(
    "sql,expected",
    [
        ("SELECT amount FROM payments WHERE id = 2", "(250,)"),
        ("SELECT COUNT(*) FROM payments WHERE amount = 100", "(2,)"),
    ],
)
def test_select_returns_rows(sql, expected):
    mod = _load_run_sql()
    out = mod.run(sql=sql, task_context={"table_info": _TABLE_INFO})
    assert expected in out


def test_update_reports_affected_and_snapshot():
    mod = _load_run_sql()
    out = mod.run(sql="UPDATE payments SET amount = 0 WHERE amount = 100", task_context={"table_info": _TABLE_INFO})
    assert "2 row(s) affected" in out
    assert "payments" in out and "row(s)" in out


def test_bad_sql_returns_error():
    mod = _load_run_sql()
    out = mod.run(sql="SELECT nonexistent_col FROM payments", task_context={"table_info": _TABLE_INFO})
    assert "SQL error" in out
    assert "run_sql again" in out


def test_missing_table_info_degrades():
    mod = _load_run_sql()
    out = mod.run(sql="SELECT 1", task_context={})
    assert "env_missing" in out
    assert "table_info" in out


def test_empty_sql_errors():
    mod = _load_run_sql()
    out = mod.run(sql="  ", task_context={"table_info": _TABLE_INFO})
    assert out.startswith("Error:") and "required" in out


# --------------------------------------------------------------------------
# 2. End-to-end through the Executor (task_context injection seam)
# --------------------------------------------------------------------------
@pytest.fixture
def executor(tmp_path):
    registry = ToolRegistry(data_dir=str(tmp_path / "tools"))
    sandbox = Sandbox(timeout=30, work_dir=str(tmp_path / "work"))
    ex = Executor(registry=registry, llm_client=MagicMock(), sandbox=sandbox)
    ex.set_work_dir(tmp_path / "work")
    registry.register(ToolEntry(
        id="seed_run_sql",
        name="run_sql",
        description="execute sql",
        source=ToolSource.USER,
        provenance="base",
        input_schema={"sql": "str - the SQL"},
        code_path=str(_TOOL_PATH),
    ))
    return ex


async def test_run_sql_end_to_end_via_executor(executor):
    """The Executor injects task_context and run_sql runs a real SELECT."""
    executor.set_task_context({"table_info": _TABLE_INFO})
    res = await executor.execute_tool("run_sql", {"sql": "SELECT SUM(amount) FROM payments"})
    assert res.success is True
    assert "(450,)" in res.output  # 100 + 250 + 100
