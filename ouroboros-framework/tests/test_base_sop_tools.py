"""Smoke tests for the seed tools under base_SOP/tools/.

Goal: verify every base_SOP tool can be invoked and returns a usable result
without crashing. The seed tools are designed to *degrade gracefully* — if an
API key, optional dependency, or external source is missing they return an
explanatory error string (often tagged `env_missing`) instead of raising. So a
"normal result" here means: a non-empty string is returned and no exception
escapes, for both the happy path and the degraded path.

This file covers the CORE base_SOP tools only. Domain-specific tools ship in
their patch's base_SOP/tools/ and are tested under that patch's own tests/.

Execution path exercised here (native builtin tools, metadata-only spec;
engine-executed): python_executor, file_read, file_write, web_search,
web_fetch, pip_install — called through Executor.execute_tool.

Network/credentialed paths are opt-in (set OURO_RUN_LIVE_TOOLS=1) so the default
run is hermetic and fast.
"""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from ouroboros.core.sandbox import Sandbox
from ouroboros.evolution.tool_registry import ToolEntry, ToolRegistry, ToolSource
from ouroboros.runtime.worker import Executor

# --------------------------------------------------------------------------
# Paths / constants
# --------------------------------------------------------------------------
TOOLS_DIR = Path(__file__).resolve().parent.parent / "base_SOP" / "tools"

# CORE seed tool spec files. All remaining core tools are native builtins
# (metadata-only spec; engine-executed). Domain-specific tools
# ship in their patch and are tested
# under that patch's own tests/.
NATIVE_BUILTIN = ["python_executor", "file_read", "file_write", "web_search", "web_fetch", "pip_install"]
ALL_TOOLS = NATIVE_BUILTIN

LIVE = os.environ.get("OURO_RUN_LIVE_TOOLS") == "1"
_live_only = pytest.mark.skipif(not LIVE, reason="Set OURO_RUN_LIVE_TOOLS=1 to exercise network/credentialed paths")


# --------------------------------------------------------------------------
# Helpers / fixtures
# --------------------------------------------------------------------------
def _load_tool_module(name: str):
    """Load a seed tool's module from disk (the same way the engine does)."""
    path = TOOLS_DIR / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def executor(tmp_path):
    """A real Executor wired to a fresh registry + sandbox, pinned to tmp.

    The builtin dispatch paths (file_*, python_executor, web_*) never touch the
    LLM, so a MagicMock client is enough and keeps construction offline.
    """
    registry = ToolRegistry(data_dir=str(tmp_path / "tools"))
    sandbox = Sandbox(timeout=30, work_dir=str(tmp_path / "work"))
    ex = Executor(registry=registry, llm_client=MagicMock(), sandbox=sandbox)
    ex.set_work_dir(tmp_path / "work")
    return ex


# --------------------------------------------------------------------------
# 1. Metadata: every seed tool declares a well-formed __TOOL_META__
# --------------------------------------------------------------------------
@pytest.mark.parametrize("name", ALL_TOOLS)
def test_tool_meta_is_wellformed(name):
    mod = _load_tool_module(name)
    meta = getattr(mod, "__TOOL_META__", None)
    assert isinstance(meta, dict), f"{name}: missing __TOOL_META__"
    assert meta["name"] == name
    assert meta["description"].strip(), f"{name}: empty description"
    assert isinstance(meta["input_schema"], dict) and meta["input_schema"]
    # All core tools are native builtins: metadata-only spec, no run().
    has_run = hasattr(mod, "run")
    assert meta.get("native") is True, f"{name}: native spec should set native=True"
    assert not has_run, f"{name}: native spec must not define run()"


# --------------------------------------------------------------------------
# 3. Native builtin tools: dispatched through Executor.execute_tool.
#    These run real local ops (python/file) or validate+degrade (web/pip)
#    without needing network in the default run.
# --------------------------------------------------------------------------
async def test_python_executor_runs_code(executor):
    result = await executor.execute_tool("python_executor", {"code": "print(6 * 7)"})
    assert result.success is True
    assert "42" in result.output


async def test_python_executor_captures_error(executor):
    result = await executor.execute_tool(
        "python_executor", {"code": "raise ValueError('boom')"}
    )
    assert result.success is False
    assert "ValueError" in result.output


async def test_file_write_then_read_roundtrip(executor):
    write_res = await executor.execute_tool(
        "file_write", {"path": "note.txt", "content": "hello tools"}
    )
    assert write_res.success is True
    assert "Written" in write_res.output

    read_res = await executor.execute_tool("file_read", {"path": "note.txt"})
    assert read_res.success is True
    assert read_res.output == "hello tools"


async def test_file_read_missing_path_errors(executor):
    res = await executor.execute_tool("file_read", {"path": ""})
    assert res.success is False
    assert "required" in res.output.lower()


async def test_file_read_nonexistent_is_graceful(executor):
    res = await executor.execute_tool("file_read", {"path": "does_not_exist.txt"})
    assert res.success is False
    assert "Error reading file" in res.output


# --------------------------------------------------------------------------
# 3b. file_write is confined to the sandbox working area.
#     Absolute paths used to be honored as-is, so an agent-authored file_write
#     could reach framework source, .env, or the evolved assets under .sea/.
#     Measured over 8501 recorded trajectories: every absolute write that
#     succeeded outside work_dir hit the HOST rather than the task sandbox the
#     agent believed it was in, so it polluted the host AND could not score.
#     Reads stay permissive (dataset/task paths legitimately live outside) and
#     only warn.
# --------------------------------------------------------------------------
async def test_file_write_absolute_inside_work_dir_is_allowed(executor, tmp_path):
    target = tmp_path / "work" / "sub" / "out.txt"
    res = await executor.execute_tool(
        "file_write", {"path": str(target), "content": "ok"}
    )
    assert res.success is True, res.output
    assert target.read_text() == "ok"


async def test_file_write_to_tmp_is_allowed(executor, tmp_path):
    import tempfile
    target = Path(tempfile.gettempdir()) / "ouro_test_write_allowed.txt"
    try:
        res = await executor.execute_tool(
            "file_write", {"path": str(target), "content": "ok"}
        )
        assert res.success is True, res.output
    finally:
        target.unlink(missing_ok=True)


@pytest.mark.parametrize("rel", ["nested/deep/file.txt", "plain.txt"])
async def test_file_write_relative_still_lands_in_work_dir(executor, tmp_path, rel):
    res = await executor.execute_tool("file_write", {"path": rel, "content": "ok"})
    assert res.success is True, res.output
    assert (tmp_path / "work" / rel).read_text() == "ok"


# What counts as "outside" here: TMPDIR on this deployment is itself under /tmp,
# so pytest's tmp_path is INSIDE an allowed root. The refusal cases below target
# the framework tree (where .env and .sea/ live) — the thing the guard exists to
# protect — and assert nothing is created there.
_FRAMEWORK_ROOT = Path(__file__).resolve().parent.parent


async def test_file_write_into_the_framework_tree_is_refused(executor):
    """This is the case that mattered: framework source, .env and .sea/."""
    forbidden = _FRAMEWORK_ROOT / "ouro_should_never_be_written.txt"
    res = await executor.execute_tool(
        "file_write", {"path": str(forbidden), "content": "pwned"}
    )
    assert res.success is False
    assert "outside the sandbox" in res.output
    assert not forbidden.exists()


async def test_file_write_to_dotenv_is_refused(executor):
    res = await executor.execute_tool(
        "file_write", {"path": str(_FRAMEWORK_ROOT / ".env"), "content": "pwned"}
    )
    assert res.success is False
    assert "outside the sandbox" in res.output


async def test_file_write_cannot_traverse_out_of_the_allowed_roots(executor):
    """`..` must be resolved BEFORE the containment decision, not after."""
    escaped = str(_FRAMEWORK_ROOT / "ouroboros" / ".." / "ouro_dotdot_escape.txt")
    res = await executor.execute_tool(
        "file_write", {"path": escaped, "content": "pwned"}
    )
    assert res.success is False
    assert not (_FRAMEWORK_ROOT / "ouro_dotdot_escape.txt").exists()


async def test_file_read_outside_the_sandbox_still_works(executor, caplog):
    """Reads must NOT be broken: dataset and task paths live outside work_dir."""
    existing = _FRAMEWORK_ROOT / "ouroboros" / "runtime" / "builtin_tools.py"
    with caplog.at_level("WARNING"):
        res = await executor.execute_tool("file_read", {"path": str(existing)})
    assert res.success is True
    assert "BuiltinTools" in res.output
    assert "outside the sandbox roots" in caplog.text, "must be logged, not silent"


async def test_web_search_missing_query_errors(executor):
    res = await executor.execute_tool("web_search", {"query": ""})
    assert res.success is False
    assert "required" in res.output.lower()


async def test_web_fetch_missing_url_errors(executor):
    res = await executor.execute_tool("web_fetch", {"url": ""})
    assert res.success is False
    assert "required" in res.output.lower()


async def test_pip_install_missing_package_errors(executor):
    res = await executor.execute_tool("pip_install", {"package": ""})
    assert res.success is False
    assert "required" in res.output.lower()


async def test_unknown_tool_is_reported(executor):
    res = await executor.execute_tool("no_such_tool", {})
    assert res.success is False
    assert "Unknown tool" in res.output


# --------------------------------------------------------------------------
# 4. Live paths (opt-in): real network / credentialed calls.
#    Run with: OURO_RUN_LIVE_TOOLS=1 pytest tests/test_base_sop_tools.py
# --------------------------------------------------------------------------
@_live_only
async def test_web_fetch_live(executor):
    res = await executor.execute_tool("web_fetch", {"url": "https://example.com"})
    assert res.success is True
    assert res.output.strip()


@_live_only
async def test_web_search_live(executor):
    res = await executor.execute_tool("web_search", {"query": "python language"})
    assert isinstance(res.output, str) and res.output.strip()


# --------------------------------------------------------------------------
# 5. OpenAI tools-schema generation (hermetic): BOTH input_schema conventions
#    must emit correct parameter names. Regression guard for the bug where a
#    forged tool's full JSON Schema ({"type","properties","required"}) was
#    iterated at the top level and emitted "type"/"properties"/"required" AS
#    parameter names, so the model called the tool with bogus args.
# --------------------------------------------------------------------------
def test_schema_flat_input(tmp_path):
    """Flat shorthand input_schema -> typed properties + required."""
    reg = ToolRegistry(data_dir=str(tmp_path / "tools"))
    reg.register(ToolEntry(
        id="t_flat", name="flat_tool", description="d", source=ToolSource.SYNTHESIZED,
        input_schema={"code": "str - the code", "verbose": "bool (optional)"},
        code_path=str(tmp_path / "x.py"),
    ))
    params = next(
        t["function"]["parameters"]
        for t in reg.get_openai_tools_schema(names=["flat_tool"])
    )
    assert set(params["properties"].keys()) == {"code", "verbose"}
    assert params["properties"]["verbose"]["type"] == "boolean"
    assert params["required"] == ["code"]  # "optional" entry not required


def test_schema_full_jsonschema_passthrough(tmp_path):
    """Full JSON Schema input_schema (forged tools) -> passed through, NOT
    flattened into bogus 'type'/'properties'/'required' parameter names."""
    reg = ToolRegistry(data_dir=str(tmp_path / "tools"))
    reg.register(ToolEntry(
        id="t_full", name="forged_tool", description="d", source=ToolSource.SYNTHESIZED,
        input_schema={
            "type": "object",
            "properties": {
                "frames_dir": {"type": "string", "description": "dir"},
                "columns": {"type": "integer", "description": "cols", "default": 2},
            },
            "required": ["frames_dir"],
        },
        code_path=str(tmp_path / "y.py"),
    ))
    params = next(
        t["function"]["parameters"]
        for t in reg.get_openai_tools_schema(names=["forged_tool"])
    )
    # Real parameter names, NOT the JSON Schema keywords.
    assert set(params["properties"].keys()) == {"frames_dir", "columns"}
    assert "type" not in params["properties"]
    assert "properties" not in params["properties"]
    assert params["required"] == ["frames_dir"]

