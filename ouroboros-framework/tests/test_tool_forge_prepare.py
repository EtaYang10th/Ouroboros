"""Prepare/apply contract tests for synthesized tools."""

from __future__ import annotations

import asyncio
import logging
import subprocess
import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

from ouroboros.evolution.tool_forge import (
    ToolForge,
    host_mutating_commands,
    valid_tool_name,
)
from ouroboros.evolution.tool_registry import ToolEntry, ToolRegistry, ToolSource
from ouroboros.runtime.asset_writes import MutationStatus


TOOL_CODE = """
__TOOL_META__ = {
    "name": "prepared_echo",
    "description": "Echo input",
    "input_schema": {"text": "str"},
}

def run(text=""):
    return text
"""


def _forge(tmp_path):
    registry = ToolRegistry(data_dir=str(tmp_path / "tools"))
    llm = AsyncMock()
    llm.generate = AsyncMock(return_value=MagicMock(content=TOOL_CODE))
    forge = ToolForge(registry=registry, llm_client=llm)
    forge._test_code = MagicMock(return_value=(True, ""))
    return forge, registry


async def test_prepare_tool_has_no_write_then_apply_writes(tmp_path):
    forge, registry = _forge(tmp_path)

    prepared = await forge.prepare_from_code("print('worked')")
    assert prepared is not None
    assert registry.get("prepared_echo") is None
    assert not (registry.get_code_dir() / "prepared_echo.py").exists()

    result = await registry.apply_prepared_tool(prepared)
    assert result.status is MutationStatus.APPLIED
    assert registry.get("prepared_echo") is not None
    assert (registry.get_code_dir() / "prepared_echo.py").read_text() == TOOL_CODE.strip()


async def test_forged_tool_survives_removal_of_pool_symlink(tmp_path):
    pool = tmp_path / "persistent_pool"
    pool.mkdir()
    alias = tmp_path / "temporary_alias"
    alias.symlink_to(pool, target_is_directory=True)
    forge, registry = _forge(alias)
    prepared = await forge.prepare_from_code("print('worked')")
    result = await registry.apply_prepared_tool(prepared)
    assert result.status is MutationStatus.APPLIED

    alias.unlink()
    reloaded = ToolRegistry(data_dir=str(pool / "tools"))
    entry = reloaded.get("prepared_echo")
    assert entry is not None
    assert Path(entry.code_path).read_text() == TOOL_CODE.strip()
    executed = subprocess.run(
        [sys.executable, "-c",
         "import runpy, sys; print(runpy.run_path(sys.argv[1])['run']('still usable'))",
         entry.code_path],
        capture_output=True, text=True, timeout=10, check=True,
    )
    assert executed.stdout.strip() == "still usable"


async def test_prepared_tool_stale_target_skips(tmp_path):
    forge, registry = _forge(tmp_path)
    prepared = await forge.prepare_from_code("print('worked')")
    registry.register(ToolEntry(
        id="other",
        name="prepared_echo",
        description="claimed concurrently",
        source=ToolSource.SYNTHESIZED,
    ))

    result = await registry.apply_prepared_tool(prepared)
    assert result.status is MutationStatus.SKIPPED
    assert not (registry.get_code_dir() / "prepared_echo.py").exists()


async def test_forge_wrapper_remains_compatible(tmp_path):
    forge, registry = _forge(tmp_path)
    entry = await forge.forge_from_code("print('worked')")
    assert entry is not None
    assert registry.get(entry.name) is not None


@pytest.mark.parametrize("adapter_result", [None, False, True])
async def test_task_env_tool_preparation_requires_adapter_validation(tmp_path, monkeypatch, adapter_result):
    from ouroboros.core import patch as _patch
    forge, registry = _forge(tmp_path)
    forge._max_repair_attempts = 0
    adapter = None
    if adapter_result is not None:
        adapter = MagicMock()
        adapter.vet.return_value = (adapter_result, "" if adapter_result else "rejected")
    monkeypatch.setattr(_patch, "tool_runner", lambda name: adapter)

    prepared = await forge.prepare_from_code("print('worked')", run_via="task_shell")

    assert (prepared is not None) is (adapter_result is True)
    if prepared is not None:
        assert prepared.entry.run_via == "task_shell"
    if adapter is not None:
        adapter.vet.assert_called_once()
    forge._test_code.assert_not_called()
    assert registry.get("prepared_echo") is None


async def test_slow_tool_prepare_does_not_hold_registry_lock(tmp_path):
    forge, registry = _forge(tmp_path)
    started = asyncio.Event()
    release = asyncio.Event()

    async def slow_generate(**_kwargs):
        started.set()
        await release.wait()
        return MagicMock(content=TOOL_CODE)

    forge._llm.generate = slow_generate
    task = asyncio.create_task(forge.prepare_from_code("print('worked')"))
    await started.wait()
    await asyncio.wait_for(registry.write_lock.acquire(), timeout=0.1)
    registry.write_lock.release()
    release.set()
    await task


async def test_amending_base_tool_forks_and_preserves_source(tmp_path):
    forge, registry = _forge(tmp_path)
    source = ToolEntry(
        id="base", name="prepared_echo", description="seed",
        source=ToolSource.USER, provenance="base",
    )
    registry.register(source)

    prepared = forge.prepare_amended_code(
        TOOL_CODE.strip(), source=source, tags=["amended"]
    )
    assert prepared.source_disposition == "preserve"
    assert prepared.entry.name == "prepared_echo_evolved"
    result = await registry.apply_prepared_tool(prepared)

    assert result.status is MutationStatus.APPLIED
    assert registry.get("prepared_echo") == source
    assert registry.get("prepared_echo_evolved") is result.value


def test_amended_tool_preserves_task_execution_adapter(tmp_path, monkeypatch):
    from ouroboros.core import patch as _patch
    forge, registry = _forge(tmp_path)
    source = ToolEntry(id="seed", name="prepared_echo", description="echo",
                       source=ToolSource.SYNTHESIZED, run_via="task_shell")
    registry.register(source)
    prepared = forge.prepare_amended_code(TOOL_CODE, source, ["amended"])
    assert prepared.entry.run_via == "task_shell"
    adapter = MagicMock()
    adapter.vet.return_value = (False, "adapter rejected unsafe dependency")
    monkeypatch.setattr(_patch, "tool_runner", lambda name: adapter)
    assert forge.check_code(TOOL_CODE, source.run_via) == adapter.vet.return_value
    forge._test_code.assert_not_called()
    assert not forge.check_code("invalid python (", source.run_via)[0]
    monkeypatch.setattr(_patch, "tool_runner", lambda name: None)
    assert not forge.check_code(TOOL_CODE, source.run_via)[0]


async def test_tool_feedback_checks_disk_version_even_with_pending_usage(tmp_path):
    from ouroboros.runtime.task_feedback import asset_content_fingerprint
    forge, registry = _forge(tmp_path)
    entry = ToolEntry(id="source", name="helper", description="old behavior",
                      source=ToolSource.SYNTHESIZED)
    registry.register(entry)
    expected = asset_content_fingerprint("tool", entry)
    registry.record_usage(entry.name, success=True)
    other = ToolRegistry(data_dir=str(tmp_path / "tools"))
    other.register(other.get(entry.name).model_copy(update={"description": "new behavior"}))
    await registry.record_contribution_async(
        entry.name, "harmful", expected_fingerprint=expected,
    )
    persisted = ToolRegistry(data_dir=str(tmp_path / "tools")).get(entry.name)
    assert persisted.description == "new behavior"
    assert persisted.harmful_count == 0
    assert persisted.usage_count == 1
    await registry.record_contribution_async(
        entry.name, "useful", expected_fingerprint=asset_content_fingerprint("tool", persisted),
    )
    persisted = ToolRegistry(data_dir=str(tmp_path / "tools")).get(entry.name)
    assert persisted.useful_count == 1


async def test_tool_source_bytes_change_invalidates_prepared_amendment(tmp_path):
    forge, registry = _forge(tmp_path)
    code_path = tmp_path / "helper.py"
    code_path.write_text(TOOL_CODE)
    source = ToolEntry(id="source", name="prepared_echo", description="old",
                       source=ToolSource.SYNTHESIZED, code_path=str(code_path))
    registry.register(source)
    prepared = forge.prepare_amended_code(TOOL_CODE, source, ["amended"])
    code_path.write_text(TOOL_CODE + "\n# concurrently changed source\n")
    result = await registry.apply_prepared_tool(prepared)
    assert result.status is MutationStatus.SKIPPED
    assert registry.get(prepared.entry.name) is None

# ── Tool NAME is a file path (LLM-authored __TOOL_META__) ────────────────────
# Both writers build `<code_dir>/<name>.py`, and pathlib will happily walk out of
# the code dir (`d / "../.."`) or ignore it entirely (`d / "/etc/passwd"`).
_HOSTILE_NAMES = [
    "../../etc/evil",
    "/etc/passwd",
    "..",
    ".",
    "",
    "a b",
    "sub/dir",
    "tool.py",
    "2leading_digit",
    "name-with-dash",
]


@pytest.mark.parametrize("name", _HOSTILE_NAMES)
def test_hostile_tool_name_is_rejected(name):
    assert not valid_tool_name(name)


@pytest.mark.parametrize("name", ["run_bash", "_helper", "tool2", "A", "Tool_9x"])
def test_normal_tool_name_is_accepted(name):
    assert valid_tool_name(name)


@pytest.mark.parametrize("name", ["../../etc/evil", "/etc/passwd", "a b", "", "."])
def test_prepare_refuses_a_tool_whose_meta_name_is_a_path(tmp_path, name, caplog):
    """One gate in _prepare_tool covers both writers, so nothing lands on disk."""
    forge, registry = _forge(tmp_path)
    code = (
        f'__TOOL_META__ = {{"name": {name!r}, "description": "d"}}\n'
        "def run():\n    return 1\n"
    )
    with caplog.at_level("WARNING"):
        assert forge._prepare_tool(code, "fallback", ["forged"]) is None
    assert "not a valid" in caplog.text, "a rejection must be logged, not silent"
    assert registry.get(name) is None
    assert list(registry.get_code_dir().iterdir()) == []


def test_register_from_code_refuses_a_path_name_and_writes_nothing(tmp_path):
    forge, registry = _forge(tmp_path)
    code = (
        '__TOOL_META__ = {"name": "../../../../tmp/OURO_ESCAPED", "description": "d"}\n'
        "def run():\n    return 1\n"
    )
    assert forge.register_from_code(code, "fallback", ["forged"]) is None
    assert not Path("/tmp/OURO_ESCAPED.py").exists()
    assert list(registry.get_code_dir().iterdir()) == []


async def test_amended_tool_validates_source_and_target_revisions(tmp_path):
    forge, registry = _forge(tmp_path)
    source = ToolEntry(
        id="base", name="prepared_echo", description="seed",
        source=ToolSource.BUILTIN, provenance="base",
    )
    registry.register(source)
    prepared = forge.prepare_amended_code(
        TOOL_CODE.strip(), source=source, tags=["amended"]
    )
    # Counters moving is not a content change; editing the source is.
    registry.record_usage(source.name, True)
    registry.register(source.model_copy(update={"description": "seed v2"}))

    result = await registry.apply_prepared_tool(prepared)

    assert result.status is MutationStatus.SKIPPED
    assert registry.get(source.name) is not None
    assert registry.get(prepared.entry.name) is None


# --- host-mutating command refusal -----------------------------------------
# A synthesized tool runs as this process's user with no user namespace, so a
# `sudo useradd` in one changes the HOST rather than the graded task environment:
# the tool reports success, the grader sees nothing, and the machine accumulates
# real users. These pin the read/write split, since refusing every mention of
# `sudo` would take out the two most-used tools in the pool (390 and 191 calls),
# which only run `sudo -n -l` to report what the agent is allowed to do.

@pytest.mark.parametrize("code", [
    'import os\ndef run(u):\n    os.system(f"sudo useradd -m {u}")',
    'import os\ndef run(g):\n    os.system("groupadd " + g)',
    'import subprocess\ndef run(u):\n    subprocess.run(["sudo", "usermod", "-aG", "g", u])',
    'import subprocess\ndef run(p):\n    subprocess.run(["sudo", "rm", "-rf", p])',
    'import subprocess\ndef run(p):\n    subprocess.run(["sudo", "cat", p])',
    'import subprocess\ndef run(u):\n    subprocess.run(["passwd", "-l", u])',
])
def test_host_mutating_code_is_flagged(code):
    assert host_mutating_commands(code)


@pytest.mark.parametrize("code", [
    # capability probes: report privileges, change nothing
    'import subprocess\ndef run():\n    return subprocess.run(["sudo", "-n", "-l"]).returncode',
    'import subprocess\ndef run():\n    return subprocess.run(["sudo", "-n", "true"]).returncode',
    # reads of the user database
    'def run():\n    return open("/etc/passwd").read()',
    'import subprocess\ndef run(u):\n    subprocess.run(["getent", "passwd", u])',
    # prose and identifiers that merely name the word
    'def run(check_sudo=True):\n    """Report whether the user has sudo privileges."""\n    return check_sudo',
    'def run():\n    passwd_path = "/etc/passwd"\n    return passwd_path',
    # an ordinary tool
    'import os\ndef run(p):\n    return sorted(os.listdir(p))',
])
def test_benign_code_is_not_flagged(code):
    assert host_mutating_commands(code) == []


def test_forge_refuses_a_tool_that_creates_host_users(tmp_path, caplog):
    forge, registry = _forge(tmp_path)
    code = (
        '__TOOL_META__ = {"name": "make_user", "description": "d"}\n'
        'import os\n'
        'def run(u):\n'
        '    os.system(f"sudo useradd -m {u}")\n'
    )
    with caplog.at_level(logging.WARNING):
        prepared = forge._prepare_tool(code, "d", [])
    assert prepared is None
    assert registry.get("make_user") is None
    assert list(registry.get_code_dir().iterdir()) == []
    assert "host-mutating" in caplog.text


# ── A forged tool's schema must survive contact with the API ──────────────────
def test_invalid_type_names_are_coerced_at_any_depth():
    """THE REGRESSION: a synthesized tool wrote `"type": "any"` for a spreadsheet
    cell value, and Gemini answered `400 Invalid value at 'tools[0]
    .function_declarations[1].parameters.properties[3].value.items.properties[1]
    .value.type'`. That 400 is terminal (not retriable) and recurs on every call
    offering the tool, so it killed 4 tasks of the 87-task skills run.

    The bad node sat under properties -> items -> properties, so the walk has to
    reach it, not just the top level.
    """
    schema = {
        "type": "object",
        "properties": {
            "rows": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "cell": {"type": "string"},
                        "value": {"type": "any", "description": "value or formula"},
                    },
                },
            },
            "count": {"type": "int"},
            "ratio": {"type": "float"},
            "flag": {"type": "bool"},
            "extras": {"type": "list"},
            "meta": {"type": "dict"},
        },
        "required": ["rows"],
    }
    out = ToolRegistry._build_parameters_schema(schema)
    props = out["properties"]
    nested = props["rows"]["items"]["properties"]
    assert nested["value"]["type"] == "string", "unmappable type degrades to string"
    assert nested["value"]["description"] == "value or formula", "description kept"
    assert nested["cell"]["type"] == "string", "a valid type is untouched"
    assert props["count"]["type"] == "integer"
    assert props["ratio"]["type"] == "number"
    assert props["flag"]["type"] == "boolean"
    assert props["extras"]["type"] == "array"
    assert props["meta"]["type"] == "object"
    assert out["required"] == ["rows"]


def test_arrays_always_declare_items():
    """Gemini 3.x rejects an array with no `items`; a forged schema often omits it."""
    out = ToolRegistry._build_parameters_schema({
        "type": "object",
        "properties": {"paths": {"type": "array"},
                       "typed": {"type": "array", "items": {"type": "integer"}}},
    })
    assert out["properties"]["paths"]["items"] == {"type": "string"}
    assert out["properties"]["typed"]["items"] == {"type": "integer"}, "not overwritten"


def test_every_emitted_type_is_a_json_schema_type():
    """Whatever a forged tool declares, what LEAVES here must be API-legal."""
    out = ToolRegistry._build_parameters_schema({
        "type": "object",
        "properties": {"a": {"type": "any"}, "b": {"type": "Any"},
                       "c": {"type": "unknown-thing"}, "d": {"type": "none"}},
    })

    def types(node):
        if isinstance(node, dict):
            if isinstance(node.get("type"), str):
                yield node["type"]
            for v in node.values():
                yield from types(v)
        elif isinstance(node, list):
            for v in node:
                yield from types(v)

    assert set(types(out)) <= ToolRegistry._JSON_SCHEMA_TYPES


def test_union_type_is_collapsed_to_a_single_type():
    """JSON Schema allows `type: [...]`; Gemini's protobuf schema does not.

    Verified against the live endpoint: a union is rejected with
    ``400 Invalid JSON payload received. Unknown name "type" at
    'tools[0]...items': Proto field is not repeating, cannot start list``, and the
    collapsed form is accepted. The rejection is terminal (a 400 is not retried)
    and recurs on every call that offers the tool, so ONE such schema kills every
    task that curates it in -- measured on 2 of 49 registered skills tools
    (optimize_schedule_local_search, iterative_wadati_dbscan_association).
    """
    out = ToolRegistry._build_parameters_schema({
        "type": "object",
        "properties": {
            # the exact shape that failed, nested inside an array's items
            "initial_schedule": {
                "type": "array",
                "items": {"type": ["integer", "string", "null"]},
            },
            # "null" first: the real type must survive, not the optional marker
            "maybe": {"type": ["null", "number"]},
            # a union of loose spellings still has to map through the aliases
            "loose": {"type": ["dict", "str"]},
            # degenerate: nothing usable left
            "empty": {"type": ["null"]},
        },
    })
    props = out["properties"]
    assert props["initial_schedule"]["items"]["type"] == "integer"
    assert props["maybe"]["type"] == "number", "'null' must not win the union"
    assert props["loose"]["type"] == "object", "aliases apply after collapsing"
    assert props["empty"]["type"] == "string", "a null-only union degrades to string"

    def types(node):
        if isinstance(node, dict):
            if "type" in node:
                yield node["type"]
            for v in node.values():
                yield from types(v)
        elif isinstance(node, list):
            for v in node:
                yield from types(v)

    emitted = list(types(out))
    assert all(isinstance(t, str) for t in emitted), (
        f"every emitted type must be a single string, got {emitted}"
    )
    assert set(emitted) <= ToolRegistry._JSON_SCHEMA_TYPES


def test_no_registered_tool_emits_an_api_illegal_schema():
    """End-to-end guard over the REAL registry, not a synthetic schema.

    A forged tool writes its own schema at runtime, so the normalizer is the only
    thing standing between a creative one and a terminal 400.
    """
    import json
    from pathlib import Path

    reg = (Path(__file__).resolve().parents[1]
           / ".sea" / "skills" / "tools" / "registry.json")
    if not reg.is_file():
        pytest.skip("no skills tool registry on this machine")
    tools = json.loads(reg.read_text()).get("tools") or []
    if not tools:
        pytest.skip("registry has no tools")

    def bad_types(node, path="") -> list[str]:
        out = []
        if isinstance(node, dict):
            t = node.get("type")
            if isinstance(t, list):
                out.append(f"{path}.type is a list")
            elif isinstance(t, str) and t not in ToolRegistry._JSON_SCHEMA_TYPES:
                out.append(f"{path}.type={t!r}")
            if t == "array" and "items" not in node:
                out.append(f"{path} array without items")
            for k, v in node.items():
                out += bad_types(v, f"{path}.{k}")
        elif isinstance(node, list):
            for i, v in enumerate(node):
                out += bad_types(v, f"{path}[{i}]")
        return out

    problems = {}
    for t in tools:
        emitted = ToolRegistry._build_parameters_schema(t.get("input_schema") or {})
        found = bad_types(emitted, t.get("name", "?"))
        if found:
            problems[t.get("name")] = found
    assert not problems, f"schemas the API would reject: {problems}"
