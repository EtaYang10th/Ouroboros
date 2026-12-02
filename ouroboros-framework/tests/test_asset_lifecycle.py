"""Removal cascades, cross-process tombstones, event log, run_via dispatch."""

from __future__ import annotations

import json
from unittest.mock import AsyncMock, MagicMock

import pytest

from ouroboros.core import patch as _patch
from ouroboros.core.sandbox import Sandbox
from ouroboros.core.schemas import Memory, MemoryType
from ouroboros.evolution import asset_lifecycle
from ouroboros.evolution.skill_packer import SkillEntry, SkillPacker
from ouroboros.evolution.tool_registry import ToolEntry, ToolRegistry, ToolSource
from ouroboros.runtime import run_via
from ouroboros.runtime.worker import Executor


def _tool(name, provenance="evolved", **kw):
    return ToolEntry(id=name, name=name, description=name,
                     source=ToolSource.SYNTHESIZED if provenance == "evolved" else ToolSource.USER,
                     provenance=provenance, **kw)


async def _skill(packer, name, tools, provenance="evolved"):
    entry = SkillEntry(id=name, name=name, description="", tools=tools,
                       instructions="## Steps\n1. x", abstract=name,
                       abstract_embedding=[1.0], provenance=provenance)
    await packer.apply_prepared_create(await packer.prepare_create(entry))


@pytest.fixture
def stores(tmp_path):
    registry = ToolRegistry(data_dir=str(tmp_path / "tools"))
    packer = SkillPacker(data_dir=str(tmp_path / "skills"), llm_client=object())
    return registry, packer


async def test_retiring_a_tool_retires_evolved_skills_and_hides_dependants(stores):
    registry, packer = stores
    registry.register(_tool("parse_x"))
    await _skill(packer, "evolved_flow", ["parse_x"])
    await _skill(packer, "seed_flow", ["parse_x"], provenance="base")

    outcome = await asset_lifecycle.retire_tool(registry, packer, "parse_x", reason="crash-dominant")

    assert outcome["status"] == "retired"
    assert packer.get_skill("evolved_flow") is None
    assert packer.get_skill("seed_flow") is not None
    assert not asset_lifecycle.deliverable_skill(registry, packer.get_skill("seed_flow"))
    mem = Memory(type=MemoryType.TOOL, content="call parse_x first", tool_refs=["parse_x"])
    assert not asset_lifecycle.deliverable_memory(registry, mem)


async def test_governance_cannot_remove_a_base_tool(stores):
    registry, packer = stores
    registry.register(_tool("seed", provenance="base"))
    assert (await asset_lifecycle.retire_tool(registry, packer, "seed", "x"))["status"] == "refused_base"
    assert (await asset_lifecycle.retire_tool(
        registry, packer, "seed", "operator", allow_base=True
    ))["status"] == "retired"


async def test_tool_cascade_also_restores_memories_folded_into_the_skill(stores):
    registry, packer = stores
    registry.register(_tool("parse_x"))
    await _skill(packer, "evolved_flow", ["parse_x"])
    vault = MagicMock()
    vault.clear_promotions = AsyncMock(return_value=["m1"])
    outcome = await asset_lifecycle.retire_tool(registry, packer, "parse_x", "crash",
                                                vault=vault)
    vault.clear_promotions.assert_awaited_once_with("evolved_flow")
    assert {"kind": "memory", "name": "m1", "action": "restore"} in outcome["cascade"]


def test_run_via_result_survives_non_ascii_and_unserializable_values():
    import subprocess
    import sys

    def run_tool(source, args):
        text = run_via.program(source, args)
        out = subprocess.run([sys.executable, "-c", text], capture_output=True, text=True).stdout
        return run_via.parse(out)

    wide = run_tool("def run():\n    return {'t': '中文 ' * 2000}\n", {})
    assert wide is not None and wide["truncated"] and wide["result"].startswith('{"t": "中文')
    odd = run_tool("def run():\n    return {float('nan'): 1, (1, 2): 3}\n", {})
    assert odd is not None and not odd["ok"] and "unserializable" in odd["error"]


async def test_run_via_seed_check_refuses_the_hidden_source(tmp_path, monkeypatch):
    forged = tmp_path / "t.py"
    forged.write_text("import subprocess\ndef run():\n    return 1\n")
    registry = ToolRegistry(data_dir=str(tmp_path / "tools"))
    registry.register(_tool("seed", provenance="base", code_path=str(tmp_path / "seed.py")))
    registry.register(_tool("t", code_path=str(forged), run_via="seed"))
    adapter = run_via.RunVia(
        wrap=lambda p: {"code": p},
        check=lambda src: ("subprocess" not in src, "subprocess is not allowed"),
    )
    monkeypatch.setattr(_patch, "tool_runner", lambda name: adapter)
    executor = Executor(registry=registry, llm_client=MagicMock())
    result = await executor.execute_tool("t", {})
    assert not result.success and "subprocess is not allowed" in result.output


async def test_retiring_a_skill_makes_its_memories_promotable(stores):
    _, packer = stores
    await _skill(packer, "flow", [])
    vault = MagicMock()
    vault.clear_promotions = AsyncMock(return_value=["m1"])
    outcome = await asset_lifecycle.retire_skill(packer, vault, "flow", reason="harm")
    vault.clear_promotions.assert_awaited_once_with("flow")
    assert outcome["cascade"] == [{"kind": "memory", "name": "m1", "action": "restore"}]


def test_stale_process_cannot_write_a_removed_tool_back(tmp_path):
    a = ToolRegistry(data_dir=str(tmp_path / "tools"))
    a.register(_tool("t1"))
    b = ToolRegistry(data_dir=str(tmp_path / "tools"))
    assert a.unregister("t1", reason="retired")
    b.record_usage("t1", success=True)
    b.flush()
    on_disk = json.loads((tmp_path / "tools" / "registry.json").read_text())
    assert [t["name"] for t in on_disk["tools"]] == []
    assert "t1" in on_disk["tombstones"]
    assert b.get("t1") is None


def test_stale_counter_flush_keeps_other_process_content_and_counts(tmp_path):
    a = ToolRegistry(data_dir=str(tmp_path / "tools"))
    a.register(_tool("t1"))
    b = ToolRegistry(data_dir=str(tmp_path / "tools"))
    a.register(_tool("t1", run_via="run_task_bash"))
    a.record_usage("t1", success=True)
    a.flush()
    b.record_usage("t1", success=True)
    b.record_usage("t1", success=False)
    b.flush()
    record = json.loads((tmp_path / "tools" / "registry.json").read_text())["tools"][0]
    assert record["run_via"] == "run_task_bash"
    assert record["usage_count"] == 3
    assert b.get("t1").run_via == "run_task_bash"


async def test_prepared_tool_does_not_resurrect_a_removed_name(tmp_path):
    from ouroboros.evolution.tool_registry import PreparedTool
    from ouroboros.runtime.asset_writes import MutationStatus, PreparedRevision

    a = ToolRegistry(data_dir=str(tmp_path / "tools"))
    a.register(_tool("t1"))
    b = ToolRegistry(data_dir=str(tmp_path / "tools"))
    prepared = PreparedTool(
        entry=_tool("t1"), code="def run():\n    return 1\n",
        target_revision=PreparedRevision.capture(b.content_view(b.get("t1"))),
    )
    a.unregister("t1", reason="retired")
    result = await b.apply_prepared_tool(prepared)
    assert result.status is MutationStatus.SKIPPED
    assert b.get("t1") is None and b.is_tombstoned("t1")


def test_refresh_drops_tools_removed_elsewhere(tmp_path):
    a = ToolRegistry(data_dir=str(tmp_path / "tools"))
    a.register(_tool("t1"))
    b = ToolRegistry(data_dir=str(tmp_path / "tools"))
    a.unregister("t1")
    b.refresh_from_disk()
    assert b.get("t1") is None


def test_register_clears_tombstone(tmp_path):
    reg = ToolRegistry(data_dir=str(tmp_path / "tools"))
    reg.register(_tool("t1"))
    reg.unregister("t1")
    assert reg.is_tombstoned("t1")
    reg.register(_tool("t1"))
    assert not reg.is_tombstoned("t1")


def test_builtins_respect_tombstones(tmp_path):
    reg = ToolRegistry(data_dir=str(tmp_path / "tools"))
    reg.register_builtins()
    reg.unregister("web_search", reason="suppressed")
    again = ToolRegistry(data_dir=str(tmp_path / "tools"))
    again.register_builtins()
    assert again.get("web_search") is None


async def test_every_store_write_path_logs_an_event(stores):
    registry, packer = stores
    registry.register(_tool("t1"))
    registry.register(_tool("t1", run_via="run_task_bash"))
    await _skill(packer, "s1", [])
    await packer.amend("s1", "## Steps\n1. y")
    packer.unregister("s1", reason="r")
    registry.unregister("t1", reason="r")
    actions = [(e["kind"], e["name"], e["action"]) for e in registry.events.read()]
    assert actions == [
        ("tool", "t1", "create"), ("tool", "t1", "amend"),
        ("skill", "s1", "create"), ("skill", "s1", "amend"),
        ("skill", "s1", "retire"), ("tool", "t1", "retire"),
    ]


def test_counter_updates_are_not_events(stores):
    registry, _ = stores
    registry.register(_tool("t1"))
    registry.record_usage("t1", success=True)
    registry.record_injection(["t1"])
    registry.flush()
    assert len(registry.events.read()) == 1


async def test_run_via_tool_executes_through_its_seed(tmp_path, monkeypatch):
    seed = tmp_path / "fake_shell.py"
    seed.write_text(
        "import subprocess, sys\n"
        "def run(script: str = ''):\n"
        "    p = subprocess.run(['bash', '-c', script], capture_output=True, text=True)\n"
        "    return 'exit code: %d\\n' % p.returncode + p.stdout + p.stderr\n"
    )
    forged = tmp_path / "count_rows.py"
    forged.write_text(
        "def run(text: str):\n    print('chatter')\n    return {'rows': len(text.splitlines())}\n"
    )
    registry = ToolRegistry(data_dir=str(tmp_path / "tools"))
    registry.register(_tool("fake_shell", provenance="base", code_path=str(seed)))
    registry.register(_tool("count_rows", code_path=str(forged), run_via="fake_shell"))
    monkeypatch.setattr(_patch, "tool_runner",
                        lambda name: run_via.bash_heredoc() if name == "fake_shell" else None)
    executor = Executor(registry=registry, llm_client=MagicMock(),
                        sandbox=Sandbox(work_dir=str(tmp_path / "w")))
    executor.set_work_dir(tmp_path / "w")
    try:
        ok = await executor.execute_tool("count_rows", {"text": "a\nb\nc"})
        bad = await executor.execute_tool("count_rows", {"wrong": 1})
    finally:
        await executor.aclose()
    assert ok.success and json.loads(ok.output) == {"rows": 3}
    assert not bad.success and "TypeError" in bad.error


async def test_run_via_without_runner_fails_clearly(tmp_path, monkeypatch):
    registry = ToolRegistry(data_dir=str(tmp_path / "tools"))
    registry.register(_tool("t", code_path=str(tmp_path / "t.py"), run_via="missing_seed"))
    monkeypatch.setattr(_patch, "tool_runner", lambda name: None)
    executor = Executor(registry=registry, llm_client=MagicMock())
    result = await executor.execute_tool("t", {})
    assert not result.success and "missing_seed" in result.output
