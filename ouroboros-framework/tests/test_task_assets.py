"""Skills and tools are created per task, from a passed task's whole trajectory."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from ouroboros.core.schemas import (
    AgentStep, Experience, StepType, Task, TaskOutcome, ToolResult,
)
from ouroboros.evolution.skill_packer import SkillEntry, SkillPacker
from ouroboros.evolution.tool_registry import ToolEntry, ToolRegistry, ToolSource
from ouroboros.runtime.manager import Manager
from ouroboros.runtime.task_assets import render_instructions, validate_skill


class _Emb:
    """Abstracts mentioning 'excel' land together; everything else apart."""

    async def embed_single(self, text):
        return [1.0, 0.0] if "excel" in (text or "").lower() else [0.0, 1.0]

    async def embed(self, texts):
        return [await self.embed_single(t) for t in texts]


def _step(tool, inp, out="ok", success=True, error=""):
    return AgentStep(
        step_type=StepType.ACTION, content="", tool_name=tool, tool_input=inp,
        tool_result=ToolResult(tool_name=tool, success=success, output=out, error=error),
    )


def _experience(task, steps, *, score=None, records=None):
    exp = Experience(task_id=task.id, trajectory=[], outcome=TaskOutcome.SUCCESS,
                     verifier_score=score)
    exp.subtask_records = records or [{"index": 1, "description": "do it",
                                       "subtask_outcome": "success", "asset_verdicts": []}]
    exp.subtask_steps = {1: steps}
    return exp


SKILL = {
    "write_skill": True, "name": "merge_excel_sheets",
    "abstract": "Merge excel sheets by a key column.",
    "when_to_use": "Two sheets must be joined on a shared id.",
    "preconditions": ["openpyxl installed"],
    "steps": ["Read both sheets with run_task_bash", "Join on the key", "Write output"],
    "known_failures": ["Header row offset: skip blank rows first"],
    "tools": ["run_task_bash"], "reasoning": "general procedure",
}


@pytest.fixture
def stores(tmp_path):
    registry = ToolRegistry(data_dir=str(tmp_path / "tools"))
    registry.register(ToolEntry(id="b", name="run_task_bash", description="shell",
                                source=ToolSource.USER, provenance="base", code_path="x.py"))
    packer = SkillPacker(data_dir=str(tmp_path / "skills"), llm_client=object(),
                         embedding_client=_Emb())
    return registry, packer


def _manager(stores, llm, forge=None):
    registry, packer = stores
    mgr = Manager(llm_client=llm, skill_packer=packer, tool_registry=registry,
                  tool_forge=forge)
    mgr._freeze = SimpleNamespace(tools=False, skills=False, memory=True)
    return mgr


@pytest.mark.parametrize("score,outcome,gt,expected", [
    ({"status": "scored", "normalized": 1.0}, TaskOutcome.FAILURE, None, True),
    ({"status": "scored", "normalized": 0.9}, TaskOutcome.SUCCESS, None, False),
    ({"status": "error"}, TaskOutcome.SUCCESS, None, True),
    (None, TaskOutcome.SUCCESS, "42", True),
    (None, TaskOutcome.FAILURE, "42", False),
])
def test_task_passed_prefers_the_verifier(stores, score, outcome, gt, expected):
    mgr = _manager(stores, AsyncMock())
    task = Task(query="q", ground_truth=gt)
    exp = _experience(task, [], score=score)
    assert mgr._task_passed(task, exp, SimpleNamespace(outcome=outcome)) is expected


async def test_failed_task_creates_nothing(stores):
    llm = AsyncMock()
    mgr = _manager(stores, llm)
    task = Task(query="q", ground_truth="x")
    report = await mgr.create_task_assets(
        task, _experience(task, []), SimpleNamespace(outcome=TaskOutcome.FAILURE)
    )
    assert report["passed"] is False
    llm.constrained_tool_call.assert_not_called()


async def test_passed_task_distills_one_skill_from_the_whole_trajectory(stores):
    registry, packer = stores
    llm = AsyncMock()
    llm.constrained_tool_call = AsyncMock(return_value=dict(SKILL))
    mgr = _manager(stores, llm)
    task = Task(query="join two sheets")
    steps = [_step("run_task_bash", {"script": "python3 -c 'print(1)'"}, out="rows=10")]
    report = await mgr.create_task_assets(
        task, _experience(task, steps, score={"status": "scored", "normalized": 1.0}),
        SimpleNamespace(outcome=TaskOutcome.SUCCESS),
    )
    assert [s["action"] for s in report["skills"]] == ["create"]
    skill = packer.get_skill("merge_excel_sheets")
    assert skill.source_task_ids == [task.id]
    assert "## Known Failures" in skill.instructions
    prompt = llm.constrained_tool_call.await_args.kwargs["messages"][1]["content"]
    assert "rows=10" in prompt and "run_task_bash" in prompt


async def test_near_duplicate_is_merged_not_added(stores):
    registry, packer = stores
    first = SkillEntry(id="1", name="excel_join", description="", tools=["run_task_bash"],
                       instructions=render_instructions(SKILL), abstract="Join excel sheets.")
    await packer.apply_prepared_create(await packer.prepare_create(first))
    merged = {k: SKILL[k] for k in ("abstract", "when_to_use", "preconditions",
                                     "steps", "known_failures", "tools")}
    merged["known_failures"] = SKILL["known_failures"] + ["Duplicate keys: dedupe first"]
    llm = AsyncMock()
    llm.constrained_tool_call = AsyncMock(side_effect=[dict(SKILL), merged])
    mgr = _manager(stores, llm)
    task = Task(query="q")
    report = await mgr.distill_task_skill(task, _experience(task, []))
    assert report["skills"] == [{"name": "excel_join", "action": "merge", "into": "excel_join"}]
    assert [s.name for s in packer.list_skills()] == ["excel_join"]
    assert "Duplicate keys" in packer.get_skill("excel_join").instructions
    assert task.id in packer.get_skill("excel_join").source_task_ids


@pytest.mark.parametrize("patch,reason", [
    ({"tools": ["missing_tool"]}, "unknown tools"),
    ({"name": "run_task_bash"}, "tool name"),
    ({"known_failures": []}, "empty known_failures"),
    ({"steps": ["open item_abc123 and copy the answer"]}, "task identifiers"),
])
def test_validation_rejects_unusable_or_leaking_skills(patch, reason):
    task = Task(id="t1", query="q", context={"item_id": "item_abc123"})
    fields = {**SKILL, **patch}
    problem = validate_skill(fields, live_tools={"run_task_bash"}, task=task, max_chars=6000)
    assert problem and reason in problem


async def test_new_skill_does_not_take_a_retired_name(stores):
    _, packer = stores
    old = SkillEntry(id="0", name="merge_excel_sheets", description="", tools=[],
                     instructions="## Steps\n1. x", abstract="other topic")
    await packer.apply_prepared_create(await packer.prepare_create(old))
    packer.unregister("merge_excel_sheets", reason="harmful")
    llm = AsyncMock()
    llm.constrained_tool_call = AsyncMock(return_value=dict(SKILL))
    mgr = _manager(stores, llm)
    task = Task(query="q")
    report = await mgr.distill_task_skill(task, _experience(task, []))
    assert report["skills"][0]["name"] == "merge_excel_sheets_2"
    assert packer.is_tombstoned("merge_excel_sheets")


async def test_declined_distillation_is_logged(stores):
    registry, packer = stores
    llm = AsyncMock()
    llm.constrained_tool_call = AsyncMock(return_value={"write_skill": False,
                                                        "reasoning": "one-off"})
    mgr = _manager(stores, llm)
    task = Task(query="q")
    await mgr.distill_task_skill(task, _experience(task, []))
    events = packer.events.read()
    assert events[-1]["action"] == "skip" and "one-off" in events[-1]["reason"]


def test_forge_candidates_skip_harmful_and_broken_steps(stores, monkeypatch):
    from ouroboros.core import patch as _patch

    monkeypatch.setattr(_patch, "forge_source", lambda: None)
    mgr = _manager(stores, AsyncMock())
    code = "import json\n" * 20
    records = [
        {"index": 1, "description": "a", "asset_verdicts": []},
        {"index": 2, "description": "b",
         "asset_verdicts": [{"kind": "tool", "ref": "python_executor", "contribution": "harmful"}]},
        {"index": 3, "description": "c", "asset_verdicts": []},
    ]
    exp = Experience(task_id="t", trajectory=[], outcome=TaskOutcome.SUCCESS)
    exp.subtask_records = records
    exp.subtask_steps = {
        1: [_step("python_executor", {"code": code + "#ok"})],
        2: [_step("python_executor", {"code": code + "#harmful"})],
        3: [_step("python_executor", {"code": code + "#broken"},
                  out="Traceback (most recent call last): boom")],
    }
    picked = mgr.forge_candidates(exp)
    assert [c[0].endswith("#ok") for c in picked] == [True]


def test_bash_forge_source_extracts_embedded_python(monkeypatch, stores):
    from ouroboros.core import patch as _patch
    from ouroboros.runtime import run_via

    monkeypatch.setattr(_patch, "forge_source", lambda: run_via.bash_forge_source("run_task_bash"))
    mgr = _manager(stores, AsyncMock())
    script = "cd /app\npython3 - <<'PY'\n" + "x = 1\n" * 40 + "PY\n"
    pairs = mgr.forge_source_steps(_step("run_task_bash", {"script": script}))
    assert pairs and pairs[0][1] == "run_task_bash" and pairs[0][0].startswith("x = 1")


@pytest.mark.parametrize("script,expected", [
    (
        'python3 -c "\nimport json\nprint(json.dumps({\'ok\': True}))\n"',
        ["\nimport json\nprint(json.dumps({'ok': True}))\n"],
    ),
    (
        "cat << 'EOF' > /root/generate_diff.py\nimport json\n"
        "print(json.dumps({'changes': []}))\nEOF\npython3 /root/generate_diff.py",
        ["import json\nprint(json.dumps({'changes': []}))"],
    ),
    ("cat\t<<'PY'\t>\t'output.py'\nprint(1)\nPY\n", ["print(1)"]),
    ("cat > output.py <<'PY'\nprint(1)\nPY\n", ["print(1)"]),
    ("python3 -c 'print(1)'", ["print(1)"]),
    ("cat <<'EOF' > notes.txt\npython3 -c 'print(1)'\nEOF\n", []),
    ('python3 -c "\nprint(1)\n', []),
    ("python3 -c '\nprint(1)\n", []),
    ("cat <<'EOF' > notes.txt\npython3 -c 'print(1)'\n", []),
    ("echo python3 -c 'print(1)'", []),
])
def test_bash_python_extraction_handles_executed_script_forms(script, expected):
    from ouroboros.runtime.run_via import python_in_bash

    assert python_in_bash(script) == expected


def test_bash_forge_candidates_keep_failure_and_harmful_gates(monkeypatch, stores):
    from ouroboros.core import patch as _patch
    from ouroboros.runtime.run_via import bash_forge_source

    monkeypatch.setattr(_patch, "forge_source", lambda: bash_forge_source("run_task_bash"))
    mgr = _manager(stores, AsyncMock())
    code = "x = 1\n" * 40
    script = f'python3 -c "\n{code}"'
    exp = Experience(task_id="t", trajectory=[], outcome=TaskOutcome.SUCCESS)
    exp.subtask_records = [
        {"index": 1, "description": "clean", "asset_verdicts": []},
        {"index": 2, "description": "harmful", "asset_verdicts": [
            {"kind": "tool", "ref": "run_task_bash", "contribution": "harmful"}
        ]},
        {"index": 3, "description": "failed", "asset_verdicts": []},
    ]
    exp.subtask_steps = {
        1: [_step("run_task_bash", {"script": script})],
        2: [_step("run_task_bash", {"script": script})],
        3: [_step("run_task_bash", {"script": script}, out="exit code: 1\nfailed")],
    }
    assert mgr.forge_candidates(exp) == [("\n" + code, "run_task_bash", "clean")]


async def test_forge_rejects_seed_name_and_hardcoded_paths(stores, monkeypatch):
    from ouroboros.core import patch as _patch
    from ouroboros.evolution.tool_forge import ToolForge, hardcoded_paths

    adapter = MagicMock()
    adapter.vet.return_value = (True, "")
    monkeypatch.setattr(_patch, "tool_runner", lambda name: adapter)
    registry, _ = stores
    llm = AsyncMock()
    llm.generate = AsyncMock(return_value=MagicMock(content=(
        "def run(path: str):\n    return {'n': 1}\n"
        "__TOOL_META__ = {'name': 'run_task_bash', 'description': 'd'}\n"
    )))
    forge = ToolForge(registry=registry, llm_client=llm)
    assert await forge.prepare_from_code("print(1)", run_via="run_task_bash") is None
    adapter.vet.assert_called_once()
    assert hardcoded_paths("def run(p='/root/data.csv'):\n    '''uses /root'''\n") == ["/root/data.csv"]


async def test_run_via_tool_is_checked_statically_and_tagged(stores, monkeypatch):
    from ouroboros.core import patch as _patch
    from ouroboros.evolution.tool_forge import ToolForge

    adapter = MagicMock()
    adapter.vet.return_value = (True, "")
    monkeypatch.setattr(_patch, "tool_runner", lambda name: adapter)
    registry, _ = stores
    llm = AsyncMock()
    llm.generate = AsyncMock(return_value=MagicMock(content=(
        "def run(path: str):\n    import some_rootfs_only_lib\n    return {'n': 1}\n"
        "__TOOL_META__ = {'name': 'count_rows', 'description': 'Count rows of a csv'}\n"
    )))
    forge = ToolForge(registry=registry, llm_client=llm)
    prepared = await forge.prepare_from_code("print(1)", run_via="run_task_bash")
    assert prepared is not None and prepared.entry.run_via == "run_task_bash"
    adapter.vet.assert_called_once()
