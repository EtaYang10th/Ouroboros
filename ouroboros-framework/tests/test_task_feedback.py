"""Task-end learning uses final evidence and never publishes an unreviewed draft."""
import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from ouroboros.core.config import get_settings
from ouroboros.core.schemas import (
    AgentStep, AssetAction, AssetKind, AssetVerdict, Experience, Memory, MemoryType,
    StepType, SubtaskVerdict, Task, TaskOutcome, TaskVerdict, ToolResult,
)
from ouroboros.evolution.skill_packer import SkillEntry, SkillPacker
from ouroboros.evolution.tool_forge import ToolForge
from ouroboros.evolution.tool_registry import ToolEntry, ToolRegistry, ToolSource
from ouroboros.runtime.judge import Judge
from ouroboros.runtime.manager import Manager, InjectedContext
from ouroboros.runtime.asset_writes import MutationResult
from ouroboros.runtime.task_feedback import asset_content_fingerprint, asset_content_view


@pytest.fixture
def task_end(monkeypatch):
    monkeypatch.setattr(get_settings().manager.evolution, "asset_feedback_mode", "task_end")


def _exp(task, score=0.0):
    return Experience(task_id=task.id, trajectory=[], outcome=TaskOutcome.FAILURE,
                      verifier_score={"status": "scored", "normalized": score},
                      final_answer="observed answer", diagnosis="the check failed")


def _review(verdicts=(), approved=()):
    return {"status": "reviewed", "asset_verdicts": list(verdicts),
            "approved_candidate_ids": list(approved), "candidate_reviews": []}


async def test_task_end_subtask_counts_observations_without_learning(task_end):
    vault = MagicMock()
    vault.update_scores = AsyncMock()
    registry = MagicMock()
    registry.record_usage = MagicMock()
    registry.record_contribution = MagicMock()
    manager = Manager(llm_client=AsyncMock(), memory_vault=vault, tool_registry=registry)
    manager._execute_asset_verdicts = AsyncMock()
    manager._write_distilled_lessons = AsyncMock()
    step = AgentStep(step_type=StepType.ACTION, tool_name="t", content="",
                     tool_result=ToolResult(tool_name="t", success=True))
    verdict = SubtaskVerdict(asset_verdicts=[AssetVerdict(
        kind=AssetKind.TOOL, ref="t", contribution="harmful",
        amendments=[{"op": "append", "content": "not a factual call failure"}],
    )])
    await manager.commit_subtask(Task(query="q"), "s", [step], "answer", verdict,
                                 injected_memory_ids=["m"],
                                 distilled_lessons=[{"type": "strategic", "content": "unscored opinion"}])
    registry.record_usage.assert_called_once_with("t", success=True)
    registry.record_contribution.assert_not_called()
    manager._execute_asset_verdicts.assert_not_awaited()
    manager._write_distilled_lessons.assert_not_awaited()
    call = vault.update_scores.await_args
    assert call.args[:2] == ("m", False)
    assert call.args[2] == ""
    assert call.kwargs["record_outcome"] is False


async def test_task_end_subtask_judge_runs_only_worker_pass(task_end):
    llm = AsyncMock()
    llm.constrained_tool_call.return_value = {"subtask_outcome": "success", "diagnosis": "ok", "handoff": "facts"}
    verdict = await Judge(llm_client=llm).inspect_subtask("s", [], ground_truth="private answer")
    assert verdict.asset_verdicts == []
    llm.chat.assert_not_awaited()
    assert "private answer" not in str(llm.constrained_tool_call.await_args)


def test_final_review_parser_rejects_duplicate_and_omitted_approvals():
    judge = Judge(llm_client=AsyncMock())
    assets = {"memories": [{"ref": "m"}], "skills": [], "tools": []}
    response = {"asset_verdicts": [
        {"kind": "memory", "ref": "m", "contribution": "useful"},
        {"kind": "memory", "ref": "m", "contribution": "harmful"},
        {"kind": "memory", "ref": "hallucinated", "contribution": "harmful"},
    ], "candidate_reviews": [
        {"candidate_id": "a", "decision": "approve", "evidence": "yes"},
        {"candidate_id": "a", "decision": "approve", "evidence": "yes"},
        {"candidate_id": "unknown", "decision": "approve", "evidence": "yes"},
        {"candidate_id": "c", "decision": "approve", "evidence": "the scored failure supports this correction"},
    ]}
    result = judge._parse_task_asset_review(response, assets,
                                             [{"candidate_id": i} for i in "abc"])
    assert result["asset_verdicts"] == []
    assert result["approved_candidate_ids"] == ["c"]
    assert judge._parse_task_asset_review({"candidate_reviews": []}, assets, [])["status"] == "review_failed"


@pytest.mark.parametrize("preview_available", [False, True])
async def test_final_judge_receives_full_source_and_real_tool_output(task_end, preview_available):
    task = Task(query="q")
    exp = _exp(task)
    exp.asset_review = {"asset_preview_available": preview_available}
    exp.verifier_score["recorded_failed_checks"] = ["private hidden check name"]
    exp.verifier_score["failed_checks"] = []
    exp.trajectory = [AgentStep(step_type=StepType.ACTION, content="called",
                               tool_name="t", tool_result=ToolResult(tool_name="t", success=False, output="actual check failure"))
                      .model_dump(mode="json")]
    llm = AsyncMock()
    llm.chat.return_value = SimpleNamespace(content=json.dumps({"asset_verdicts": [], "candidate_reviews": []}))
    result = await Judge(llm_client=llm).inspect_task_assets(
        task, exp, TaskVerdict(outcome=TaskOutcome.FAILURE),
        assets_in_play={"skills": [{"ref": "s", "instructions": "FULL BODY TAIL"}],
                        "tools": [{"ref": "t", "code": "def run(): return 42"}]}, candidates=[],
    )
    assert result["status"] == "reviewed"
    prompt = llm.chat.await_args.kwargs["messages"][1]["content"]
    assert "FULL BODY TAIL" in prompt and "def run(): return 42" in prompt
    assert "actual check failure" in prompt and '"normalized": 0.0' in prompt
    assert "private hidden check name" not in prompt
    assert json.loads(prompt)["asset_preview_available"] is preview_available
    assert exp.verifier_score["recorded_failed_checks"] == ["private hidden check name"]


async def test_final_feedback_counts_once_without_recounting_access(task_end):
    task = Task(query="q")
    exp = _exp(task)
    memory = Memory(id="m", type=MemoryType.STRATEGIC, content="old", access_count=2)
    vault = MagicMock()
    vault.get = AsyncMock(return_value=memory)
    vault.update_scores = AsyncMock()
    manager = Manager(llm_client=AsyncMock(), memory_vault=vault)
    manager.prepare_task_asset_candidates = AsyncMock(return_value=[])
    manager._execute_asset_verdicts = AsyncMock()
    judge = SimpleNamespace(inspect_task_assets=AsyncMock(return_value=_review([
        AssetVerdict(kind=AssetKind.MEMORY, ref="m", contribution="harmful", evidence="caused wrong output")
    ])))
    snapshot = {**memory.model_dump(mode="json"), "ref": "m",
                "content_fingerprint": asset_content_fingerprint("memory", memory)}
    await manager.commit_task_asset_feedback(task, exp, TaskVerdict(), judge,
                                               {"memories": [snapshot, snapshot]})
    await manager.commit_task_asset_feedback(task, exp, TaskVerdict(), judge,
                                               {"memories": [snapshot]})
    assert judge.inspect_task_assets.await_count == 1
    vault.update_scores.assert_awaited_once()
    assert vault.update_scores.await_args.kwargs["contribution_only"] is True
    assert vault.update_scores.await_args.kwargs["record_outcome"] is False


async def test_no_feedback_never_prepares_or_reviews(task_end):
    task = Task(query="q")
    exp = _exp(task)
    exp.verifier_score = {"status": "error"}
    manager = Manager(llm_client=AsyncMock())
    manager.prepare_task_asset_candidates = AsyncMock()
    judge = SimpleNamespace(inspect_task_assets=AsyncMock())
    await manager.commit_task_asset_feedback(task, exp, TaskVerdict(), judge, {})
    assert exp.asset_review["status"] == "no_feedback"
    manager.prepare_task_asset_candidates.assert_not_awaited()
    judge.inspect_task_assets.assert_not_awaited()


async def test_readonly_never_prepares_or_reviews(task_end):
    task = Task(query="q", ground_truth="known answer")
    manager = Manager(llm_client=AsyncMock(), readonly=True)
    manager.prepare_task_asset_candidates = AsyncMock()
    judge = SimpleNamespace(inspect_task_assets=AsyncMock())
    exp = _exp(task)
    await manager.commit_task_asset_feedback(task, exp, TaskVerdict(), judge, {})
    assert exp.asset_review["status"] == "readonly"
    manager.prepare_task_asset_candidates.assert_not_awaited()
    judge.inspect_task_assets.assert_not_awaited()


async def test_task_end_legacy_commit_cannot_bypass_review(task_end):
    task = Task(query="q")
    manager = Manager(llm_client=AsyncMock())
    manager._commit_memory = AsyncMock()
    manager.create_task_assets = AsyncMock()
    exp = _exp(task, 1.0)
    assert await manager.commit(task, exp, TaskVerdict()) is exp
    assert exp.asset_review["status"] == "no_task_review_context"
    manager._commit_memory.assert_not_awaited()
    manager.create_task_assets.assert_not_awaited()


async def test_task_asset_helpers_cannot_publish_without_review(task_end):
    task = Task(query="q")
    exp = _exp(task, 1.0)
    manager = Manager(llm_client=AsyncMock())
    reports = [await manager.create_task_assets(task, exp, TaskVerdict()),
               await manager.distill_task_skill(task, exp),
               await manager.forge_task_tools(task, exp)]
    assert all("explicit final asset review" in report["skipped"][0]["reason"] for report in reports)
    manager._llm.constrained_tool_call.assert_not_awaited()


async def test_preview_failure_blocks_positive_skill_but_keeps_approved_failure_memory(task_end):
    task = Task(query="q", ground_truth="known correct output")
    exp = _exp(task)
    memory = Memory(id="new", type=MemoryType.STRATEGIC, content="avoid this observed failure")
    vault = MagicMock()
    vault.apply_prepared_write = AsyncMock(return_value=MutationResult.applied(memory))
    packer = MagicMock()
    packer.apply_prepared_create = AsyncMock()
    manager = Manager(llm_client=AsyncMock(), memory_vault=vault, skill_packer=packer)
    drafts = [
        {"candidate_id": "memory", "kind": "memory", "ref": "new", "action": "create",
         "content": memory.content, "prepared": object()},
        {"candidate_id": "skill", "kind": "skill", "ref": "s", "action": "create",
         "name": "s", "instructions": "positive recipe", "prepared": object()},
    ]
    manager.prepare_task_asset_candidates = AsyncMock(return_value=drafts)
    judge = SimpleNamespace(inspect_task_assets=AsyncMock(return_value=_review(approved=["memory", "skill"])))
    preview = AsyncMock(return_value={"status": "scored", "normalized": 0.0})
    await manager.commit_task_asset_feedback(task, exp, TaskVerdict(), judge, {}, preview_callback=preview)
    vault.apply_prepared_write.assert_awaited_once()
    packer.apply_prepared_create.assert_not_awaited()
    assert exp.asset_production["memories"][0]["status"] == "applied"
    assert exp.asset_production["skipped"][0]["reason"] == "preview did not pass"
    assert exp.asset_review["asset_preview_available"] is True


@pytest.mark.parametrize("kind", ["skill", "tool"])
@pytest.mark.parametrize("feedback_source", ["explicit", "experience"])
async def test_final_failure_cannot_publish_despite_stale_success_score(task_end, kind, feedback_source):
    task = Task(query="q")
    exp = _exp(task, 1.0)
    failed = {"status": "scored", "normalized": 0.0}
    if feedback_source == "experience":
        exp.feedback_score = failed
    packer, registry = MagicMock(), MagicMock()
    packer.apply_prepared_create = AsyncMock()
    registry.apply_prepared_tool = AsyncMock()
    manager = Manager(llm_client=AsyncMock(), skill_packer=packer, tool_registry=registry)
    manager.prepare_task_asset_candidates = AsyncMock(return_value=[{
        "candidate_id": "candidate", "kind": kind, "ref": "new", "action": "create",
        "prepared": object(),
    }])
    judge = SimpleNamespace(inspect_task_assets=AsyncMock(return_value=_review(approved=["candidate"])))
    await manager.commit_task_asset_feedback(
        task, exp, TaskVerdict(outcome=TaskOutcome.SUCCESS), judge, {},
        verifier_score=failed if feedback_source == "explicit" else None,
    )
    packer.apply_prepared_create.assert_not_awaited()
    registry.apply_prepared_tool.assert_not_awaited()
    assert exp.asset_production["skipped"][0]["reason"] == "final feedback did not pass"


async def test_stale_asset_is_not_credited_or_amended(task_end):
    task = Task(query="q")
    exp = _exp(task)
    old = Memory(id="m", type=MemoryType.STRATEGIC, content="old")
    newer = old.model_copy(update={"content": "newer"})
    vault = MagicMock()
    vault.get = AsyncMock(return_value=newer)
    vault.update_scores = AsyncMock()
    manager = Manager(llm_client=AsyncMock(), memory_vault=vault)
    manager.prepare_task_asset_candidates = AsyncMock(return_value=[])
    judge = SimpleNamespace(inspect_task_assets=AsyncMock(return_value=_review()))
    await manager.commit_task_asset_feedback(task, exp, TaskVerdict(), judge,
        {"memories": [{**old.model_dump(mode="json"), "ref": "m",
                       "content_fingerprint": asset_content_fingerprint("memory", old)}]})
    vault.update_scores.assert_not_awaited()
    assert judge.inspect_task_assets.await_args.kwargs["assets_in_play"]["memories"] == []
    assert exp.asset_review["stale_assets"] == [{"kind": "memory", "ref": "m"}]


def test_skill_snapshot_keeps_full_body_and_actual_excerpt(task_end, monkeypatch):
    monkeypatch.setattr(get_settings().manager.retrieval, "skill_inject_max_tokens", 1)
    skill = SkillEntry(id="s", name="s", description="", instructions="HEAD and valuable TAIL", tools=[])
    manager = Manager(llm_client=AsyncMock())
    ctx = InjectedContext()
    manager._fill_skill_context(ctx, [skill])
    item = ctx.skill_items[0]
    assert item["instructions"] == "HEAD"
    assert item["full_instructions"] == skill.instructions
    assert item["content_fingerprint"] == asset_content_fingerprint("skill", skill)


def test_tool_fingerprint_covers_call_contract():
    tool = {"description": "d", "code": "def run(): pass", "input_schema": {"x": "str"},
            "output_schema": {"value": "str"}, "dependencies": ["pandas"]}
    original = asset_content_fingerprint("tool", tool)
    for key, changed in (("input_schema", {}), ("output_schema", {}), ("dependencies", [])):
        assert asset_content_fingerprint("tool", {**tool, key: changed}) != original


async def test_failed_task_can_repair_old_tool_without_recounting_usage(task_end, tmp_path):
    registry = ToolRegistry(data_dir=str(tmp_path / "tools"))
    code = ('__TOOL_META__ = {"name": "repairable", "description": "increment", '
            '"input_schema": {"x": "int"}}\n'
            'def run(x=0):\n    return x + 1\n')
    path = registry.get_code_dir() / "repairable.py"
    path.write_text(code)
    entry = ToolEntry(id="old", name="repairable", description="increment",
                      source=ToolSource.SYNTHESIZED, run_via="run_task_bash",
                      code_path=str(path), usage_count=3, success_count=2, failure_count=1)
    registry.register(entry)
    forge = ToolForge(registry=registry, llm_client=AsyncMock())
    forge.check_code = MagicMock(return_value=(True, ""))
    manager = Manager(llm_client=AsyncMock(), tool_registry=registry, tool_forge=forge)
    manager.prepare_task_asset_candidates = AsyncMock(return_value=[])
    av = AssetVerdict(kind=AssetKind.TOOL, ref=entry.name, action=AssetAction.AMEND,
                      contribution="harmful", evidence="the scored failure shows an off by one",
                      amendment_target="code", amendments=[{
                          "op": "replace", "target": "return x + 1", "content": "return x + 2"}])
    judge = SimpleNamespace(inspect_task_assets=AsyncMock(return_value=_review([av])))
    task = Task(query="q", ground_truth="2")
    exp = _exp(task)
    snapshot = {**asset_content_view("tool", entry), "ref": entry.name,
                "content_fingerprint": asset_content_fingerprint("tool", entry)}
    await manager.commit_task_asset_feedback(task, exp, TaskVerdict(), judge,
                                           {"tools": [snapshot]},
                                           preview_callback=AsyncMock(return_value={"status": "scored", "normalized": 0.0}))
    forge.check_code.assert_called_once()
    assert forge.check_code.call_args.kwargs == {"run_via": "run_task_bash"}
    original = registry.get(entry.name)
    repaired = registry.get("repairable_evolved")
    assert original is not None and repaired is not None
    assert repaired.run_via == original.run_via == "run_task_bash"
    assert original.usage_count == 3 and original.success_count == 2 and original.failure_count == 1
    assert original.harmful_count == 1
    assert path.read_text() == code
    assert "return x + 2" in Path(repaired.code_path).read_text()
    assert exp.asset_review["executed_actions"][0]["status"] == "applied"


async def test_asset_changed_during_preview_is_not_credited_or_repaired(task_end):
    task = Task(query="q")
    exp = _exp(task)
    old = Memory(id="m", type=MemoryType.STRATEGIC, content="old")
    newer = old.model_copy(update={"content": "newer"})
    vault = MagicMock()
    vault.get = AsyncMock(return_value=old)
    vault.update_scores = AsyncMock()
    manager = Manager(llm_client=AsyncMock(), memory_vault=vault)
    manager.prepare_task_asset_candidates = AsyncMock(return_value=[])
    manager._execute_asset_verdicts = AsyncMock()
    judge = SimpleNamespace(inspect_task_assets=AsyncMock(return_value=_review([
        AssetVerdict(kind=AssetKind.MEMORY, ref="m", contribution="harmful", evidence="wrong")
    ])))

    async def preview(*args):
        vault.get.return_value = newer
        return {"status": "scored", "normalized": 1.0}

    await manager.commit_task_asset_feedback(task, exp, TaskVerdict(), judge,
        {"memories": [{**old.model_dump(mode="json"), "ref": "m"}]}, preview_callback=preview)
    vault.update_scores.assert_not_awaited()
    assert manager._execute_asset_verdicts.await_args.args[0].asset_verdicts == []
    assert exp.asset_review["stale_assets"] == [{"kind": "memory", "ref": "m"}]


async def test_review_failure_applies_no_candidates(task_end):
    task = Task(query="q", ground_truth="answer")
    exp = _exp(task)
    vault = MagicMock()
    vault.apply_prepared_write = AsyncMock()
    manager = Manager(llm_client=AsyncMock(), memory_vault=vault)
    manager.prepare_task_asset_candidates = AsyncMock(return_value=[{
        "candidate_id": "m", "kind": "memory", "ref": "m", "action": "create", "prepared": object(),
    }])
    judge = SimpleNamespace(inspect_task_assets=AsyncMock(return_value={"status": "review_failed"}))
    await manager.commit_task_asset_feedback(task, exp, TaskVerdict(), judge, {})
    vault.apply_prepared_write.assert_not_awaited()
    assert exp.asset_review["status"] == "review_failed"


class _Emb:
    async def embed_single(self, text):
        return [1.0, 0.0]

    async def embed(self, texts):
        return [[1.0, 0.0] for _ in texts]


@pytest.mark.parametrize("approve", [False, True])
async def test_skill_draft_is_reviewed_before_any_write(task_end, tmp_path, approve):
    packer = SkillPacker(data_dir=str(tmp_path / "skills"), llm_client=object(), embedding_client=_Emb())
    llm = AsyncMock()
    llm.constrained_tool_call.return_value = {
        "write_skill": True, "name": "inspect_failure", "abstract": "Inspect errors before retrying",
        "when_to_use": "An operation fails", "preconditions": [],
        "steps": ["Read the error", "Check its cause"], "known_failures": ["Blind retry repeats errors"],
        "tools": [], "reasoning": "reusable diagnostic procedure",
    }
    manager = Manager(llm_client=llm, skill_packer=packer)
    task = Task(query="q")
    exp = _exp(task, 1.0)
    drafts = await manager.prepare_task_asset_candidates(task, exp, TaskVerdict())
    assert len(drafts) == 1
    assert packer.list_skills() == []
    assert not list((tmp_path / "skills").glob("**/SKILL.md"))
    manager.prepare_task_asset_candidates = AsyncMock(return_value=drafts)
    judge = SimpleNamespace(inspect_task_assets=AsyncMock(return_value=_review(
        approved=[drafts[0]["candidate_id"]] if approve else [])))
    await manager.commit_task_asset_feedback(task, exp, TaskVerdict(), judge, {})
    if approve:
        assert packer.get_skill("inspect_failure") is not None
        assert exp.asset_production["skills"][0]["status"] == "applied"
    else:
        assert packer.list_skills() == []
        assert exp.asset_production["skipped"][0]["reason"] == "not explicitly approved"


@pytest.mark.parametrize("preview_passed", [False, True])
async def test_old_skill_repair_is_previewed_and_never_overwritten_by_merge(task_end, tmp_path, preview_passed):
    packer = SkillPacker(data_dir=str(tmp_path / "skills"), llm_client=object(), embedding_client=_Emb())
    skill = SkillEntry(id="s", name="inspect_failure", description="diagnose", tools=[],
                       instructions="Always retry blindly", abstract="Inspect errors", usage_count=2)
    await packer.apply_prepared_create(await packer.prepare_create(skill))
    prepared = await packer.prepare_amend(skill.name, "A competing merged recipe")
    manager = Manager(llm_client=AsyncMock(), skill_packer=packer)
    manager.prepare_task_asset_candidates = AsyncMock(return_value=[{
        "candidate_id": "merge", "kind": "skill", "ref": skill.name, "source_ref": skill.name,
        "action": "merge", "name": skill.name, "instructions": prepared.entry.instructions,
        "prepared": prepared,
    }])
    av = AssetVerdict(kind=AssetKind.SKILL, ref=skill.name, action=AssetAction.AMEND,
                      contribution="harmful", evidence="blind retries repeated the scored failure",
                      amendments=[{"op": "replace", "target": "retry blindly", "content": "read the error first"}])
    judge = SimpleNamespace(inspect_task_assets=AsyncMock(return_value=_review([av], ["merge"])))

    async def preview(drafts, approved_ids, exp):
        repair = next(d for d in drafts if d["action"] == "amend")
        assert repair["candidate_id"] in approved_ids
        assert repair["instructions"] == "Always read the error first"
        assert packer.get_skill(skill.name).instructions == "Always retry blindly"
        return {"status": "scored", "normalized": 1.0 if preview_passed else 0.0}

    task = Task(query="q")
    exp = _exp(task)
    await manager.commit_task_asset_feedback(task, exp, TaskVerdict(), judge,
        {"skills": [{**asset_content_view("skill", skill), "ref": skill.name}]}, preview_callback=preview)
    actual = packer.get_skill(skill.name)
    assert actual.instructions == "Always read the error first"
    assert actual.usage_count == 2 and actual.harmful_count == 1
    assert exp.asset_review["executed_actions"][0]["status"] == "applied"
    expected = "target already repaired by final review" if preview_passed else "preview did not pass"
    assert exp.asset_production["skipped"][0]["reason"] == expected


async def test_failed_old_skill_repair_does_not_block_approved_merge(task_end, tmp_path):
    packer = SkillPacker(data_dir=str(tmp_path / "skills"), llm_client=object(), embedding_client=_Emb())
    skill = SkillEntry(id="s", name="inspect_failure", description="diagnose", tools=[],
                       instructions="Read the error", abstract="Inspect errors")
    await packer.apply_prepared_create(await packer.prepare_create(skill))
    prepared = await packer.prepare_amend(skill.name, "Read the error and check its cause")
    manager = Manager(llm_client=AsyncMock(), skill_packer=packer)
    manager.prepare_task_asset_candidates = AsyncMock(return_value=[{
        "candidate_id": "merge", "kind": "skill", "ref": skill.name, "source_ref": skill.name,
        "action": "merge", "instructions": prepared.entry.instructions, "prepared": prepared,
    }])
    av = AssetVerdict(kind=AssetKind.SKILL, ref=skill.name, action=AssetAction.AMEND,
                      contribution="neutral", evidence="a proposed edit whose quoted target is absent",
                      amendments=[{"op": "replace", "target": "absent target", "content": "correction"}])
    judge = SimpleNamespace(inspect_task_assets=AsyncMock(return_value=_review([av], ["merge"])))
    task = Task(query="q")
    exp = _exp(task)
    await manager.commit_task_asset_feedback(
        task, exp, TaskVerdict(), judge,
        {"skills": [{**asset_content_view("skill", skill), "ref": skill.name}]},
        preview_callback=AsyncMock(return_value={"status": "scored", "normalized": 1.0}),
    )
    assert exp.asset_review["executed_actions"][0]["status"] == "skipped"
    assert exp.asset_production["skills"][0]["status"] == "applied"
    assert packer.get_skill(skill.name).instructions == "Read the error and check its cause"


async def test_skill_contribution_waiting_for_lock_checks_disk_version(tmp_path):
    directory = str(tmp_path / "skills")
    first = SkillPacker(data_dir=directory, llm_client=object(), embedding_client=_Emb())
    old = SkillEntry(id="s", name="inspect_failure", description="diagnose", tools=[],
                     instructions="old procedure", abstract="Inspect errors")
    await first.apply_prepared_create(await first.prepare_create(old))
    second = SkillPacker(data_dir=directory, llm_client=object(), embedding_client=_Emb())
    await first._write_lock.acquire()
    pending = asyncio.create_task(first.record_contribution_async(
        old.name, "harmful", expected_fingerprint=asset_content_fingerprint("skill", old)))
    await asyncio.sleep(0)
    await second.amend(old.name, "new procedure")
    first._write_lock.release()
    await pending
    current = first.get_skill(old.name)
    assert current.instructions == "new procedure" and current.harmful_count == 0


async def test_memory_amend_rechecks_actual_source_after_initial_review(task_end):
    original = Memory(id="m", type=MemoryType.STRATEGIC, content="old procedure")
    newer = original.model_copy(update={"content": "new procedure"})
    vault = MagicMock()
    vault.get = AsyncMock(return_value=newer)
    vault.prepare_update_in_place = AsyncMock()
    manager = Manager(llm_client=AsyncMock(), memory_vault=vault)
    av = AssetVerdict(kind=AssetKind.MEMORY, ref="m", action=AssetAction.AMEND,
                      amendments=[{"op": "append", "content": "fix"}],
                      expected_content_fingerprint=asset_content_fingerprint("memory", original))
    events = []
    await manager._execute_asset_verdicts(SimpleNamespace(asset_verdicts=[av]), events)
    vault.prepare_update_in_place.assert_not_awaited()
    assert events[0]["action"] == "stale_review"


async def test_tool_description_waiting_for_lock_does_not_overwrite_new_version(task_end, tmp_path):
    directory = str(tmp_path / "tools")
    first = ToolRegistry(data_dir=directory)
    entry = ToolEntry(id="t", name="inspect_failure", description="old guidance", source=ToolSource.SYNTHESIZED)
    first.register(entry)
    second = ToolRegistry(data_dir=directory)
    manager = Manager(llm_client=AsyncMock(), tool_registry=first)
    av = AssetVerdict(kind=AssetKind.TOOL, ref=entry.name, action=AssetAction.AMEND,
                      amendment_target="description", amendments=[{"op": "append", "content": "fix"}],
                      expected_content_fingerprint=asset_content_fingerprint("tool", entry))
    events = []
    await first.write_lock.acquire()
    pending = asyncio.create_task(manager._execute_asset_verdicts(SimpleNamespace(asset_verdicts=[av]), events))
    await asyncio.sleep(0)
    second.register(entry.model_copy(update={"description": "new guidance"}))
    first.write_lock.release()
    await pending
    assert first.get(entry.name).description == "new guidance"
    assert events[0]["action"] == "stale_review"


async def test_prepared_tool_repair_rejects_changed_source_bytes(tmp_path):
    registry = ToolRegistry(data_dir=str(tmp_path / "tools"))
    path = registry.get_code_dir() / "repairable.py"
    original = '__TOOL_META__ = {"name": "repairable", "description": "old"}\ndef run(): return 1\n'
    path.write_text(original)
    entry = ToolEntry(id="t", name="repairable", description="old", source=ToolSource.SYNTHESIZED,
                      code_path=str(path))
    registry.register(entry)
    forge = ToolForge(registry=registry, llm_client=AsyncMock())
    prepared = forge.prepare_amended_code(original.replace("return 1", "return 2"), source=entry, tags=[])
    path.write_text(original.replace("return 1", "return 3"))
    result = await registry.apply_prepared_tool(prepared)
    assert result.value is None
    assert registry.get("repairable_evolved") is None
    assert "return 3" in path.read_text()


async def test_base_memory_fork_does_not_apply_an_unreviewed_merge(task_end):
    original = Memory(id="m", type=MemoryType.STRATEGIC, content="old procedure", provenance="base")
    vault = MagicMock()
    vault.get = AsyncMock(side_effect=[original, None])
    vault.prepare_store_deduped = AsyncMock(return_value=SimpleNamespace(decision="merge"))
    vault.apply_prepared_write = AsyncMock()
    manager = Manager(llm_client=AsyncMock(), memory_vault=vault)
    av = AssetVerdict(kind=AssetKind.MEMORY, ref="m", action=AssetAction.AMEND,
                      amendments=[{"op": "append", "content": "fix"}],
                      expected_content_fingerprint=asset_content_fingerprint("memory", original))
    events = []
    await manager._execute_asset_verdicts(SimpleNamespace(asset_verdicts=[av]), events)
    vault.apply_prepared_write.assert_not_awaited()
    assert events[0]["action"] == "unreviewed_merge_skipped"


@pytest.mark.parametrize("readonly", [False, True])
async def test_planning_injection_counts_observations_only(task_end, readonly):
    memory = Memory(id="m", type=MemoryType.STRATEGIC, content="check prerequisites")
    skill = SkillEntry(id="s", name="inspect_failure", description="diagnose", tools=[],
                       instructions="inspect", abstract="Inspect errors")
    vault = MagicMock()
    vault.update_scores = AsyncMock()
    packer = MagicMock()
    packer.record_skill_usage = MagicMock()
    manager = Manager(llm_client=AsyncMock(), memory_vault=vault, skill_packer=packer, readonly=readonly)
    manager._screen_memory_candidates = AsyncMock(return_value=[])
    manager._screen_skill_candidates = AsyncMock(return_value=[])
    manager._screen_tool_candidates = AsyncMock(return_value=[])
    manager._curate_delivery = AsyncMock(return_value={
        "memories": [memory], "skills": [skill], "tool_names": [], "reasoning": "relevant",
    })
    await manager.deliver_for_plan(Task(query="q"))
    if readonly:
        vault.update_scores.assert_not_awaited()
        packer.record_skill_usage.assert_not_called()
    else:
        packer.record_skill_usage.assert_called_once_with([skill.name])
        vault.update_scores.assert_awaited_once()
        assert vault.update_scores.await_args.kwargs["record_outcome"] is False
        assert vault.update_scores.await_args.args[2] == ""


async def test_skill_merge_cannot_bind_reviewed_output_to_a_new_source(task_end, tmp_path):
    packer = SkillPacker(data_dir=str(tmp_path / "skills"), llm_client=object(), embedding_client=_Emb())
    old = SkillEntry(id="s", name="inspect_failure", description="diagnose", tools=[],
                     instructions="old procedure", abstract="Inspect errors")
    await packer.apply_prepared_create(await packer.prepare_create(old))
    llm = AsyncMock()
    manager = Manager(llm_client=llm, skill_packer=packer)

    async def merge(**kwargs):
        await packer.amend(old.name, "new procedure written while merging")
        return {"abstract": "Inspect errors", "when_to_use": "An operation fails",
                "preconditions": [], "steps": ["Inspect error"],
                "known_failures": ["Blind retries repeat errors"], "tools": []}

    llm.constrained_tool_call.side_effect = merge
    fresh = {"abstract": "Inspect errors", "when_to_use": "An operation fails",
             "preconditions": [], "steps": ["Inspect error"],
             "known_failures": ["Blind retries repeat errors"], "tools": []}
    report = await manager._merge_into_skill(old, fresh, Task(query="q"), set(),
                                              {"skills": [], "skipped": []}, prepare_only=True)
    assert "drafts" not in report
    assert report["skipped"][0]["reason"] == "merge source changed or disappeared"
    assert packer.get_skill(old.name).instructions == "new procedure written while merging"


async def test_review_records_its_own_applied_content_without_rereading_newer_content(task_end):
    original = Memory(id="m", type=MemoryType.STRATEGIC, content="old")
    vault = MagicMock()
    vault.get = AsyncMock(return_value=original)
    manager = Manager(llm_client=AsyncMock(), memory_vault=vault)
    manager.prepare_task_asset_candidates = AsyncMock(return_value=[])

    async def apply(verdict, events, **kwargs):
        events.append({"kind": "memory", "ref": "m", "new_ref": "m", "action": "amended",
                       "content": "this attempt's approved repair"})
        vault.get.return_value = original.model_copy(update={"content": "another attempt's later repair"})

    manager._execute_asset_verdicts = AsyncMock(side_effect=apply)
    av = AssetVerdict(kind=AssetKind.MEMORY, ref="m", action=AssetAction.AMEND,
                      amendments=[{"op": "append", "content": "fix"}])
    judge = SimpleNamespace(inspect_task_assets=AsyncMock(return_value=_review([av])))
    task = Task(query="q")
    exp = _exp(task)
    await manager.commit_task_asset_feedback(task, exp, TaskVerdict(), judge,
        {"memories": [{**asset_content_view("memory", original), "ref": "m"}]})
    assert exp.asset_review["attempt_id"] == exp.id
    assert exp.asset_review["executed_actions"][0]["content"] == "this attempt's approved repair"
    assert vault.get.await_count == 3
