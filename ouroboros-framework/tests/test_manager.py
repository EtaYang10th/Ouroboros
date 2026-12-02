"""Tests for the Manager role (asset lifecycle + delivery hub).

The Manager is the only role with add/remove power over tools/skills/memory.
These hermetic tests cover its invariants:
- commit (task-level) = distill + record only, NO asset work.
- commit_subtask (the ONLY asset-cleaning point): packs skills on success,
  scores tools by attribution, executes Judge keep/retire rulings.
- deliver / deliver_for_plan: two-stage curation (coarse-screen -> LLM curate)
  with fail-safe fallbacks.
- base (seed) whitelist: provenance=base assets are NEVER hard-deleted.
- search_memory_for_worker (Q1), store_deduped (Q3).

Judge-side parsing lives in test_judge.py.
"""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from ouroboros.core.schemas import (
    AgentStep,
    AssetAction,
    AssetKind,
    AssetVerdict,
    Experience,
    StepType,
    SubtaskVerdict,
    Task,
    TaskOutcome,
    TaskVerdict,
    ToolResult,
)
from ouroboros.runtime.manager import Manager, InjectedContext
from ouroboros.runtime.asset_writes import MutationResult


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _sv(outcome=TaskOutcome.SUCCESS, asset_verdicts=None):
    """Build a SubtaskVerdict for tests."""
    return SubtaskVerdict(
        subtask_outcome=outcome,
        asset_verdicts=asset_verdicts or [],
    )


def _mem(provenance="evolved", mem_id="m1", content="some lesson"):
    """Build a Memory for whitelist tests."""
    from ouroboros.core.schemas import Memory, MemoryType, Provenance

    return Memory(
        id=mem_id,
        type=MemoryType.STRATEGIC,
        content=content,
        provenance=Provenance(provenance),
    )


def _exp(trajectory, outcome):
    return Experience(task_id="t", trajectory=trajectory, outcome=outcome)


def _step(tool_name, success=True, error=""):
    return AgentStep(
        step_type=StepType.ACTION,
        content=f"{tool_name}(...)",
        tool_name=tool_name,
        tool_result=ToolResult(tool_name=tool_name, success=success, error=error),
    )


def _ops_mem():
    m = MagicMock()
    m.id = "m1"
    m.content = "ffprobe missing -> use imageio_ffmpeg.get_ffmpeg_exe()"
    m.type = MagicMock(value="tool")
    m.score = 0.5
    return m


def _policy_mem():
    m = MagicMock()
    m.id = "m2"
    m.content = "AIGC Deceptive Policy > definitions ..."
    m.type = MagicMock(value="procedural")
    m.score = 0.5
    return m


def _tool(name, desc):
    t = MagicMock()
    t.name = name
    t.description = desc
    return t


def _py_step(code, success=True, error=""):
    return AgentStep(
        step_type=StepType.ACTION,
        content="python_executor(...)",
        tool_name="python_executor",
        tool_input={"code": code},
        tool_result=ToolResult(tool_name="python_executor", success=success, output="ok", error=error),
    )


async def test_task_commit_memory_apply_uses_vault_lock():
    """Task-level prepared writes acquire the vault-owned lock."""
    lock = asyncio.Lock()
    observed = []
    candidate = _mem(content="distilled")

    class Vault:
        async def distill_candidates(self, experience, assets_in_play=None):
            return [candidate]

        async def prepare_store_deduped(self, mem):
            return mem

        async def apply_prepared_write(self, prepared):
            async with lock:
                observed.append(lock.locked())
                return MutationResult.applied(prepared)

    mgr = Manager(llm_client=AsyncMock(), memory_vault=Vault())
    out = await mgr.commit(
        Task(query="q"), _exp([], TaskOutcome.SUCCESS),
        TaskVerdict(outcome=TaskOutcome.SUCCESS),
    )
    assert observed == [True]
    assert out.distilled_principles == ["distilled"]


async def test_two_managers_share_store_write_mutex():
    """Managers sharing one vault serialize through that vault's lock."""
    entered = asyncio.Event()
    release = asyncio.Event()
    second_ready = asyncio.Event()
    second_entered = asyncio.Event()
    active = 0
    max_active = 0

    class Vault:
        def __init__(self):
            self.write_lock = asyncio.Lock()

        async def prepare_score_update(self, memory_id, *args, **kwargs):
            if memory_id == "m2":
                second_ready.set()
            return memory_id

        async def apply_prepared_feedback(self, prepared):
            nonlocal active, max_active
            async with self.write_lock:
                active += 1
                max_active = max(max_active, active)
                if prepared == "m2":
                    second_entered.set()
                entered.set()
                await release.wait()
                active -= 1
                return MutationResult.applied()

    vault = Vault()
    first = Manager(llm_client=AsyncMock(), memory_vault=vault)
    second = Manager(llm_client=AsyncMock(), memory_vault=vault)
    one = asyncio.create_task(first.record_memory_feedback(["m1"], True))
    await entered.wait()
    two = asyncio.create_task(second.record_memory_feedback(["m2"], True))
    await second_ready.wait()
    assert not second_entered.is_set()
    assert max_active == 1
    release.set()
    await asyncio.gather(one, two)
    assert max_active == 1


# ---------------------------------------------------------------------------
# Manager.commit: task-level = distill + record only, NO asset work
# ---------------------------------------------------------------------------

async def test_commit_does_not_touch_assets():
    """Task-level commit must NOT score tools, retire, or pack skills."""
    skill_packer = MagicMock()
    skill_packer.record_tool_usage = MagicMock()
    registry = MagicMock()
    registry.record_usage = MagicMock()
    registry.get = MagicMock(return_value=None)

    mgr = Manager(llm_client=AsyncMock(), skill_packer=skill_packer, tool_registry=registry)
    traj = [
        {"tool_name": "a", "tool_result": {"success": True}},
        {"tool_name": "b", "tool_result": {"success": True}},
    ]
    verdict = TaskVerdict(outcome=TaskOutcome.SUCCESS)
    await mgr.commit(Task(query="q"), _exp(traj, TaskOutcome.SUCCESS), verdict)

    skill_packer.record_tool_usage.assert_not_called()
    registry.record_usage.assert_not_called()
# ---------------------------------------------------------------------------
# Manager.commit_subtask: the ONLY place assets are cleaned (per subtask)
# ---------------------------------------------------------------------------

async def test_commit_subtask_scoring_respects_attribution():
    """Tools penalized only when Judge rules retire/amend on them via asset_verdicts."""
    registry = MagicMock()
    calls = []
    registry.record_usage = MagicMock(side_effect=lambda name, success: calls.append((name, success)))
    registry.get = MagicMock(return_value=None)

    mgr = Manager(llm_client=AsyncMock(), tool_registry=registry)
    steps = [
        _step("broken_tool", success=False, error="x"),
        _step("good_tool", success=True),
        _step("misused_tool", success=False, error="y"),
    ]
    verdict = _sv(
        TaskOutcome.FAILURE,
        asset_verdicts=[
            AssetVerdict(kind=AssetKind.TOOL, ref="broken_tool",
                         action=AssetAction.RETIRE, evidence="step 0: tool code crashed"),
        ],
    )
    await mgr.commit_subtask(Task(query="q"), "do x", steps, "partial", verdict=verdict)

    assert ("broken_tool", False) in calls       # Judge retired -> penalized
    assert ("good_tool", True) in calls           # clean -> success
    # misused_tool has no retire/amend verdict, scored by its own error signal
    assert ("misused_tool", False) in calls       # has error -> counted as failure


async def test_commit_subtask_executes_retirement_no_gt():
    """A subtask-level retire ruling is downgraded to keep (no hard delete).

    Removal is left to periodic governance; commit_subtask never deletes.
    """
    vault = MagicMock()
    vault.delete = AsyncMock(return_value=True)
    vault.store = AsyncMock()
    vault.get = AsyncMock(return_value=_mem(provenance="evolved"))
    mgr = Manager(llm_client=AsyncMock(), memory_vault=vault)
    steps = [_step("python_executor", success=False, error="followed bad memory advice")]
    verdict = _sv(
        TaskOutcome.FAILURE,
        asset_verdicts=[AssetVerdict(kind=AssetKind.MEMORY, ref="m1",
                                     action=AssetAction.RETIRE, evidence="step 0 followed it and failed")],
    )
    report = await mgr.commit_subtask(Task(query="q"), "do x", steps, None, verdict=verdict)
    vault.delete.assert_not_awaited()
    assert report["retire_counts"]["memories_retired"] == 0
    assert report["executed_retirements"][0]["action"] == "retire_downgraded_to_keep"
# ---------------------------------------------------------------------------
# Manager: deliver + memory feedback loop
# ---------------------------------------------------------------------------

async def test_deliver_retrieves_memory_unconditionally():
    mem = MagicMock()
    mem.id = "m1"
    mem.content = "use imageio when cv2 hits libGL"
    mem.type = MagicMock(value="procedural")
    mem.score = 0.7
    vault = MagicMock()
    vault.retrieve_sampled = AsyncMock(return_value=[mem])
    vault.record_retrievals = AsyncMock()

    # Curation LLM selects the single candidate memory.
    llm = AsyncMock()
    llm.constrained_tool_call = AsyncMock(return_value={
        "selected_memory_ids": ["m1"], "selected_skill_names": [],
        "selected_tool_names": None, "reasoning": "relevant"})
    mgr = Manager(llm_client=llm, memory_vault=vault)
    ctx = await mgr.deliver("extract frames from video", "find false info")

    assert isinstance(ctx, InjectedContext)
    assert ctx.memory_ids == ["m1"]
    assert "imageio" in ctx.memory_context
    vault.record_retrievals.assert_awaited_once_with(["m1"])


async def test_record_memory_feedback_updates_scores():
    vault = MagicMock()
    vault.update_scores = AsyncMock()
    mgr = Manager(llm_client=AsyncMock(), memory_vault=vault)

    await mgr.record_memory_feedback(["m1", "m2"], was_useful=True)
    assert vault.update_scores.await_count == 2
    # Default keeps the outcome-scoring leg on.
    for c in vault.update_scores.await_args_list:
        assert c.kwargs.get("record_outcome", True) is True


async def test_record_memory_feedback_can_skip_outcome_leg():
    """record_outcome=False threads through to vault.update_scores."""
    vault = MagicMock()
    vault.update_scores = AsyncMock()
    mgr = Manager(llm_client=AsyncMock(), memory_vault=vault)

    await mgr.record_memory_feedback(
        ["m1"], was_useful=True,
        contributions={"m1": {"label": "useful", "note": ""}},
        record_outcome=False,
    )
    call = vault.update_scores.await_args_list[0]
    assert call.args[0] == "m1"
    assert call.kwargs.get("record_outcome") is False


async def test_commit_subtask_final_adjudication_skips_outcome_feedback():
    """A terminal synthesis subtask: outcome leg skipped, contribution kept, no pack."""
    vault = MagicMock()
    vault.update_scores = AsyncMock()
    skill_packer = MagicMock()
    skill_packer.record_tool_usage = MagicMock()
    skill_packer.auto_pack = AsyncMock(return_value=[MagicMock(name="skill")])

    mgr = Manager(llm_client=AsyncMock(), memory_vault=vault, skill_packer=skill_packer)
    steps = [_step("frame_extractor"), _step("ocr_reader")]
    verdict = _sv(
        TaskOutcome.SUCCESS,
        asset_verdicts=[AssetVerdict(kind=AssetKind.MEMORY, ref="m1",
                                     action=AssetAction.KEEP, contribution="useful",
                                     evidence="decisive support")],
    )
    report = await mgr.commit_subtask(
        Task(query="q"), "synthesize and emit verdict", steps, "success: {json}",
        verdict=verdict, injected_memory_ids=["m1"],
        is_final_adjudication=True,
    )
    # Contribution attribution still applied, but outcome leg is OFF.
    call = vault.update_scores.await_args_list[0]
    assert call.args[0] == "m1"
    assert call.kwargs.get("record_outcome") is False
    # No skill packing even though subtask_outcome is success.
    skill_packer.record_tool_usage.assert_not_called()
    assert not report["packed_skills"]


async def test_commit_subtask_non_final_keeps_outcome_and_creates_no_skill():
    """A normal successful subtask keeps the outcome leg; skills come only from
    the task-level commit."""
    vault = MagicMock()
    vault.update_scores = AsyncMock()
    skill_packer = MagicMock()

    mgr = Manager(llm_client=AsyncMock(), memory_vault=vault, skill_packer=skill_packer)
    steps = [_step("frame_extractor"), _step("ocr_reader")]
    report = await mgr.commit_subtask(
        Task(query="q"), "extract text", steps, "found: hello",
        verdict=_sv(TaskOutcome.SUCCESS), injected_memory_ids=["m1"],
        is_final_adjudication=False,
    )
    call = vault.update_scores.await_args_list[0]
    assert call.kwargs.get("record_outcome") is True
    assert report["packed_skills"] == []
    assert not skill_packer.method_calls
# ---------------------------------------------------------------------------
# Manager: deliver CURATION (coarse-screen -> one LLM curation pass)
# ---------------------------------------------------------------------------

async def test_deliver_curation_selects_subset():
    """LLM curation picks only the relevant memory + tool subset for the subtask."""
    m1, m2 = _ops_mem(), _policy_mem()
    vault = MagicMock()
    vault.retrieve_sampled = AsyncMock(return_value=[m1, m2])
    registry = MagicMock()
    registry.list_all = MagicMock(return_value=[
        _tool("python_executor", "run python"),
        _tool("google_search", "search google (needs api key)"),
    ])
    skill = MagicMock()
    skill.name = "audio_transcribe"
    skill.tools = ["python_executor"]
    skill.abstract = "Transcribe audio from a video to find spoken claims."
    packer = MagicMock()
    packer.search_semantic = AsyncMock(return_value=[skill])

    llm = AsyncMock()
    llm.constrained_tool_call = AsyncMock(return_value={
        "selected_memory_ids": ["m1"], "selected_skill_names": ["audio_transcribe"],
        "selected_tool_names": ["python_executor"], "reasoning": "needs transcription only"})

    mgr = Manager(
        llm_client=llm, memory_vault=vault, skill_packer=packer, tool_registry=registry,
    )
    ctx = await mgr.deliver("extract audio and transcribe video", "find false info")

    # Only the ops memory is injected (policy memory dropped by curation).
    assert ctx.memory_ids == ["m1"]
    assert "imageio_ffmpeg" in ctx.memory_context
    # Only the relevant tool is delivered (google_search dropped).
    assert ctx.tool_names == ["python_executor"]
    assert any(s["name"] == "audio_transcribe" for s in ctx.skill_items)
    assert ctx.curation_reasoning


async def test_deliver_curation_llm_failure_falls_back():
    """If curation raises, fall back to coarse-screened tools with a reason."""
    m1, m2 = _ops_mem(), _policy_mem()
    vault = MagicMock()
    vault.retrieve_sampled = AsyncMock(return_value=[m1, m2])
    registry = MagicMock()
    registry.list_all = MagicMock(return_value=[_tool("python_executor", "run python")])

    llm = AsyncMock()
    llm.constrained_tool_call = AsyncMock(side_effect=RuntimeError("llm down"))

    mgr = Manager(llm_client=llm, memory_vault=vault, tool_registry=registry)
    ctx = await mgr.deliver("do something", "task")

    # Fallback keeps the screened memories and coarse-screened tools.
    assert set(ctx.memory_ids) == {"m1", "m2"}
    assert ctx.tool_names == ["python_executor"]
    assert "LLM call failed" in ctx.tool_fallback_reason


async def test_deliver_curation_parse_failure_falls_back():
    """No curation tool-call => coarse fallback with an explicit reason."""
    m1 = _ops_mem()
    vault = MagicMock()
    vault.retrieve_sampled = AsyncMock(return_value=[m1])
    registry = MagicMock()
    registry.list_all = MagicMock(return_value=[_tool("python_executor", "run python")])

    llm = AsyncMock()
    # Constrained decoding returns None when the model produced no usable
    # tool_call after retries (the empty-turn quirk) => full fallback.
    llm.constrained_tool_call = AsyncMock(return_value=None)

    mgr = Manager(llm_client=llm, memory_vault=vault, tool_registry=registry)
    ctx = await mgr.deliver("do something", "task")

    assert ctx.memory_ids == ["m1"]
    assert ctx.tool_names == ["python_executor"]
    assert "no tool_call" in ctx.tool_fallback_reason


async def test_deliver_curation_empty_tool_selection_means_no_tools():
    """An explicit empty selected_tool_names ruling provides no tools."""
    m1 = _ops_mem()
    vault = MagicMock()
    vault.retrieve_sampled = AsyncMock(return_value=[m1])
    registry = MagicMock()
    registry.list_all = MagicMock(return_value=[_tool("python_executor", "run python")])

    llm = AsyncMock()
    llm.constrained_tool_call = AsyncMock(return_value={
        "selected_memory_ids": ["m1"], "selected_skill_names": [],
        "selected_tool_names": [], "reasoning": "none"})

    mgr = Manager(llm_client=llm, memory_vault=vault, tool_registry=registry)
    ctx = await mgr.deliver("do something", "task")

    assert ctx.memory_ids == ["m1"]
    assert ctx.tool_names == []
    assert ctx.raw_tool_names == []


async def test_deliver_unknown_tool_selection_uses_coarse_candidates():
    registry = MagicMock()
    registry.list_all = MagicMock(return_value=[_tool("python_executor", "run python")])
    llm = AsyncMock()
    llm.constrained_tool_call = AsyncMock(return_value={
        "selected_memory_ids": [], "selected_skill_names": [],
        "selected_tool_names": ["missing_tool"], "reasoning": "wrong name"})
    mgr = Manager(llm_client=llm, tool_registry=registry)
    ctx = await mgr.deliver("do something", "task")
    assert ctx.raw_tool_names == ["missing_tool"]
    assert ctx.tool_names == ["python_executor"]
    assert "unknown tool" in ctx.tool_fallback_reason


def test_fill_skill_context_enforces_per_skill_budget(monkeypatch):
    """Each selected skill gets its own instruction budget and is injected."""
    from ouroboros.core.config import get_settings
    from ouroboros.runtime.injected_context import InjectedContext

    monkeypatch.setattr(
        get_settings().manager.retrieval, "skill_inject_max_tokens", 10
    )
    manager = Manager(llm_client=AsyncMock())
    skills = [
        SimpleNamespace(
            name="first",
            abstract="first abstract",
            instructions="A" * 80,
            tools=[],
        ),
        SimpleNamespace(
            name="second",
            abstract="second abstract",
            instructions="B" * 80,
            tools=[],
        ),
    ]
    ctx = InjectedContext()

    manager._fill_skill_context(ctx, skills)

    payload = ctx.skill_context.split("\n\n", 1)[1]
    assert "=== Skill: first ===" in payload
    assert "=== Skill: second ===" in payload
    assert "A" * 40 in payload
    assert "A" * 41 not in payload
    assert "B" * 40 in payload
    assert "B" * 41 not in payload
    assert [item["name"] for item in ctx.skill_items] == ["first", "second"]
    assert [item["instructions_chars"] for item in ctx.skill_items] == [40, 40]


async def test_deliver_screens_memory_per_bucket(monkeypatch):
    """Coarse-screen retrieves in 4 buckets: evolved x3 types + base x1 (all types).

    Uses a positive base budget so all four buckets fire (the shipped default is
    base=0, which is exercised separately in test_deliver_zero_budget_skips_bucket).
    """
    from ouroboros.core.config import get_settings
    monkeypatch.setattr(get_settings().manager.retrieval, "candidate_budget_base", 1)

    m1 = _ops_mem()
    vault = MagicMock()
    vault.retrieve_sampled = AsyncMock(return_value=[m1])
    registry = MagicMock()
    registry.list_all = MagicMock(return_value=[_tool("python_executor", "run python")])
    llm = AsyncMock()
    llm.constrained_tool_call = AsyncMock(return_value={
        "selected_memory_ids": ["m1"], "selected_skill_names": [],
        "selected_tool_names": ["python_executor"], "reasoning": "ok"})

    mgr = Manager(llm_client=llm, memory_vault=vault, tool_registry=registry)
    await mgr.deliver("do something", "task")

    # 4 hybrid-retrieve calls: evolved strategic/procedural/tool + base bucket.
    assert vault.retrieve_sampled.await_count == 4
    provs = [c.kwargs.get("provenance") for c in vault.retrieve_sampled.call_args_list]
    assert provs.count("evolved") == 3
    assert provs.count("base") == 1
    # The 3 evolved buckets each pass a memory_type; the base bucket does not.
    base_call = [c for c in vault.retrieve_sampled.call_args_list if c.kwargs.get("provenance") == "base"][0]
    assert "memory_type" not in base_call.kwargs or base_call.kwargs.get("memory_type") is None


async def test_deliver_zero_budget_skips_bucket(monkeypatch):
    """A per-bucket budget of 0 means ZERO: that bucket's recall is skipped.

    Guards against the qdrant vector leg's limit=0 == "no limit" footgun: a 0
    budget must recall nothing, not the whole bucket. Here base=0 and the tool
    bucket=0, leaving only the strategic + procedural evolved buckets.
    """
    from ouroboros.core.config import get_settings
    r = get_settings().manager.retrieval
    monkeypatch.setattr(r, "candidate_budget_base", 0)
    monkeypatch.setattr(r, "candidate_budget_tool", 0)

    m1 = _ops_mem()
    vault = MagicMock()
    vault.retrieve_sampled = AsyncMock(return_value=[m1])
    registry = MagicMock()
    registry.list_all = MagicMock(return_value=[_tool("python_executor", "run python")])
    llm = AsyncMock()
    llm.constrained_tool_call = AsyncMock(return_value={
        "selected_memory_ids": ["m1"], "selected_skill_names": [],
        "selected_tool_names": ["python_executor"], "reasoning": "ok"})

    mgr = Manager(llm_client=llm, memory_vault=vault, tool_registry=registry)
    await mgr.deliver("do something", "task")

    # Only strategic + procedural evolved buckets fire; base + tool are skipped.
    assert vault.retrieve_sampled.await_count == 2
    provs = [c.kwargs.get("provenance") for c in vault.retrieve_sampled.call_args_list]
    assert provs.count("base") == 0
    mtypes = {str(c.kwargs.get("memory_type")) for c in vault.retrieve_sampled.call_args_list}
    assert not any("TOOL" in m.upper() for m in mtypes)
# ---------------------------------------------------------------------------
# Manager: _execute_asset_verdicts (Judge-driven retirement)
# ---------------------------------------------------------------------------

async def test_execute_verdicts_retires_memory():
    """A subtask-level retire ruling is DOWNGRADED to keep (no hard delete).

    Subtask-level retire is disabled by design: removal is left to periodic
    governance with cross-task evidence. The harm signal flows via contribution.
    """
    vault = MagicMock()
    vault.delete = AsyncMock(return_value=True)
    vault.get = AsyncMock(return_value=_mem(provenance="evolved"))
    mgr = Manager(llm_client=AsyncMock(), memory_vault=vault)

    executed: list = []
    verdict = _sv(
        TaskOutcome.FAILURE,
        asset_verdicts=[
            AssetVerdict(kind=AssetKind.MEMORY, ref="m1", action=AssetAction.RETIRE,
                         evidence="advice contradicted by the run"),
            AssetVerdict(kind=AssetKind.MEMORY, ref="m2", action=AssetAction.KEEP),
        ],
    )
    rep = await mgr._execute_asset_verdicts(verdict, executed=executed)
    vault.delete.assert_not_awaited()  # NO deletion at subtask level
    assert rep["memories_retired"] == 0
    downgraded = [e for e in executed if e.get("action") == "retire_downgraded_to_keep"]
    assert len(downgraded) == 1 and downgraded[0]["ref"] == "m1"


async def test_execute_verdicts_protects_builtin_tool():
    """A retire ruling on a builtin/user tool is structurally refused."""
    builtin = MagicMock()
    builtin.source = MagicMock(value="builtin")
    registry = MagicMock()
    registry.get = MagicMock(return_value=builtin)
    registry.unregister = MagicMock(return_value=True)

    mgr = Manager(llm_client=AsyncMock(), tool_registry=registry)
    verdict = _sv(
        TaskOutcome.FAILURE,
        asset_verdicts=[
            AssetVerdict(kind=AssetKind.TOOL, ref="python_executor",
                         action=AssetAction.RETIRE, evidence="judge slipped"),
        ],
    )
    rep = await mgr._execute_asset_verdicts(verdict)
    registry.unregister.assert_not_called()
    assert rep["tools_retired"] == 0


async def test_subtask_level_tool_retire_is_downgraded_to_keep():
    """A subtask-level retire on a tool is downgraded to keep (no unregister, no
    skill cascade), because one subtask's view is too narrow to delete a shared
    asset. Removal happens in the periodic sweep instead — see
    ``test_govern_tool_assets_retires_failure_dominant_tool``.

    Renamed from ``..._retires_synthesized_tool_and_cascades_skill``: that name
    described the pre-2026-06-29 behaviour and read as if retirement were being
    asserted here, while the body asserts the opposite. A future reader looking to
    restore tool retirement would have been misled into thinking deletion was
    rejected by design at EVERY level, rather than only at this one.
    """
    synth = MagicMock()
    synth.source = MagicMock(value="synthesized")
    registry = MagicMock()
    registry.get = MagicMock(return_value=synth)
    registry.unregister = MagicMock(return_value=True)

    skill = MagicMock(); skill.name = "bad_combo"
    skill_packer = MagicMock()
    skill_packer.skills_referencing_tool = MagicMock(return_value=[skill])
    skill_packer.unregister = MagicMock(return_value=True)

    mgr = Manager(llm_client=AsyncMock(), tool_registry=registry, skill_packer=skill_packer)
    executed: list = []
    verdict = _sv(
        TaskOutcome.FAILURE,
        asset_verdicts=[
            AssetVerdict(kind=AssetKind.TOOL, ref="broken_synth",
                         action=AssetAction.RETIRE, evidence="raises NameError in its own body"),
        ],
    )
    rep = await mgr._execute_asset_verdicts(verdict, executed=executed)
    skill_packer.unregister.assert_not_called()
    registry.unregister.assert_not_called()
    assert rep["tools_retired"] == 0
    assert rep["skills_retired"] == 0
    assert executed and executed[0]["action"] == "retire_downgraded_to_keep"


def _scored_tool(name, *, usage, success, failure, provenance="evolved",
                 source="synthesized", useful=0, harmful=0):
    t = MagicMock()
    t.name = name
    t.usage_count = usage
    t.success_count = success
    t.failure_count = failure
    t.useful_count = useful
    t.harmful_count = harmful
    t.provenance = provenance
    t.source = MagicMock(value=source)
    t.code_path = f"/tmp/{name}.py"
    return t


async def test_govern_tool_assets_retires_failure_dominant_tool():
    """The periodic sweep is what actually removes a bad synthesized tool.

    Without it, subtask-level retire is downgraded (see the test above) and nothing
    else deletes tools, so a failing tool stayed in the pool forever: failure_count
    grew but nothing read it.
    """
    bad = _scored_tool("keeps_failing", usage=12, success=3, failure=9)
    registry = MagicMock()
    registry.list_all = MagicMock(return_value=[bad])
    registry.get = MagicMock(return_value=bad)
    registry.unregister = MagicMock(return_value=True)
    skill_packer = MagicMock()
    skill_packer.skills_referencing_tool = MagicMock(return_value=[])

    mgr = Manager(llm_client=AsyncMock(), tool_registry=registry, skill_packer=skill_packer)
    rep = await mgr.govern_tool_assets()

    assert registry.unregister.call_args.args == ("keeps_failing",)
    assert rep["reviewed"] == 1
    assert rep["retired"] == 1


async def test_govern_tool_assets_retires_harm_dominant_tool_that_never_crashes():
    """The gap this closes: a tool that NEVER crashes but is useless/misleading.

    Its calls all return cleanly (failure_count ~ 0), so the crash-dominant rule
    can never fire — the real case was a host-probe tool at usage=214,
    success=213, failure=1 dumping the orchestrator's own os.environ into every
    context while the tasks graded sandbox state. The Judge's `contribution`
    attribution (harmful_count) is the only thing that can see this.
    """
    useless = _scored_tool("scans_host_env", usage=214, success=213, failure=1,
                           useful=0, harmful=6)
    registry = MagicMock()
    registry.list_all = MagicMock(return_value=[useless])
    registry.get = MagicMock(return_value=useless)
    registry.unregister = MagicMock(return_value=True)
    skill_packer = MagicMock()
    skill_packer.skills_referencing_tool = MagicMock(return_value=[])

    mgr = Manager(llm_client=AsyncMock(), tool_registry=registry,
                  skill_packer=skill_packer)
    rep = await mgr.govern_tool_assets()

    assert registry.unregister.call_args.args == ("scans_host_env",)
    assert rep["reviewed"] == 1
    assert rep["retired"] == 1


async def test_govern_tool_assets_spares_useful_tool_with_occasional_harm():
    """core-dominant tools are kept: harm must OUTWEIGH core (and exceed 1)."""
    proven = _scored_tool("actually_useful", usage=30, success=30, failure=0,
                          useful=9, harmful=2)
    one_off = _scored_tool("one_bad_call", usage=30, success=30, failure=0,
                           useful=0, harmful=1)  # harm > useful but harm not > 1
    registry = MagicMock()
    registry.list_all = MagicMock(return_value=[proven, one_off])
    registry.unregister = MagicMock(return_value=True)

    mgr = Manager(llm_client=AsyncMock(), tool_registry=registry,
                  skill_packer=MagicMock())
    rep = await mgr.govern_tool_assets()

    registry.unregister.assert_not_called()
    assert rep["reviewed"] == 2
    assert rep["retired"] == 0


async def test_record_tool_contributions_accumulates_on_registry():
    """commit_subtask's tool leg pushes the Judge's core/harmful onto the registry."""
    registry = MagicMock()
    registry.record_contribution = MagicMock()
    mgr = Manager(llm_client=AsyncMock(), tool_registry=registry)
    verdict = _sv(
        TaskOutcome.SUCCESS,
        asset_verdicts=[
            AssetVerdict(kind=AssetKind.TOOL, ref="t_bad", contribution="harmful"),
            AssetVerdict(kind=AssetKind.TOOL, ref="t_good", contribution="useful"),
            AssetVerdict(kind=AssetKind.TOOL, ref="t_meh", contribution="neutral"),
            AssetVerdict(kind=AssetKind.MEMORY, ref="m1", contribution="harmful"),
        ],
    )
    await mgr._record_tool_contributions_async(verdict)
    calls = {c.args for c in registry.record_contribution.call_args_list}
    assert calls == {("t_bad", "harmful"), ("t_good", "useful")}


async def test_govern_tool_assets_spares_healthy_and_immature_tools():
    """Success-dominant tools stay; so do tools without enough evidence yet."""
    healthy = _scored_tool("works_fine", usage=20, success=18, failure=2)
    immature = _scored_tool("brand_new", usage=1, success=0, failure=1)  # below min_review_access
    registry = MagicMock()
    registry.list_all = MagicMock(return_value=[healthy, immature])
    registry.unregister = MagicMock(return_value=True)

    mgr = Manager(llm_client=AsyncMock(), tool_registry=registry,
                  skill_packer=MagicMock())
    rep = await mgr.govern_tool_assets()

    registry.unregister.assert_not_called()
    assert rep["retired"] == 0
    assert rep["reviewed"] == 1, "an immature tool must not even be reviewed"


async def test_govern_tool_assets_never_touches_base_or_builtin():
    """Human-provided assets are out of reach even with a terrible record."""
    seed = _scored_tool("run_bash", usage=50, success=1, failure=49, provenance="base")
    builtin = _scored_tool("python_executor", usage=50, success=1, failure=49, source="builtin")
    registry = MagicMock()
    registry.list_all = MagicMock(return_value=[seed, builtin])
    registry.unregister = MagicMock(return_value=True)

    mgr = Manager(llm_client=AsyncMock(), tool_registry=registry,
                  skill_packer=MagicMock())
    rep = await mgr.govern_tool_assets()

    registry.unregister.assert_not_called()
    assert rep["retired"] == 0
    assert rep["reviewed"] == 0


async def test_govern_tool_assets_is_inert_in_readonly():
    """Frozen/eval runs must not mutate the pool."""
    bad = _scored_tool("keeps_failing", usage=12, success=3, failure=9)
    registry = MagicMock()
    registry.list_all = MagicMock(return_value=[bad])
    registry.unregister = MagicMock(return_value=True)

    mgr = Manager(llm_client=AsyncMock(), tool_registry=registry,
                  skill_packer=MagicMock(), readonly=True)
    rep = await mgr.govern_tool_assets()

    registry.unregister.assert_not_called()
    assert rep["retired"] == 0


async def test_execute_verdicts_keep_is_noop():
    """A keep ruling deletes nothing."""
    vault = MagicMock(); vault.delete = AsyncMock(return_value=True)
    mgr = Manager(llm_client=AsyncMock(), memory_vault=vault)
    verdict = _sv(
        TaskOutcome.SUCCESS,
        asset_verdicts=[AssetVerdict(kind=AssetKind.MEMORY, ref="m1", action=AssetAction.KEEP)],
    )
    rep = await mgr._execute_asset_verdicts(verdict)
    vault.delete.assert_not_awaited()
    assert rep["memories_retired"] == 0


# ---------------------------------------------------------------------------
# Manager: _execute_asset_verdicts AMEND (repair valuable-but-flawed assets)
# ---------------------------------------------------------------------------

async def test_amend_evolved_memory_replaces_original():
    """Amending an evolved memory updates it IN PLACE (no delete+create)."""
    vault = MagicMock()
    mem = _mem(provenance="evolved", content="old general lesson")
    mem.embedding = [0.1, 0.2]
    vault.get = AsyncMock(return_value=mem)
    vault.store = AsyncMock()
    vault.delete = AsyncMock()

    async def _uip(m, new_content):
        m.content = new_content

    vault.update_in_place = AsyncMock(side_effect=_uip)
    mgr = Manager(llm_client=AsyncMock(), memory_vault=vault)

    executed: list = []
    verdict = _sv(
        TaskOutcome.FAILURE,
        asset_verdicts=[
            AssetVerdict(kind=AssetKind.MEMORY, ref="m1", action=AssetAction.AMEND,
                         evidence="over-general; dropped its precondition this case",
                         amended_content="When X, do Y — but not when Z."),
        ],
    )
    rep = await mgr._execute_asset_verdicts(verdict, executed)
    # In-place: update_in_place called, no delete, no fresh store.
    vault.update_in_place.assert_awaited_once()
    vault.delete.assert_not_awaited()
    vault.store.assert_not_awaited()
    assert mem.content == "When X, do Y — but not when Z."
    assert rep["memories_amended"] == 1
    assert executed and executed[0]["action"] == "amended"


async def test_amend_evolved_memory_bumps_amend_count_in_same_upsert():
    """An in-place AMEND increments amend_count on the SAME object handed to
    update_in_place (so it rides the same upsert; no extra store call)."""
    vault = MagicMock()
    mem = _mem(provenance="evolved", content="old general lesson")
    mem.embedding = [0.1, 0.2]
    assert mem.amend_count == 0
    vault.get = AsyncMock(return_value=mem)
    vault.store = AsyncMock()
    vault.delete = AsyncMock()

    seen_count = {}

    async def _uip(m, new_content):
        m.content = new_content
        # amend_count must already be bumped BEFORE update_in_place runs, so it
        # persists in the same model_dump upsert.
        seen_count["at_upsert"] = m.amend_count

    vault.update_in_place = AsyncMock(side_effect=_uip)
    mgr = Manager(llm_client=AsyncMock(), memory_vault=vault)

    executed: list = []
    verdict = _sv(
        TaskOutcome.FAILURE,
        asset_verdicts=[
            AssetVerdict(kind=AssetKind.MEMORY, ref="m1", action=AssetAction.AMEND,
                         evidence="over-general; narrow it",
                         amended_content="When X, do Y — but not when Z."),
        ],
    )
    await mgr._execute_asset_verdicts(verdict, executed)
    assert mem.amend_count == 1
    assert seen_count.get("at_upsert") == 1  # bumped before the upsert
    vault.store.assert_not_awaited()          # no extra write beyond update_in_place


async def test_amend_base_memory_fork_does_not_bump_original_amend_count():
    """A base AMEND forks a NEW evolved entry; the base original's amend_count
    is NOT touched (the fork is a fresh entry, not an in-place rewrite)."""
    base = _mem(provenance="base")
    assert base.amend_count == 0
    vault = MagicMock()
    # No prior fork exists: base id -> base memory, carrier id -> None.
    vault.get = AsyncMock(side_effect=lambda mid: base if mid == "m1" else None)
    vault.store = AsyncMock(return_value="new_id")
    vault.delete = AsyncMock()
    vault.update_in_place = AsyncMock()
    mgr = Manager(llm_client=AsyncMock(), memory_vault=vault)

    executed: list = []
    verdict = _sv(
        TaskOutcome.FAILURE,
        asset_verdicts=[
            AssetVerdict(kind=AssetKind.MEMORY, ref="m1", action=AssetAction.AMEND,
                         evidence="base too broad",
                         amended_content="When X (and only then), do Y."),
        ],
    )
    await mgr._execute_asset_verdicts(verdict, executed)
    vault.update_in_place.assert_not_awaited()  # fork path, no in-place rewrite
    assert base.amend_count == 0                # original base untouched


async def test_amend_base_memory_forks_and_preserves_original():
    """Amending a base memory forks a NEW evolved entry; base is never deleted."""
    base = _mem(provenance="base")
    vault = MagicMock()
    # No prior fork exists: base id -> base memory, carrier id -> None.
    vault.get = AsyncMock(side_effect=lambda mid: base if mid == "m1" else None)
    vault.store = AsyncMock(return_value="new_id")
    vault.delete = AsyncMock(return_value=True)
    mgr = Manager(llm_client=AsyncMock(), memory_vault=vault)

    executed: list = []
    verdict = _sv(
        TaskOutcome.FAILURE,
        asset_verdicts=[
            AssetVerdict(kind=AssetKind.MEMORY, ref="m1", action=AssetAction.AMEND,
                         evidence="base lesson too broad for this case",
                         amended_content="When X (and only then), do Y."),
        ],
    )
    rep = await mgr._execute_asset_verdicts(verdict, executed)
    vault.store.assert_awaited_once()
    vault.delete.assert_not_awaited()  # base original preserved
    assert rep["memories_amended"] == 1
    assert executed and executed[0]["action"] == "amended_fork_base"


async def test_amend_base_memory_first_fork_uses_deterministic_carrier_id():
    """The FIRST amend of a base forks a single carrier at the deterministic
    uuid5-derived id (the memory analogue of the skill side's {base}_amended)."""
    base = _mem(provenance="base")
    vault = MagicMock()
    vault.get = AsyncMock(side_effect=lambda mid: base if mid == "m1" else None)
    vault.store = AsyncMock(return_value="new_id")
    vault.update_in_place = AsyncMock()
    mgr = Manager(llm_client=AsyncMock(), memory_vault=vault)

    executed: list = []
    verdict = _sv(
        TaskOutcome.FAILURE,
        asset_verdicts=[
            AssetVerdict(kind=AssetKind.MEMORY, ref="m1", action=AssetAction.AMEND,
                         evidence="base too broad",
                         amended_content="When X (and only then), do Y."),
        ],
    )
    await mgr._execute_asset_verdicts(verdict, executed)
    vault.store.assert_awaited_once()
    vault.update_in_place.assert_not_awaited()  # first fork is a fresh store
    stored = vault.store.await_args.args[0]
    assert stored.id == Manager._memory_fork_carrier_id("m1")
    assert executed[0]["action"] == "amended_fork_base"
    assert executed[0]["new_ref"] == stored.id


async def test_amend_base_memory_second_amend_updates_single_carrier():
    """A SECOND amend of the same base UPDATES the existing fork in place (single
    fork carrier) instead of breeding another near-duplicate. Mirrors the skill
    side's {base}_amended overwrite. amend_count on the carrier is bumped."""
    base = _mem(provenance="base")
    carrier_id = Manager._memory_fork_carrier_id("m1")
    fork = _mem(provenance="evolved", mem_id=carrier_id, content="prior fork text")
    fork.amend_count = 0

    def _get(mid):
        if mid == "m1":
            return base
        if mid == carrier_id:
            return fork
        return None

    vault = MagicMock()
    vault.get = AsyncMock(side_effect=_get)
    vault.store = AsyncMock(return_value="new_id")
    vault.update_in_place = AsyncMock()
    mgr = Manager(llm_client=AsyncMock(), memory_vault=vault)

    executed: list = []
    verdict = _sv(
        TaskOutcome.FAILURE,
        asset_verdicts=[
            AssetVerdict(kind=AssetKind.MEMORY, ref="m1", action=AssetAction.AMEND,
                         evidence="narrow further",
                         amended_content="When X and Z (and only then), do Y."),
        ],
    )
    rep = await mgr._execute_asset_verdicts(verdict, executed)
    # No new fork stored: the single carrier is updated in place.
    vault.store.assert_not_awaited()
    vault.update_in_place.assert_awaited_once()
    updated_mem, new_content = vault.update_in_place.await_args.args
    assert updated_mem.id == carrier_id
    assert new_content == "When X and Z (and only then), do Y."
    assert fork.amend_count == 1  # bumped on the carrier
    assert base.amend_count == 0  # base original never touched
    assert rep["memories_amended"] == 1
    assert executed[0]["action"] == "amended_fork_base_update"
    assert executed[0]["new_ref"] == carrier_id


async def test_amend_tool_rejected_when_code_fails_sandbox():
    """An amended tool whose corrected code fails the sandbox is NOT committed
    (fail-safe keep: never replace a working tool with broken code)."""
    synth = MagicMock(); synth.source = MagicMock(value="synthesized")
    synth.provenance = "evolved"; synth.description = "does a thing"
    registry = MagicMock()
    registry.get = MagicMock(return_value=synth)
    registry.unregister = MagicMock(return_value=True)
    forge = MagicMock()
    forge.test_code = MagicMock(return_value=(False, "SyntaxError: bad"))
    forge.register_from_code = MagicMock()

    mgr = Manager(llm_client=AsyncMock(), tool_registry=registry, tool_forge=forge)
    executed: list = []
    verdict = _sv(
        TaskOutcome.FAILURE,
        asset_verdicts=[
            AssetVerdict(kind=AssetKind.TOOL, ref="synth_tool", action=AssetAction.AMEND,
                         evidence="logic bug", amended_content="def run(): broken("),
        ],
    )
    rep = await mgr._execute_asset_verdicts(verdict, executed)
    forge.register_from_code.assert_not_called()
    registry.unregister.assert_not_called()
    assert rep["tools_amended"] == 0
    assert executed and executed[0]["action"] == "keep"


async def test_amend_tool_applies_structured_diff_to_code_read_from_disk(tmp_path):
    """Structured amendments must patch the tool's CURRENT source.

    ToolEntry carries only ``code_path`` (the text lives on PreparedTool), so
    reading ``entry.code`` always came back empty and every structured amend
    silently fell through to the legacy full-replacement branch — which the
    Judge leaves blank when it emits amendments, so the amend was then rejected
    as "amended code empty".
    """
    code_file = tmp_path / "synth_tool.py"
    code_file.write_text("def run(x):\n    return x + 1\n")

    synth = MagicMock()
    synth.source = MagicMock(value="synthesized")
    synth.provenance = "evolved"
    synth.description = "adds one"
    synth.name = "synth_tool"
    synth.code_path = str(code_file)

    registry = MagicMock()
    registry.get = MagicMock(return_value=synth)
    registry.unregister = MagicMock(return_value=True)
    new_entry = MagicMock(); new_entry.name = "synth_tool"
    forge = MagicMock()
    forge.test_code = MagicMock(return_value=(True, ""))
    forge.register_from_code = MagicMock(return_value=new_entry)

    mgr = Manager(llm_client=AsyncMock(), tool_registry=registry, tool_forge=forge)
    executed: list = []
    verdict = _sv(
        TaskOutcome.FAILURE,
        asset_verdicts=[
            AssetVerdict(
                kind=AssetKind.TOOL, ref="synth_tool", action=AssetAction.AMEND,
                evidence="off-by-one",
                amendments=[{"op": "replace", "target": "return x + 1",
                             "content": "return x + 2"}],
                amended_content="",  # Judge leaves this empty when it emits ops
            ),
        ],
    )
    rep = await mgr._execute_asset_verdicts(verdict, executed)

    # The diff was applied to the on-disk source, not silently dropped.
    forge.test_code.assert_called_once()
    patched = forge.test_code.call_args.args[0]
    assert "return x + 2" in patched
    assert "return x + 1" not in patched
    assert rep["tools_amended"] == 1
    assert executed and executed[0]["action"] == "amended"


async def test_amend_tool_description_does_not_write_python(tmp_path):
    """A usage-boundary amendment updates metadata while leaving source intact."""
    code_file = tmp_path / "sandbox_tool.py"
    original = "def run(path):\n    return path\n"
    code_file.write_text(original)
    synth = MagicMock()
    synth.source = MagicMock(value="synthesized")
    synth.provenance = "evolved"
    synth.description = "Reads files from the host environment."
    synth.name = "sandbox_tool"
    synth.code_path = str(code_file)
    registry = MagicMock()
    registry.get = MagicMock(return_value=synth)
    registry.register = MagicMock()
    synth.model_copy.side_effect = lambda update: SimpleNamespace(
        description=update["description"], updated_at=update["updated_at"]
    )
    forge = MagicMock()
    mgr = Manager(llm_client=AsyncMock(), tool_registry=registry, tool_forge=forge)
    executed = []
    verdict = _sv(TaskOutcome.FAILURE, asset_verdicts=[AssetVerdict(
        kind=AssetKind.TOOL, ref="sandbox_tool", action=AssetAction.AMEND,
        amendment_target="description", evidence="host/sandbox boundary",
        amendments=[{"op": "replace", "target": "host environment",
                      "content": "the task sandbox only"}],
    )])
    report = await mgr._execute_asset_verdicts(verdict, executed)
    assert report["tools_amended"] == 1
    registry.register.assert_called_once()
    updated = registry.register.call_args.args[0]
    assert "task sandbox only" in updated.description
    assert code_file.read_text() == original
    forge.test_code.assert_not_called()
    assert executed[0]["amendment_target"] == "description"


async def test_amend_tool_without_code_path_falls_back_not_crashes():
    """An unreadable/absent code_path degrades to the legacy path, not an error."""
    synth = MagicMock()
    synth.source = MagicMock(value="synthesized")
    synth.provenance = "evolved"
    synth.description = "does a thing"
    synth.name = "synth_tool"
    synth.code_path = None

    registry = MagicMock()
    registry.get = MagicMock(return_value=synth)
    forge = MagicMock()
    forge.test_code = MagicMock(return_value=(True, ""))
    new_entry = MagicMock(); new_entry.name = "synth_tool"
    forge.register_from_code = MagicMock(return_value=new_entry)

    mgr = Manager(llm_client=AsyncMock(), tool_registry=registry, tool_forge=forge)
    executed: list = []
    verdict = _sv(
        TaskOutcome.FAILURE,
        asset_verdicts=[
            AssetVerdict(
                kind=AssetKind.TOOL, ref="synth_tool", action=AssetAction.AMEND,
                evidence="rewrite it",
                amendments=[{"op": "replace", "target": "a", "content": "b"}],
                amended_content="def run(x):\n    return x\n",
            ),
        ],
    )
    rep = await mgr._execute_asset_verdicts(verdict, executed)
    # Legacy path: the caller-stripped amended_content is what gets validated.
    assert forge.test_code.call_args.args[0] == "def run(x):\n    return x"
    assert rep["tools_amended"] == 1


async def test_amend_builtin_tool_is_refused():
    """A builtin tool must never be code-mutated, seed provenance included.

    Builtins are registered as source=BUILTIN + provenance="base", so a guard
    requiring BOTH non-synthesized AND non-base never fired and forked an
    "evolved" copy of an engine-native builtin. Aligned with _retire_tool.
    """
    builtin = MagicMock()
    builtin.source = MagicMock(value="builtin")
    builtin.provenance = "base"
    builtin.description = "web search"
    builtin.name = "web_search"
    builtin.code_path = None

    registry = MagicMock()
    registry.get = MagicMock(return_value=builtin)
    forge = MagicMock()
    forge.test_code = MagicMock(return_value=(True, ""))
    forge.register_from_code = MagicMock()

    mgr = Manager(llm_client=AsyncMock(), tool_registry=registry, tool_forge=forge)
    executed: list = []
    verdict = _sv(
        TaskOutcome.FAILURE,
        asset_verdicts=[
            AssetVerdict(
                kind=AssetKind.TOOL, ref="web_search", action=AssetAction.AMEND,
                evidence="judge wants to rewrite a builtin",
                amendments=[{"op": "append", "content": "# extra"}],
                amended_content="def run(): pass",
            ),
        ],
    )
    rep = await mgr._execute_asset_verdicts(verdict, executed)
    forge.test_code.assert_not_called()
    forge.register_from_code.assert_not_called()
    assert rep["tools_amended"] == 0
    assert executed and executed[0]["action"] == "refused_builtin"


async def test_amend_user_seed_tool_is_refused():
    """source=USER + provenance=base (a human seed tool) is protected too."""
    seed = MagicMock()
    seed.source = MagicMock(value="user")
    seed.provenance = "base"
    seed.description = "run sql"
    seed.name = "run_sql"
    seed.code_path = None

    registry = MagicMock()
    registry.get = MagicMock(return_value=seed)
    forge = MagicMock()
    forge.test_code = MagicMock(return_value=(True, ""))
    forge.register_from_code = MagicMock()

    mgr = Manager(llm_client=AsyncMock(), tool_registry=registry, tool_forge=forge)
    executed: list = []
    verdict = _sv(
        TaskOutcome.FAILURE,
        asset_verdicts=[
            AssetVerdict(kind=AssetKind.TOOL, ref="run_sql", action=AssetAction.AMEND,
                         evidence="wants a rewrite",
                         amended_content="def run(): pass"),
        ],
    )
    rep = await mgr._execute_asset_verdicts(verdict, executed)
    forge.register_from_code.assert_not_called()
    assert rep["tools_amended"] == 0
    assert executed and executed[0]["action"] == "refused_builtin"


async def test_prepare_pair_merge_returns_none_on_empty_content():
    """Empty merged content must return None, the sentinel callers check for.

    Returning False passed neither the ``item is None`` nor the
    ``isinstance(item, BaseException)`` check, so False was handed to
    apply_prepared_pair_merge as if it were a prepared memory.
    """
    mgr = Manager(llm_client=AsyncMock(), memory_vault=MagicMock())
    a, b = _mem(mem_id="m1"), _mem(mem_id="m2")
    for decision in ({"decision": "merge", "content": ""},
                     {"decision": "merge", "content": "   "},
                     {"decision": "merge"}):
        assert await mgr._prepare_pair_merge(a, b, decision) is None


async def test_merge_memory_pairs_skips_merge_with_empty_content():
    """End to end: a 'merge' ruling with empty content is kept, never applied.

    The empty-content guard used to return False, which slipped past the
    caller's ``item is None`` check and was applied as if it were a prepared
    memory.
    """
    from ouroboros.core.schemas import Memory, MemoryType

    a = Memory(id="a1", type=MemoryType.STRATEGIC, content="lesson A",
               provenance="evolved")
    b = Memory(id="b2", type=MemoryType.STRATEGIC, content="lesson B",
               provenance="evolved")
    vault = MagicMock()
    vault.find_merge_pairs = AsyncMock(return_value=[(a, b)])
    vault.store = AsyncMock()
    vault.delete = AsyncMock(return_value=True)

    llm = AsyncMock()
    llm.generate = AsyncMock(return_value=MagicMock(content=(
        '{"decision": "merge", "merged_type": "strategic", "content": ""}'
    )))
    mgr = Manager(llm_client=llm, memory_vault=vault)
    report = await mgr.merge_memory_pairs()

    assert report["merged"] == 0
    assert report["kept"] == 1
    vault.store.assert_not_awaited()
    vault.delete.assert_not_awaited()


async def test_judge_whole_text_skill_replacement_is_not_applied():
    """The Judge sees a clipped skill body, so its whole-text rewrite is ignored."""
    skill = MagicMock(); skill.name = "combo"; skill.provenance = "evolved"
    new_entry = MagicMock(); new_entry.name = "combo"
    packer = MagicMock()
    packer.get_skill = MagicMock(return_value=skill)
    packer.amend = AsyncMock(return_value=new_entry)

    mgr = Manager(llm_client=AsyncMock(), skill_packer=packer)
    executed: list = []
    verdict = _sv(
        TaskOutcome.FAILURE,
        asset_verdicts=[
            AssetVerdict(kind=AssetKind.SKILL, ref="combo", action=AssetAction.AMEND,
                         evidence="workflow missed a precondition step",
                         amended_content="1. First check Z.\n2. Then run the combo."),
        ],
    )
    rep = await mgr._execute_asset_verdicts(verdict, executed)
    packer.amend.assert_not_awaited()
    assert rep["skills_amended"] == 0


# ---------------------------------------------------------------------------
# Subtask-level RETIRE is disabled for EVERY asset kind
# ---------------------------------------------------------------------------
# This replaces a five-test "base (seed) whitelist" section that no longer
# discriminated. Those tests fed a base-provenance asset to
# _execute_asset_verdicts and asserted it was not deleted -- but the method now
# downgrades retire to keep BEFORE looking at provenance, so they passed
# identically with provenance="evolved" and never called vault.get /
# registry.get at all. They read as "base is protected from deletion" while
# actually only re-proving the downgrade.
#
# The real base-is-never-deleted invariant is asserted where deletion can
# actually happen: test_govern_tool_assets_never_touches_base_or_builtin,
# test_merge_memory_pairs_refuses_base_member, and the amend_base_* forking
# tests above.

@pytest.mark.parametrize(
    "kind,ref,counter",
    [
        (AssetKind.MEMORY, "m1", "memories_retired"),
        (AssetKind.SKILL, "policy_workflow", "skills_retired"),
        (AssetKind.TOOL, "broken_synth", "tools_retired"),
    ],
)
async def test_subtask_retire_is_downgraded_for_every_kind(kind, ref, counter):
    """No asset kind can be deleted on one subtask's evidence, and the referencing
    skill of a retired-then-downgraded tool is not cascaded either."""
    vault = MagicMock()
    vault.delete = AsyncMock(return_value=True)
    vault.get = AsyncMock(return_value=_mem(provenance="evolved"))

    registry = MagicMock()
    registry.unregister = MagicMock(return_value=True)

    referencing = MagicMock(); referencing.name = "seed_combo"
    skill_packer = MagicMock()
    skill_packer.unregister = MagicMock(return_value=True)
    skill_packer.skills_referencing_tool = MagicMock(return_value=[referencing])

    mgr = Manager(llm_client=AsyncMock(), memory_vault=vault,
                  tool_registry=registry, skill_packer=skill_packer)
    executed: list = []
    verdict = _sv(
        TaskOutcome.FAILURE,
        asset_verdicts=[
            AssetVerdict(kind=kind, ref=ref, action=AssetAction.RETIRE,
                         evidence="judge ruled retire on one subtask"),
        ],
    )

    rep = await mgr._execute_asset_verdicts(verdict, executed)

    assert rep[counter] == 0
    assert executed and executed[0]["action"] == "retire_downgraded_to_keep"
    vault.delete.assert_not_awaited()
    registry.unregister.assert_not_called()
    skill_packer.unregister.assert_not_called()


# ---------------------------------------------------------------------------
# Q1: Manager.search_memory_for_worker (Worker-initiated on-demand recall)
# ---------------------------------------------------------------------------

async def test_search_memory_returns_relevant_lessons():
    """A relevant past lesson is recalled + gated and rendered for the Worker."""
    mem = _ops_mem()
    vault = MagicMock()
    vault.retrieve_sampled = AsyncMock(return_value=[mem])
    llm = AsyncMock()
    llm.constrained_tool_call = AsyncMock(return_value={
        "selected_memory_ids": ["m1"], "reasoning": "directly relevant"})
    mgr = Manager(llm_client=llm, memory_vault=vault)

    out = await mgr.search_memory_for_worker(
        "ffmpeg not found", keywords=["ffmpeg", "ffprobe"]
    )
    assert "imageio_ffmpeg" in out
    # Hybrid recall runs across 4 buckets (3 evolved + base).
    assert vault.retrieve_sampled.await_count == 4


async def test_search_memory_empty_when_no_candidate():
    """No recalled candidate => empty string (don't even call the gate LLM)."""
    vault = MagicMock()
    vault.retrieve_sampled = AsyncMock(return_value=[])
    llm = AsyncMock()
    llm.constrained_tool_call = AsyncMock(return_value={"selected_memory_ids": ["x"]})
    mgr = Manager(llm_client=llm, memory_vault=vault)

    out = await mgr.search_memory_for_worker("some novel error", keywords=[])
    assert out == ""
    llm.constrained_tool_call.assert_not_awaited()


async def test_search_memory_empty_when_gate_selects_nothing():
    """Candidate exists but the gate LLM selects none => empty string."""
    mem = _ops_mem()
    vault = MagicMock()
    vault.retrieve_sampled = AsyncMock(return_value=[mem])
    llm = AsyncMock()
    llm.constrained_tool_call = AsyncMock(return_value={"selected_memory_ids": []})
    mgr = Manager(llm_client=llm, memory_vault=vault)

    out = await mgr.search_memory_for_worker("unrelated request", keywords=["foo"])
    assert out == ""


async def test_search_memory_failsafe_renders_screened_on_llm_error():
    """Gate LLM raising => fall back to rendering the screened candidates."""
    mem = _ops_mem()
    vault = MagicMock()
    vault.retrieve_sampled = AsyncMock(return_value=[mem])
    llm = AsyncMock()
    llm.constrained_tool_call = AsyncMock(side_effect=RuntimeError("llm down"))
    mgr = Manager(llm_client=llm, memory_vault=vault)

    out = await mgr.search_memory_for_worker("err", keywords=["ffmpeg"])
    # Fail-safe: a Worker that explicitly asked for memory gets the screened set.
    assert "imageio_ffmpeg" in out


async def test_search_memory_empty_input_short_circuits():
    """Empty query and no keywords => no recall, empty string."""
    vault = MagicMock()
    vault.retrieve_sampled = AsyncMock(return_value=[_ops_mem()])
    mgr = Manager(llm_client=AsyncMock(), memory_vault=vault)

    out = await mgr.search_memory_for_worker("   ", keywords=[])
    assert out == ""
    vault.retrieve_sampled.assert_not_awaited()
# ---------------------------------------------------------------------------
# Q2: Manager.deliver_for_plan (plan-stage asset curation)
# ---------------------------------------------------------------------------

async def test_deliver_for_plan_curates_plan_assets():
    """Plan-stage delivery reuses the two-stage pipeline keyed on the task query."""
    m1 = _ops_mem()
    vault = MagicMock()
    vault.retrieve_sampled = AsyncMock(return_value=[m1])
    registry = MagicMock()
    registry.list_all = MagicMock(return_value=[_tool("video_review_extractor", "extract frames+audio")])
    skill = MagicMock()
    skill.name = "video_content_review"
    skill.tools = ["python_executor"]
    skill.abstract = "Identify false information in a video end to end."
    packer = MagicMock()
    packer.search_semantic = AsyncMock(return_value=[skill])
    llm = AsyncMock()
    llm.constrained_tool_call = AsyncMock(return_value={
        "scene": "Deciding whether a video makes false claims.",
        "keywords": [], "selected_memory_ids": ["m1"],
        "selected_skill_names": ["video_content_review"],
        "selected_tool_names": ["video_review_extractor"], "reasoning": "shapes the plan"})

    mgr = Manager(
        llm_client=llm, memory_vault=vault, skill_packer=packer, tool_registry=registry,
    )
    ctx = await mgr.deliver_for_plan(
        Task(query="Identify the false information in the current video.",
             context={"video_title": "t", "audio_transcript": "a"})
    )

    assert ctx.memory_ids == ["m1"]
    assert ctx.tool_names == ["video_review_extractor"]
    assert any(s["name"] == "video_content_review" for s in ctx.skill_items)
    assert ctx.scene == "Deciding whether a video makes false claims."


async def test_deliver_for_plan_failsafe_on_llm_error():
    """Plan-stage curation failure falls back to coarse-screened tools."""
    m1 = _ops_mem()
    vault = MagicMock()
    vault.retrieve_sampled = AsyncMock(return_value=[m1])
    registry = MagicMock()
    registry.list_all = MagicMock(return_value=[_tool("python_executor", "run python")])
    llm = AsyncMock()
    llm.constrained_tool_call = AsyncMock(side_effect=RuntimeError("llm down"))

    mgr = Manager(llm_client=llm, memory_vault=vault, tool_registry=registry)
    ctx = await mgr.deliver_for_plan(Task(query="some task", context={"k": "v"}))

    assert ctx.memory_ids == ["m1"]
    assert ctx.tool_names == ["python_executor"]
    assert ctx.scene == ""  # scene synthesis also failed -> empty, fall back to plain query


async def test_deliver_for_plan_scene_from_curation_call():
    """The scene is produced by the SINGLE plan-curation LLM call.

    Coarse screening uses task.query alone (the scene isn't known yet). The one
    curation pass both names the scene and selects assets; the scene is carried
    out on ctx for the Worker to reuse per subtask. No separate scene LLM call.
    """
    m1 = _ops_mem()
    vault = MagicMock()
    vault.retrieve_sampled = AsyncMock(return_value=[m1])
    registry = MagicMock()
    registry.list_all = MagicMock(return_value=[_tool("python_executor", "run python")])
    llm = AsyncMock()
    llm.constrained_tool_call = AsyncMock(return_value={
        "scene": "Deciding whether a political attack video is a policy violation.",
        "keywords": [], "selected_memory_ids": [], "selected_skill_names": [],
        "selected_tool_names": None, "reasoning": ""})
    mgr = Manager(llm_client=llm, memory_vault=vault, tool_registry=registry)
    ctx = await mgr.deliver_for_plan(
        Task(query="Classify this video.", context={"audio_transcript": "he is far-right"})
    )
    # Scene carried out for the Worker to reuse per subtask.
    assert ctx.scene == "Deciding whether a political attack video is a policy violation."
    # Exactly ONE LLM call (merged scene + curation) — no separate scene synthesis.
    assert llm.constrained_tool_call.await_count == 1
    # Coarse screen used task.query (parallel-free now, but still query-only).
    called_query = vault.retrieve_sampled.await_args_list[0].args[0]
    assert "Classify this video." in called_query


async def test_deliver_uses_scene_in_retrieval_query():
    """deliver() concatenates the passed scene onto the memory-retrieval query."""
    m1 = _ops_mem()
    vault = MagicMock()
    vault.retrieve_sampled = AsyncMock(return_value=[m1])
    registry = MagicMock()
    registry.list_all = MagicMock(return_value=[_tool("python_executor", "run python")])
    llm = AsyncMock()
    llm.constrained_tool_call = AsyncMock(return_value={
        "selected_memory_ids": [], "selected_skill_names": [],
        "selected_tool_names": None, "reasoning": ""})
    mgr = Manager(llm_client=llm, memory_vault=vault, tool_registry=registry)
    await mgr.deliver(
        "Review the transcript and frames.", "Classify this video.",
        scene="Deciding whether political speech is protected.",
    )
    called_query = vault.retrieve_sampled.await_args_list[0].args[0]
    assert "Review the transcript and frames." in called_query
    assert "protected" in called_query


async def test_deliver_empty_scene_falls_back_to_subtask_desc():
    """With no scene, deliver() retrieves on the plain subtask description."""
    m1 = _ops_mem()
    vault = MagicMock()
    vault.retrieve_sampled = AsyncMock(return_value=[m1])
    registry = MagicMock()
    registry.list_all = MagicMock(return_value=[_tool("python_executor", "run python")])
    llm = AsyncMock()
    llm.constrained_tool_call = AsyncMock(return_value={
        "selected_memory_ids": [], "selected_skill_names": [],
        "selected_tool_names": None, "reasoning": ""})
    mgr = Manager(llm_client=llm, memory_vault=vault, tool_registry=registry)
    await mgr.deliver("Transcribe the audio.", "task", scene="")
    called_query = vault.retrieve_sampled.await_args_list[0].args[0]
    assert called_query == "Transcribe the audio."


async def test_deliver_shows_scene_in_curation_prompt():
    """deliver() passes the scene into the LLM curation prompt (not just retrieval)."""
    m1 = _ops_mem()
    vault = MagicMock()
    vault.retrieve_sampled = AsyncMock(return_value=[m1])
    registry = MagicMock()
    registry.list_all = MagicMock(return_value=[_tool("python_executor", "run python")])
    llm = AsyncMock()
    llm.constrained_tool_call = AsyncMock(return_value={
        "selected_memory_ids": [], "selected_skill_names": [],
        "selected_tool_names": None, "reasoning": ""})
    mgr = Manager(llm_client=llm, memory_vault=vault, tool_registry=registry)
    await mgr.deliver(
        "Review the transcript and frames.", "Classify this video.",
        scene="Deciding whether a claim is supported by the evidence.",
    )
    user_prompt = llm.constrained_tool_call.await_args.kwargs["messages"][-1]["content"]
    assert "Scene: Deciding whether a claim is supported by the evidence." in user_prompt
    # Scene line sits right after the subtask header line.
    assert "Subtask: Review the transcript and frames." in user_prompt


async def test_deliver_empty_scene_omits_curation_scene_line():
    """With no scene, no 'Scene:' line is rendered in the prompt."""
    m1 = _ops_mem()
    vault = MagicMock()
    vault.retrieve_sampled = AsyncMock(return_value=[m1])
    registry = MagicMock()
    registry.list_all = MagicMock(return_value=[_tool("python_executor", "run python")])
    llm = AsyncMock()
    llm.constrained_tool_call = AsyncMock(return_value={
        "selected_memory_ids": [], "selected_skill_names": [],
        "selected_tool_names": None, "reasoning": ""})
    mgr = Manager(llm_client=llm, memory_vault=vault, tool_registry=registry)
    await mgr.deliver("Transcribe the audio.", "task", scene="")
    user_prompt = llm.constrained_tool_call.await_args.kwargs["messages"][-1]["content"]
    # Line-anchored: the scene renders as its own "Scene: ..." line, so absence
    # must be checked per line (a bare substring would also match other labels).
    assert not any(
        line.startswith("Scene:") for line in user_prompt.splitlines()
    )


def test_build_curation_prompt_scene_only_render():
    """The scene line renders once, right after the header, task-agnostically."""
    from ouroboros.runtime.manager import Manager
    prompt = Manager._build_curation_prompt(
        "Do the thing.", [], [], [], header="Subtask",
        scene="Deciding whether the two records describe the same entity.",
    )
    lines = prompt.splitlines()
    assert lines[0] == "Subtask: Do the thing."
    assert lines[1] == "Scene: Deciding whether the two records describe the same entity."
    # No plan-stage task-content block on the subtask path.
    assert "Task content (for naming the scene):" not in prompt


def test_build_curation_prompt_scene_and_task_content_coexist():
    """If both are present (theoretical), each renders on its own labelled line."""
    from ouroboros.runtime.manager import Manager
    prompt = Manager._build_curation_prompt(
        "Plan it.", [], [], [], header="Task",
        task_content="raw content here",
        scene="A one-line scene.",
    )
    assert "Scene: A one-line scene." in prompt
    assert "Task content (for naming the scene):" in prompt
    assert "raw content here" in prompt
# ---------------------------------------------------------------------------
# Q3: MemoryVault.store_deduped (write-time semantic dedup via LLM merge)
# ---------------------------------------------------------------------------

async def test_store_deduped_merges_into_existing():
    """A near-duplicate triggers an LLM merge that UPDATES the existing entry."""
    from ouroboros.core.schemas import Memory, MemoryType
    from ouroboros.evolution.memory_vault import MemoryVault

    existing = Memory(id="old-id", type=MemoryType.TOOL, content="old lesson", provenance="evolved")
    vault = MemoryVault.__new__(MemoryVault)  # bypass __init__ (no Qdrant/embedding deps)
    vault._config = MagicMock(write_dedup_cosine=0.92)
    vault._aux_temperature = 0.2
    vault._embedding = MagicMock()
    vault._embedding.embed_single = AsyncMock(return_value=[0.1, 0.2, 0.3])
    vault._store = MagicMock()
    vault._store.upsert = MagicMock()
    vault._llm = MagicMock()
    vault._llm.generate = AsyncMock(return_value=MagicMock(content='{"content": "merged lesson"}'))
    vault.store = AsyncMock()  # should NOT be called on a merge
    vault._retrieve = AsyncMock(return_value=[existing])

    fresh = Memory(type=MemoryType.TOOL, content="new lesson saying the same thing", provenance="evolved")
    result = await vault.store_deduped(fresh)

    assert result.id == "old-id"           # existing entry kept (history preserved)
    assert result.content == "merged lesson"
    vault.store.assert_not_awaited()        # new entry NOT written
    vault._store.upsert.assert_called_once()  # existing updated in place


async def test_store_deduped_stores_new_when_no_duplicate():
    """No near-duplicate => plain store of the new memory."""
    from ouroboros.core.schemas import Memory, MemoryType
    from ouroboros.evolution.memory_vault import MemoryVault

    vault = MemoryVault.__new__(MemoryVault)
    vault._config = MagicMock(write_dedup_cosine=0.92)
    vault._aux_temperature = 0.2
    vault._embedding = MagicMock()
    vault._embedding.embed_single = AsyncMock(return_value=[0.1, 0.2, 0.3])
    vault._llm = MagicMock()
    vault.store = AsyncMock()
    vault._retrieve = AsyncMock(return_value=[])  # no duplicate

    fresh = Memory(type=MemoryType.TOOL, content="a brand new lesson", provenance="evolved")
    result = await vault.store_deduped(fresh)

    assert result is fresh
    vault.store.assert_awaited_once()


async def test_store_deduped_failsafe_stores_new_on_merge_failure():
    """If the merge LLM output is unparseable, fall back to storing the new entry."""
    from ouroboros.core.schemas import Memory, MemoryType
    from ouroboros.evolution.memory_vault import MemoryVault

    existing = Memory(id="old-id", type=MemoryType.TOOL, content="old lesson", provenance="evolved")
    vault = MemoryVault.__new__(MemoryVault)
    vault._config = MagicMock(write_dedup_cosine=0.92)
    vault._aux_temperature = 0.2
    vault._embedding = MagicMock()
    vault._embedding.embed_single = AsyncMock(return_value=[0.1, 0.2, 0.3])
    vault._store = MagicMock()
    vault._llm = MagicMock()
    vault._llm.generate = AsyncMock(return_value=MagicMock(content="not json"))
    vault.store = AsyncMock()
    vault._retrieve = AsyncMock(return_value=[existing])

    fresh = Memory(type=MemoryType.TOOL, content="dup lesson", provenance="evolved")
    result = await vault.store_deduped(fresh)

    assert result is fresh
    vault.store.assert_awaited_once()  # fail-safe: never drop a lesson
# ---------------------------------------------------------------------------
# amend via structured diff (integration with _amend_memory)
# ---------------------------------------------------------------------------

async def test_amend_evolved_memory_via_diff_in_place():
    """Structured diff amends evolved memory IN PLACE (no delete+create)."""
    vault = MagicMock()
    mem = _mem(provenance="evolved", content="Always escalate political claims.")
    mem.embedding = [0.1, 0.2]
    vault.get = AsyncMock(return_value=mem)
    vault.store = AsyncMock()
    vault.delete = AsyncMock()

    async def _uip(m, new_content):
        m.content = new_content

    vault.update_in_place = AsyncMock(side_effect=_uip)
    mgr = Manager(llm_client=AsyncMock(), memory_vault=vault)

    executed: list = []
    verdict = _sv(
        TaskOutcome.FAILURE,
        asset_verdicts=[
            AssetVerdict(kind=AssetKind.MEMORY, ref="m1", action=AssetAction.AMEND,
                         evidence="over-general; political speech has higher bar",
                         amendments=[{"op": "replace",
                                      "target": "Always escalate political claims.",
                                      "content": "Escalate political claims ONLY IF they meet the harm threshold."}]),
        ],
    )
    rep = await mgr._execute_asset_verdicts(verdict, executed)
    # No delete — in-place update via update_in_place.
    vault.delete.assert_not_awaited()
    vault.store.assert_not_awaited()  # no fresh store either
    vault.update_in_place.assert_awaited_once()
    assert rep["memories_amended"] == 1
    assert executed[0]["action"] == "amended"
    assert mem.content == "Escalate political claims ONLY IF they meet the harm threshold."


async def test_amend_memory_fallback_to_amended_content():
    """Legacy fallback: if amendments is empty but amended_content set, use it."""
    vault = MagicMock()
    mem = _mem(provenance="evolved", content="old lesson")
    mem.embedding = [0.1]
    vault.get = AsyncMock(return_value=mem)

    async def _uip(m, new_content):
        m.content = new_content

    vault.update_in_place = AsyncMock(side_effect=_uip)
    mgr = Manager(llm_client=AsyncMock(), memory_vault=vault)

    executed: list = []
    verdict = _sv(
        TaskOutcome.FAILURE,
        asset_verdicts=[
            AssetVerdict(kind=AssetKind.MEMORY, ref="m1", action=AssetAction.AMEND,
                         evidence="legacy path",
                         amended_content="new full lesson"),
        ],
    )
    rep = await mgr._execute_asset_verdicts(verdict, executed)
    assert rep["memories_amended"] == 1
    assert mem.content == "new full lesson"


# ---------------------------------------------------------------------------
# forge dedup: description vs description (post-forge guard)
# ---------------------------------------------------------------------------

async def test_tool_already_covered_catches_same_description():
    """Tools with near-identical descriptions are flagged as covered."""
    entry = MagicMock()
    entry.provenance = "evolved"
    entry.name = "google_custom_search"
    entry.description = "Search the web using Google and return results."
    registry = MagicMock()
    registry.list_all = MagicMock(return_value=[entry])
    mgr = Manager(llm_client=AsyncMock(), tool_registry=registry)

    # New tool with very similar description
    new_desc = "Search the web using Google Custom Search and return results."
    assert await mgr._tool_already_covered(new_desc, exclude_name="new_google_search") is True


async def test_tool_already_covered_allows_different_capability():
    """Tools with genuinely different descriptions pass through."""
    entry = MagicMock()
    entry.provenance = "evolved"
    entry.name = "transcribe_audio_fast"
    entry.description = "Transcribe audio from a media file using Whisper."
    registry = MagicMock()
    registry.list_all = MagicMock(return_value=[entry])
    mgr = Manager(llm_client=AsyncMock(), tool_registry=registry)

    new_desc = "Search the web using DuckDuckGo and return HTML results."
    assert await mgr._tool_already_covered(new_desc, exclude_name="duckduckgo_search") is False


async def test_tool_already_covered_excludes_self():
    """The exclude_name param prevents the just-forged tool matching itself."""
    entry = MagicMock()
    entry.provenance = "evolved"
    entry.name = "web_search_v2"
    entry.description = "Search the web and return results."
    registry = MagicMock()
    registry.list_all = MagicMock(return_value=[entry])
    mgr = Manager(llm_client=AsyncMock(), tool_registry=registry)

    # Same description, same name excluded -> not covered
    assert await mgr._tool_already_covered("Search the web and return results.", exclude_name="web_search_v2") is False


# ---------------------------------------------------------------------------
# Asset freeze: a frozen kind stops NEW asset creation (amend/scoring stay on)
# ---------------------------------------------------------------------------

from ouroboros.core.config import FreezeAssetsConfig


def _set_freeze(mgr, tools=False, skills=False, memory=False):
    """Override a Manager's cached freeze switches (constructed unfrozen by the
    autouse conftest fixture)."""
    mgr._freeze = FreezeAssetsConfig(tools=tools, skills=skills, memory=memory)


async def test_freeze_memory_blocks_distilled_lesson_writes():
    """memory frozen => commit_subtask does NOT write distilled lessons."""
    vault = MagicMock()
    vault.store_deduped = AsyncMock()
    vault.store = AsyncMock()
    mgr = Manager(llm_client=AsyncMock(), memory_vault=vault)
    _set_freeze(mgr, memory=True)

    steps = [_step("a")]
    report = await mgr.commit_subtask(
        Task(query="q"), "do x", steps, "ok", verdict=_sv(TaskOutcome.SUCCESS),
        distilled_lessons=[{"type": "tool", "content": "a lesson"}],
    )
    vault.store_deduped.assert_not_awaited()
    vault.store.assert_not_awaited()
    assert report["distilled_lessons"] == []


async def test_freeze_memory_blocks_task_commit_distill():
    """memory frozen => commit() skips distill entirely (no distill LLM call)."""
    vault = MagicMock()
    vault.distill = AsyncMock(return_value=[])
    vault.store = AsyncMock()
    vault.store_deduped = AsyncMock()
    mgr = Manager(llm_client=AsyncMock(), memory_vault=vault)
    _set_freeze(mgr, memory=True)

    traj = [{"tool_name": "a", "tool_result": {"success": True}}]
    verdict = TaskVerdict(outcome=TaskOutcome.FAILURE, memory="a failure tip")
    exp = await mgr.commit(Task(query="q"), _exp(traj, TaskOutcome.FAILURE), verdict)
    vault.distill.assert_not_awaited()
    vault.store.assert_not_awaited()
    vault.store_deduped.assert_not_awaited()
    assert exp.distilled_principles == []


async def test_freeze_does_not_block_amend():
    """Freezing creation must NOT block amend (evolve repair stays available)."""
    vault = MagicMock()
    mem = _mem(provenance="evolved", content="old lesson")
    mem.embedding = [0.1]
    vault.get = AsyncMock(return_value=mem)
    vault.store = AsyncMock()
    vault.delete = AsyncMock()

    async def _uip(m, new_content):
        m.content = new_content

    vault.update_in_place = AsyncMock(side_effect=_uip)
    mgr = Manager(llm_client=AsyncMock(), memory_vault=vault)
    _set_freeze(mgr, tools=True, skills=True, memory=True)

    steps = [_step("a", success=False, error="followed bad advice")]
    verdict = _sv(
        TaskOutcome.FAILURE,
        asset_verdicts=[
            AssetVerdict(kind=AssetKind.MEMORY, ref="m1", action=AssetAction.AMEND,
                         evidence="over-general",
                         amended_content="When X, do Y — but not when Z."),
        ],
    )
    report = await mgr.commit_subtask(Task(query="q"), "do x", steps, None, verdict=verdict)
    # amend executed in place despite memory being frozen.
    vault.update_in_place.assert_awaited_once()
    assert report["retire_counts"]["memories_retired"] == 0
    assert mem.content == "When X, do Y — but not when Z."


# ---------------------------------------------------------------------------
# Post-hoc pairwise memory merge
# ---------------------------------------------------------------------------

async def test_merge_memory_pairs_merges_redundant_pair():
    """A 'merge' decision writes one consolidated memory and deletes the pair."""
    from ouroboros.core.schemas import Memory, MemoryType

    a = Memory(id="a1", type=MemoryType.STRATEGIC, content="Check comments for corrections.",
               provenance="evolved", source_task_id="t1")
    b = Memory(id="b2", type=MemoryType.PROCEDURAL, content="Read the comment section to spot corrections.",
               provenance="evolved", source_task_id="t1")
    vault = MagicMock()
    vault.find_merge_pairs = AsyncMock(return_value=[(a, b)])
    vault.store = AsyncMock()
    vault.delete = AsyncMock(return_value=True)

    llm = AsyncMock()
    llm.generate = AsyncMock(return_value=MagicMock(content=(
        '{"decision": "merge", "merged_type": "strategic", '
        '"content": "When verifying claims, check the comment section for crowd corrections."}'
    )))
    mgr = Manager(llm_client=llm, memory_vault=vault)
    report = await mgr.merge_memory_pairs(scope_task_ids={"t1"})

    assert report["merged"] == 1
    assert report["kept"] == 0
    vault.store.assert_awaited_once()
    # both originals deleted
    deleted = {c.args[0] for c in vault.delete.await_args_list}
    assert deleted == {"a1", "b2"}


async def test_merge_memory_pairs_inherits_promoted_flag():
    """If either member was promoted into a skill, the merged result stays sealed.

    'Promoted into a skill' is a fact that must travel with the content: the
    consolidated lesson must NOT become eligible for re-promotion (which would
    push already-in-skill content into the carrier a second time).
    """
    from ouroboros.core.schemas import Memory, MemoryType

    a = Memory(id="a1", type=MemoryType.STRATEGIC, content="Check comments for corrections.",
               provenance="evolved", source_task_id="t1", promoted_to_skill=True,
               promoted_into="verify_claims")
    b = Memory(id="b2", type=MemoryType.PROCEDURAL, content="Read the comment section to spot corrections.",
               provenance="evolved", source_task_id="t1", promoted_to_skill=False)
    vault = MagicMock()
    vault.find_merge_pairs = AsyncMock(return_value=[(a, b)])
    stored: list = []
    vault.store = AsyncMock(side_effect=lambda m: stored.append(m))
    vault.delete = AsyncMock(return_value=True)

    llm = AsyncMock()
    llm.generate = AsyncMock(return_value=MagicMock(content=(
        '{"decision": "merge", "merged_type": "strategic", '
        '"content": "When verifying claims, check the comment section for crowd corrections."}'
    )))
    mgr = Manager(llm_client=llm, memory_vault=vault)
    report = await mgr.merge_memory_pairs(scope_task_ids={"t1"})

    assert report["merged"] == 1
    assert len(stored) == 1
    # The merged lesson inherits the sealed (promoted) state so it is never re-promoted.
    assert stored[0].promoted_to_skill is True
    # ...and keeps its target, so retiring that skill unseals it again.
    assert stored[0].promoted_into == "verify_claims"



async def test_merge_memory_pairs_keep_leaves_both():
    """A 'keep' decision touches neither memory."""
    from ouroboros.core.schemas import Memory, MemoryType

    a = Memory(id="a1", type=MemoryType.TOOL, content="google_search caps at 5 results.",
               provenance="evolved")
    b = Memory(id="b2", type=MemoryType.STRATEGIC, content="Prefer primary sources over blogs.",
               provenance="evolved")
    vault = MagicMock()
    vault.find_merge_pairs = AsyncMock(return_value=[(a, b)])
    vault.store = AsyncMock()
    vault.delete = AsyncMock(return_value=True)

    llm = AsyncMock()
    llm.generate = AsyncMock(return_value=MagicMock(content=(
        '{"decision": "keep", "merged_type": "tool", "content": ""}'
    )))
    mgr = Manager(llm_client=llm, memory_vault=vault)
    report = await mgr.merge_memory_pairs()

    assert report["merged"] == 0
    assert report["kept"] == 1
    vault.store.assert_not_awaited()
    vault.delete.assert_not_awaited()


async def test_merge_memory_pairs_refuses_base_member():
    """Even if the LLM says merge, a base member in the pair aborts the merge."""
    from ouroboros.core.schemas import Memory, MemoryType

    a = Memory(id="a1", type=MemoryType.STRATEGIC, content="seed principle", provenance="base")
    b = Memory(id="b2", type=MemoryType.STRATEGIC, content="evolved echo of it", provenance="evolved")
    vault = MagicMock()
    vault.find_merge_pairs = AsyncMock(return_value=[(a, b)])
    vault.store = AsyncMock()
    vault.delete = AsyncMock(return_value=True)

    llm = AsyncMock()
    llm.generate = AsyncMock(return_value=MagicMock(content=(
        '{"decision": "merge", "merged_type": "strategic", "content": "merged"}'
    )))
    mgr = Manager(llm_client=llm, memory_vault=vault)
    report = await mgr.merge_memory_pairs()

    assert report["merged"] == 0
    assert report["kept"] == 1
    vault.store.assert_not_awaited()
    vault.delete.assert_not_awaited()


async def test_merge_memory_pairs_empty_when_no_pairs():
    """No candidate pairs => no LLM calls, empty report."""
    vault = MagicMock()
    vault.find_merge_pairs = AsyncMock(return_value=[])
    llm = AsyncMock()
    llm.generate = AsyncMock()
    mgr = Manager(llm_client=llm, memory_vault=vault)
    report = await mgr.merge_memory_pairs()

    assert report == {"pairs_reviewed": 0, "merged": 0, "kept": 0, "merged_events": []}
    llm.generate.assert_not_awaited()


# ---------------------------------------------------------------------------
# Manager: per-memory contribution feedback (core/harmful accumulation)
# ---------------------------------------------------------------------------

async def test_record_memory_feedback_passes_contribution_and_note():
    """Contribution label + harm note flow through to vault.update_scores."""
    vault = MagicMock()
    vault.update_scores = AsyncMock()
    mgr = Manager(llm_client=AsyncMock(), memory_vault=vault)

    await mgr.record_memory_feedback(
        ["m1", "m2"], was_useful=False,
        contributions={
            "m1": {"label": "harmful", "note": "misfired on opinion video"},
            "m2": {"label": "useful", "note": ""},
        },
    )
    calls = {c.args[0]: c.args for c in vault.update_scores.await_args_list}
    assert calls["m1"] == ("m1", False, "harmful", "misfired on opinion video")
    assert calls["m2"] == ("m2", False, "useful", "")


def test_memory_record_contribution_counters_and_harm_notes():
    """record_contribution bumps the right counter and caps harm notes at 3."""
    from ouroboros.core.schemas import Memory, MemoryType

    m = Memory(type=MemoryType.STRATEGIC, content="x")
    m.record_contribution("useful")
    m.record_contribution("useful")
    m.record_contribution("harmful", "note1")
    m.record_contribution("harmful", "note2")
    m.record_contribution("harmful", "note3")
    m.record_contribution("harmful", "note4")
    assert m.useful_count == 2
    assert m.harmful_count == 4
    # ring buffer keeps only the last 3 notes
    assert m.recent_harm_notes == ["note2", "note3", "note4"]


def test_memory_record_access_counts_success_failure():
    """record_access splits into success/failure counters alongside score drift."""
    from ouroboros.core.schemas import Memory, MemoryType

    m = Memory(type=MemoryType.STRATEGIC, content="x", score=0.5)
    m.record_access(True)
    m.record_access(False)
    m.record_access(True)
    assert m.success_count == 2
    assert m.failure_count == 1
    assert m.access_count == 3


# ---------------------------------------------------------------------------
# Memory score drift: the Judge's attribution outranks the subtask outcome
# ---------------------------------------------------------------------------

def _mem_at(score: float):
    from ouroboros.core.schemas import Memory, MemoryType

    return Memory(type=MemoryType.STRATEGIC, content="x", score=score)


def test_harmful_memory_loses_score_on_a_successful_subtask():
    """The whole point: riding a successful subtask must not reward a harmful
    memory. Before the attribution reached the drift, this gained +0.05."""
    m = _mem_at(0.5)
    m.record_access(True, "harmful")
    assert m.score < 0.5
    # The outcome counter still records what it observed.
    assert m.success_count == 1


def test_useful_memory_gains_score_on_a_failed_subtask():
    """Mirror case: a memory that was decisive-right is not punished for a
    subtask that failed for unrelated reasons."""
    m = _mem_at(0.5)
    m.record_access(False, "useful")
    assert m.score > 0.5
    assert m.failure_count == 1


def test_neutral_attribution_leaves_the_retrieval_prior_alone():
    m = _mem_at(0.5)
    m.record_access(True, "neutral")
    m.record_access(False, "neutral")
    assert m.score == 0.5
    assert (m.success_count, m.failure_count) == (1, 1)


def test_no_attribution_keeps_the_outcome_only_drift():
    """Datasets whose Judge emits no attribution must behave exactly as before."""
    up = _mem_at(0.5)
    up.record_access(True)
    assert up.score == pytest.approx(0.55)
    down = _mem_at(0.5)
    down.record_access(False)
    assert down.score == pytest.approx(0.48)


def test_harm_outweighs_help_per_event():
    """One decisive-wrong recall must cost more than one decisive-right earns,
    or a mostly-fine memory that occasionally decides wrong never drifts down."""
    from ouroboros.core.schemas import contribution_drift

    assert abs(contribution_drift("harmful", True)) > contribution_drift("useful", True)


def test_severity_sharpens_harm_and_never_softens_it():
    from ouroboros.core.schemas import contribution_drift

    base = contribution_drift("harmful", True, 1.0)
    assert contribution_drift("harmful", True, 4.0) < base
    # Below 1.0 is clamped: a domain may sharpen the penalty, not discount it.
    assert contribution_drift("harmful", True, 0.1) == base
    # It must never flip sign into a reward.
    assert contribution_drift("harmful", True, 99.0) < 0


def test_severity_does_not_touch_useful_or_neutral():
    from ouroboros.core.schemas import contribution_drift

    assert contribution_drift("useful", True, 4.0) == contribution_drift("useful", True)
    assert contribution_drift("neutral", True, 4.0) == 0.0


def test_score_stays_clamped_to_unit_range():
    low = _mem_at(0.02)
    low.record_access(True, "harmful", 4.0)
    assert low.score == 0.0
    high = _mem_at(0.99)
    high.record_access(True, "useful")
    assert high.score == 1.0


# ---------------------------------------------------------------------------
# Manager: periodic governance (promote / scope-amend / retire)
# ---------------------------------------------------------------------------

class _StubEmbedding:
    """Zero-vector embedding client.

    SkillPacker resolves `_embedding` lazily, so a packer built without one
    silently downloads and runs sentence-transformers the first time governance
    embeds an abstract — 58s inside what is otherwise a mock-only test. These
    tests assert skill-carrier bookkeeping, never similarity, so a constant
    vector is enough. Real embedding behavior is covered in test_skill_packer.py.
    """

    async def embed_single(self, text: str) -> list[float]:
        return [1.0, 0.0, 0.0]

    async def embed(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0, 0.0] for _ in texts]


def _gov_packer(tmp_path, **kwargs):
    """A SkillPacker that never touches the real embedding model."""
    from ouroboros.evolution.skill_packer import SkillPacker

    kwargs.setdefault("llm_client", AsyncMock())
    return SkillPacker(
        data_dir=str(tmp_path / "skills"),
        embedding_client=_StubEmbedding(),
        **kwargs,
    )


def _gov_vault_for(candidates):
    """A MagicMock vault wired for governance: candidate listing + write stubs."""
    vault = MagicMock()
    vault.list_governance_candidates = AsyncMock(return_value=list(candidates))
    vault._embedding = MagicMock()
    vault._embedding.embed_single = AsyncMock(return_value=[1.0, 0.0, 0.0])
    vault._store = MagicMock()
    vault._store.upsert = MagicMock()

    async def _mark_promoted(mem, into=""):
        mem.promoted_to_skill = True
        mem.promoted_into = into

    async def _update_in_place(mem, new_content):
        mem.content = new_content

    vault.mark_promoted = AsyncMock(side_effect=_mark_promoted)
    vault.update_in_place = AsyncMock(side_effect=_update_in_place)
    vault.embed_text = AsyncMock(return_value=[1.0, 0.0, 0.0])
    return vault


async def test_govern_promotes_proven_memory_into_single_carrier(tmp_path, monkeypatch):
    """A high-core memory is folded into the base skill's single carrier; a
    SECOND promotion accumulates on the SAME carrier (no _amended2 breeding)."""
    from ouroboros.core.config import get_settings
    from ouroboros.core.schemas import Memory, MemoryType

    # This test exercises the PROMOTE branch; the shipped config disables it.
    monkeypatch.setattr(get_settings().manager.evolution.memory_governance,
                        "promote_enabled", True, raising=False)

    packer = _gov_packer(tmp_path)
    packer.register_seed(name="inv", tools=["t1", "t2"],
                         instructions="# Inv\n\n## Pitfalls\n- be careful",
                         abstract="investigate videos")

    m1 = Memory(type=MemoryType.STRATEGIC, content="opinion videos default to approve",
                useful_count=5, harmful_count=0, access_count=9)
    m2 = Memory(type=MemoryType.STRATEGIC, content="cite credible source before escalating",
                useful_count=4, harmful_count=0, access_count=8)
    vault = _gov_vault_for([m1, m2])

    llm = AsyncMock()
    llm.generate = AsyncMock(side_effect=[
        MagicMock(content="<<<<<<< SEARCH\n- be careful\n=======\n- be careful\n- opinion default approve\n>>>>>>> REPLACE"),
        MagicMock(content="<<<<<<< SEARCH\n- opinion default approve\n=======\n- opinion default approve\n- cite source first\n>>>>>>> REPLACE"),
    ])
    mgr = Manager(llm_client=llm, memory_vault=vault, skill_packer=packer)

    report = await mgr.govern_memory_assets()
    assert report["promoted"] == 2
    # Exactly ONE evolved carrier exists (base + single {base}_amended).
    names = {s.name for s in packer.list_skills()}
    assert names == {"inv", "inv_amended"}
    carrier = packer.get_skill("inv_amended")
    # Both promotions accumulated onto the one carrier.
    assert "opinion default approve" in carrier.instructions
    assert "cite source first" in carrier.instructions
    # Memories were marked promoted (idempotent guard) -> upsert called.
    assert m1.promoted_to_skill is True
    assert m2.promoted_to_skill is True


async def test_govern_promotes_into_evolved_skill_when_enabled(tmp_path, monkeypatch):
    """Dataset patches may opt in to promoting a mature memory into an evolved skill."""
    from ouroboros.core.config import get_settings
    from ouroboros.core.schemas import Memory, MemoryType
    from ouroboros.evolution.skill_packer import SkillEntry

    monkeypatch.setattr(get_settings().manager.evolution.memory_governance,
                        "promote_enabled", True, raising=False)
    monkeypatch.setattr(get_settings().manager.evolution.memory_governance,
                        "promote_to_evolved_skills", True, raising=False)

    packer = _gov_packer(tmp_path)
    evolved = SkillEntry(
        id="evolved1", name="workflow", tools=["run_task_bash"],
        description="A structured input inspection workflow",
        instructions="# Workflow\n\n- inspect input",
        provenance="evolved", abstract="inspect structured input",
        abstract_embedding=[1.0, 0.0, 0.0],
    )
    await packer.apply_prepared_create(await packer.prepare_create(evolved))
    memory = Memory(
        type=MemoryType.PROCEDURAL, content="validate input schema before writing",
        useful_count=5, harmful_count=0, access_count=10,
        embedding=[1.0, 0.0, 0.0],
    )
    vault = _gov_vault_for([memory])
    llm = AsyncMock()
    llm.generate = AsyncMock(return_value=MagicMock(
        content="<<<<<<< SEARCH\n- inspect input\n=======\n- inspect input\n- validate schema\n>>>>>>> REPLACE"
    ))
    mgr = Manager(llm_client=llm, memory_vault=vault, skill_packer=packer)

    report = await mgr.govern_memory_assets()

    assert report["promoted"] == 1
    assert packer.get_skill("workflow").provenance == "evolved"
    assert "validate schema" in packer.get_skill("workflow").instructions
    assert memory.promoted_to_skill is True


async def test_govern_promotion_is_idempotent(tmp_path):
    """An already-promoted memory is not promoted again."""
    from ouroboros.core.schemas import Memory, MemoryType

    packer = _gov_packer(tmp_path)
    packer.register_seed(name="inv", tools=["t1"], instructions="body", abstract="a")
    m = Memory(type=MemoryType.STRATEGIC, content="x",
               useful_count=9, harmful_count=0, access_count=20, promoted_to_skill=True)
    vault = _gov_vault_for([m])
    llm = AsyncMock()
    llm.generate = AsyncMock()
    mgr = Manager(llm_client=llm, memory_vault=vault, skill_packer=packer)

    report = await mgr.govern_memory_assets()
    assert report["promoted"] == 0
    llm.generate.assert_not_awaited()  # never even synthesized a diff


async def test_govern_promotes_high_traffic_memory_under_harm_rate_gate(tmp_path, monkeypatch):
    """A proven high-traffic memory with a RARE misfire (harm=1 over access=125,
    a 0.8% rate) must still promote via the ratio gate, even though harm > the
    absolute promote_harmful_max floor (0). A low-traffic memory with the same
    single harm hit does NOT qualify (rate gate needs enough traffic) and falls
    through to scope-amend instead."""
    from ouroboros.core.config import get_settings
    from ouroboros.core.schemas import Memory, MemoryType

    # This test exercises the PROMOTE branch; the shipped config disables it.
    monkeypatch.setattr(get_settings().manager.evolution.memory_governance,
                        "promote_enabled", True, raising=False)

    packer = _gov_packer(tmp_path)
    packer.register_seed(name="inv", tools=["t1", "t2"],
                         instructions="# Inv\n\n## Pitfalls\n- be careful",
                         abstract="investigate videos")

    # Workhorse: harm=1 but access=125 -> rate 0.008 <= 0.05, and access >= 20.
    proven = Memory(type=MemoryType.STRATEGIC, content="scrutinize expert videos for AI",
                    useful_count=17, harmful_count=1, access_count=125)
    # Low-traffic: same single harm but only access=6 -> rate gate does not apply
    # (below promote_harmful_rate_min_access) and harm > absolute floor -> amend.
    fresh = Memory(type=MemoryType.STRATEGIC, content="niche lesson used rarely",
                   useful_count=4, harmful_count=1, access_count=6)
    fresh.recent_harm_notes = ["misfired on a satire clip"]
    vault = _gov_vault_for([proven, fresh])
    # _scope_amend_memory -> _amend_memory reads the target back via vault.get.
    vault.get = AsyncMock(return_value=fresh)

    llm = AsyncMock()
    llm.generate = AsyncMock(side_effect=[
        # promotion diff (proven -> carrier)
        MagicMock(content="<<<<<<< SEARCH\n- be careful\n=======\n- be careful\n- scrutinize expert videos for AI\n>>>>>>> REPLACE"),
        # scope-amend diff (fresh: narrow its scope)
        MagicMock(content="<<<<<<< SEARCH\nniche lesson used rarely\n=======\nniche lesson used rarely (not for satire)\n>>>>>>> REPLACE"),
    ])
    mgr = Manager(llm_client=llm, memory_vault=vault, skill_packer=packer)

    report = await mgr.govern_memory_assets()
    # Only the high-traffic workhorse promotes; the low-traffic one is amended.
    assert report["promoted"] == 1
    assert report["amended"] == 1
    assert proven.promoted_to_skill is True
    assert fresh.promoted_to_skill is False


async def test_govern_duplicate_memory_marked_promoted_no_edit(tmp_path, monkeypatch):
    """A near-duplicate memory whose lesson the skill already covers: the agent
    returns empty amendments -> skill is NOT edited, but the memory IS marked
    promoted so it is not re-attempted every sweep."""
    from ouroboros.core.config import get_settings
    from ouroboros.core.schemas import Memory, MemoryType

    # This test exercises the PROMOTE branch; the shipped config disables it.
    monkeypatch.setattr(get_settings().manager.evolution.memory_governance,
                        "promote_enabled", True, raising=False)

    packer = _gov_packer(tmp_path)
    packer.register_seed(name="inv", tools=["t1"],
                         instructions="# Inv\n\n## Pitfalls\n- opinion videos default approve",
                         abstract="investigate videos")
    m = Memory(type=MemoryType.STRATEGIC, content="opinion videos should default to approve",
               useful_count=5, harmful_count=0, access_count=9)
    vault = _gov_vault_for([m])
    llm = AsyncMock()
    # Agent judges the skill already covers it.
    llm.generate = AsyncMock(return_value=MagicMock(content="COVERED"))
    mgr = Manager(llm_client=llm, memory_vault=vault, skill_packer=packer)

    report = await mgr.govern_memory_assets()
    assert report["promoted"] == 0
    assert report["promoted_duplicate"] == 1
    # The memory was marked promoted (so it won't be re-attempted) ...
    assert m.promoted_to_skill is True
    vault.mark_promoted.assert_called()
    # ... but no evolved carrier was created (skill left untouched).
    assert {s.name for s in packer.list_skills()} == {"inv"}


@pytest.mark.parametrize("reply", [
    "The skill already states this lesson; no edit needed.",
    "NOT_BELONG",
])
async def test_govern_promotion_unclear_or_unrelated_reply_does_not_mark(
    tmp_path, monkeypatch, reply,
):
    """A reply without blocks or COVERED must not mark the memory promoted:
    a malformed answer would otherwise retire it from promotion forever."""
    from ouroboros.core.config import get_settings
    from ouroboros.core.schemas import Memory, MemoryType

    monkeypatch.setattr(get_settings().manager.evolution.memory_governance,
                        "promote_enabled", True, raising=False)
    packer = _gov_packer(tmp_path)
    packer.register_seed(name="inv", tools=["t1"], instructions="- a", abstract="a")
    m = Memory(type=MemoryType.STRATEGIC, content="x",
               useful_count=5, harmful_count=0, access_count=9)
    vault = _gov_vault_for([m])
    llm = AsyncMock()
    llm.generate = AsyncMock(return_value=MagicMock(content=reply))
    mgr = Manager(llm_client=llm, memory_vault=vault, skill_packer=packer)

    report = await mgr.govern_memory_assets()
    assert report["promoted"] == report["promoted_duplicate"] == 0
    assert m.promoted_to_skill is False
    assert {s.name for s in packer.list_skills()} == {"inv"}


async def test_govern_promotion_llm_failure_does_not_mark(tmp_path):
    """A transient LLM call failure (exception) leaves the memory UNMARKED so a
    later sweep retries (distinct from a no-block reply, which is a deliberate
    'already covered' decline)."""
    from ouroboros.core.schemas import Memory, MemoryType

    packer = _gov_packer(tmp_path)
    packer.register_seed(name="inv", tools=["t1"], instructions="body", abstract="a")
    m = Memory(type=MemoryType.STRATEGIC, content="x",
               useful_count=5, harmful_count=0, access_count=9)
    vault = _gov_vault_for([m])
    llm = AsyncMock()
    llm.generate = AsyncMock(side_effect=RuntimeError("network blip"))
    mgr = Manager(llm_client=llm, memory_vault=vault, skill_packer=packer)

    report = await mgr.govern_memory_assets()
    assert report["promoted"] == 0
    assert report["promoted_duplicate"] == 0
    assert m.promoted_to_skill is False  # NOT marked -> retried next sweep


async def test_govern_promotion_partial_does_not_increment_promoted(
    tmp_path, monkeypatch
):
    """A completed skill write plus failed memory mark is reported as partial."""
    from ouroboros.core.config import get_settings
    from ouroboros.core.schemas import Memory, MemoryType

    cfg = get_settings().manager.evolution.memory_governance
    monkeypatch.setattr(cfg, "promote_enabled", True, raising=False)
    memory = Memory(
        type=MemoryType.STRATEGIC, content="new proven lesson",
        useful_count=5, harmful_count=0, access_count=9,
    )
    vault = _gov_vault_for([memory])
    vault._write_lock = asyncio.Lock()
    vault.write_lock = vault._write_lock
    vault.prepare_mark_promoted = AsyncMock(return_value=object())
    vault._matches_prepared_promotion_unlocked = MagicMock(return_value=True)
    vault._apply_prepared_promotion_unlocked = MagicMock(
        return_value=MutationResult.skipped()
    )

    packer = _gov_packer(tmp_path)
    packer.register_seed(
        name="inv", tools=["t1"],
        instructions="# Inv\n\n- existing", abstract="investigate",
    )
    llm = AsyncMock()
    llm.generate = AsyncMock(return_value=MagicMock(
        content=(
            "<<<<<<< SEARCH\n- existing\n=======\n"
            "- existing\n- new proven lesson\n>>>>>>> REPLACE"
        )
    ))
    manager = Manager(
        llm_client=llm, memory_vault=vault, skill_packer=packer
    )

    report = await manager.govern_memory_assets()

    assert report["promoted"] == 0
    assert report["skipped"] == 1
    assert report["events"][0]["action"] == "promote_partial"
    assert packer.get_skill("inv_amended") is not None
    assert memory.promoted_to_skill is False


async def test_govern_scope_amends_good_but_harmful_memory(tmp_path):
    """A memory with a good record (core>0) that recently caused harm is
    scope-amended in place, NOT retired ('give it a chance')."""
    from ouroboros.core.schemas import Memory, MemoryType

    m = Memory(type=MemoryType.STRATEGIC,
               content="unverified crisis footage is miscontextualized -> escalate",
               useful_count=3, harmful_count=2, access_count=7,
               recent_harm_notes=["over-escalated a credible news report"])
    vault = _gov_vault_for([m])
    vault.get = AsyncMock(return_value=m)  # _amend_memory reads original via get
    llm = AsyncMock()
    llm.generate = AsyncMock(return_value=MagicMock(
        content=(
            "<<<<<<< SEARCH\n"
            "unverified crisis footage is miscontextualized -> escalate\n"
            "=======\n"
            "unverified crisis footage is miscontextualized -> escalate UNLESS it is credible news reporting.\n"
            ">>>>>>> REPLACE"
        )
    ))
    mgr = Manager(llm_client=llm, memory_vault=vault)

    report = await mgr.govern_memory_assets()
    assert report["amended"] == 1
    assert report["retired"] == 0
    assert report["amend_missed"] == 0
    # In-place amend: original content updated + upserted (not deleted).
    assert "UNLESS it is credible news reporting." in m.content
    vault.update_in_place.assert_called()


async def test_govern_scope_amend_miss_is_recorded():
    """A scope-amend whose diff never lands leaves the memory intact (unchanged
    behaviour) but must no longer be invisible: it emits a scope_amend_miss event
    carrying why it missed."""
    from ouroboros.core.schemas import Memory, MemoryType

    m = Memory(type=MemoryType.STRATEGIC, content="the stored lesson text",
               useful_count=3, harmful_count=2, access_count=7,
               recent_harm_notes=["misfired on a satire clip"])
    vault = _gov_vault_for([m])
    vault.get = AsyncMock(return_value=m)
    llm = AsyncMock()
    llm.generate = AsyncMock(return_value=MagicMock(
        content=("<<<<<<< SEARCH\na quote that is not in the memory\n"
                 "=======\nreplacement\n>>>>>>> REPLACE")
    ))
    mgr = Manager(llm_client=llm, memory_vault=vault)

    report = await mgr.govern_memory_assets()
    assert report["amended"] == 0
    assert report["amend_missed"] == 1
    assert m.content == "the stored lesson text"
    miss = [e for e in report["events"] if e["action"] == "scope_amend_miss"]
    assert len(miss) == 1
    assert miss[0]["miss_reason"] == "all_blocks_missed_target"
    assert miss[0]["harm_notes"] == 1


async def test_govern_scope_amend_miss_when_no_blocks_synthesized():
    """The other silent path: the LLM declined to produce any diff."""
    from ouroboros.core.schemas import Memory, MemoryType

    m = Memory(type=MemoryType.STRATEGIC, content="lesson text",
               useful_count=3, harmful_count=1, access_count=7,
               recent_harm_notes=["misfired once"])
    vault = _gov_vault_for([m])
    vault.get = AsyncMock(return_value=m)
    llm = AsyncMock()
    llm.generate = AsyncMock(return_value=MagicMock(content="no diff needed"))
    mgr = Manager(llm_client=llm, memory_vault=vault)

    report = await mgr.govern_memory_assets()
    assert report["amend_missed"] == 1
    miss = [e for e in report["events"] if e["action"] == "scope_amend_miss"]
    assert miss[0]["miss_reason"] == "no_blocks_synthesized"


async def test_govern_retires_purely_harmful_memory():
    """A memory whose harm dominates (harm>core and harm>1) is retired."""
    from ouroboros.core.schemas import Memory, MemoryType

    m = Memory(type=MemoryType.STRATEGIC, content="lookup_policy is defective, avoid it",
               useful_count=0, harmful_count=4, access_count=6, score=0.1)
    vault = _gov_vault_for([m])
    vault.get = AsyncMock(return_value=m)  # _is_base_memory check -> evolved
    vault.delete = AsyncMock(return_value=True)
    mgr = Manager(llm_client=AsyncMock(), memory_vault=vault)

    report = await mgr.govern_memory_assets()
    assert report["retired"] == 1
    vault.delete.assert_awaited_once_with(m.id)


async def test_govern_retires_when_harm_dominates_despite_some_core():
    """New rule: harm>core AND harm>1 retires even a memory with SOME core value
    (harm-dominant is not a 'give it a chance' case). useful=1, harm=3 -> retire."""
    from ouroboros.core.schemas import Memory, MemoryType

    m = Memory(type=MemoryType.STRATEGIC, content="over-broad routing rule",
               useful_count=1, harmful_count=3, access_count=8, score=0.5)
    vault = _gov_vault_for([m])
    vault.get = AsyncMock(return_value=m)
    vault.delete = AsyncMock(return_value=True)
    mgr = Manager(llm_client=AsyncMock(), memory_vault=vault)

    report = await mgr.govern_memory_assets()
    assert report["retired"] == 1
    assert report["amended"] == 0  # NOT given a chance — harm dominates
    vault.delete.assert_awaited_once_with(m.id)


async def test_govern_promotes_do_not_starve_retire(tmp_path, monkeypatch):
    """Regression: promotions must NOT consume the budget that amend/retire need.

    Previously a single shared budget was spent promote-first, starving retire to
    0 every sweep. With independent per-category budgets, a retire-eligible memory
    is retired even when promote candidates exceed the per-category cap.
    """
    from ouroboros.core.schemas import Memory, MemoryType
    from ouroboros.core.config import get_settings

    # Cap each category at 2 actions/sweep; enable the promote branch (the
    # shipped config disables it, but this test exercises promote vs retire).
    monkeypatch.setattr(get_settings().manager.evolution.memory_governance,
                        "max_actions_per_sweep", 2, raising=False)
    monkeypatch.setattr(get_settings().manager.evolution.memory_governance,
                        "promote_enabled", True, raising=False)

    packer = _gov_packer(tmp_path)
    packer.register_seed(name="inv", tools=["t1", "t2"],
                         instructions="# Inv\n\n## Pitfalls\n- be careful",
                         abstract="investigate videos")

    # 3 promote-eligible (exceeds the cap of 2) + 1 retire-eligible (harm dominates).
    proms = [Memory(type=MemoryType.STRATEGIC, content=f"proven lesson {i}",
                    useful_count=5, harmful_count=0, access_count=9) for i in range(3)]
    retiree = Memory(type=MemoryType.STRATEGIC, content="harm-dominant rule",
                     useful_count=0, harmful_count=3, access_count=8, score=0.4)
    vault = _gov_vault_for(proms + [retiree])
    vault.get = AsyncMock(return_value=retiree)
    vault.delete = AsyncMock(return_value=True)

    llm = AsyncMock()
    llm.generate = AsyncMock(return_value=MagicMock(
        content="<<<<<<< SEARCH\n## Pitfalls\n=======\n## Pitfalls\n- x\n>>>>>>> REPLACE"))
    mgr = Manager(llm_client=llm, memory_vault=vault, skill_packer=packer)

    report = await mgr.govern_memory_assets()
    # Promote is capped at 2, but retire STILL fires (independent budget).
    assert report["promoted"] == 2
    assert report["retired"] == 1
    vault.delete.assert_awaited_once_with(retiree.id)


async def test_govern_skips_immature_and_neutral_memories():
    """Mixed-but-uneventful memories that have CHAPERONED successes are stable
    background knowledge -> skipped (NOT retired)."""
    from ouroboros.core.schemas import Memory, MemoryType

    # useful==0 & harm==0 but success_count>0: background knowledge that rode along
    # on successful subtasks. Must be kept, not retired by the pure-dead path.
    m = Memory(type=MemoryType.STRATEGIC, content="neutral lesson",
               useful_count=0, harmful_count=0, access_count=10, score=0.6,
               success_count=7)
    vault = _gov_vault_for([m])
    mgr = Manager(llm_client=AsyncMock(), memory_vault=vault)
    report = await mgr.govern_memory_assets()
    assert report == {"reviewed": 1, "promoted": 0, "promoted_duplicate": 0,
                      "amended": 0, "amend_missed": 0, "retired": 0,
                      "skipped": 1, "events": []}


async def test_govern_retires_pure_dead_weight_memory(monkeypatch):
    """A memory accessed enough but NEVER decisive, NEVER harmful, and NEVER in
    play on a success (success_count==0) is pure dead weight -> retired.

    Dead-weight retirement is DISABLED by default (default.yaml ships
    retire_useless_min_access=0), so this test opts the behavior back in
    explicitly rather than relying on the global default.
    """
    from ouroboros.core.schemas import Memory, MemoryType
    from ouroboros.core.config import get_settings

    monkeypatch.setattr(get_settings().manager.evolution.memory_governance,
                        "retire_useless_min_access", 5)
    m = Memory(type=MemoryType.STRATEGIC, content="dead weight lesson",
               useful_count=0, harmful_count=0, access_count=10, score=0.5,
               success_count=0)
    vault = _gov_vault_for([m])
    vault.delete = AsyncMock(return_value=True)
    vault.get = AsyncMock(return_value=m)  # evolved (not base) -> deletion allowed
    mgr = Manager(llm_client=AsyncMock(), memory_vault=vault)
    report = await mgr.govern_memory_assets()
    assert report["retired"] == 1
    assert report["skipped"] == 0
    vault.delete.assert_awaited_once_with(m.id)


# ---------------------------------------------------------------------------
# READ-ONLY (eval) mode: asset state stays unchanged while retrieval/delivery
# remains active. Used by a `--frozen` run.
# ---------------------------------------------------------------------------

async def test_readonly_commit_subtask_mutates_nothing():
    """In read-only mode commit_subtask retires/packs/scores NOTHING."""
    vault = MagicMock()
    vault.delete = AsyncMock(return_value=True)
    vault.update_scores = AsyncMock()
    registry = MagicMock()
    skill_packer = MagicMock()
    skill_packer.pack = AsyncMock()
    mgr = Manager(
        llm_client=AsyncMock(), memory_vault=vault,
        tool_registry=registry, skill_packer=skill_packer, readonly=True,
    )
    steps = [_step("python_executor", success=False, error="bad advice")]
    verdict = _sv(
        TaskOutcome.FAILURE,
        asset_verdicts=[AssetVerdict(kind=AssetKind.MEMORY, ref="m1",
                                     action=AssetAction.RETIRE,
                                     evidence="step 0 followed it and failed")],
    )
    report = await mgr.commit_subtask(
        Task(query="q"), "do x", steps, None, verdict=verdict,
        injected_memory_ids=["m1"], distilled_lessons=[{"type": "strategic", "content": "x"}],
    )
    # No retire, no feedback write-back, no skill pack.
    vault.delete.assert_not_awaited()
    vault.update_scores.assert_not_awaited()
    skill_packer.pack.assert_not_awaited()
    assert report["retire_counts"] == {
        "memories_retired": 0, "skills_retired": 0, "tools_retired": 0
    }
    assert report["executed_retirements"] == []


async def test_readonly_commit_task_writes_no_memory():
    """In read-only mode the task-level commit distills/persists NOTHING."""
    vault = MagicMock()
    vault.distill = AsyncMock()
    vault.store = AsyncMock()
    vault.store_deduped = AsyncMock()
    mgr = Manager(llm_client=AsyncMock(), memory_vault=vault, readonly=True)
    exp = _exp([], TaskOutcome.FAILURE)
    verdict = TaskVerdict(outcome=TaskOutcome.FAILURE, diagnosis="d",
                          memory="a reusable failure tip")
    out = await mgr.commit(Task(query="q"), exp, verdict)
    vault.distill.assert_not_awaited()
    vault.store.assert_not_awaited()
    vault.store_deduped.assert_not_awaited()
    assert out.distilled_principles == []


async def test_readonly_record_memory_feedback_only_frozen_leg():
    """Read-only feedback is inert unless it is the frozen marker leg."""
    vault = MagicMock()
    vault.update_scores = AsyncMock()
    mgr = Manager(llm_client=AsyncMock(), memory_vault=vault, readonly=True)
    await mgr.record_memory_feedback(["m1", "m2"], was_useful=True)
    vault.update_scores.assert_not_awaited()
    await mgr.record_memory_feedback(["m1"], was_useful=True, frozen=True)
    vault.update_scores.assert_awaited_once()
    assert vault.update_scores.await_args.kwargs["frozen"] is True


async def test_readonly_merge_and_govern_are_noops():
    vault = MagicMock()
    vault.find_merge_pairs = AsyncMock(return_value=[("a", "b")])
    vault.list_governance_candidates = AsyncMock(return_value=[])
    mgr = Manager(llm_client=AsyncMock(), memory_vault=vault, readonly=True)

    merge_report = await mgr.merge_memory_pairs()
    assert merge_report["merged"] == 0
    vault.find_merge_pairs.assert_not_awaited()

    gov_report = await mgr.govern_memory_assets()
    assert gov_report["reviewed"] == 0
    vault.list_governance_candidates.assert_not_awaited()


async def test_readonly_still_delivers_memory():
    """Read-only blocks WRITES, not retrieval: deliver still injects memory."""
    mem = MagicMock()
    mem.id = "m1"
    mem.content = "use imageio when cv2 hits libGL"
    mem.type = MagicMock(value="procedural")
    mem.score = 0.7
    vault = MagicMock()
    vault.retrieve_sampled = AsyncMock(return_value=[mem])
    vault.record_retrievals = AsyncMock()
    llm = AsyncMock()
    llm.constrained_tool_call = AsyncMock(return_value={
        "selected_memory_ids": ["m1"], "selected_skill_names": [],
        "selected_tool_names": None, "reasoning": "relevant"})
    mgr = Manager(llm_client=llm, memory_vault=vault, readonly=True)
    ctx = await mgr.deliver("extract frames from video", "find false info")
    assert ctx.memory_ids == ["m1"]
    vault.record_retrievals.assert_not_awaited()


# ---------------------------------------------------------------------------
# FROZEN RUNS: Judge feedback and retrieval counters never change the pool.
# ---------------------------------------------------------------------------

async def test_frozen_commit_subtask_writes_only_markers():
    """A frozen verdict records contribution markers (frozen_* mirror) only."""
    from ouroboros.core.schemas import Memory, MemoryType
    from ouroboros.evolution.tool_registry import ToolEntry, ToolSource

    mem = Memory(id="m1", type=MemoryType.STRATEGIC, content="a lesson")
    tool = ToolEntry(id="t1", name="t1", description="d",
                     source=ToolSource.SYNTHESIZED)

    vault = MagicMock()
    vault.update_scores = AsyncMock(
        side_effect=lambda mid, ok, contribution="", note="",
        record_outcome=True, frozen=False, severity=1.0: mem.record_contribution(
            contribution, note, frozen=frozen
        )
    )
    vault.distill = AsyncMock()
    vault.store_deduped = AsyncMock()
    vault.delete = AsyncMock(return_value=True)

    def _tool_contrib(name, contribution, frozen=False):
        if contribution == "useful":
            tool.useful_count += 1
            if frozen:
                tool.frozen_useful_count += 1

    registry = MagicMock()
    registry.record_contribution = MagicMock(side_effect=_tool_contrib)
    registry.register = MagicMock()
    registry.unregister = MagicMock(return_value=True)

    skill_packer = MagicMock()
    skill_packer.record_contribution_async = AsyncMock()
    skill_packer.pack = AsyncMock()
    tool_forge = MagicMock()
    tool_forge.synthesize = AsyncMock()

    mgr = Manager(
        llm_client=AsyncMock(), memory_vault=vault, tool_registry=registry,
        skill_packer=skill_packer, tool_forge=tool_forge, readonly=True,
    )
    verdict = _sv(
        TaskOutcome.SUCCESS,
        asset_verdicts=[
            AssetVerdict(kind=AssetKind.MEMORY, ref="m1", contribution="useful"),
            AssetVerdict(kind=AssetKind.TOOL, ref="t1", contribution="useful"),
        ],
    )
    report = await mgr.commit_subtask(
        Task(query="q"), "do x", [_step("t1")], "answer", verdict=verdict,
        injected_memory_ids=["m1"],
        distilled_lessons=[{"type": "strategic", "content": "x"}],
    )

    registry.record_contribution.assert_called_once()
    skill_packer.record_contribution_async.assert_not_awaited()
    vault.update_scores.assert_awaited_once()
    assert vault.update_scores.await_args.kwargs["record_outcome"] is False
    assert mem.useful_count == 1 and mem.frozen_useful_count == 1
    assert mem.score == 0.5
    assert tool.useful_count == 1 and tool.frozen_useful_count == 1

    # Nothing else moved: no new assets, no retires, no lessons.
    skill_packer.pack.assert_not_awaited()
    tool_forge.synthesize.assert_not_awaited()
    vault.delete.assert_not_awaited()
    vault.store_deduped.assert_not_awaited()
    registry.register.assert_not_called()
    registry.unregister.assert_not_called()
    assert report["packed_skills"] == []
    assert report["distilled_lessons"] == []
    assert report["executed_retirements"] == []
    assert report["retire_counts"] == {
        "memories_retired": 0, "skills_retired": 0, "tools_retired": 0
    }


async def test_frozen_neutral_verdicts_write_nothing():
    """A frozen run with no non-neutral verdict must not touch the vault."""
    vault = MagicMock()
    vault.update_scores = AsyncMock()
    registry = MagicMock()
    registry.record_contribution = MagicMock()
    mgr = Manager(
        llm_client=AsyncMock(), memory_vault=vault, tool_registry=registry,
        readonly=True,
    )
    verdict = _sv(
        TaskOutcome.SUCCESS,
        asset_verdicts=[
            AssetVerdict(kind=AssetKind.MEMORY, ref="m1", contribution="neutral"),
        ],
    )
    await mgr.commit_subtask(
        Task(query="q"), "do x", [], "answer", verdict=verdict,
        injected_memory_ids=["m1"],
    )
    vault.update_scores.assert_not_awaited()
    registry.record_contribution.assert_not_called()


# ===========================================================================
# Skill compaction sweep
# ===========================================================================

def _evolved_skill(name: str, instructions: str):
    s = MagicMock()
    s.name = name
    s.provenance = "evolved"
    s.instructions = instructions
    return s


def _base_skill(name: str, instructions: str):
    s = MagicMock()
    s.name = name
    s.provenance = "base"
    s.instructions = instructions
    return s


async def test_compact_skills_only_over_threshold_evolved(monkeypatch):
    """Only evolved skills exceeding trigger_chars are reviewed; base is skipped."""
    from ouroboros.core import config as cfgmod
    settings = cfgmod.get_settings()
    monkeypatch.setattr(settings.manager.evolution.skill_compaction, "trigger_chars", 50)
    monkeypatch.setattr(settings.manager.evolution.skill_compaction, "max_skills_per_sweep", 5)

    long_text = "x" * 100 + "\nDUP\nDUP"
    long_skill = _evolved_skill("big_amended", long_text)
    short_skill = _evolved_skill("small_amended", "short")
    big_base = _base_skill("policy", "y" * 200)

    packer = MagicMock()
    packer.list_skills = MagicMock(return_value=[long_skill, short_skill, big_base])
    # amend returns a new entry (overwrite in place).
    new_entry = MagicMock(); new_entry.name = "big_amended"
    packer.amend = AsyncMock(return_value=new_entry)

    llm = AsyncMock()
    llm.generate = AsyncMock(return_value=MagicMock(
        content="<<<<<<< SEARCH\nDUP\nDUP\n=======\nDUP\n>>>>>>> REPLACE"
    ))
    mgr = Manager(llm_client=llm, skill_packer=packer)

    report = await mgr.compact_skills()
    assert report["reviewed"] == 1  # only long evolved skill
    assert report["compacted"] == 1
    packer.amend.assert_awaited_once()
    # The auditable event carries the diff evidence.
    ev = report["events"][0]
    assert ev["action"] == "compact"
    assert ev["skill_name"] == "big_amended"
    assert ev["chars_before"] > ev["chars_after"]
    assert ev["blocks_applied"] == 1


async def test_compact_skills_shrink_floor_rejects(monkeypatch):
    """A rewrite shrinking below min_shrink_ratio is rejected (skill kept)."""
    from ouroboros.core import config as cfgmod
    settings = cfgmod.get_settings()
    monkeypatch.setattr(settings.manager.evolution.skill_compaction, "trigger_chars", 10)
    monkeypatch.setattr(settings.manager.evolution.skill_compaction, "min_shrink_ratio", 0.5)

    original = "SKELETON LINE ONE\nSKELETON LINE TWO\nSKELETON LINE THREE\nEXTRA"
    skill = _evolved_skill("over_amended", original)
    packer = MagicMock()
    packer.list_skills = MagicMock(return_value=[skill])
    packer.amend = AsyncMock()

    # LLM tries to delete almost everything (suspected skeleton deletion).
    llm = AsyncMock()
    llm.generate = AsyncMock(return_value=MagicMock(
        content=(
            "<<<<<<< SEARCH\n"
            "SKELETON LINE ONE\nSKELETON LINE TWO\nSKELETON LINE THREE\n"
            "=======\n\n>>>>>>> REPLACE"
        )
    ))
    mgr = Manager(llm_client=llm, skill_packer=packer)

    report = await mgr.compact_skills()
    assert report["compacted"] == 0
    assert report["skipped"] == 1
    packer.amend.assert_not_awaited()  # original kept, never written
    assert report["events"][0]["action"] == "compact_rejected"


async def test_compact_skills_grow_ceiling_rejects(monkeypatch):
    """A rewrite that GROWS the skill (>= max_grow_ratio) is rejected (kept).

    This is the guard against the observed regression where 'compaction'
    monotonically inflated skills instead of shrinking them."""
    from ouroboros.core import config as cfgmod
    settings = cfgmod.get_settings()
    monkeypatch.setattr(settings.manager.evolution.skill_compaction, "trigger_chars", 10)
    monkeypatch.setattr(settings.manager.evolution.skill_compaction, "min_shrink_ratio", 0.4)
    monkeypatch.setattr(settings.manager.evolution.skill_compaction, "max_grow_ratio", 1.0)

    original = "ANCHOR LINE\nfiller filler filler"
    skill = _evolved_skill("grow_amended", original)
    packer = MagicMock()
    packer.list_skills = MagicMock(return_value=[skill])
    packer.amend = AsyncMock()

    # LLM "compacts" by REPLACING the anchor with a much longer version → grows.
    llm = AsyncMock()
    llm.generate = AsyncMock(return_value=MagicMock(
        content=(
            "<<<<<<< SEARCH\n"
            "ANCHOR LINE\n"
            "=======\n"
            "ANCHOR LINE plus a lot of additional appended verbose content here\n"
            ">>>>>>> REPLACE"
        )
    ))
    mgr = Manager(llm_client=llm, skill_packer=packer)

    report = await mgr.compact_skills()
    assert report["compacted"] == 0
    assert report["skipped"] == 1
    packer.amend.assert_not_awaited()  # original kept, never written
    ev = report["events"][0]
    assert ev["action"] == "compact_rejected"
    assert ev["action_detail"] == "rejected_grow"
    assert ev["chars_after"] >= ev["chars_before"]


async def test_compact_skills_readonly_noop():
    """Read-only mode performs no compaction at all."""
    packer = MagicMock()
    packer.list_skills = MagicMock(return_value=[_evolved_skill("a_amended", "z" * 99999)])
    mgr = Manager(llm_client=AsyncMock(), skill_packer=packer, readonly=True)
    report = await mgr.compact_skills()
    assert report == {"reviewed": 0, "compacted": 0, "skipped": 0, "events": []}


async def test_compact_skills_no_blocks_skips(monkeypatch):
    """When the agent judges the skill already tight (no blocks), it is skipped."""
    from ouroboros.core import config as cfgmod
    settings = cfgmod.get_settings()
    monkeypatch.setattr(settings.manager.evolution.skill_compaction, "trigger_chars", 10)

    skill = _evolved_skill("tight_amended", "a" * 50)
    packer = MagicMock()
    packer.list_skills = MagicMock(return_value=[skill])
    packer.amend = AsyncMock()
    llm = AsyncMock()
    llm.generate = AsyncMock(return_value=MagicMock(content="already tight, nothing to do"))
    mgr = Manager(llm_client=llm, skill_packer=packer)
    report = await mgr.compact_skills()
    assert report["reviewed"] == 1
    assert report["compacted"] == 0
    assert report["skipped"] == 1
    packer.amend.assert_not_awaited()


# ---------------------------------------------------------------------------
# _format_trajectory_for_distill: the dict tool_input regression.
# AgentStep.tool_input is typed Optional[dict[str, Any]] (e.g. {"sql": "..."}).
# The old code did `tool_input[:200]`, which slices a DICT and raises
# "unhashable type: 'slice'" — this bubbled out of the distill coro inside the
# parallel asyncio.gather in worker.py and was swallowed as a warning, losing
# BOTH the verdict and the distilled lessons. Formatting must never raise for a
# dict/str/None tool_input.
# ---------------------------------------------------------------------------

def test_format_trajectory_for_distill_dict_tool_input_no_slice_error():
    """A step whose tool_input is a dict must format without raising, and must
    still surface the tool name (regression for unhashable type: 'slice')."""
    mgr = Manager(llm_client=AsyncMock())
    # Both a plain dict-step and a real AgentStep with a dict tool_input.
    steps = [
        {"step_type": "action", "tool_name": "run_sql",
         "tool_input": {"sql": "SELECT * FROM t WHERE id = 1"}},
        AgentStep(
            step_type=StepType.ACTION,
            content="",
            tool_name="run_sql",
            tool_input={"sql": "x" * 500},  # long -> exercises the [:200] truncation
        ),
    ]
    out = mgr._format_trajectory_for_distill(steps)  # must NOT raise
    assert "run_sql" in out
    assert "SELECT * FROM t" in out
    # Truncation still applies to the stringified dict (kept bounded).
    for line in out.splitlines():
        assert len(line) < 260


def test_format_trajectory_for_distill_handles_none_and_str_tool_input():
    """None and legacy str tool_input still format cleanly (shape-agnostic)."""
    mgr = Manager(llm_client=AsyncMock())
    steps = [
        {"step_type": "observation", "content": "no tool here", "tool_input": None},
        {"step_type": "action", "tool_name": "shell", "tool_input": "ls -la"},
    ]
    out = mgr._format_trajectory_for_distill(steps)
    assert "no tool here" in out
    assert "shell" in out and "ls -la" in out


# ---------------------------------------------------------------------------
# SKILL contribution attribution + govern_skill_assets
# ---------------------------------------------------------------------------

def _contrib_packer():
    """A skill packer exposing the contribution seam (sync + async)."""
    packer = MagicMock()
    packer.record_contribution = MagicMock()
    packer.record_contribution_async = AsyncMock()
    packer.record_tool_usage = MagicMock()
    packer.auto_pack = AsyncMock(return_value=[])
    return packer


def _gov_skill(name, usage=10, useful=0, harm=0, provenance="evolved",
               instructions="body text", notes=None):
    return SimpleNamespace(
        name=name, usage_count=usage, useful_count=useful, harmful_count=harm,
        provenance=provenance, instructions=instructions,
        recent_harm_notes=list(notes or []),
    )


async def test_commit_subtask_records_skill_contribution():
    """A harmful skill ruling reaches the packer's counters."""
    packer = _contrib_packer()
    mgr = Manager(llm_client=AsyncMock(), skill_packer=packer)
    verdict = _sv(TaskOutcome.SUCCESS, asset_verdicts=[
        AssetVerdict(kind=AssetKind.SKILL, ref="pol", contribution="harmful",
                     evidence="told the agent to pick the milder label"),
        AssetVerdict(kind=AssetKind.SKILL, ref="other", contribution="neutral"),
    ])
    await mgr.commit_subtask(Task(query="q"), "do x", [_step("a")], "ok",
                             verdict=verdict)

    packer.record_contribution_async.assert_awaited_once()
    args = packer.record_contribution_async.await_args
    assert args[0][0] == "pol"
    assert args[0][1] == "harmful"
    assert args[1]["frozen"] is False


async def test_readonly_commit_subtask_records_frozen_skill_marker():
    """Frozen runs record the skill marker (frozen=True) but never pack."""
    packer = _contrib_packer()
    mgr = Manager(llm_client=AsyncMock(), skill_packer=packer, readonly=True)
    verdict = _sv(TaskOutcome.SUCCESS, asset_verdicts=[
        AssetVerdict(kind=AssetKind.SKILL, ref="pol", contribution="harmful",
                     evidence="why"),
    ])
    await mgr.commit_subtask(Task(query="q"), "do x", [_step("a")], "ok",
                             verdict=verdict)

    packer.record_contribution_async.assert_awaited_once()
    assert packer.record_contribution_async.await_args.kwargs["frozen"] is True
    packer.auto_pack.assert_not_called()


async def test_govern_skill_assets_amends_harm_dominant_with_merit():
    """A skill with proven value gets narrowed, not deleted."""
    skill = _gov_skill("pol", usage=20, useful=2, harm=7,
                       instructions="always prefer the milder label",
                       notes=["picked the milder label without checking"])
    packer = _contrib_packer()
    packer.list_skills = MagicMock(return_value=[skill])
    packer.unregister = MagicMock(return_value=True)

    mgr = Manager(llm_client=AsyncMock(), skill_packer=packer)
    mgr._scope_amend_skill = AsyncMock(return_value=(True, {"skill": "pol"}))
    rep = await mgr.govern_skill_assets()

    assert rep["reviewed"] == 1
    assert rep["amended"] == 1
    assert rep["retired"] == 0
    packer.unregister.assert_not_called()


async def test_govern_skill_assets_retires_pure_harm():
    """Harm with ZERO useful evidence has nothing worth narrowing."""
    skill = _gov_skill("junk", usage=12, useful=0, harm=5)
    packer = _contrib_packer()
    packer.list_skills = MagicMock(return_value=[skill])
    packer.unregister = MagicMock(return_value=True)

    mgr = Manager(llm_client=AsyncMock(), skill_packer=packer)
    rep = await mgr.govern_skill_assets()

    assert rep["retired"] == 1
    assert packer.unregister.call_args.args == ("junk",)


async def test_govern_skill_assets_never_retires_base():
    """A base (seed) skill is an immutable anchor: amend-only, never deleted."""
    skill = _gov_skill("seed", usage=12, useful=0, harm=5, provenance="base",
                       notes=["misfired"])
    packer = _contrib_packer()
    packer.list_skills = MagicMock(return_value=[skill])
    packer.unregister = MagicMock(return_value=True)

    mgr = Manager(llm_client=AsyncMock(), skill_packer=packer)
    mgr._scope_amend_skill = AsyncMock(return_value=(True, {"skill": "seed"}))
    rep = await mgr.govern_skill_assets()

    packer.unregister.assert_not_called()
    assert rep["retired"] == 0
    assert rep["amended"] == 1


async def test_govern_skill_assets_spares_useful_and_immature():
    """Not harm-dominant, or not enough traffic yet -> say nothing about it."""
    packer = _contrib_packer()
    packer.list_skills = MagicMock(return_value=[
        _gov_skill("good", usage=30, useful=9, harm=1),   # useful dominates
        _gov_skill("green", usage=1, useful=0, harm=3),   # below min_review_access
        _gov_skill("once", usage=20, useful=0, harm=1),   # harm not > 1
    ])
    packer.unregister = MagicMock(return_value=True)

    mgr = Manager(llm_client=AsyncMock(), skill_packer=packer)
    rep = await mgr.govern_skill_assets()

    assert rep["reviewed"] == 0
    assert (rep["amended"], rep["retired"]) == (0, 0)
    packer.unregister.assert_not_called()


async def test_govern_skill_assets_is_inert_in_readonly():
    """Frozen/eval runs must not mutate the skill pool."""
    packer = _contrib_packer()
    packer.list_skills = MagicMock(return_value=[
        _gov_skill("junk", usage=12, useful=0, harm=5)
    ])
    packer.unregister = MagicMock(return_value=True)

    mgr = Manager(llm_client=AsyncMock(), skill_packer=packer, readonly=True)
    rep = await mgr.govern_skill_assets()

    packer.unregister.assert_not_called()
    assert rep["retired"] == 0


async def test_govern_skill_assets_reports_amend_miss():
    """A scope-amend that never lands is recorded, not silently counted."""
    skill = _gov_skill("pol", usage=20, useful=2, harm=7, notes=["misfired"])
    packer = _contrib_packer()
    packer.list_skills = MagicMock(return_value=[skill])

    mgr = Manager(llm_client=AsyncMock(), skill_packer=packer)
    mgr._scope_amend_skill = AsyncMock(
        return_value=(False, {"miss_reason": "all_blocks_missed_target"})
    )
    rep = await mgr.govern_skill_assets()

    assert rep["amended"] == 0
    assert rep["amend_missed"] == 1
    assert rep["events"][0]["action"] == "skill_scope_amend_miss"


async def test_govern_skill_assets_consumes_evidence_on_landed_amend():
    """A landed amend clears the harm evidence so the next sweep re-derives nothing."""
    skill = _gov_skill("pol", usage=20, useful=2, harm=7, notes=["misfired"])
    packer = _contrib_packer()
    packer.list_skills = MagicMock(return_value=[skill])
    packer.reset_harm_evidence = MagicMock(return_value=True)

    mgr = Manager(llm_client=AsyncMock(), skill_packer=packer)
    mgr._scope_amend_skill = AsyncMock(return_value=(True, {"skill": "pol"}))
    await mgr.govern_skill_assets()

    packer.reset_harm_evidence.assert_called_once_with("pol")


async def test_govern_skill_assets_keeps_evidence_on_missed_amend():
    """A miss must NOT consume the evidence — nothing was fixed."""
    skill = _gov_skill("pol", usage=20, useful=2, harm=7, notes=["misfired"])
    packer = _contrib_packer()
    packer.list_skills = MagicMock(return_value=[skill])
    packer.reset_harm_evidence = MagicMock(return_value=True)

    mgr = Manager(llm_client=AsyncMock(), skill_packer=packer)
    mgr._scope_amend_skill = AsyncMock(return_value=(False, {"miss_reason": "x"}))
    await mgr.govern_skill_assets()

    packer.reset_harm_evidence.assert_not_called()


async def test_scope_amend_skill_without_harm_notes_does_nothing():
    """No harm evidence means no boundary to derive: leave the text alone."""
    packer = _contrib_packer()
    mgr = Manager(llm_client=AsyncMock(), skill_packer=packer)
    ok, detail = await mgr._scope_amend_skill(
        _gov_skill("pol", instructions="body", notes=[])
    )
    assert ok is False
    assert detail["miss_reason"] == "no_blocks_synthesized"


async def test_govern_amend_error_does_not_abort_retire():
    """One memory's amend raising (a concurrent rewrite) is that memory's miss;
    the sweep still reaches the retire loop."""
    from ouroboros.core.schemas import Memory, MemoryType

    amendee = Memory(type=MemoryType.STRATEGIC, content="good but harmful",
                     useful_count=5, harmful_count=2, access_count=9,
                     recent_harm_notes=["misfired"])
    retiree = Memory(type=MemoryType.STRATEGIC, content="harm-dominant rule",
                     useful_count=1, harmful_count=4, access_count=9)
    vault = _gov_vault_for([amendee, retiree])
    vault.get = AsyncMock(side_effect=lambda mid: {amendee.id: amendee,
                                                    retiree.id: retiree}[mid])
    vault.delete = AsyncMock(return_value=True)
    mgr = Manager(llm_client=AsyncMock(), memory_vault=vault)
    mgr._scope_amend_memory = AsyncMock(
        side_effect=ValueError("memory content changed before preparing amendment"))

    report = await mgr.govern_memory_assets()
    assert report["amend_missed"] == 1
    assert report["retired"] == 1
    vault.delete.assert_awaited_once_with(retiree.id)


async def test_govern_retire_rechecks_current_counters():
    """Retire decides on the counters at apply time, not the sweep's snapshot."""
    from ouroboros.core.schemas import Memory, MemoryType

    snap = Memory(type=MemoryType.STRATEGIC, content="rule",
                  useful_count=1, harmful_count=3, access_count=9)
    recovered = snap.model_copy(update={"useful_count": 10})
    vault = _gov_vault_for([snap])
    vault.get = AsyncMock(return_value=recovered)
    vault.delete = AsyncMock(return_value=True)
    mgr = Manager(llm_client=AsyncMock(), memory_vault=vault)

    report = await mgr.govern_memory_assets()
    assert report["retired"] == 0
    vault.delete.assert_not_awaited()
