"""Tests for the Judge role (parsing / safety invariants).

The Judge only evaluates — it never writes assets. These hermetic tests cover
its parsing surface:
- asset-verdict parsing safety (drop not-in-play refs, fail-safe downgrade of
  evidence-less retires).
- subtask handoff parsing (substantive output handed to the next subtask).

Manager-side execution of those verdicts lives in test_manager.py.
"""

import json
from unittest.mock import AsyncMock, patch


from ouroboros.core.schemas import (
    AgentStep,
    AssetAction,
    AssetKind,
    ContentSource,
    StepType,
    TaskOutcome,
    ToolResult,
)
from ouroboros.runtime.judge import Judge


# ---------------------------------------------------------------------------
# Judge: asset-verdict parsing (safety invariants)
# ---------------------------------------------------------------------------

def test_format_assets_warns_near_full_skill():
    """A near-compaction-budget in-play skill gets an inline WARNING; a small one does not."""
    from ouroboros.core.config import get_settings
    trigger = int(get_settings().manager.evolution.skill_compaction.trigger_chars or 0)
    assert trigger > 0  # config sanity: warning logic is only meaningful when enabled
    assets = {
        "memories": [],
        "skills": [
            {"ref": "big_skill", "tools": [], "abstract": "a", "instructions_chars": trigger},
            {"ref": "small_skill", "tools": [], "abstract": "b", "instructions_chars": 10},
        ],
        "tools": [],
    }
    text = Judge._format_assets(assets)
    # The near-full skill is flagged; the small one is not.
    big_line = next(l for l in text.splitlines() if "big_skill" in l)
    small_line = next(l for l in text.splitlines() if "small_skill" in l)
    assert "WARNING" in big_line and "compaction" in big_line
    assert "WARNING" not in small_line


def test_format_assets_shows_amend_count_when_repeated():
    """A memory amended before gets an '(amended N times before)' note; a
    never-amended memory shows no such note (neutral, task-agnostic wording)."""
    assets = {
        "memories": [
            {"ref": "hot", "type": "strategic", "content": "broad lesson",
             "amend_count": 3},
            {"ref": "fresh", "type": "strategic", "content": "new lesson",
             "amend_count": 0},
        ],
        "skills": [],
        "tools": [],
    }
    text = Judge._format_assets(assets)
    hot_line = next(l for l in text.splitlines() if "hot" in l)
    fresh_line = next(l for l in text.splitlines() if "fresh" in l)
    assert "amended 3 times before" in hot_line
    assert "amended" not in fresh_line


def test_judge_drops_not_in_play_asset_ref():
    """A ruling on an asset that was not in play is ignored (never deletes)."""
    j = Judge(llm_client=AsyncMock())
    assets = {"memories": [{"ref": "m1"}], "skills": [], "tools": []}
    raw = [{"kind": "memory", "ref": "ghost", "action": "retire", "evidence": "x"}]
    out = j._parse_asset_verdicts(raw, assets)
    assert out == []


def test_judge_retire_without_evidence_downgraded_to_keep():
    """A retire ruling lacking evidence is downgraded to keep (fail-safe)."""
    j = Judge(llm_client=AsyncMock())
    assets = {"memories": [{"ref": "m1"}], "skills": [], "tools": []}
    raw = [{"kind": "memory", "ref": "m1", "action": "retire", "evidence": ""}]
    out = j._parse_asset_verdicts(raw, assets)
    assert len(out) == 1
    assert out[0].action == AssetAction.KEEP


def test_judge_action_is_derived_not_declared():
    """The Judge no longer emits a keep/retire/amend verb. `action` is DERIVED:
    an entry with no amendments is KEEP regardless of any stray verb the model
    emits (subtask-level retire is disabled — removal is governance-only)."""
    j = Judge(llm_client=AsyncMock())
    assets = {"memories": [{"ref": "m1"}], "skills": [], "tools": []}
    # Even if a model slips in a legacy "retire"/"keep" verb, it is ignored;
    # with no amendments attached the entry is inert KEEP.
    raw = [{"kind": "memory", "ref": "m1", "action": "retire",
            "evidence": "misled the agent into checking args"}]
    out = j._parse_asset_verdicts(raw, assets)
    assert len(out) == 1
    assert out[0].action == AssetAction.KEEP
    assert out[0].kind == AssetKind.MEMORY


def test_judge_amendments_presence_derives_amend():
    """An entry carrying usable amendments is derived as AMEND even with no
    declared verb; an entry with neither amendments nor amended_content is the
    inert KEEP default."""
    j = Judge(llm_client=AsyncMock())
    assets = {"memories": [{"ref": "m1"}, {"ref": "m2"}], "skills": [], "tools": []}
    raw = [
        {"kind": "memory", "ref": "m1", "contribution": "harmful",
         "evidence": "over-general rule misfired here",
         "amendments": [{"op": "append", "content": "...UNLESS the subject is a historical figure."}]},
        {"kind": "memory", "ref": "m2", "contribution": "neutral"},
    ]
    out = j._parse_asset_verdicts(raw, assets)
    by_ref = {v.ref: v for v in out}
    assert by_ref["m1"].action == AssetAction.AMEND
    assert by_ref["m1"].contribution == "harmful"  # amend + harmful are orthogonal
    assert by_ref["m2"].action == AssetAction.KEEP


def test_judge_parses_tool_amendment_target():
    """Tool guidance and source edits carry an explicit edit surface."""
    j = Judge(llm_client=AsyncMock())
    assets = {"memories": [], "skills": [], "tools": [{"ref": "t1"}, {"ref": "t2"}]}
    raw = [
        {"kind": "tool", "ref": "t1", "amendment_target": "description",
         "amendments": [{"op": "append", "content": "Use inside the task sandbox."}]},
        {"kind": "tool", "ref": "t2", "amendment_target": "code",
         "amended_content": "def run():\n    return 1"},
    ]
    out = j._parse_asset_verdicts(raw, assets)
    assert {v.ref: v.amendment_target for v in out} == {"t1": "description", "t2": "code"}


async def test_judge_gt_guidance_block_only_when_gt_present():
    """The GROUND TRUTH guidance block is appended to the ASSET-pass (5.2) system
    prompt only when a ground truth is supplied; it never appears in the
    worker-facing pass (5.1)."""
    from ouroboros.core.prompts import JUDGE_SUBTASK_GROUND_TRUTH
    marker = JUDGE_SUBTASK_GROUND_TRUTH.strip().splitlines()[1]  # a line unique to the block

    llm = AsyncMock()
    # 5.1 worker pass now goes through constrained_tool_call (returns a dict);
    # 5.2 asset pass still uses chat (returns free-text JSON content).
    llm.constrained_tool_call = AsyncMock(return_value={
        "subtask_outcome": "success", "diagnosis": "", "handoff": ""})
    llm.chat = AsyncMock(return_value=type("R", (), {"content": "{}"})())
    j = Judge(llm_client=llm)
    empty = {"memories": [], "skills": [], "tools": []}

    await j.inspect_subtask("decide", [], assets_in_play=empty, ground_truth="Approve")
    # Two calls were made: 5.1 (worker, constrained) and 5.2 (assets, chat). The
    # GT marker must be in the asset-pass system prompt and never the worker pass.
    asset_sys = llm.chat.await_args.kwargs["messages"][0]["content"]
    worker_sys = llm.constrained_tool_call.await_args.kwargs["messages"][0]["content"]
    assert marker in asset_sys
    assert marker not in worker_sys

    llm.chat.reset_mock()
    llm.constrained_tool_call.reset_mock()
    await j.inspect_subtask("decide", [], assets_in_play=empty)
    assert marker not in llm.chat.await_args.kwargs["messages"][0]["content"]
    assert marker not in llm.constrained_tool_call.await_args.kwargs["messages"][0]["content"]


def test_judge_parses_memory_contribution():
    """A memory verdict's contribution (core/harmful) is parsed through."""
    j = Judge(llm_client=AsyncMock())
    assets = {"memories": [{"ref": "m1"}, {"ref": "m2"}], "skills": [], "tools": []}
    raw = [
        {"kind": "memory", "ref": "m1", "action": "keep", "contribution": "useful"},
        {"kind": "memory", "ref": "m2", "action": "keep",
         "contribution": "harmful", "evidence": "misfired on opinion video"},
    ]
    out = j._parse_asset_verdicts(raw, assets)
    by_ref = {v.ref: v for v in out}
    assert by_ref["m1"].contribution == "useful"
    assert by_ref["m2"].contribution == "harmful"


def test_judge_contribution_invalid_defaults_neutral():
    """Unknown contribution values fall back to neutral, for every kind."""
    j = Judge(llm_client=AsyncMock())
    assets = {"memories": [{"ref": "m1"}], "skills": [{"ref": "s1"}],
              "tools": [{"ref": "t1"}]}
    raw = [
        {"kind": "memory", "ref": "m1", "action": "keep", "contribution": "bogus"},
        {"kind": "skill", "ref": "s1", "action": "keep", "contribution": "bogus"},
        {"kind": "tool", "ref": "t1", "action": "keep", "contribution": "bogus"},
    ]
    out = j._parse_asset_verdicts(raw, assets)
    by_ref = {v.ref: v for v in out}
    assert by_ref["m1"].contribution == "neutral"
    assert by_ref["s1"].contribution == "neutral"
    assert by_ref["t1"].contribution == "neutral"


def test_judge_parses_skill_contribution():
    """A SKILL verdict's contribution survives the parser.

    It used to be hard-collapsed to neutral, which left a skill with only
    usage_count — a number that rises on every injection whether the playbook
    carried the subtask or steered it wrong. A harmful instruction could
    therefore never accumulate evidence against itself.
    """
    j = Judge(llm_client=AsyncMock())
    assets = {"memories": [], "skills": [{"ref": "s1"}, {"ref": "s2"}], "tools": []}
    raw = [
        {"kind": "skill", "ref": "s1", "action": "keep", "contribution": "harmful",
         "evidence": "its boundary test told the agent to pick the milder label"},
        {"kind": "skill", "ref": "s2", "action": "keep", "contribution": "useful"},
    ]
    out = j._parse_asset_verdicts(raw, assets)
    by_ref = {v.ref: v for v in out}
    assert by_ref["s1"].contribution == "harmful"
    assert by_ref["s2"].contribution == "useful"


def test_judge_parses_tool_contribution():
    """A TOOL verdict's contribution is parsed through.

    This is the only usefulness signal a tool has: success_count merely records
    that the call did not raise, so a tool returning clean-but-irrelevant content
    is invisible without it.
    """
    j = Judge(llm_client=AsyncMock())
    assets = {"memories": [], "skills": [],
              "tools": [{"ref": "t_good"}, {"ref": "t_bad"}]}
    raw = [
        {"kind": "tool", "ref": "t_good", "action": "keep", "contribution": "useful"},
        {"kind": "tool", "ref": "t_bad", "action": "keep", "contribution": "harmful",
         "evidence": "returned host env while the task was about sandbox state"},
    ]
    out = j._parse_asset_verdicts(raw, assets)
    by_ref = {v.ref: v for v in out}
    assert by_ref["t_good"].contribution == "useful"
    assert by_ref["t_bad"].contribution == "harmful"


def test_judge_amend_with_content_kept():
    """An amend ruling carrying amended_content survives parsing intact."""
    j = Judge(llm_client=AsyncMock())
    assets = {"memories": [{"ref": "m1"}], "skills": [], "tools": []}
    raw = [{
        "kind": "memory", "ref": "m1", "action": "amend",
        "evidence": "rule misfired here because it dropped its precondition",
        "amended_content": "When X holds, do Y — but not when Z.",
    }]
    out = j._parse_asset_verdicts(raw, assets)
    assert len(out) == 1
    assert out[0].action == AssetAction.AMEND
    assert out[0].amended_content == "When X holds, do Y — but not when Z."


def test_judge_amend_without_content_downgraded_to_keep():
    """An amend ruling lacking amended_content is downgraded to keep (fail-safe)."""
    j = Judge(llm_client=AsyncMock())
    assets = {"memories": [{"ref": "m1"}], "skills": [], "tools": []}
    raw = [{"kind": "memory", "ref": "m1", "action": "amend",
            "evidence": "flawed", "amended_content": "   "}]
    out = j._parse_asset_verdicts(raw, assets)
    assert len(out) == 1
    assert out[0].action == AssetAction.KEEP


async def test_judge_inspect_subtask_passes_ground_truth_to_asset_pass_only():
    """When ground_truth is provided, it is rendered into the ASSET-pass (5.2)
    user message (for memory scrutiny) and NEVER into the worker-facing pass
    (5.1) — the structural guarantee that GT can't leak to the worker."""
    llm = AsyncMock()
    llm.constrained_tool_call = AsyncMock(return_value={
        "subtask_outcome": "success", "diagnosis": "", "handoff": ""})
    llm.chat = AsyncMock(return_value=type("R", (), {"content": "{}"})())
    j = Judge(llm_client=llm)
    await j.inspect_subtask(
        "decide the outcome", [], assets_in_play={"memories": [], "skills": [], "tools": []},
        ground_truth="Approve",
    )
    asset_user = llm.chat.await_args.kwargs["messages"][-1]["content"]
    worker_user = llm.constrained_tool_call.await_args.kwargs["messages"][-1]["content"]
    assert "Approve" in asset_user
    assert "ground truth" in asset_user.lower()
    assert "Approve" not in worker_user  # GT never reaches the worker-facing pass


async def test_judge_inspect_subtask_no_gt_block_when_absent():
    """With no ground_truth, no GT block leaks into the prompt (behavior unchanged)."""
    llm = AsyncMock()
    llm.constrained_tool_call = AsyncMock(return_value={
        "subtask_outcome": "success", "diagnosis": "", "handoff": ""})
    llm.chat = AsyncMock(return_value=type("R", (), {"content": "{}"})())
    j = Judge(llm_client=llm)
    await j.inspect_subtask(
        "transcribe audio", [], assets_in_play={"memories": [], "skills": [], "tools": []},
    )
    asset_user = llm.chat.await_args.kwargs["messages"][-1]["content"]
    worker_user = llm.constrained_tool_call.await_args.kwargs["messages"][-1]["content"]
    assert "ground truth" not in asset_user.lower()
    assert "ground truth" not in worker_user.lower()


async def test_inspect_retries_only_failed_parallel_request():
    worker_calls = 0
    asset_calls = 0
    llm = AsyncMock()

    async def worker(**kwargs):
        nonlocal worker_calls
        worker_calls += 1
        return {"subtask_outcome": "success", "diagnosis": "ok", "handoff": "h"}

    async def asset(**kwargs):
        nonlocal asset_calls
        asset_calls += 1
        if asset_calls == 1:
            raise RuntimeError("transient")
        return type("R", (), {"content": '{"asset_verdicts": []}'})()

    llm.constrained_tool_call = AsyncMock(side_effect=worker)
    llm.chat = AsyncMock(side_effect=asset)
    verdict = await Judge(llm_client=llm).inspect_subtask(
        "x", [], assets_in_play={"memories": [], "skills": [], "tools": []}
    )
    assert verdict.handoff == "h"
    assert worker_calls == 1
    assert asset_calls == 2


async def test_readonly_skips_asset_pass_only_when_disabled():
    """The asset pass runs under readonly by default (frozen records markers).

    Turning ``asset_pass_in_readonly`` off restores the legacy behaviour, and
    that switch is the ONLY thing that skips the pass on a frozen run.
    """
    def _judge_with_llm():
        llm = AsyncMock()
        llm.constrained_tool_call = AsyncMock(return_value={
            "subtask_outcome": "success", "diagnosis": "ok", "handoff": "h"})
        llm.chat = AsyncMock(
            return_value=type("R", (), {"content": '{"asset_verdicts": []}'})()
        )
        return llm

    llm = _judge_with_llm()
    verdict = await Judge(llm_client=llm).inspect_subtask(
        "x", [], assets_in_play={"memories": [], "skills": [], "tools": []},
        readonly=True,
    )
    assert verdict.handoff == "h"
    llm.chat.assert_awaited()

    llm = _judge_with_llm()
    with patch("ouroboros.runtime.judge.get_settings") as settings:
        settings.return_value.judge.asset_pass_in_readonly = False
        verdict = await Judge(llm_client=llm).inspect_subtask(
            "x", [], assets_in_play={"memories": [], "skills": [], "tools": []},
            readonly=True,
        )
    assert verdict.handoff == "h"
    llm.chat.assert_not_awaited()


def test_asset_evidence_failure_uses_full_trace():
    j = Judge(llm_client=AsyncMock())
    steps = [AgentStep(
        step_type=StepType.ACTION,
        content="call",
        tool_name="t",
        tool_result=ToolResult(success=False, output="bad", error="boom"),
    )]
    with patch("ouroboros.runtime.judge.get_settings") as settings:
        settings.return_value.judge.compact_asset_evidence = True
        text, mode = j._asset_evidence_view(
            steps, {"memories": [], "skills": [], "tools": []}
        )
    assert mode == "full-fallback"
    assert "boom" in text


def test_asset_evidence_builtin_success_is_compact():
    j = Judge(llm_client=AsyncMock())
    steps = [
        AgentStep(step_type=StepType.THOUGHT, content="unrelated internal reasoning"),
        AgentStep(
            step_type=StepType.ACTION, content="read", tool_name="reader",
            tool_result=ToolResult(success=True, output="evidence"),
        ),
        AgentStep(
            step_type=StepType.OBSERVATION, content="final conclusion",
            content_source=ContentSource.MODEL_TEXT,
        ),
    ]
    with patch("ouroboros.runtime.judge.get_settings") as settings:
        settings.return_value.judge.compact_asset_evidence = True
        text, mode = j._asset_evidence_view(
            steps,
            {"memories": [], "skills": [], "tools": [
                {"ref": "reader", "source": "builtin", "description": "read"}
            ]},
        )
    assert mode == "compact"
    assert "evidence" in text
    assert "final conclusion" in text
    assert "unrelated internal reasoning" not in text


async def test_task_grade_non_success_retries_full_trajectory():
    from ouroboros.core.schemas import Task

    llm = AsyncMock()
    llm.constrained_tool_call = AsyncMock(side_effect=[
        {"outcome": "failure", "diagnosis": "insufficient", "memory": "tip"},
        {"outcome": "success", "diagnosis": "full evidence confirms", "memory": ""},
    ])
    j = Judge(llm_client=llm)
    steps = [AgentStep(step_type=StepType.OBSERVATION, content="full-only detail")]
    with patch("ouroboros.runtime.judge.get_settings") as settings:
        settings.return_value.judge.compact_task_grade_evidence = True
        verdict = await j.grade_task(
            Task(query="q"), steps, final_answer="answer",
            subtask_records=[{"index": 1, "description": "s", "result": "r"}],
        )
    assert verdict.outcome == TaskOutcome.SUCCESS
    assert llm.constrained_tool_call.await_count == 2
    fallback_user = llm.constrained_tool_call.await_args.args[0][-1]["content"]
    assert "full-only detail" in fallback_user


async def test_judge_grade_task_no_gt_grades_independently():
    """With no ground_truth (a frozen run), grade_task must NOT crash and
    must NOT inject a GT block — it grades by independent judgement."""
    from ouroboros.core.schemas import Task

    llm = AsyncMock()
    # grade_task now goes through constrained_tool_call (returns a dict).
    llm.constrained_tool_call = AsyncMock(return_value={
        "outcome": "success", "diagnosis": "did the work", "memory": ""})
    j = Judge(llm_client=llm)
    task = Task(query="classify this video", ground_truth=None)
    verdict = await j.grade_task(task, [], final_answer='{"gt_policy": "Approve"}')
    assert verdict.outcome == TaskOutcome.SUCCESS
    # messages is passed positionally to constrained_tool_call.
    user_msg = llm.constrained_tool_call.await_args.args[0][-1]["content"]
    assert "ground truth" not in user_msg.lower()


# ---------------------------------------------------------------------------
# Judge: structural anti-leak guarantee (GT never reaches the worker-facing pass)
# ---------------------------------------------------------------------------

async def test_inspect_subtask_worker_pass_never_receives_gt():
    """Structural anti-leak guarantee: even a GT-echoing model can't leak, because
    the worker-facing pass (5.1) is never handed the ground truth. We assert the
    diagnosis/handoff come from the GT-blind pass and the GT text is absent from
    that pass's input entirely."""
    worker_args = {
        "subtask_outcome": "failure",
        "diagnosis": "Agent flagged protected commentary; re-check the exemption.",
        "handoff": "Claims extracted; fact-check pending.",
    }
    asset_out = json.dumps({"asset_verdicts": []})

    llm = AsyncMock()
    # 5.1 (worker) now uses constrained_tool_call (dict); 5.2 (assets) uses chat.
    llm.constrained_tool_call = AsyncMock(return_value=worker_args)
    llm.chat = AsyncMock(return_value=type("R", (), {"content": asset_out})())
    j = Judge(llm_client=llm)
    v = await j.inspect_subtask(
        "decide", [], assets_in_play={"memories": [], "skills": [], "tools": []},
        ground_truth='{"gt_policy": "Approve"}',
    )
    assert v.subtask_outcome == TaskOutcome.FAILURE
    # GT text must not appear in the worker-facing (5.1) prompt at all.
    worker_user = llm.constrained_tool_call.await_args.kwargs["messages"][-1]["content"]
    assert "Approve" not in worker_user


# ---------------------------------------------------------------------------
# Judge: subtask handoff parsing (substantive output for the next subtask)
# ---------------------------------------------------------------------------

def test_judge_parses_handoff_field():
    """A verdict carrying a handoff string is parsed onto SubtaskVerdict."""
    j = Judge(llm_client=AsyncMock())
    raw = json.dumps({
        "subtask_outcome": "success",
        "diagnosis": "transcribed the video",
        "handoff": "Transcript saved at /tmp/sea/cache/x/transcript.txt; key claim: died 2022-02-25.",
    })
    v = j._parse_worker_verdict(raw)
    assert v.handoff.startswith("Transcript saved at")
    assert v.subtask_outcome == TaskOutcome.SUCCESS


def test_judge_coerces_dict_handoff_to_string():
    """Regression: models sometimes emit `handoff`/`diagnosis` as a nested JSON
    object instead of a string; the parser must serialize it rather than let
    SubtaskVerdict validation blow up (which nulled the whole verdict → the
    subtask lost its outcome/diagnosis/handoff and drove the 5.1 regression)."""
    j = Judge(llm_client=AsyncMock())
    raw = json.dumps({
        "subtask_outcome": "success",
        "diagnosis": {"cause": "none", "detail": "all good"},
        "handoff": {"video_summary": {"topic": "x"}, "claims": ["a", "b"]},
    })
    v = j._parse_worker_verdict(raw)
    assert isinstance(v.handoff, str) and "video_summary" in v.handoff
    assert isinstance(v.diagnosis, str) and "cause" in v.diagnosis
    assert v.subtask_outcome == TaskOutcome.SUCCESS


def test_judge_task_verdict_coerces_dict_diagnosis():
    """Regression (same class as the handoff bug): a dict `diagnosis` in the
    task-grade output must be serialized, not crash TaskVerdict construction."""
    j = Judge(llm_client=AsyncMock())
    raw = json.dumps({"outcome": "failure", "diagnosis": {"why": "wrong tier"}, "memory": "tip"})
    v = j._parse_task_verdict(raw)
    assert v.outcome == TaskOutcome.FAILURE
    assert isinstance(v.diagnosis, str) and "why" in v.diagnosis
    assert v.memory == "tip"


def test_judge_non_success_outcome_collapses_to_failure():
    """subtask_outcome is binary: any non-'success' value (incl. legacy
    'partial') collapses to FAILURE."""
    j = Judge(llm_client=AsyncMock())
    for val in ("partial", "failure", "banana"):
        v = j._parse_worker_verdict(json.dumps({"subtask_outcome": val, "diagnosis": "d"}))
        assert v.subtask_outcome == TaskOutcome.FAILURE
        assert v.handoff == ""


def test_judge_handoff_empty_on_parse_failure():
    """A non-JSON response fails safe: empty handoff, success outcome."""
    j = Judge(llm_client=AsyncMock())
    v = j._parse_worker_verdict("not json at all")
    assert v.handoff == ""
    assert v.subtask_outcome == TaskOutcome.SUCCESS
    assert v.asset_verdicts == []
