"""Judge-side anchoring: score reconciliation and the symmetric compact re-check.

Two behaviors are pinned here.

RECONCILIATION. The grade prompt says the objective score is authoritative, but a
model handed a 0 and a fluent transcript still sometimes returns "success". The
benchmark reports the number, so the RECORDED grade is forced to agree with a REAL
score in code. Crucially it must stay inert for an UNSCORED status: coercing
"unjudgeable"/"error" to FAILURE would punish the agent for harness faults, which
is the failure class the whole design exists to avoid.

COMPACT RE-CHECK SYMMETRY. The full-trajectory re-grade used to fire only on a
non-success verdict, so a compact "failure" got a second chance to become a success
while a compact "success" was never re-examined. Since compaction drops tool OUTPUT
— where build errors and non-zero exits live — that asymmetry pushed systematically
toward success. Both directions now get the same second look.
"""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ouroboros.core.config import get_settings  # noqa: E402
from ouroboros.core.schemas import (  # noqa: E402
    AgentStep,
    StepType,
    Task,
    TaskOutcome,
    TaskVerdict,
)
from ouroboros.core.verifier import VerifierScore, VerifierStatus  # noqa: E402
from ouroboros.runtime.judge import Judge  # noqa: E402

pytestmark = pytest.mark.asyncio


def _judge():
    return Judge(llm_client=AsyncMock())


def _scored(value, maximum=1.0):
    return VerifierScore(
        status=VerifierStatus.SCORED, score=value, max_score=maximum
    )


# ── Reconciliation: a real score wins ────────────────────────────────────────
async def test_zero_score_overrides_an_llm_success():
    """The measured false-positive direction: fluent transcript, score 0."""
    verdict = TaskVerdict(outcome=TaskOutcome.SUCCESS, diagnosis="looked great")
    out = Judge._reconcile_with_verifier(verdict, _scored(0.0))
    assert out.outcome == TaskOutcome.FAILURE
    assert "[objective verifier]" in out.diagnosis


async def test_full_score_overrides_an_llm_failure():
    """Symmetric: the score also rescues a run the Judge wrongly condemned."""
    verdict = TaskVerdict(outcome=TaskOutcome.FAILURE, diagnosis="looked wrong",
                          memory="a tip")
    out = Judge._reconcile_with_verifier(verdict, _scored(1.0))
    assert out.outcome == TaskOutcome.SUCCESS
    assert out.memory == "", "a success must not carry a failure calibration tip"


async def test_partial_score_becomes_partial():
    verdict = TaskVerdict(outcome=TaskOutcome.SUCCESS, diagnosis="")
    out = Judge._reconcile_with_verifier(verdict, _scored(0.5))
    assert out.outcome == TaskOutcome.PARTIAL


async def test_agreeing_score_leaves_the_verdict_untouched():
    verdict = TaskVerdict(outcome=TaskOutcome.SUCCESS, diagnosis="fine")
    out = Judge._reconcile_with_verifier(verdict, _scored(1.0))
    assert out.outcome == TaskOutcome.SUCCESS
    assert "[objective verifier]" not in out.diagnosis


async def test_fractional_max_score_is_normalized():
    verdict = TaskVerdict(outcome=TaskOutcome.FAILURE, diagnosis="")
    out = Judge._reconcile_with_verifier(verdict, _scored(9.0, maximum=9.0))
    assert out.outcome == TaskOutcome.SUCCESS


# ── Reconciliation stays inert without a real score ──────────────────────────
@pytest.mark.parametrize("score", [
    None,
    VerifierScore.unjudgeable("no-verifier-dir"),
    VerifierScore.errored("timeout>900s"),
    VerifierScore.disabled("disabled-by-config"),
    VerifierScore.unjudgeable("container-never-built"),
])
async def test_unscored_statuses_never_change_the_grade(score):
    """Coercing these to FAILURE is the bug this design exists to prevent: it
    would blame the agent (and the assets in play) for a harness fault."""
    verdict = TaskVerdict(outcome=TaskOutcome.SUCCESS, diagnosis="ok", memory="")
    out = Judge._reconcile_with_verifier(verdict, score)
    assert out.outcome == TaskOutcome.SUCCESS
    assert "[objective verifier]" not in out.diagnosis


async def test_override_can_be_disabled_by_config():
    """Keeps the LLM grade recorded while still SHOWING the score to the Judge,
    so the disagreement rate between the two can be measured."""
    settings = get_settings()
    original = settings.verifier.override_task_grade
    settings.verifier.override_task_grade = False
    try:
        verdict = TaskVerdict(outcome=TaskOutcome.SUCCESS, diagnosis="")
        out = Judge._reconcile_with_verifier(verdict, _scored(0.0))
        assert out.outcome == TaskOutcome.SUCCESS
    finally:
        settings.verifier.override_task_grade = original


# ── The score reaches the prompt ─────────────────────────────────────────────
async def _grade_with(judge, score, outcome=TaskOutcome.SUCCESS):
    judge._llm.constrained_tool_call = AsyncMock(return_value={
        "outcome": outcome.value, "diagnosis": "d", "memory": "",
    })
    await judge.grade_task(
        Task(query="q"),
        [AgentStep(step_type=StepType.OBSERVATION, content="obs")],
        final_answer="a",
        verifier_score=score,
    )
    return judge._llm.constrained_tool_call.await_args_list[0].args[0]


async def test_scored_evidence_is_rendered_into_the_grade_prompt():
    judge = _judge()
    messages = await _grade_with(judge, _scored(0.0))
    user = messages[1]["content"]
    assert "Objective verifier result" in user
    assert "AUTHORITATIVE" in user


async def test_disabled_score_adds_nothing_to_the_prompt():
    """The ablation must produce the pre-change prompt."""
    judge = _judge()
    messages = await _grade_with(judge, VerifierScore.disabled("off"))
    assert "Objective verifier result" not in messages[1]["content"]


async def test_unjudgeable_evidence_warns_against_reading_absence_as_low():
    judge = _judge()
    messages = await _grade_with(judge, VerifierScore.unjudgeable("no-verifier-dir"))
    assert "NO SCORE AVAILABLE" in messages[1]["content"]


async def test_grade_prompt_states_the_score_outranks_the_transcript():
    """A dataset with a scorer must be told the score beats the transcript.

    The rule ships as an opt-in constant rather than default prompt text, because
    a dataset with no scorer can never see that section. So it reaches the prompt
    through the hook a scoring dataset registers.
    """
    from ouroboros.core import patch as patch_mod
    from ouroboros.core.prompts import (
        JUDGE_VERIFIER_AUTHORITY,
        build_judge_task_grade_system,
    )

    patch_mod.register_addendums(
        "t", {"judge_verifier_authority": JUDGE_VERIFIER_AUTHORITY}
    )
    try:
        text = build_judge_task_grade_system()
        assert "Objective verifier result" in text
        assert "OUTRANKS" in text
        assert "NOT a low score" in text
        assert "{judge_verifier_authority}" not in text
    finally:
        patch_mod.register_addendums("t", {})


async def test_grade_prompt_omits_verifier_rules_without_a_scorer():
    """A dataset with no scorer must NOT carry rules about a section it never gets.

    Rules about absent evidence are dead weight in every grading call, and a
    small-endpoint dataset with no verifier is the case that pays for it.
    """
    from ouroboros.core import patch as patch_mod
    from ouroboros.core.prompts import build_judge_task_grade_system

    patch_mod.register_addendums("t", {})
    try:
        text = build_judge_task_grade_system()
        assert "Objective verifier result" not in text
        assert "Automated delivery checks" not in text
        assert "{judge_verifier_authority}" not in text
        assert "{judge_delivery_checks}" not in text
    finally:
        patch_mod.register_addendums("t", {})


async def test_asset_pass_receives_the_score_but_never_the_worker_pass():
    """The score is a scalar, but it still only goes where GT goes: pass 5.2.

    Pass 5.1's output flows to the worker/replan, so nothing outcome-derived may
    enter it — the same information barrier the ground truth respects.
    """
    judge = _judge()
    judge._llm.constrained_tool_call = AsyncMock(return_value={
        "subtask_outcome": "success", "diagnosis": "d", "handoff": "h",
    })
    judge._llm.chat = AsyncMock(return_value=type("R", (), {"content": "{}"})())

    await judge.inspect_subtask(
        "sub", [AgentStep(step_type=StepType.OBSERVATION, content="obs")],
        assets_in_play={"memories": [], "skills": [], "tools": []},
        verifier_score=_scored(0.0),
    )

    worker_prompt = judge._llm.constrained_tool_call.await_args.kwargs.get("messages")
    worker_text = "\n".join(m["content"] for m in worker_prompt)
    assert "Objective verifier result" not in worker_text, (
        "the worker-facing pass must stay outcome-blind"
    )

    asset_text = "\n".join(
        m["content"] for m in judge._llm.chat.await_args.kwargs["messages"]
    )
    assert "Objective verifier result" in asset_text


# ── Compact re-check symmetry ────────────────────────────────────────────────
async def test_compact_success_is_rechecked_on_the_full_trajectory():
    """The asymmetry fix: a compact SUCCESS now gets the same second look."""
    settings = get_settings()
    originals = (
        settings.judge.compact_task_grade_evidence,
        settings.judge.recheck_compact_success,
    )
    settings.judge.compact_task_grade_evidence = True
    settings.judge.recheck_compact_success = True
    try:
        judge = _judge()
        judge._llm.constrained_tool_call = AsyncMock(return_value={
            "outcome": "success", "diagnosis": "d", "memory": "",
        })
        await judge.grade_task(
            Task(query="q", context={"work_dir": "/tmp/x"}),
            [AgentStep(step_type=StepType.OBSERVATION, content="obs")],
            final_answer="a",
            subtask_records=[{"index": 0, "description": "s", "handoff": "h"}],
        )
        phases = [
            c.kwargs.get("phase")
            for c in judge._llm.constrained_tool_call.await_args_list
        ]
        assert "judge.grade_task_full_fallback" in phases
    finally:
        (settings.judge.compact_task_grade_evidence,
         settings.judge.recheck_compact_success) = originals


async def test_legacy_one_directional_recheck_can_be_restored():
    settings = get_settings()
    originals = (
        settings.judge.compact_task_grade_evidence,
        settings.judge.recheck_compact_success,
    )
    settings.judge.compact_task_grade_evidence = True
    settings.judge.recheck_compact_success = False
    try:
        judge = _judge()
        judge._llm.constrained_tool_call = AsyncMock(return_value={
            "outcome": "success", "diagnosis": "d", "memory": "",
        })
        await judge.grade_task(
            Task(query="q", context={"work_dir": "/tmp/x"}),
            [AgentStep(step_type=StepType.OBSERVATION, content="obs")],
            final_answer="a",
            subtask_records=[{"index": 0, "description": "s", "handoff": "h"}],
        )
        phases = [
            c.kwargs.get("phase")
            for c in judge._llm.constrained_tool_call.await_args_list
        ]
        assert "judge.grade_task_full_fallback" not in phases
    finally:
        (settings.judge.compact_task_grade_evidence,
         settings.judge.recheck_compact_success) = originals


async def test_recheck_default_is_symmetric():
    assert get_settings().judge.recheck_compact_success is True


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
