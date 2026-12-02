"""Worker-level wiring: pass@1 recording, and the score reaching the Judge.

Complements the unit tests next door:
- ``test_verifier_signal.py``      the policy / missing-vs-zero data model.
- ``test_delivery_environment.py`` the rebuilt delivery verification.
- this file                        that the Worker actually USES both, since a
                                   correct component that nothing calls is worth
                                   nothing.

The fixtures mirror ``test_worker.py``'s mocked-collaborator style so the
orchestration is exercised without real LLM/sandbox access.
"""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ouroboros.core.schemas import (  # noqa: E402
    AgentStep,
    Experience,
    StepType,
    SubtaskVerdict,
    Task,
    TaskOutcome,
    TaskVerdict,
    ToolResult,
)
from ouroboros.core.verifier import (  # noqa: E402
    VerifierPolicy,
    VerifierScore,
    VerifierStatus,
)
from ouroboros.runtime.judge import Judge  # noqa: E402
from ouroboros.runtime.manager import InjectedContext  # noqa: E402
from ouroboros.runtime.worker import Executor, Planner, SubTask, Worker  # noqa: E402

pytestmark = pytest.mark.asyncio

_ENV_MISSING = (
    "Error: this task's environment could not be built (build-failed:run(exit=100)) "
    "— env_missing. Proceed with your best reasoning."
)


def _planner():
    planner = AsyncMock(spec=Planner)
    planner.plan_next = AsyncMock(return_value=([SubTask(description="do it")], True))
    planner.last_keywords = []
    planner.last_task_tags = {}
    planner.last_sops = []
    return planner


def _executor(tool_output="ok"):
    executor = AsyncMock(spec=Executor)
    executor.get_tool_info = MagicMock(return_value=None)
    executor.tool_registry = None
    executor.execute = AsyncMock(return_value=([
        AgentStep(
            step_type=StepType.ACTION,
            content='run_task_bash({"script": "ls /root/answer.json"})',
            tool_name="run_task_bash",
            tool_input={"script": "ls /root/answer.json"},
            tool_result=ToolResult(
                tool_name="run_task_bash", success=True, output=tool_output
            ),
        ),
        AgentStep(step_type=StepType.OBSERVATION, content="done"),
    ], {"start_input": {}, "turns": []}))
    return executor


def _judge(outcome=TaskOutcome.SUCCESS, memory="tip"):
    judge = MagicMock(spec=Judge)
    judge.inspect_subtask = AsyncMock(return_value=SubtaskVerdict(
        subtask_outcome=TaskOutcome.SUCCESS, diagnosis="ok",
    ))
    judge.grade_task = AsyncMock(return_value=TaskVerdict(
        outcome=outcome, diagnosis="graded", memory=memory,
    ))
    judge.build_experience = MagicMock(side_effect=lambda task, traj, oc: Experience(
        task_id=task.id, trajectory=[], outcome=oc, token_usage=10,
    ))
    return judge


def _manager():
    manager = MagicMock()
    manager.deliver = AsyncMock(return_value=InjectedContext())
    manager.deliver_for_plan = AsyncMock(return_value=InjectedContext())
    manager.search_memory_for_worker = AsyncMock(return_value="")
    manager.record_memory_feedback = AsyncMock(return_value=None)
    manager.distill_subtask_lessons = AsyncMock(return_value=[])
    manager.commit_subtask = AsyncMock(return_value={
        "packed_skills": [], "executed_retirements": [],
        "distilled_lessons": [], "retire_counts": {},
    })
    manager.commit = AsyncMock(
        side_effect=lambda task, experience, verdict, assets_in_play=None: experience
    )
    manager.is_readonly = False
    return manager


def _task(**ctx):
    context = {
        "item_id": "demo-item",
        "delivery_contract": {
            "sandbox_tools": ["run_task_bash"],
            "required_paths": ["/root/answer.json"],
        },
    }
    context.update(ctx)
    return Task(query="do the thing", context=context)


def _worker(judge, *, verifier=None, policy=None, replans=0, executor=None):
    return Worker(
        planner=_planner(),
        executor=executor or _executor(),
        judge=judge,
        manager=_manager(),
        max_task_replans=replans,
        verifier=verifier,
        verifier_policy=policy,
    )


def _policy(**kw):
    defaults = dict(enabled=True, frozen=False, verifier_available=True,
                    verifier_id="stub")
    defaults.update(kw)
    return VerifierPolicy(**defaults)


class _Stub:
    verifier_id = "stub"

    def __init__(self, result):
        self._result = result
        self.calls = 0

    def score(self, task, final_answer):
        self.calls += 1
        return self._result


# ── The score reaches the Judge ──────────────────────────────────────────────
async def test_score_is_passed_to_grade_task_on_an_evolving_run():
    stub = _Stub(VerifierScore(status=VerifierStatus.SCORED, score=1.0))
    judge = _judge()
    await _worker(judge, verifier=stub, policy=_policy()).run(_task())

    assert stub.calls == 1
    passed = judge.grade_task.await_args.kwargs["verifier_score"]
    assert passed is not None and passed.status is VerifierStatus.SCORED
    assert passed.score == 1.0


async def test_frozen_run_never_calls_the_scorer_and_judge_gets_none():
    """The held-out grader must not run at test time, by construction."""
    stub = _Stub(VerifierScore(status=VerifierStatus.SCORED, score=1.0))
    judge = _judge()
    await _worker(judge, verifier=stub, policy=_policy(frozen=True)).run(_task())

    assert stub.calls == 0, "a frozen run must not execute the held-out grader"
    assert judge.grade_task.await_args.kwargs["verifier_score"] is None


async def test_ablation_switch_leaves_the_judge_trajectory_only():
    stub = _Stub(VerifierScore(status=VerifierStatus.SCORED, score=1.0))
    judge = _judge()
    await _worker(judge, verifier=stub, policy=_policy(enabled=False)).run(_task())

    assert stub.calls == 0
    assert judge.grade_task.await_args.kwargs["verifier_score"] is None


async def test_no_policy_at_all_behaves_like_before_the_feature_existed():
    judge = _judge()
    await _worker(judge).run(_task())
    assert judge.grade_task.await_args.kwargs["verifier_score"] is None


async def test_score_record_lands_on_the_experience():
    stub = _Stub(VerifierScore(status=VerifierStatus.SCORED, score=0.0))
    exp = await _worker(_judge(), verifier=stub, policy=_policy()).run(_task())
    assert exp.verifier_score is not None
    assert exp.verifier_score["status"] == "scored"
    assert exp.verifier_score["score"] == 0.0


async def test_scorer_error_is_recorded_as_error_not_as_zero():
    class _Boom:
        verifier_id = "stub"

        def score(self, task, final_answer):
            raise RuntimeError("grader exploded")

    exp = await _worker(_judge(), verifier=_Boom(), policy=_policy()).run(_task())
    assert exp.verifier_score["status"] == "error"
    assert exp.verifier_score["score"] is None


# ── Container absent ─────────────────────────────────────────────────────────
async def test_missing_container_is_not_sent_to_the_scorer():
    """Nothing ran, so there is nothing to grade — and a 0 here would be a lie."""
    stub = _Stub(VerifierScore(status=VerifierStatus.SCORED, score=0.0))
    exp = await _worker(
        _judge(), verifier=stub, policy=_policy(),
        executor=_executor(tool_output=_ENV_MISSING),
    ).run(_task())

    assert stub.calls == 0
    assert exp.verifier_score["status"] == "unjudgeable"
    assert exp.verifier_score["score"] is None
    assert exp.verifier_score["reason"] == "container-never-built"


async def test_missing_container_forces_failure_and_is_labelled_infrastructure():
    exp = await _worker(
        _judge(outcome=TaskOutcome.SUCCESS),
        executor=_executor(tool_output=_ENV_MISSING),
    ).run(_task())

    assert exp.outcome == TaskOutcome.FAILURE
    assert "[infrastructure]" in exp.diagnosis
    assert exp.delivery_check["environment_missing"] is True
    assert exp.delivery_check["ok"] is False


async def test_missing_container_writes_no_calibration_memory():
    """A "lesson" from an episode that never ran would pollute the shared pool."""
    exp = await _worker(
        _judge(outcome=TaskOutcome.FAILURE, memory="always check the schema"),
        executor=_executor(tool_output=_ENV_MISSING),
    ).run(_task())
    assert exp.grade_memory == ""


async def test_healthy_run_records_environment_verified():
    exp = await _worker(_judge()).run(_task())
    assert exp.delivery_check["environment_missing"] is False
    assert exp.outcome == TaskOutcome.SUCCESS


# ── pass@1 ───────────────────────────────────────────────────────────────────
async def test_first_attempt_outcome_recorded_without_replans():
    exp = await _worker(_judge(), replans=0).run(_task())
    assert exp.first_attempt_outcome == TaskOutcome.SUCCESS.value
    assert exp.attempts == 1


async def test_pass_at_1_survives_a_replan_that_succeeds():
    """THE point of the field: upstream allows no retries, so attempt 1's grade
    must stay reportable next to our (possibly better) final outcome."""
    judge = _judge()
    judge.grade_task = AsyncMock(side_effect=[
        TaskVerdict(outcome=TaskOutcome.FAILURE, diagnosis="first try failed",
                    memory="tip"),
        TaskVerdict(outcome=TaskOutcome.SUCCESS, diagnosis="retry worked",
                    memory=""),
    ])
    exp = await _worker(judge, replans=1).run(_task())

    assert exp.outcome == TaskOutcome.SUCCESS, "the retry's result is the final one"
    assert exp.first_attempt_outcome == TaskOutcome.FAILURE.value, (
        "pass@1 must NOT be overwritten by the successful retry"
    )
    assert exp.attempts == 2


async def test_attempts_counts_every_whole_task_try():
    judge = _judge()
    judge.grade_task = AsyncMock(return_value=TaskVerdict(
        outcome=TaskOutcome.FAILURE, diagnosis="nope", memory="tip",
    ))
    exp = await _worker(judge, replans=2).run(_task())
    assert exp.attempts == 3
    assert exp.first_attempt_outcome == TaskOutcome.FAILURE.value


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
