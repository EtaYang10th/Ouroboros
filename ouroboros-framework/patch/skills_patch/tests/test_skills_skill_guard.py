from __future__ import annotations

from types import SimpleNamespace

import pytest

from ouroboros.core.schemas import Experience, Task, TaskOutcome
from patch.skills_patch.manager import SkillsManager


def _manager():
    manager = SkillsManager(memory_vault=None, skill_packer=None, readonly=False)
    manager._freeze.skills = False
    return manager


@pytest.mark.parametrize("score,outcome,expected", [
    ({"status": "scored", "normalized": 1.0}, TaskOutcome.SUCCESS, True),
    ({"status": "scored", "normalized": 0.5}, TaskOutcome.SUCCESS, False),
    ({"status": "error"}, TaskOutcome.SUCCESS, False),
    (None, TaskOutcome.SUCCESS, False),
])
def test_only_an_objective_pass_creates_assets(score, outcome, expected):
    task = Task(id="t", query="task")
    experience = Experience(task_id=task.id, trajectory=[], outcome=outcome, verifier_score=score)
    assert _manager()._task_passed(task, experience, SimpleNamespace(outcome=outcome)) is expected


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome,normalized", [
    (TaskOutcome.FAILURE, 0.0),
    (TaskOutcome.PARTIAL, 0.5),
])
async def test_retry_tip_contains_confirmed_paths_and_exposed_checks(outcome, normalized):
    manager = _manager()
    task = Task(id="feedback", query="task")
    experience = Experience(
        task_id=task.id,
        trajectory=[],
        outcome=outcome,
        delivery_check={"environment_missing": False, "absent_paths": ["/root/acc_report.md"]},
        verifier_score={
            "status": "scored", "normalized": normalized,
            "failed_checks": ["test_report_keywords"],
        },
    )
    verdict = SimpleNamespace(outcome=outcome, memory="Always verify the output.")
    result = await manager.commit(task, experience, verdict)
    assert 'missing_required_paths: ["/root/acc_report.md"]' in verdict.memory
    assert 'failed_checks: ["test_report_keywords"]' in verdict.memory
    assert "Always verify the output." in verdict.memory
    assert result.grade_memory == verdict.memory


@pytest.mark.asyncio
@pytest.mark.parametrize("status,environment_missing", [
    ("error", False),
    ("unjudgeable", False),
    ("scored", True),
])
async def test_retry_tip_does_not_treat_infrastructure_errors_as_agent_failures(status, environment_missing):
    manager = _manager()
    task = Task(id="infrastructure", query="task")
    experience = Experience(
        task_id=task.id,
        trajectory=[],
        outcome=TaskOutcome.FAILURE,
        grade_memory="Original tip.",
        delivery_check={
            "environment_missing": environment_missing,
            "absent_paths": ["/root/acc_report.md"],
        },
        verifier_score={
            "status": status, "normalized": 0.0,
            "failed_checks": ["test_report_keywords"],
        },
    )
    verdict = SimpleNamespace(outcome=TaskOutcome.FAILURE, memory="Original tip.")
    result = await manager.commit(task, experience, verdict)
    assert verdict.memory == "Original tip."
    assert result.grade_memory == "Original tip."


@pytest.mark.asyncio
async def test_retry_tip_does_not_expose_recorded_only_failed_checks():
    manager = _manager()
    task = Task(id="hidden", query="task")
    experience = Experience(
        task_id=task.id,
        trajectory=[],
        outcome=TaskOutcome.FAILURE,
        grade_memory="Original tip.",
        verifier_score={
            "status": "scored", "normalized": 0.0,
            "failed_checks": [],
            "recorded_failed_checks": ["test_report_keywords"],
        },
    )
    verdict = SimpleNamespace(outcome=TaskOutcome.FAILURE, memory="Original tip.")
    result = await manager.commit(task, experience, verdict)
    assert verdict.memory == "Original tip."
    assert result.grade_memory == "Original tip."
