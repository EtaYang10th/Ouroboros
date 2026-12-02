"""Optional artifact previews use the same execution and disclosure rules."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from ouroboros.core.verifier import (
    VerifierPolicy, VerifierScore, VerifierStatus,
    finalize_task_score, preview_task_assets,
)


@pytest.mark.asyncio
async def test_ordinary_verifier_does_not_run_twice():
    verifier = SimpleNamespace(score=Mock())
    feedback = VerifierScore(VerifierStatus.SCORED, score=0.5)
    assert await preview_task_assets(verifier, "task", "answer", "exp", []) is None
    assert await finalize_task_score(
        verifier, "task", "answer", "exp", feedback_score=feedback
    ) is feedback
    verifier.score.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["preview_assets", "finalize_score"])
async def test_optional_hooks_obey_frozen_policy(method):
    callback = Mock(return_value=VerifierScore(VerifierStatus.SCORED, score=1.0))
    verifier = SimpleNamespace(verifier_id="test", **{method: callback})
    policy = VerifierPolicy(enabled=True, frozen=True, verifier_available=True)
    if method == "preview_assets":
        result = await preview_task_assets(verifier, "task", "a", "exp", [], policy=policy)
    else:
        result = await finalize_task_score(verifier, "task", "a", "exp", policy=policy)
    assert result.status is VerifierStatus.DISABLED
    callback.assert_not_called()


@pytest.mark.asyncio
async def test_preview_passes_approvals_and_hides_check_names():
    callback = Mock(return_value=VerifierScore(
        VerifierStatus.SCORED, score=1.0, failed_checks=("hidden",)
    ))
    verifier = SimpleNamespace(verifier_id="test", preview_assets=callback)
    candidates = [{"candidate_id": "keep"}, {"candidate_id": "reject"}]
    result = await preview_task_assets(
        verifier, "task", "answer", "exp", candidates, approved_ids=["keep"]
    )
    callback.assert_called_once_with(
        "task", "answer", "exp", candidates, approved_ids=["keep"]
    )
    assert result.failed_checks == ()
    assert result.recorded_failed_checks == ("hidden",)


@pytest.mark.asyncio
async def test_finalization_failure_is_error_not_feedback_success():
    verifier = SimpleNamespace(verifier_id="test", finalize_score=Mock(side_effect=RuntimeError("broken")))
    result = await finalize_task_score(
        verifier, "task", "answer", "exp",
        feedback_score=VerifierScore(VerifierStatus.SCORED, score=1.0),
    )
    assert result.status is VerifierStatus.ERROR
    assert result.score is None
