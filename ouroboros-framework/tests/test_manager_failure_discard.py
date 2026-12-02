"""Test that Manager discards memory from failed tasks with ground truth."""

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from ouroboros.core.schemas import (
    Experience,
    Task,
    TaskOutcome,
)
from ouroboros.runtime.manager import Manager


@pytest.fixture
def mock_memory_vault():
    """Mock MemoryVault for testing."""
    vault = MagicMock()
    vault.distill_candidates = AsyncMock(return_value=[])
    vault.prepare_store_deduped = AsyncMock()
    vault.apply_prepared_write = AsyncMock()
    return vault


@pytest.fixture
def manager(mock_memory_vault):
    """Create a Manager instance with mocked dependencies."""
    mgr = Manager(
        llm_client=MagicMock(),
        memory_vault=mock_memory_vault,
        tool_registry=MagicMock(),
    )
    return mgr


@pytest.mark.asyncio
async def test_failed_task_with_gt_discards_memory(manager, mock_memory_vault):
    """Failed task with ground truth should NOT write any distilled memory."""
    # Create a task with ground truth
    task = Task(
        id="test_task_1",
        query="Test query",
        ground_truth="Expected answer",
    )

    # Create a failed verdict
    verdict = MagicMock()
    verdict.outcome = TaskOutcome.FAILURE
    verdict.memory = "This is a failure tip"

    # Create experience
    experience = Experience(task_id=task.id, trajectory=[], outcome=verdict.outcome)

    # Commit should return early without calling distill
    result = await manager.commit(task, experience, verdict)

    # Assertions
    assert result.distilled_principles == []
    mock_memory_vault.distill_candidates.assert_not_called()
    mock_memory_vault.prepare_store_deduped.assert_not_called()
    mock_memory_vault.apply_prepared_write.assert_not_called()


@pytest.mark.asyncio
async def test_successful_task_with_gt_writes_memory(manager, mock_memory_vault):
    """Successful task with ground truth SHOULD write distilled memory."""
    # Create a task with ground truth
    task = Task(
        id="test_task_2",
        query="Test query",
        ground_truth="Expected answer",
    )

    # Create a successful verdict
    verdict = MagicMock()
    verdict.outcome = TaskOutcome.SUCCESS
    verdict.memory = ""  # No failure tip for success

    # Create experience
    experience = Experience(task_id=task.id, trajectory=[], outcome=verdict.outcome)

    # Mock distill returning a candidate
    mock_memory = MagicMock()
    mock_memory.content = "Useful lesson learned"
    mock_memory_vault.distill_candidates.return_value = [mock_memory]

    mock_prepared = MagicMock()
    mock_memory_vault.prepare_store_deduped.return_value = mock_prepared

    mock_result = MagicMock()
    mock_result.value = mock_memory
    mock_memory_vault.apply_prepared_write.return_value = mock_result

    # Commit should proceed with distillation
    result = await manager.commit(task, experience, verdict)

    # Assertions
    assert len(result.distilled_principles) > 0
    mock_memory_vault.distill_candidates.assert_called_once()
    mock_memory_vault.prepare_store_deduped.assert_called()
    mock_memory_vault.apply_prepared_write.assert_called()


@pytest.mark.asyncio
async def test_failed_task_without_gt_writes_memory(manager, mock_memory_vault):
    """Failed task WITHOUT ground truth SHOULD still write memory (exploration tasks)."""
    # Create a task WITHOUT ground truth
    task = Task(
        id="test_task_3",
        query="Exploratory query",
        ground_truth=None,  # No GT
    )

    # Create a failed verdict
    verdict = MagicMock()
    verdict.outcome = TaskOutcome.FAILURE
    verdict.memory = "Exploration failure tip"

    # Create experience
    experience = Experience(task_id=task.id, trajectory=[], outcome=verdict.outcome)

    # Mock distill and tip writing
    mock_memory_vault.distill_candidates.return_value = []

    mock_tip_memory = MagicMock()
    mock_tip_memory.content = "Exploration failure tip"
    mock_prepared = MagicMock()
    mock_memory_vault.prepare_store_deduped.return_value = mock_prepared

    mock_result = MagicMock()
    mock_result.value = mock_tip_memory
    mock_memory_vault.apply_prepared_write.return_value = mock_result

    # Commit should proceed (no GT, so no early return)
    result = await manager.commit(task, experience, verdict)

    # Assertions: failure tip should be written
    mock_memory_vault.distill_candidates.assert_called_once()
    mock_memory_vault.prepare_store_deduped.assert_called()
    assert len(result.distilled_principles) == 1
    assert result.distilled_principles[0] == "Exploration failure tip"


@pytest.mark.asyncio
async def test_partial_outcome_with_gt_discards_memory(manager, mock_memory_vault):
    """Partial outcome (not SUCCESS) with ground truth should also discard memory."""
    # Create a task with ground truth
    task = Task(
        id="test_task_4",
        query="Test query",
        ground_truth="Expected answer",
    )

    # Create a partial verdict
    verdict = MagicMock()
    verdict.outcome = TaskOutcome.PARTIAL
    verdict.memory = ""

    # Create experience
    experience = Experience(task_id=task.id, trajectory=[], outcome=verdict.outcome)

    # Commit should return early
    result = await manager.commit(task, experience, verdict)

    # Assertions
    assert result.distilled_principles == []
    mock_memory_vault.distill_candidates.assert_not_called()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
