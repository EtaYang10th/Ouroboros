"""Tests for Worker orchestration (rolling plan_next -> execute -> handoff).

The Worker drives the loop with mocked Judge + Manager collaborators, so these
hermetic tests isolate orchestration from the real three-role logic (which lives
in test_judge.py / test_manager.py). Covers:
- basic run + observability records populated on the Experience.
- task-level replan gating (whole-task re-run; independent of planning shape).
- rolling multi-layer execution (plan_next emits one layer per round until
  is_final, feeding each completed layer's handoffs to the next round).
- the Judge's per-subtask handoff feeding the next layer.
- the Executor terminal-answer hooks (the patch seam) + vision + search_memory.
"""

import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from ouroboros.core.config import get_settings
from ouroboros.core.llm import LLMClient
from ouroboros.core.schemas import (
    AgentStep,
    Experience,
    LLMResponse,
    StepType,
    SubtaskVerdict,
    Task,
    TaskOutcome,
    TaskVerdict,
    ToolResult,
)
from ouroboros.runtime.worker import Worker, Executor, Planner, SubTask
from ouroboros.runtime.judge import Judge


def _pin_executor_seams(executor):
    """Pin Executor's sync seams on an AsyncMock(spec=Executor).

    AsyncMock would otherwise make get_tool_info() return a coroutine and
    tool_registry a mock collection (which the snapshot then tries to export).
    tool_registry=None mirrors the real "no registry bound" test path.
    """
    executor.get_tool_info = MagicMock(return_value=None)
    executor.tool_registry = None
    # These are synchronous Executor seams; AsyncMock would create an
    # un-awaited coroutine every time Worker pins a task workspace.
    executor.set_work_dir = MagicMock()
    executor.set_task_context = MagicMock()
    return executor


@pytest.fixture
def mock_planner():
    """Create a mock rolling Planner.

    Under rolling / incremental planning the Worker calls
    ``plan_next(...) -> (subtasks, is_final)`` once per layer. The default mock
    emits a single final layer with one subtask.
    """
    planner = AsyncMock(spec=Planner)
    planner.plan_next = AsyncMock(return_value=(
        [SubTask(description="Calculate the result")], True,
    ))
    planner.last_keywords = []
    planner.last_task_tags = {}
    planner.last_sops = []
    return planner


@pytest.fixture
def mock_executor():
    """Create a mock Executor."""
    executor = AsyncMock(spec=Executor)
    _pin_executor_seams(executor)
    executor.execute = AsyncMock(return_value=([
        AgentStep(step_type=StepType.THOUGHT, content="I need to calculate this"),
        AgentStep(step_type=StepType.ACTION, content="python_executor({\"code\": \"print(42)\"})",
                  tool_name="python_executor", tool_input={"code": "print(42)"},
                  tool_result=ToolResult(tool_name="python_executor", success=True, output="42\n")),
        AgentStep(step_type=StepType.OBSERVATION, content="42"),
    ], {"start_input": {}, "turns": []}))
    return executor


@pytest.fixture
def mock_judge():
    """Create a mock Judge with the split API (per-subtask + task-level)."""
    judge = MagicMock(spec=Judge)
    # Per-subtask inspection: clean subtask, no attribution, no asset rulings.
    judge.inspect_subtask = AsyncMock(return_value=SubtaskVerdict(
        subtask_outcome=TaskOutcome.SUCCESS,
        diagnosis="subtask ok",
    ))
    # Task-level grade.
    judge.grade_task = AsyncMock(return_value=TaskVerdict(
        outcome=TaskOutcome.SUCCESS,
        diagnosis="Task completed successfully",
        memory="",
    ))
    # build_experience is synchronous (no writes) in the three-role design.
    judge.build_experience = MagicMock(return_value=Experience(
        task_id="test-task",
        trajectory=[],
        outcome=TaskOutcome.SUCCESS,
        token_usage=100,
    ))
    return judge


@pytest.fixture
def mock_manager():
    """Create a mock Manager (exposes the Manager API the loop calls)."""
    from ouroboros.runtime.manager import InjectedContext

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

    async def _commit(task, experience, verdict, assets_in_play=None):
        return experience

    manager.commit = AsyncMock(side_effect=_commit)
    return manager
class TestWorker:
    """Test the Worker orchestration."""

    @pytest.mark.parametrize("final_value,expected", [(1.0, "success"), (0.0, "failure"), (None, "failure")])
    async def test_task_end_score_review_and_official_finalization(
        self, tmp_path, monkeypatch, mock_planner, mock_executor, mock_judge,
        mock_manager, final_value, expected,
    ):
        from ouroboros.core.verifier import VerifierPolicy, VerifierScore, VerifierStatus
        from ouroboros.observe.state_snapshot import StateSnapshot
        from ouroboros.runtime.manager import InjectedContext
        from ouroboros.core.task_view import prompt_visible_context

        monkeypatch.setattr(get_settings().manager.evolution, "asset_feedback_mode", "task_end")
        order = []
        initial = VerifierScore(status=VerifierStatus.SCORED, score=0.0)
        official = (VerifierScore(status=VerifierStatus.SCORED, score=final_value)
                    if final_value is not None else VerifierScore.errored("commit evidence missing"))
        verifier = MagicMock()

        def score(task, answer):
            order.append("score")
            assert task.context["_asset_attempt_id"]
            return initial

        def preview(task, answer, exp, drafts, approved_ids=None):
            order.append("preview")
            assert exp.id == task.context["_asset_attempt_id"]
            assert exp.feedback_score["normalized"] == 0.0
            return VerifierScore(status=VerifierStatus.SCORED, score=1.0)

        def finalize(task, answer, exp):
            order.append("official")
            assert exp.asset_review["completed"]
            return official

        verifier.score = score
        verifier.preview_assets = preview
        verifier.finalize_score = finalize
        mock_manager.is_readonly = False
        mock_manager.merge_memory_pairs = AsyncMock(return_value={})
        mock_manager.deliver.return_value = InjectedContext(
            memory_ids=["m"], memory_items=[{"ref": "m", "content": "observed lesson", "type": "strategic"}],
            skill_items=[{"name": "s", "instructions": "shown excerpt", "full_instructions": "full body",
                          "abstract": "procedure", "tools": [], "provenance": "evolved"}],
        )
        mock_manager.deliver_for_plan.return_value = InjectedContext(
            memory_ids=["plan_m"], memory_items=[{"content": "plan lesson", "type": "strategic"}],
            skill_items=[{"name": "plan_skill", "instructions": "excerpt", "full_instructions": "planning skill body", "tools": []}],
        )

        async def commit(task, exp, verdict, judge, assets, verifier_score=None, preview_callback=None):
            order.append("review")
            assert verifier_score.score == 0.0
            by_ref = {item["ref"]: item for item in assets["skills"]}
            assert by_ref["s"]["instructions"] == "full body"
            assert by_ref["s"]["observed_instructions"] == "shown excerpt"
            assert by_ref["plan_skill"]["instructions"] == "planning skill body"
            assert by_ref["plan_skill"]["observed_instructions"] == ""
            assert {item["ref"] for item in assets["memories"]} == {"m", "plan_m"}
            await preview_callback([], [], exp)
            exp.asset_review = {"completed": True, "status": "reviewed"}
            return exp

        mock_manager.commit_task_asset_feedback = AsyncMock(side_effect=commit)
        snapshot = StateSnapshot(output_dir=str(tmp_path / "snapshot"))
        worker = Worker(
            planner=mock_planner, executor=mock_executor, judge=mock_judge,
            manager=mock_manager, snapshot=snapshot, max_task_replans=0,
            verifier=verifier, verifier_policy=VerifierPolicy(
                enabled=True, frozen=False, verifier_available=True,
            ),
        )
        task = Task(query="do the task")
        exp = await worker.run(task)
        assert order == ["score", "review", "preview", "official"]
        assert exp.outcome.value == expected
        assert exp.first_attempt_outcome == expected
        assert exp.verifier_score["status"] == official.status.value
        assert exp.feedback_score["normalized"] == 0.0
        assert "_asset_attempt_id" not in prompt_visible_context(task.context)
        assert "asset_drafts" not in exp.model_dump()
        mock_manager.distill_subtask_lessons.assert_not_awaited()
        mock_manager.commit.assert_not_awaited()
        state = snapshot.generate()
        assert state["verifier_score"] == exp.verifier_score
        assert state["feedback_score"] == exp.feedback_score
        assert state["planning_assets"] == exp.planning_assets
        mock_manager.merge_memory_pairs.assert_not_awaited()
        assert state["reflection"]["outcome"] == expected

    async def test_basic_run(self, mock_planner, mock_executor, mock_judge, mock_manager):
        """Test basic task execution through the loop."""
        mock_planner.last_plan_record = {
            "round": 1,
            "status": "parsed",
            "attempts": [{"raw_response": "synthetic plan", "parse_error": ""}],
        }
        loop = Worker(
            planner=mock_planner,
            executor=mock_executor,
            judge=mock_judge,
            manager=mock_manager,
        )

        task = Task(query="What is 6 * 7?", ground_truth="42")
        experience = await loop.run(task)

        assert experience.outcome == TaskOutcome.SUCCESS
        mock_planner.plan_next.assert_called_once()
        mock_executor.execute.assert_called_once()
        # Judge split: per-subtask inspection + one task-level grade.
        mock_judge.inspect_subtask.assert_called_once()
        mock_judge.grade_task.assert_called_once()
        mock_judge.build_experience.assert_called_once()

        # Root cause 2: the Worker must populate the observability records on the
        # Experience so the trajectory file captures what was injected/produced.
        assert experience.final_answer is not None
        assert len(experience.subtask_records) == 1
        assert experience.planner_records == [mock_planner.last_plan_record]
        rec = experience.subtask_records[0]
        assert rec["description"] == "Calculate the result"
        assert "injected_memories" in rec and "injected_skills" in rec
        assert "result" in rec
        # Per-subtask judge fields are recorded.
        assert "subtask_outcome" in rec
        assert "asset_verdicts" in rec and "executed_retirements" in rec
        # executed_retirements aggregated on the experience is a list.
        assert isinstance(experience.executed_retirements, list)

        # inspect_subtask must be called with the assets_in_play kwarg.
        _, kwargs = mock_judge.inspect_subtask.call_args
        assert "assets_in_play" in kwargs
        assert set(kwargs["assets_in_play"].keys()) == {"memories", "skills", "tools"}

    async def test_task_commit_finalizes_pending_memory_production_and_amendments(
        self, tmp_path, mock_planner, mock_executor, mock_judge, mock_manager,
    ):
        """Deferred Manager writes remain auditable and reach the final snapshot."""
        from ouroboros.observe.state_snapshot import StateSnapshot

        candidates = [{"type": "strategic", "content": "Provisional synthetic lesson"}]
        pending_amendments = [{
            "kind": "memory", "ref": "existing-memory", "action": "amend",
            "evidence": "Synthetic evidence", "amended_content": "Updated synthetic lesson",
        }]
        written = [{"type": "strategic", "content": "Final synthetic lesson"}]
        executed = [{
            "kind": "memory", "ref": "existing-memory", "action": "amended",
            "new_ref": "existing-memory", "evidence": "Synthetic evidence",
        }]
        mock_manager.commit_subtask.return_value.update({
            "distillation_candidates": candidates,
            "memory_write_status": "pending",
            "pending_memory_amendments": pending_amendments,
            "memory_amendment_status": "pending",
        })
        snapshot = StateSnapshot(output_dir=str(tmp_path))

        async def finalize(task, experience, verdict, assets_in_play=None):
            record = experience.subtask_records[0]
            assert record["distillation_candidates"] == candidates
            assert record["memory_write_status"] == "pending"
            assert record["pending_memory_amendments"] == pending_amendments
            assert record["memory_amendment_status"] == "pending"
            assert record["distilled_lessons"] == []
            assert record["executed_retirements"] == []
            before = snapshot.generate()
            assert before["distilled"]["memories"] == []
            assert before["subtasks_meta"][0].get("distilled_lessons", []) == []
            assert before["subtasks_meta"][0]["executed_retirements"] == []
            record["distilled_lessons"] = written
            record["memory_write_status"] = "committed"
            record["executed_retirements"] = list(executed)
            record["memory_amendment_status"] = "committed"
            experience.executed_retirements.extend(executed)
            return experience

        mock_manager.commit.side_effect = finalize
        loop = Worker(
            planner=mock_planner, executor=mock_executor, judge=mock_judge,
            manager=mock_manager, snapshot=snapshot,
        )
        experience = await loop.run(Task(query="Synthetic task", ground_truth="42"))

        mock_manager.commit.assert_awaited_once()
        record = experience.subtask_records[0]
        assert record["distillation_candidates"] == candidates
        assert record["distilled_lessons"] == written
        assert record["executed_retirements"] == executed
        assert experience.executed_retirements == executed
        state = json.loads((tmp_path / "ouroboros_state.json").read_text())
        assert state["subtasks_meta"][0]["distilled_lessons"] == written
        assert state["subtasks_meta"][0]["executed_retirements"] == executed
        assert state["retirements"] == executed
        assert state["distilled"]["memories"] == [{
            "content": "Final synthetic lesson", "type": "6.1 strategic",
        }]
        assert state["task_history"][-1]["distilled_counts"]["memories"] == 1

    async def test_discarded_pending_memory_is_not_reported_as_produced(
        self, tmp_path, mock_planner, mock_executor, mock_judge, mock_manager,
    ):
        """A candidate retained for auditing must never count as a successful write."""
        from ouroboros.observe.state_snapshot import StateSnapshot

        candidates = [{"type": "strategic", "content": "Discarded synthetic lesson"}]
        mock_manager.commit_subtask.return_value.update({
            "distillation_candidates": candidates,
            "memory_write_status": "pending",
        })

        async def discard(task, experience, verdict, assets_in_play=None):
            record = experience.subtask_records[0]
            assert record["distillation_candidates"] == candidates
            assert record["memory_write_status"] == "pending"
            record["memory_write_status"] = "discarded_after_review"
            return experience

        mock_manager.commit.side_effect = discard
        loop = Worker(
            planner=mock_planner, executor=mock_executor, judge=mock_judge,
            manager=mock_manager, snapshot=StateSnapshot(output_dir=str(tmp_path)),
        )
        experience = await loop.run(Task(query="Synthetic task", ground_truth="42"))

        record = experience.subtask_records[0]
        assert record["distillation_candidates"] == candidates
        assert record["memory_write_status"] == "discarded_after_review"
        assert record["distilled_lessons"] == []
        state = json.loads((tmp_path / "ouroboros_state.json").read_text())
        assert state["subtasks_meta"][0].get("distilled_lessons", []) == []
        assert state["distilled"]["memories"] == []
        assert state["task_history"][-1]["distilled_counts"]["memories"] == 0

    async def test_replan_on_failure(self, mock_planner, mock_executor, mock_judge, mock_manager):
        """Test that task-level replan is triggered on a non-success grade."""
        mock_judge.grade_task = AsyncMock(return_value=TaskVerdict(
            outcome=TaskOutcome.FAILURE,
            diagnosis="Approach was wrong",
            memory="When the task asks X, first verify Y before concluding.",
        ))
        mock_judge.build_experience = MagicMock(return_value=Experience(
            task_id="test",
            trajectory=[],
            outcome=TaskOutcome.FAILURE,
            token_usage=50,
        ))

        loop = Worker(
            planner=mock_planner,
            executor=mock_executor,
            judge=mock_judge,
            manager=mock_manager,
            max_task_replans=1,
        )

        task = Task(query="Complex task")
        await loop.run(task)

        # Should have attempted the task (replan creates a new Worker internally)
        assert mock_planner.plan_next.call_count >= 1
        # The retry must receive the failure tip as ROUND-1 planning context
        # (prior_failure), so it plans WITH the reason it failed rather than
        # blindly repeating. The retry's first plan_next carries the tip.
        retry_call = mock_planner.plan_next.call_args_list[-1]
        retry_ctx = retry_call.kwargs.get("context")
        assert retry_ctx is not None
        assert "verify Y" in retry_ctx.get("prior_failure", "")

    async def test_retry_keeps_work_dir_when_tool_runner_is_started(
        self, mock_planner, mock_executor, mock_judge, mock_manager, tmp_path, monkeypatch,
    ):
        from ouroboros.core.sandbox import Sandbox
        from ouroboros.evolution.tool_registry import ToolRegistry

        monkeypatch.setattr("ouroboros.core.sandbox._SANDBOX_CACHE_DIR", str(tmp_path / "cache"))
        monkeypatch.setattr(Sandbox, "_ensure_gpu_detection", classmethod(lambda cls: None))
        executor = Executor(registry=ToolRegistry(data_dir=str(tmp_path / "tools")),
                            llm_client=AsyncMock())
        execution_result = mock_executor.execute.return_value

        async def execute(*args, **kwargs):
            executor._synth_runner = MagicMock()
            return execution_result

        executor.execute = AsyncMock(side_effect=execute)
        mock_judge.grade_task.return_value = TaskVerdict(outcome=TaskOutcome.FAILURE, diagnosis="retry")
        loop = Worker(planner=mock_planner, executor=executor, judge=mock_judge,
                      manager=mock_manager, max_task_replans=1)
        await loop.run(Task(query="solve"))
        assert executor.execute.await_count == 2
        assert executor._work_dir == loop._work_dir

    async def test_a_better_scoring_retry_is_adopted_even_without_success(
        self, mock_planner, mock_executor, mock_judge, mock_manager
    ):
        """A retry that RAISED the objective score must be the reported result.

        The old code returned the retry only on outcome==SUCCESS, so a chain that
        improved 0.0 -> 0.5 without reaching 1.0 reported attempt 1 and threw the
        better attempt away. Measured on the 87-task skills run: 46 of 46 failed
        chains reported attempt 1's trajectory byte-for-byte.
        """
        scores = iter([
            {"status": "scored", "normalized": 0.0, "score": 0.0},
            {"status": "scored", "normalized": 0.5, "score": 0.5},
        ])
        made: list[Experience] = []

        def _build(*_a, **_k):
            exp = Experience(
                task_id="test", trajectory=[],
                outcome=TaskOutcome.FAILURE, token_usage=50,
            )
            exp.verifier_score = next(scores)
            made.append(exp)
            return exp

        mock_judge.grade_task = AsyncMock(return_value=TaskVerdict(
            outcome=TaskOutcome.FAILURE, diagnosis="not solved", memory="tip",
        ))
        mock_judge.build_experience = MagicMock(side_effect=_build)

        loop = Worker(
            planner=mock_planner, executor=mock_executor, judge=mock_judge,
            manager=mock_manager, max_task_replans=1,
        )
        result = await loop.run(Task(query="Improvable task"))

        assert len(made) == 2, "expected one attempt plus one retry"
        assert result is made[1], (
            "the retry scored 0.5 against attempt 1's 0.0, so it must be the "
            "reported result; returning attempt 1 discards paid-for work"
        )
        assert result.verifier_score["normalized"] == 0.5
        # pass@1 still belongs to the FIRST attempt.
        assert result.first_attempt_outcome == TaskOutcome.FAILURE.value
        assert result.attempts == 2

    async def test_check_fraction_breaks_the_tie_a_binary_reward_cannot(
        self, mock_planner, mock_executor, mock_judge, mock_manager
    ):
        """On a binary-reward benchmark the score ties, so checks must decide.

        Measured on the skills run: across all 39 failed replan chains with two
        recorded attempts, the normalized score tied 39/39 (79 of 87 verifiers
        write a literal 1 or 0). Comparing on score alone is correct but inert
        there, and still reports attempt 1.
        """
        records = iter([
            {"status": "scored", "normalized": 0.0, "score": 0.0,
             "checks_passed": 1, "checks_total": 4},
            {"status": "scored", "normalized": 0.0, "score": 0.0,
             "checks_passed": 3, "checks_total": 4},
        ])
        made: list[Experience] = []

        def _build(*_a, **_k):
            exp = Experience(task_id="test", trajectory=[],
                             outcome=TaskOutcome.FAILURE, token_usage=50)
            exp.verifier_score = next(records)
            made.append(exp)
            return exp

        mock_judge.grade_task = AsyncMock(return_value=TaskVerdict(
            outcome=TaskOutcome.FAILURE, diagnosis="not solved", memory="tip",
        ))
        mock_judge.build_experience = MagicMock(side_effect=_build)

        loop = Worker(
            planner=mock_planner, executor=mock_executor, judge=mock_judge,
            manager=mock_manager, max_task_replans=1,
        )
        result = await loop.run(Task(query="Binary-reward task"))
        assert result is made[1], "3/4 verifiable checks beats 1/4 at the same 0.0 score"

    async def test_a_regressing_retry_is_not_adopted(
        self, mock_planner, mock_executor, mock_judge, mock_manager
    ):
        """"Latest wins" would report the WORSE attempt.

        Real case: reserves-at-risk-calc went 3/5 -> 1/5 on its retry.
        """
        records = iter([
            {"status": "scored", "normalized": 0.0, "score": 0.0,
             "checks_passed": 3, "checks_total": 5},
            {"status": "scored", "normalized": 0.0, "score": 0.0,
             "checks_passed": 1, "checks_total": 5},
        ])
        made: list[Experience] = []

        def _build(*_a, **_k):
            exp = Experience(task_id="test", trajectory=[],
                             outcome=TaskOutcome.FAILURE, token_usage=50)
            exp.verifier_score = next(records)
            made.append(exp)
            return exp

        mock_judge.grade_task = AsyncMock(return_value=TaskVerdict(
            outcome=TaskOutcome.FAILURE, diagnosis="not solved", memory="tip",
        ))
        mock_judge.build_experience = MagicMock(side_effect=_build)

        loop = Worker(
            planner=mock_planner, executor=mock_executor, judge=mock_judge,
            manager=mock_manager, max_task_replans=1,
        )
        result = await loop.run(Task(query="Regressing task"))
        assert result is made[0], "a retry that passed FEWER checks must not be adopted"

    async def test_deepest_attempt_of_a_chain_is_persisted(
        self, mock_planner, mock_executor, mock_judge, mock_manager
    ):
        """Every attempt must reach the sink, including the last one.

        The sink fires before a replan, so the final link (max_task_replans == 0)
        never saw it. Measured: 50 items reported attempts=3 while the directory
        held ZERO attempt3 files, i.e. the deepest attempt existed only inside the
        aggregate token totals and could not be inspected at all.
        """
        made: list[Experience] = []

        def _build(*_a, **_k):
            exp = Experience(task_id="test", trajectory=[],
                             outcome=TaskOutcome.FAILURE, token_usage=50)
            exp.verifier_score = {"status": "scored", "normalized": 0.0,
                                  "score": 0.0, "checks_passed": 1,
                                  "checks_total": 4}
            made.append(exp)
            return exp

        mock_judge.grade_task = AsyncMock(return_value=TaskVerdict(
            outcome=TaskOutcome.FAILURE, diagnosis="not solved", memory="tip",
        ))
        mock_judge.build_experience = MagicMock(side_effect=_build)

        saved: list[Experience] = []
        loop = Worker(
            planner=mock_planner, executor=mock_executor, judge=mock_judge,
            manager=mock_manager, max_task_replans=2,
        )
        loop.on_attempt_complete = lambda _t, e: saved.append(e)

        await loop.run(Task(query="Three-attempt chain"))

        assert len(made) == 3, "expected attempt 1 plus two retries"
        assert len(saved) == 3, (
            f"all 3 attempts must be persisted, got {len(saved)}; the deepest "
            f"attempt was the one previously dropped"
        )
        assert saved[-1] is made[-1], "the last saved attempt must be the deepest one"

    async def test_replan_retry_resets_the_task_workspace_after_sinking(
        self, mock_planner, mock_executor, mock_judge, mock_manager
    ):
        """A retry must start from a clean environment, and only after the sink.

        Measured on SkillFlow PPT: attempt 2 found attempt 1's output file still
        present, concluded the task was already done, and submitted the artifact
        that had just scored zero — burning the retry. Order matters as much as
        the call: the sink persists the attempt FROM that workspace, so resetting
        first would delete what it is about to record.
        """
        order: list[str] = []
        mock_executor.reset_task_workspaces = AsyncMock(
            side_effect=lambda: order.append("reset")
        )
        mock_judge.grade_task = AsyncMock(return_value=TaskVerdict(
            outcome=TaskOutcome.FAILURE, diagnosis="not solved", memory="tip",
        ))
        mock_judge.build_experience = MagicMock(side_effect=lambda *_a, **_k: Experience(
            task_id="test", trajectory=[],
            outcome=TaskOutcome.FAILURE, token_usage=50,
        ))

        loop = Worker(
            planner=mock_planner, executor=mock_executor, judge=mock_judge,
            manager=mock_manager, max_task_replans=1,
        )
        loop.on_attempt_complete = lambda _t, _e: order.append("sink")
        await loop.run(Task(query="Retry must not inherit the failed workspace"))

        assert "reset" in order, (
            "a replan retry must reset the task workspace; without it the retry "
            "inherits the failed attempt's output file"
        )
        assert order.index("sink") < order.index("reset"), (
            f"the sink must persist the attempt before its workspace is reset; "
            f"got {order}"
        )

    async def test_a_solved_task_never_resets_its_workspace(
        self, mock_planner, mock_executor, mock_judge, mock_manager
    ):
        """No replan, no reset: that workspace may BE the graded submission."""
        mock_executor.reset_task_workspaces = AsyncMock()
        loop = Worker(
            planner=mock_planner, executor=mock_executor, judge=mock_judge,
            manager=mock_manager, max_task_replans=1,
        )
        await loop.run(Task(query="Solved first try"))
        mock_executor.reset_task_workspaces.assert_not_awaited()

    async def test_first_attempt_of_a_one_shot_task_is_not_double_saved(
        self, mock_planner, mock_executor, mock_judge, mock_manager
    ):
        """A task that never replans must not self-persist.

        run_eval already writes it under its own name; sinking it too would
        duplicate every trajectory on disk as `.attempt1.json`.
        """
        saved: list[Experience] = []
        loop = Worker(
            planner=mock_planner, executor=mock_executor, judge=mock_judge,
            manager=mock_manager, max_task_replans=0,
        )
        loop.on_attempt_complete = lambda _t, e: saved.append(e)
        await loop.run(Task(query="One-shot success"))
        assert saved == [], "a non-retry attempt must not be sunk"

    async def test_equal_scoring_retry_does_not_replace_the_first_attempt(
        self, mock_planner, mock_executor, mock_judge, mock_manager
    ):
        """No improvement => keep the earlier attempt.

        Strictly-better only, so a retry that changed nothing cannot overwrite the
        record (which would also move pass@1's provenance for free).
        """
        made: list[Experience] = []

        def _build(*_a, **_k):
            exp = Experience(
                task_id="test", trajectory=[],
                outcome=TaskOutcome.FAILURE, token_usage=50,
            )
            exp.verifier_score = {"status": "scored", "normalized": 0.0, "score": 0.0}
            made.append(exp)
            return exp

        mock_judge.grade_task = AsyncMock(return_value=TaskVerdict(
            outcome=TaskOutcome.FAILURE, diagnosis="not solved", memory="tip",
        ))
        mock_judge.build_experience = MagicMock(side_effect=_build)

        loop = Worker(
            planner=mock_planner, executor=mock_executor, judge=mock_judge,
            manager=mock_manager, max_task_replans=1,
        )
        result = await loop.run(Task(query="Unimprovable task"))

        assert len(made) == 2
        assert result is made[0], "an equal-scoring retry must not replace attempt 1"

    async def test_unscored_retry_never_outranks_a_measured_attempt(
        self, mock_planner, mock_executor, mock_judge, mock_manager
    ):
        """An UNJUDGEABLE retry must not replace an attempt with a real 0.0.

        "Not gradeable" is not "wrong": promoting it would swap a measured record
        for an unmeasured one and lose the only anchor the run has.
        """
        records = iter([
            {"status": "scored", "normalized": 0.0, "score": 0.0},
            {"status": "unjudgeable", "normalized": None, "score": None},
        ])
        made: list[Experience] = []

        def _build(*_a, **_k):
            exp = Experience(
                task_id="test", trajectory=[],
                outcome=TaskOutcome.FAILURE, token_usage=50,
            )
            exp.verifier_score = next(records)
            made.append(exp)
            return exp

        mock_judge.grade_task = AsyncMock(return_value=TaskVerdict(
            outcome=TaskOutcome.FAILURE, diagnosis="not solved", memory="tip",
        ))
        mock_judge.build_experience = MagicMock(side_effect=_build)

        loop = Worker(
            planner=mock_planner, executor=mock_executor, judge=mock_judge,
            manager=mock_manager, max_task_replans=1,
        )
        result = await loop.run(Task(query="Task whose retry cannot be graded"))
        assert result is made[0]

    async def test_partial_retry_is_adopted_when_no_verifier_scores_exist(
        self, mock_planner, mock_executor, mock_judge, mock_manager
    ):
        """With no objective score, outcome rank still orders the attempts."""
        outcomes = iter([TaskOutcome.FAILURE, TaskOutcome.PARTIAL])
        made: list[Experience] = []

        def _build(*_a, **_k):
            exp = Experience(
                task_id="test", trajectory=[],
                outcome=next(outcomes), token_usage=50,
            )
            made.append(exp)
            return exp

        mock_judge.grade_task = AsyncMock(return_value=TaskVerdict(
            outcome=TaskOutcome.FAILURE, diagnosis="not solved", memory="tip",
        ))
        mock_judge.build_experience = MagicMock(side_effect=_build)

        loop = Worker(
            planner=mock_planner, executor=mock_executor, judge=mock_judge,
            manager=mock_manager, max_task_replans=1,
        )
        result = await loop.run(Task(query="Partially solvable task"))
        assert len(made) == 2
        assert result is made[1], "PARTIAL outranks FAILURE when neither is scored"

    async def test_no_replan_when_disabled(self, mock_planner, mock_executor, mock_judge, mock_manager):
        """Test that replan is skipped when max_task_replans=0."""
        mock_judge.grade_task = AsyncMock(return_value=TaskVerdict(
            outcome=TaskOutcome.FAILURE,
            diagnosis="Failed",
            memory="A reusable tip.",
        ))
        mock_judge.build_experience = MagicMock(return_value=Experience(
            task_id="test",
            trajectory=[],
            outcome=TaskOutcome.FAILURE,
            token_usage=50,
        ))

        loop = Worker(
            planner=mock_planner,
            executor=mock_executor,
            judge=mock_judge,
            manager=mock_manager,
            max_task_replans=0,
        )

        task = Task(query="Will fail")
        await loop.run(task)

        # Only one plan attempt (single final layer, no task-level replan)
        assert mock_planner.plan_next.call_count == 1

    async def test_multiple_subtasks(self, mock_executor, mock_judge, mock_manager):
        """Test execution of multiple sub-tasks in one final (parallel) layer."""
        planner = AsyncMock(spec=Planner)
        planner.plan_next = AsyncMock(return_value=([
            SubTask(description="Step 1: gather data"),
            SubTask(description="Step 2: process data"),
            SubTask(description="Step 3: output result"),
        ], True))
        planner.last_keywords = []
        planner.last_task_tags = {}
        planner.last_sops = []

        # Hermetic: inject a mock LLM so the aggregation step (3 subtasks ->
        # _aggregate_results) does not hit a real API.
        agg_llm = AsyncMock(spec=LLMClient)
        agg_llm.chat = AsyncMock(return_value=LLMResponse(content="aggregated answer"))

        loop = Worker(
            llm_client=agg_llm,
            planner=planner,
            executor=mock_executor,
            judge=mock_judge,
            manager=mock_manager,
        )

        task = Task(query="Multi-step task")
        await loop.run(task)

        # Executor should be called once per subtask
        assert mock_executor.execute.call_count == 3
class TestSubtaskHandoff:
    """The Judge's per-subtask handoff feeds the NEXT subtask's context,
    replacing the brittle 'last observation only' handoff."""

    async def test_handoff_propagates_to_next_subtask(self, mock_judge, mock_manager):
        """A non-empty handoff from layer 1 appears in layer 2's context."""
        planner = AsyncMock(spec=Planner)
        # Rolling: layer 1 (transcribe), then layer 2 (verify) which is final.
        planner.plan_next = AsyncMock(side_effect=[
            ([SubTask(description="Step 1: transcribe")], False),
            ([SubTask(description="Step 2: verify claims")], True),
        ])
        planner.last_keywords = []
        planner.last_task_tags = {}
        planner.last_sops = []

        # Executor returns a half-finished last observation (the kind of value
        # the OLD handoff would have leaked downstream).
        executor = AsyncMock(spec=Executor)
        _pin_executor_seams(executor)
        executor.execute = AsyncMock(return_value=([
            AgentStep(step_type=StepType.OBSERVATION, content="Successfully installed easyocr"),
        ], {"start_input": {}, "turns": []}))

        # The Judge curates a substantive handoff instead.
        handoff = "Transcript at /tmp/x/transcript.txt; claim: died 2022-02-25; ffmpeg via imageio symlink."
        mock_judge.inspect_subtask = AsyncMock(return_value=SubtaskVerdict(
            subtask_outcome=TaskOutcome.SUCCESS,
            diagnosis="transcribed",
            handoff=handoff,
        ))

        agg_llm = AsyncMock(spec=LLMClient)
        agg_llm.chat = AsyncMock(return_value=LLMResponse(content="final"))

        loop = Worker(
            llm_client=agg_llm,
            planner=planner,
            executor=executor,
            judge=mock_judge,
            manager=mock_manager,
        )

        await loop.run(Task(query="multi-step"))

        # Second execute call must have received the handoff in its context,
        # NOT the raw "Successfully installed easyocr" last observation.
        assert executor.execute.call_count == 2
        _, second_kwargs = executor.execute.call_args_list[1]
        ctx = second_kwargs.get("context", "")
        assert handoff in ctx
        assert "Successfully installed easyocr" not in ctx

    async def test_handoff_falls_back_to_last_observation(self, mock_judge, mock_manager):
        """When the Judge yields no handoff, the downstream context falls back
        to the last observation (prior contract preserved)."""
        planner = AsyncMock(spec=Planner)
        planner.plan_next = AsyncMock(side_effect=[
            ([SubTask(description="Step 1")], False),
            ([SubTask(description="Step 2")], True),
        ])
        planner.last_keywords = []
        planner.last_task_tags = {}
        planner.last_sops = []

        executor = AsyncMock(spec=Executor)
        _pin_executor_seams(executor)
        executor.execute = AsyncMock(return_value=([
            AgentStep(step_type=StepType.OBSERVATION, content="raw last observation"),
        ], {"start_input": {}, "turns": []}))

        # Empty handoff -> worker must fall back to subtask_answer.
        mock_judge.inspect_subtask = AsyncMock(return_value=SubtaskVerdict(
            subtask_outcome=TaskOutcome.SUCCESS,
            diagnosis="d",
            handoff="",
        ))

        agg_llm = AsyncMock(spec=LLMClient)
        agg_llm.chat = AsyncMock(return_value=LLMResponse(content="final"))

        loop = Worker(
            llm_client=agg_llm,
            planner=planner,
            executor=executor,
            judge=mock_judge,
            manager=mock_manager,
        )

        await loop.run(Task(query="multi-step"))

        _, second_kwargs = executor.execute.call_args_list[1]
        ctx = second_kwargs.get("context", "")
        assert "raw last observation" in ctx

    def test_handoff_protection_is_bounded_and_traceable(self):
        text = "conclusion\n" + ("sensitive detail " * 600) + "\nunresolved issue"
        protected = Worker._protect_handoff(text)
        assert len(protected) <= 4096
        assert protected.startswith("conclusion")
        assert "unresolved issue" in protected
        assert "original_chars=" in protected
        assert "sha256=" in protected

    def test_handoff_legacy_switch_restores_full_text(self):
        text = "x" * 5000
        with patch("ouroboros.runtime.worker.get_settings") as settings:
            settings.return_value.runtime.protect_handoff = False
            settings.return_value.runtime.handoff_max_chars = 4096
            assert Worker._protect_handoff(text) == text


class TestTaskContextCompaction:
    def test_model_view_drops_duplicate_audit_and_bounds_path_list(self):
        planner = Planner(llm_client=AsyncMock())
        task = Task(
            query="Analyze the supplied transcript.",
            context={
                "item_id": "audit-123",
                "duplicate": "Analyze the supplied transcript.",
                "frames": [f"/frames/{i}.jpg" for i in range(8)],
                "transcript": "material evidence",
            },
        )
        with patch("ouroboros.runtime.worker.get_settings") as settings:
            settings.return_value.runtime.compact_task_context = True
            rendered = planner._render_task_content(task)
        assert "audit-123" not in rendered
        assert "duplicate" not in rendered
        assert "material evidence" in rendered
        assert "/frames/0.jpg" in rendered
        assert "/frames/3.jpg" not in rendered
        assert "+5 more" in rendered

    def test_context_legacy_switch_restores_audit_fields(self):
        planner = Planner(llm_client=AsyncMock())
        task = Task(query="q", context={"item_id": "audit-123", "payload": "x"})
        with patch("ouroboros.runtime.worker.get_settings") as settings:
            settings.return_value.runtime.compact_task_context = False
            rendered = planner._render_task_content(task)
        assert "item_id: audit-123" in rendered
class TestExecutorSearchMemory:
    """The search_memory builtin lets the Worker pull its own past lessons."""

    async def test_search_memory_routes_to_callback(self):
        """A search_memory tool call routes to the callback and injects the result."""
        # LLM: turn 1 calls search_memory, turn 2 concludes.
        llm = AsyncMock()
        llm.chat = AsyncMock(side_effect=[
            LLMResponse(content="", tool_calls=[{
                "id": "c1", "type": "function",
                "function": {"name": "search_memory", "arguments": {
                    "query": "ffmpeg not found", "keywords": ["ffmpeg"],
                }},
            }]),
            LLMResponse(content="done", tool_calls=[]),
        ])

        executor = Executor(llm_client=llm)
        search_calls = []

        async def fake_search(query, keywords):
            search_calls.append((query, list(keywords)))
            return "- Install imageio-ffmpeg and use get_ffmpeg_exe()."

        steps, _raw_io = await executor.execute(
            query="transcribe", available_tools=["search_memory"],
            search_memory=fake_search,
        )

        # The callback was invoked with the agent's query + keywords.
        assert len(search_calls) == 1
        assert search_calls[0][0] == "ffmpeg not found"
        assert "ffmpeg" in search_calls[0][1]
        # The lessons surface as a tool observation step.
        assert any(
            s.step_type == StepType.OBSERVATION and "imageio-ffmpeg" in (s.content or "")
            for s in steps
        )

    async def test_search_memory_benign_without_callback(self):
        """No callback wired => search_memory degrades to a benign message."""
        llm = AsyncMock()
        llm.chat = AsyncMock(side_effect=[
            LLMResponse(content="", tool_calls=[{
                "id": "c1", "type": "function",
                "function": {"name": "search_memory", "arguments": {"query": "x"}},
            }]),
            LLMResponse(content="done", tool_calls=[]),
        ])
        executor = Executor(llm_client=llm)

        # No search_memory callback passed -> tool returns a benign result, no raise.
        steps, _raw_io = await executor.execute(
            query="x", available_tools=["search_memory"],
        )
        assert any(s.step_type == StepType.OBSERVATION for s in steps)

    async def test_tool_result_reuse_observation_tracks_later_reference(self):
        llm = AsyncMock()
        llm.chat = AsyncMock(side_effect=[
            LLMResponse(content="", tool_calls=[{
                "id": "c1", "type": "function",
                "function": {"name": "search_memory", "arguments": {"query": "x"}},
            }]),
            LLMResponse(content="Use /tmp/artifact-123 in the final answer."),
        ])
        executor = Executor(llm_client=llm)

        async def fake_search(query, keywords):
            return "saved path: /tmp/artifact-123"

        _, raw_io = await executor.execute(
            query="x", available_tools=["search_memory"], search_memory=fake_search
        )
        observation = raw_io["tool_result_observations"][0]
        assert observation["repeat_sends"] == 1
        assert observation["later_reference_count"] == 1
        assert "_reference_candidates" not in observation

    async def test_tool_result_reuse_legacy_switch_disables_observation(self):
        llm = AsyncMock()
        llm.chat = AsyncMock(return_value=LLMResponse(content="done"))
        settings_obj = get_settings()
        old = settings_obj.worker.executor.observe_tool_result_reuse
        settings_obj.worker.executor.observe_tool_result_reuse = False
        try:
            executor = Executor(llm_client=llm)
        finally:
            settings_obj.worker.executor.observe_tool_result_reuse = old
        _, raw_io = await executor.execute(query="x", available_tools=[])
        assert "tool_result_observations" not in raw_io


class TestIndependentRetry:
    """`_run_independent_retry_failed_once` must isolate the legs from each other.

    Judge inspection and lesson distillation run together here. The retry block
    had no fallback `except`, so a leg failing TWICE propagated out of the
    helper and the caller's broad handler discarded the OTHER leg's successful
    result as well — a healthy Judge verdict (handoff, diagnosis,
    asset_verdicts) was dropped because distillation happened to fail.
    """

    async def test_second_failure_is_returned_as_a_value(self):
        from ouroboros.runtime.worker import _run_independent_retry_failed_once

        judge_calls = {"n": 0}
        distill_calls = {"n": 0}

        async def judge_leg():
            judge_calls["n"] += 1
            return {"verdict": "intact"}

        async def distill_leg():
            distill_calls["n"] += 1
            raise RuntimeError(f"distill failed #{distill_calls['n']}")

        verdict, lessons = await _run_independent_retry_failed_once(
            judge_leg, distill_leg
        )
        # The healthy leg survives its sibling's total failure.
        assert verdict == {"verdict": "intact"}
        assert judge_calls["n"] == 1, "the successful leg must not be re-run"
        # The failed leg comes back as a value the caller can degrade on.
        assert isinstance(lessons, BaseException)
        assert distill_calls["n"] == 2, "the failed leg gets exactly one retry"

    async def test_retry_that_succeeds_replaces_the_failure(self):
        from ouroboros.runtime.worker import _run_independent_retry_failed_once

        attempts = {"n": 0}

        async def flaky():
            attempts["n"] += 1
            if attempts["n"] == 1:
                raise RuntimeError("transient")
            return "recovered"

        async def stable():
            return "ok"

        first, second = await _run_independent_retry_failed_once(flaky, stable)
        assert first == "recovered"
        assert second == "ok"

    async def test_cancellation_still_propagates(self):
        import asyncio as _asyncio

        from ouroboros.runtime.worker import _run_independent_retry_failed_once

        async def cancelled():
            raise _asyncio.CancelledError()

        async def stable():
            return "ok"

        with pytest.raises(_asyncio.CancelledError):
            await _run_independent_retry_failed_once(cancelled, stable)

    async def test_cancellation_during_retry_propagates(self):
        import asyncio as _asyncio

        from ouroboros.runtime.worker import _run_independent_retry_failed_once

        attempts = {"n": 0}

        async def fails_then_cancels():
            attempts["n"] += 1
            if attempts["n"] == 1:
                raise RuntimeError("transient")
            raise _asyncio.CancelledError()

        async def stable():
            return "ok"

        with pytest.raises(_asyncio.CancelledError):
            await _run_independent_retry_failed_once(fails_then_cancels, stable)


class TestExecutorThoughtRecording:
    """Reasoning text accompanying a tool call is recorded EVERY turn.

    The trajectory is the only input Judge and distillation receive, so text the
    model emits alongside a tool call has to land in `steps` on every turn. The
    guard used a cross-turn counter (`tool_call_count == 0`), so only the very
    first tool call of the whole subtask ever recorded its reasoning.
    """

    async def test_thought_recorded_on_every_turn_not_just_the_first(self):
        def _call(cid):
            return {"id": cid, "type": "function",
                    "function": {"name": "search_memory", "arguments": {"query": cid}}}

        llm = AsyncMock()
        llm.chat = AsyncMock(side_effect=[
            LLMResponse(content="reasoning turn one", tool_calls=[_call("c1")]),
            LLMResponse(content="reasoning turn two", tool_calls=[_call("c2")]),
            LLMResponse(content="reasoning turn three", tool_calls=[_call("c3")]),
            LLMResponse(content="final answer", finish_reason="stop"),
        ])
        executor = Executor(llm_client=llm)

        async def search(query, keywords):
            return f"observed {query}"

        steps, _raw = await executor.execute(
            "q", available_tools=["search_memory"], search_memory=search
        )
        thoughts = [s.content for s in steps if s.step_type == StepType.THOUGHT]
        assert "reasoning turn one" in thoughts
        assert "reasoning turn two" in thoughts, "later turns' reasoning was dropped"
        assert "reasoning turn three" in thoughts

    async def test_thought_recorded_once_per_turn_not_once_per_tool_call(self):
        """A turn with several tool calls records its shared reasoning ONCE."""
        llm = AsyncMock()
        llm.chat = AsyncMock(side_effect=[
            LLMResponse(content="shared reasoning", tool_calls=[
                {"id": "c1", "type": "function",
                 "function": {"name": "search_memory", "arguments": {"query": "a"}}},
                {"id": "c2", "type": "function",
                 "function": {"name": "search_memory", "arguments": {"query": "b"}}},
            ]),
            LLMResponse(content="final answer", finish_reason="stop"),
        ])
        executor = Executor(llm_client=llm)

        async def search(query, keywords):
            return f"observed {query}"

        steps, _raw = await executor.execute(
            "q", available_tools=["search_memory"], search_memory=search
        )
        thoughts = [s.content for s in steps if s.step_type == StepType.THOUGHT]
        assert thoughts.count("shared reasoning") == 1


class TestExecutorTruncationRecovery:
    async def test_truncation_recovers_once_without_repeating_tool(self):
        llm = AsyncMock()
        repeated = {
            "id": "c2", "type": "function",
            "function": {"name": "search_memory", "arguments": {"query": "x"}},
        }
        llm.chat = AsyncMock(side_effect=[
            LLMResponse(content="", tool_calls=[{
                "id": "c1", "type": "function",
                "function": {"name": "search_memory", "arguments": {"query": "x"}},
            }]),
            LLMResponse(content="discard me" * 100, finish_reason="length"),
            LLMResponse(content="", tool_calls=[repeated]),
            LLMResponse(content="concise final", finish_reason="stop"),
        ])
        executor = Executor(llm_client=llm)
        calls = []

        async def search(query, keywords):
            calls.append(query)
            return "fact at /tmp/fact.txt"

        steps, raw = await executor.execute(
            "q", available_tools=["search_memory"], search_memory=search
        )
        assert calls == ["x"]
        assert raw["truncation_recovery_attempted"] is True
        assert "discard me" not in json.dumps(raw)
        assert any(s.content == "concise final" for s in steps)
        assert "max_tokens" not in llm.chat.await_args_list[1].kwargs
        # The compact budget applies to the ONE recovery turn...
        assert llm.chat.await_args_list[2].kwargs["max_tokens"] == 4096
        # ...and is released afterwards. It used to latch on for the rest of the
        # subtask, permanently capping the model and replaying cached tool
        # results (see test_truncation_recovery_does_not_latch_on).
        assert "max_tokens" not in llm.chat.await_args_list[3].kwargs

    async def test_truncation_recovery_does_not_latch_on(self):
        """Recovery is one turn, not a permanent degraded mode.

        ``recovery_active`` had no reset point, so after a single truncation
        every later turn stayed pinned to the small max_tokens budget AND kept
        reusing cached tool results — the model could never observe new
        environment state again.
        """
        def _call(cid, query):
            return {"id": cid, "type": "function",
                    "function": {"name": "search_memory",
                                 "arguments": {"query": query}}}

        llm = AsyncMock()
        llm.chat = AsyncMock(side_effect=[
            LLMResponse(content="", tool_calls=[_call("c1", "x")]),   # 0 normal
            LLMResponse(content="truncated" * 50, finish_reason="length"),  # 1
            LLMResponse(content="", tool_calls=[_call("c2", "x")]),   # 2 recovery
            LLMResponse(content="", tool_calls=[_call("c3", "x")]),   # 3 post
            LLMResponse(content="final", finish_reason="stop"),       # 4
        ])
        executor = Executor(llm_client=llm)
        calls: list[str] = []

        async def search(query, keywords):
            calls.append(query)
            return f"result #{len(calls)}"

        steps, raw = await executor.execute(
            "q", available_tools=["search_memory"], search_memory=search
        )

        # Budget: capped on the recovery turn only.
        assert "max_tokens" not in llm.chat.await_args_list[0].kwargs
        assert llm.chat.await_args_list[2].kwargs["max_tokens"] == 4096
        assert "max_tokens" not in llm.chat.await_args_list[3].kwargs
        assert "max_tokens" not in llm.chat.await_args_list[4].kwargs
        # Cache reuse: suppressed on the recovery turn (turn 2 replays turn 0's
        # result), then the tool really runs again on turn 3.
        assert calls == ["x", "x"]
        assert any(
            s.step_type == StepType.OBSERVATION and "result #2" in (s.content or "")
            for s in steps
        ), "post-recovery turn was still served a stale cached tool result"
        assert raw["truncation_recovery_attempted"] is True

    async def test_second_truncation_fails_without_leaking_body(self):
        llm = AsyncMock()
        llm.chat = AsyncMock(side_effect=[
            LLMResponse(content="first secret", finish_reason="length"),
            LLMResponse(content="second secret", finish_reason="length"),
        ])
        executor = Executor(llm_client=llm)
        steps, raw = await executor.execute("q", available_tools=[])
        assert llm.chat.await_count == 2
        assert "max_tokens" not in llm.chat.await_args_list[0].kwargs
        assert llm.chat.await_args_list[1].kwargs["max_tokens"] == 4096
        assert raw["truncation_recovery_failed"] is True
        rendered = json.dumps(raw) + " ".join(s.content for s in steps)
        assert "first secret" not in rendered
        assert "second secret" not in rendered


class _BouncingExecutor(Executor):
    """A stand-in for a patch's Executor subclass (domain-free vocabulary).

    Exercises the seam with no reference to any real domain: a terminal answer
    must carry MARKER, or it is bounced with this subclass's own wording.
    """

    def terminal_instruction(self) -> str:
        return "Put MARKER in your final answer."

    def final_answer_retries(self) -> int:
        return 1

    def reject_final_answer(self, answer: str) -> str:
        return "" if "MARKER" in (answer or "") else "Redo it — MARKER missing."


class TestExecutorTerminalHooks:
    """The ``patch.executor_class`` seam: terminal instruction + answer bounce.

    The core Executor's hooks are inert ("" / 0), so a dataset with no patch
    subclass runs the loop exactly as before. A subclass supplies both the
    delivery form and the rejection wording; the core only calls the hooks.
    """

    async def test_core_executor_states_nothing_and_never_bounces(self):
        """The default hooks are inert: no extra block, no bounce, one turn."""
        llm = AsyncMock()
        llm.chat = AsyncMock(return_value=LLMResponse(content="bare answer"))
        executor = Executor(llm_client=llm)
        assert executor.terminal_instruction() == ""
        assert executor.final_answer_retries() == 0
        assert executor.reject_final_answer("anything") == ""
        steps, raw = await executor.execute(query="decide", is_terminal=True)
        assert llm.chat.await_count == 1
        obs = [s for s in steps if s.step_type == StepType.OBSERVATION]
        assert obs and obs[-1].content == "bare answer"

    async def test_subclass_instruction_is_spliced_only_on_the_terminal_step(self):
        """The block reaches the system prompt for a sink subtask, not before."""
        llm = AsyncMock()
        llm.chat = AsyncMock(return_value=LLMResponse(content="MARKER done"))
        executor = _BouncingExecutor(llm_client=llm)

        _steps, raw = await executor.execute(query="decide", is_terminal=True)
        assert "Put MARKER in your final answer." in raw["start_input"]["system"]

        llm.chat.reset_mock()
        _steps, raw = await executor.execute(query="gather", is_terminal=False)
        assert "MARKER" not in raw["start_input"]["system"]

    async def test_rejected_terminal_answer_is_bounced_then_accepted(self):
        """A bad answer is bounced once with the subclass's wording, then kept."""
        llm = AsyncMock()
        llm.chat = AsyncMock(side_effect=[
            LLMResponse(content="no marker here"),
            LLMResponse(content="MARKER and the rest"),
        ])
        executor = _BouncingExecutor(llm_client=llm)
        steps, _raw = await executor.execute(query="decide", is_terminal=True)

        assert llm.chat.await_count == 2
        bounce = llm.chat.await_args_list[1].kwargs["messages"][-1]
        assert bounce == {"role": "user", "content": "Redo it — MARKER missing."}
        obs = [s for s in steps if s.step_type == StepType.OBSERVATION]
        assert obs and obs[-1].content == "MARKER and the rest"

    async def test_bounce_budget_is_bounded(self):
        """With the budget spent, a still-bad answer is accepted, never looped."""
        llm = AsyncMock()
        llm.chat = AsyncMock(return_value=LLMResponse(content="still no marker"))
        executor = _BouncingExecutor(llm_client=llm)
        steps, _raw = await executor.execute(query="decide", is_terminal=True)

        assert llm.chat.await_count == 2, "one bounce, then accept"
        obs = [s for s in steps if s.step_type == StepType.OBSERVATION]
        assert obs and obs[-1].content == "still no marker"

    async def test_non_terminal_step_is_never_bounced(self):
        """A gathering subtask may end however it likes; the hooks are skipped."""
        llm = AsyncMock()
        llm.chat = AsyncMock(return_value=LLMResponse(content="an evidence note"))
        executor = _BouncingExecutor(llm_client=llm)
        await executor.execute(query="gather facts", is_terminal=False)
        assert llm.chat.await_count == 1

    async def test_worker_builds_the_patch_executor_through_the_seam(self):
        """No patch => core Executor; a registered subclass => that subclass."""
        from ouroboros.core import patch as _patch

        active = _patch.active_patch()
        try:
            _patch.clear()
            assert type(Worker(llm_client=AsyncMock())._executor) is Executor
            _patch.register_addendums(
                "dummy", {}, executor_class=_BouncingExecutor,
            )
            assert type(Worker(llm_client=AsyncMock())._executor) is _BouncingExecutor
        finally:
            _patch.clear()
            if active is not None:
                _patch.register_addendums(
                    active.name, active.addendums,
                    seed_dir=active.seed_dir,
                    memory_tags_path=active.memory_tags_path,
                    executor_class=active.executor_class,
                )

    async def test_exhausted_step_budget_still_yields_a_text_answer(self):
        """A terminal subtask that runs out of steps mid-tool-loop must still answer.

        A model that keeps calling tools until the budget runs out never produces
        a text turn: the loop just ended and the caller fell back to the last
        OBSERVATION -- i.e. a raw tool payload became the final answer. Measured
        on a 10-task lifelong batch: 2 of 10 items ended exactly this way, both
        scored `no-bash-fence`. One extra tool-free turn is spent to get the
        deliverable.
        """
        from ouroboros.core.config import get_settings

        max_steps = get_settings().runtime.max_steps
        tool_turn = LLMResponse(
            content="",
            tool_calls=[{
                "id": "c1", "type": "function",
                "function": {"name": "python_executor",
                             "arguments": '{"code": "print(1)"}'},
            }],
        )
        final = "MARKER and the deliverable"
        llm = AsyncMock()
        # Every in-loop turn calls a tool; the extra turn returns the deliverable.
        llm.chat = AsyncMock(side_effect=[tool_turn] * max_steps + [LLMResponse(content=final)])
        executor = _BouncingExecutor(llm_client=llm)
        steps, raw = await executor.execute(query="do the thing", is_terminal=True)

        assert llm.chat.await_count == max_steps + 1, "no forced final turn was spent"
        obs = [s for s in steps if s.step_type == StepType.OBSERVATION]
        assert obs and "MARKER" in obs[-1].content, (
            "final observation is still a tool payload, not the deliverable"
        )
        assert any(t.get("forced_final") for t in raw["turns"])
        # The subclass's block is restated on the forced turn.
        forced_prompt = llm.chat.await_args_list[-1].kwargs["messages"][-1]["content"]
        assert "Put MARKER in your final answer." in forced_prompt

    async def test_exhausted_budget_is_not_forced_for_non_terminal_steps(self):
        """A mid-plan subtask may legitimately end on a tool result."""
        from ouroboros.core.config import get_settings

        max_steps = get_settings().runtime.max_steps
        tool_turn = LLMResponse(
            content="",
            tool_calls=[{
                "id": "c1", "type": "function",
                "function": {"name": "python_executor",
                             "arguments": '{"code": "print(1)"}'},
            }],
        )
        llm = AsyncMock()
        llm.chat = AsyncMock(side_effect=[tool_turn] * max_steps)
        executor = Executor(llm_client=llm)
        await executor.execute(query="gather", is_terminal=False)
        assert llm.chat.await_count == max_steps, "spent an extra turn on a non-sink step"


class TestExecutorVision:
    """The view_images builtin shows images to the multimodal model directly."""

    async def test_view_images_injects_multimodal_turn(self, tmp_path):
        """view_images result -> a follow-up user turn with image_url block;
        the base64 is stripped from the recorded step (no trajectory bloat)."""
        from PIL import Image

        # Two small real images on disk for the tool to stitch.
        p1 = tmp_path / "f0.jpg"
        p2 = tmp_path / "f1.jpg"
        Image.new("RGB", (32, 32), "red").save(p1)
        Image.new("RGB", (32, 32), "blue").save(p2)

        llm = AsyncMock()
        captured = {}

        async def chat(messages, tools=None, **kw):
            # Turn 1: ask to view images. Turn 2: capture messages then conclude.
            if llm.chat.await_count == 1:
                return LLMResponse(content="", tool_calls=[{
                    "id": "c1", "type": "function",
                    "function": {"name": "view_images",
                                 "arguments": {"paths": [str(p1), str(p2)]}},
                }])
            captured["messages"] = messages
            return LLMResponse(content="I can see two colored squares.", tool_calls=[])

        llm.chat = AsyncMock(side_effect=chat)
        executor = Executor(llm_client=llm)
        executor.set_work_dir(tmp_path)

        steps, _raw_io = await executor.execute(query="look", available_tools=["view_images"])

        # A multimodal user turn with an image_url block was appended.
        msgs = captured["messages"]
        mm = [m for m in msgs if isinstance(m.get("content"), list)]
        assert mm, "expected a multimodal user message"
        blocks = mm[-1]["content"]
        assert any(b.get("type") == "image_url" for b in blocks)
        url = next(b["image_url"]["url"] for b in blocks if b.get("type") == "image_url")
        assert url.startswith("data:image/jpeg;base64,")

        # The recorded action step's tool_result must NOT carry the base64
        # (stripped to keep the persisted trajectory small).
        action_steps = [s for s in steps if s.tool_name == "view_images"]
        assert action_steps
        assert action_steps[0].tool_result.image_data_urls == []

    async def test_view_images_missing_paths_errors(self, tmp_path):
        """All-missing paths -> failure result, no multimodal turn."""
        executor = Executor(llm_client=AsyncMock())
        executor.set_work_dir(tmp_path)
        # Builtin bodies moved behind the BuiltinTools seam; go through the
        # public execute_tool() dispatch rather than a private _exec_* method.
        res = await executor.execute_tool("view_images", {"paths": [str(tmp_path / "nope.jpg")]})
        assert res.success is False
        assert res.image_data_urls == []


class TestAggregateResults:
    """Final-answer aggregation must respect the DAG: the TERMINAL (decision)
    subtask is authoritative and must never be overridden by an upstream
    (supporting) subtask's result. Regression guard for the observed bug where
    an early analysis step's 'Dangerous' label overrode the decision layer's
    'Approve' ruling.
    """

    def _bare_worker(self):
        # Bypass __init__: _aggregate_results only needs _llm (for the
        # multi-terminal LLM path). The single-terminal path is deterministic.
        w = Worker.__new__(Worker)
        agg_llm = AsyncMock(spec=LLMClient)
        agg_llm.chat = AsyncMock(return_value=LLMResponse(content="LLM-SYNTHESIZED"))
        w._llm = agg_llm
        return w, agg_llm

    async def test_single_terminal_is_authoritative_no_llm(self):
        w, agg_llm = self._bare_worker()
        # 0 (analysis) -> 2 (decision); 1 also feeds 2. Sink = index 2.
        results = [
            {"index": 0, "subtask": "analyze", "result": "h0",
             "answer": '{"gt_policy": "Category A"}', "dependencies": []},
            {"index": 1, "subtask": "verify", "result": "h1",
             "answer": "evidence", "dependencies": []},
            {"index": 2, "subtask": "decide", "result": "handoff-approve",
             "answer": '{"gt_policy": "Approve"}', "dependencies": [0, 1]},
        ]
        task = Task(query="classify")
        out = await w._aggregate_results(task, results)
        # Decision layer wins verbatim (full answer incl. JSON), no LLM call.
        assert out == '{"gt_policy": "Approve"}'
        agg_llm.chat.assert_not_awaited()

    async def test_multiple_terminals_use_llm(self):
        w, agg_llm = self._bare_worker()
        # Two independent sinks -> LLM synthesis path.
        results = [
            {"index": 0, "subtask": "a", "result": "r0", "dependencies": []},
            {"index": 1, "subtask": "b", "result": "r1", "dependencies": []},
        ]
        out = await w._aggregate_results(Task(query="q"), results)
        assert out == "LLM-SYNTHESIZED"
        agg_llm.chat.assert_awaited_once()

    async def test_deepest_sink_collapses_shallow_sink_verbatim(self):
        # Two sinks: a SHALLOW analysis sink (index 1, no deps, nobody consumes
        # it) and the DEEP decision sink (index 3, end of 0->2->3 chain). The
        # collapse keeps only the deepest -> single terminal -> verbatim, so the
        # shallow analysis label can't dilute the real decision. Regression guard
        # for the multi-sink over-cut root cause.
        from ouroboros.core.config import get_settings
        cfg = get_settings().worker.aggregator
        orig = cfg.collapse_multi_sink_to_deepest
        cfg.collapse_multi_sink_to_deepest = True
        try:
            w, agg_llm = self._bare_worker()
            results = [
                {"index": 0, "subtask": "gather", "result": "r0",
                 "answer": "e0", "dependencies": []},
                {"index": 1, "subtask": "shallow-analyze", "result": "r1",
                 "answer": '{"gt_policy": "Category B"}', "dependencies": []},
                {"index": 2, "subtask": "mid", "result": "r2",
                 "answer": "e2", "dependencies": [0]},
                {"index": 3, "subtask": "decide", "result": "r3",
                 "answer": '{"gt_policy": "Approve"}', "dependencies": [2]},
            ]
            out = await w._aggregate_results(Task(query="q"), results)
            assert out == '{"gt_policy": "Approve"}'
            agg_llm.chat.assert_not_awaited()
        finally:
            cfg.collapse_multi_sink_to_deepest = orig

    async def test_collapse_disabled_keeps_all_sinks_llm(self):
        # Same topology, but switch OFF => both sinks rule => LLM synthesis
        # (prior behavior preserved, config is a clean rollback).
        from ouroboros.core.config import get_settings
        cfg = get_settings().worker.aggregator
        orig = cfg.collapse_multi_sink_to_deepest
        cfg.collapse_multi_sink_to_deepest = False
        try:
            w, agg_llm = self._bare_worker()
            results = [
                {"index": 1, "subtask": "shallow", "result": "r1",
                 "answer": '{"gt_policy": "Category B"}', "dependencies": []},
                {"index": 3, "subtask": "decide", "result": "r3",
                 "answer": '{"gt_policy": "Approve"}', "dependencies": [2]},
                {"index": 2, "subtask": "mid", "result": "r2",
                 "answer": "e2", "dependencies": []},
            ]
            out = await w._aggregate_results(Task(query="q"), results)
            assert out == "LLM-SYNTHESIZED"
            agg_llm.chat.assert_awaited_once()
        finally:
            cfg.collapse_multi_sink_to_deepest = orig

    async def test_diamond_dag_depth_is_path_independent(self):
        """A diamond (A->B, A->C, B->D, C->D) must not under-report depth.

        The depth helper memoised a value computed while some nodes were pruned
        by the `seen` set, then reused it on a different path — returning a
        too-small depth. Depth picks the authoritative sink, so a wrong value
        silently changes which subtask's answer becomes the final answer. Here
        the shallow sink E (depth 0) must lose to D (depth 2) regardless of the
        order the diamond's branches get walked.
        """
        from ouroboros.core.config import get_settings
        cfg = get_settings().worker.aggregator
        orig = cfg.collapse_multi_sink_to_deepest
        cfg.collapse_multi_sink_to_deepest = True
        try:
            w, agg_llm = self._bare_worker()
            results = [
                {"index": 0, "subtask": "A", "result": "rA", "answer": "eA",
                 "dependencies": []},
                {"index": 1, "subtask": "B", "result": "rB", "answer": "eB",
                 "dependencies": [0]},
                {"index": 2, "subtask": "C", "result": "rC", "answer": "eC",
                 "dependencies": [0]},
                {"index": 3, "subtask": "D", "result": "rD",
                 "answer": "DEEP-SINK", "dependencies": [1, 2]},
                {"index": 4, "subtask": "E", "result": "rE",
                 "answer": "SHALLOW-SINK", "dependencies": []},
            ]
            out = await w._aggregate_results(Task(query="q"), results)
            assert out == "DEEP-SINK"
            agg_llm.chat.assert_not_awaited()
        finally:
            cfg.collapse_multi_sink_to_deepest = orig

    async def test_cyclic_edges_do_not_make_one_sink_look_shallower(self):
        """Sinks behind a dependency cycle must be measured consistently.

        `seen` prunes cycle members, so a depth computed on one path is only
        valid for that path. Memoising it by node alone leaked the pruned value
        into the other branch: here sinks 2 and 3 are both depth 2, but the memo
        reported 1 for whichever branch was walked second and silently collapsed
        it away — dropping a co-equal ruling from the final answer.
        """
        from ouroboros.core.config import get_settings
        cfg = get_settings().worker.aggregator
        orig = cfg.collapse_multi_sink_to_deepest
        cfg.collapse_multi_sink_to_deepest = True
        try:
            w, agg_llm = self._bare_worker()
            # 0 <-> 1 (cycle); sink 2 hangs off 0, sink 3 hangs off 1.
            results = [
                {"index": 0, "subtask": "s0", "result": "r0", "answer": "e0",
                 "dependencies": [1]},
                {"index": 1, "subtask": "s1", "result": "r1", "answer": "e1",
                 "dependencies": [0]},
                {"index": 2, "subtask": "s2", "result": "r2", "answer": "SINK-A",
                 "dependencies": [0]},
                {"index": 3, "subtask": "s3", "result": "r3", "answer": "SINK-B",
                 "dependencies": [1]},
            ]
            out = await w._aggregate_results(Task(query="q"), results)
            # Both sinks tie at the max depth => neither is collapsed away.
            assert out == "LLM-SYNTHESIZED"
            agg_llm.chat.assert_awaited_once()
        finally:
            cfg.collapse_multi_sink_to_deepest = orig

    async def test_single_subtask_returned_directly(self):
        w, agg_llm = self._bare_worker()
        results = [{"index": 0, "subtask": "only", "result": "handoff",
                    "answer": '{"gt_policy": "Approve"}', "dependencies": []}]
        out = await w._aggregate_results(Task(query="q"), results)
        assert out == '{"gt_policy": "Approve"}'
        agg_llm.chat.assert_not_awaited()

    async def test_missing_edges_falls_back_to_llm(self):
        # Older snapshots without dependency metadata: keep prior LLM behavior.
        w, agg_llm = self._bare_worker()
        results = [
            {"subtask": "a", "result": "r0"},
            {"subtask": "b", "result": "r1"},
        ]
        out = await w._aggregate_results(Task(query="q"), results)
        assert out == "LLM-SYNTHESIZED"
        agg_llm.chat.assert_awaited_once()


class TestLayerWidth:
    """The rolling planner caps ONE layer's fan-out to max_parallel_subtasks (+1
    slack) and clears intra-layer dependencies (layer members are independent)."""

    def test_width_truncation(self):
        planner = Planner(llm_client=AsyncMock())
        planner._max_parallel_subtasks = 2
        # width cap = max_parallel_subtasks + 1 = 3. A layer of 5 -> keep 3.
        sts = [SubTask(description=d) for d in ("a", "b", "c", "d", "e")]
        out = planner._enforce_layer_width(sts)
        assert [s.description for s in out] == ["a", "b", "c"]

    def test_intra_layer_deps_cleared(self):
        planner = Planner(llm_client=AsyncMock())
        planner._max_parallel_subtasks = 5
        # Any deps the model emitted within a layer are dropped — a rolling
        # layer's members are mutually independent by construction.
        sts = [
            SubTask(description="a"),
            SubTask(description="b", dependencies=[0]),
        ]
        out = planner._enforce_layer_width(sts)
        assert all(s.dependencies == [] for s in out)


class TestPlannerKeywords:
    """Planner produces task-level + per-subtask keywords (object or legacy array)."""

    def test_parse_object_shape_with_keywords(self):
        planner = Planner(llm_client=AsyncMock())
        raw = (
            '{"keywords": ["climate", "factuality"], "subtasks": ['
            '{"description": "verify frames", "dependencies": [], "keywords": ["frame", "image"]},'
            '{"description": "conclude", "dependencies": [0], "keywords": ["verdict"]}]}'
        )
        subtasks, global_kw, _tags, _final = planner._parse_subtasks(raw)
        assert global_kw == ["climate", "factuality"]
        assert [s.description for s in subtasks] == ["verify frames", "conclude"]
        assert subtasks[0].keywords == ["frame", "image"]
        assert subtasks[1].keywords == ["verdict"]
        # Rolling layer members are independent: any emitted deps are dropped.
        assert all(s.dependencies == [] for s in subtasks)

    def test_parse_legacy_array_shape(self):
        """A bare array still parses; no global keywords, empty per-subtask keywords."""
        planner = Planner(llm_client=AsyncMock())
        raw = '[{"description": "a", "dependencies": []}]'
        subtasks, global_kw, _tags, is_final = planner._parse_subtasks(raw)
        assert global_kw == []
        assert subtasks[0].description == "a"
        assert subtasks[0].keywords == []
        assert is_final is False

    def test_parse_reads_is_final(self):
        """The rolling planner self-reports the final (decision) layer."""
        planner = Planner(llm_client=AsyncMock())
        raw = '{"is_final": true, "subtasks": [{"description": "decide"}]}'
        subtasks, _kw, _tags, is_final = planner._parse_subtasks(raw)
        assert is_final is True
        assert subtasks[0].description == "decide"


class TestIsFinalBoundToTheAnswer:
    """``is_final`` is bound to the task's ANSWER, not left to self-report alone.

    A layer that already states the answer IS the final layer, whatever it
    reported. The core cannot recognize an answer on its own (a benchmark's answer
    schema is domain knowledge), so it asks a detector the active patch registers.
    A dataset that registers none behaves exactly as before.
    """

    # A domain-free stand-in for a patch's detector: "ANSWER=" means an answer.
    @staticmethod
    def _detector(text: str) -> bool:
        return "ANSWER=" in (text or "")

    @pytest.fixture
    def _detector_on(self):
        """Register the stand-in detector, restoring any real patch after."""
        from ouroboros.core import patch as _patch

        active = _patch.active_patch()
        _patch.register_addendums("dummy", {}, verdict_detector=self._detector)
        try:
            yield
        finally:
            _patch.clear()
            if active is not None:
                _patch.register_addendums(
                    active.name, active.addendums,
                    seed_dir=active.seed_dir,
                    memory_tags_path=active.memory_tags_path,
                    verdict_detector=active.verdict_detector,
                )

    def test_a_layer_that_states_the_answer_is_final(self, _detector_on):
        """is_final=false + an answer in a description => corrected to final.

        This is the case the binding exists for: a "gathering" layer that already
        names the answer has nothing left to gather, and running another layer
        after it only lets a later step feel bound by a guess.
        """
        planner = Planner(llm_client=AsyncMock())
        raw = (
            '{"is_final": false, "subtasks": ['
            '{"description": "note the finding ANSWER=x"}]}'
        )
        _subtasks, _kw, _tags, is_final = planner._parse_subtasks(raw)
        assert is_final is True

    def test_a_final_layer_without_the_answer_stays_final(self, _detector_on):
        """The normal shape: the planner plans the decision, the executor answers.

        The plan itself carries no answer yet, so nothing is corrected — this
        must not be mistaken for an inconsistency.
        """
        planner = Planner(llm_client=AsyncMock())
        raw = '{"is_final": true, "subtasks": [{"description": "rule on the case"}]}'
        _subtasks, _kw, _tags, is_final = planner._parse_subtasks(raw)
        assert is_final is True

    def test_a_gathering_layer_without_the_answer_stays_non_final(self, _detector_on):
        """A genuine gathering layer is untouched."""
        planner = Planner(llm_client=AsyncMock())
        raw = '{"is_final": false, "subtasks": [{"description": "check the claim"}]}'
        _subtasks, _kw, _tags, is_final = planner._parse_subtasks(raw)
        assert is_final is False

    def test_only_one_of_several_subtasks_needs_the_answer(self, _detector_on):
        """The layer is final if ANY of its members already states the answer."""
        planner = Planner(llm_client=AsyncMock())
        raw = (
            '{"is_final": false, "subtasks": ['
            '{"description": "check the claim"},'
            '{"description": "ANSWER=x"}]}'
        )
        _subtasks, _kw, _tags, is_final = planner._parse_subtasks(raw)
        assert is_final is True

    def test_no_registered_detector_changes_nothing(self):
        """The hard requirement: a dataset with no detector behaves as before."""
        from ouroboros.core import patch as _patch

        active = _patch.active_patch()
        _patch.clear()
        try:
            planner = Planner(llm_client=AsyncMock())
            raw = (
                '{"is_final": false, "subtasks": ['
                '{"description": "note the finding ANSWER=x"}]}'
            )
            _subtasks, _kw, _tags, is_final = planner._parse_subtasks(raw)
            assert is_final is False
        finally:
            if active is not None:
                _patch.register_addendums(
                    active.name, active.addendums,
                    seed_dir=active.seed_dir,
                    memory_tags_path=active.memory_tags_path,
                    verdict_detector=active.verdict_detector,
                )

    def test_a_raising_detector_leaves_the_plan_alone(self):
        """A buggy patch predicate must never break planning."""
        from ouroboros.core import patch as _patch

        def _boom(_text):
            raise RuntimeError("bad detector")

        active = _patch.active_patch()
        _patch.register_addendums("dummy", {}, verdict_detector=_boom)
        try:
            planner = Planner(llm_client=AsyncMock())
            raw = '{"is_final": false, "subtasks": [{"description": "ANSWER=x"}]}'
            subtasks, _kw, _tags, is_final = planner._parse_subtasks(raw)
            assert is_final is False
            assert len(subtasks) == 1
        finally:
            _patch.clear()
            if active is not None:
                _patch.register_addendums(
                    active.name, active.addendums,
                    seed_dir=active.seed_dir,
                    memory_tags_path=active.memory_tags_path,
                    verdict_detector=active.verdict_detector,
                )

    def test_a_patch_can_register_its_own_verdict_detector(self):
        """The domain side of the seam: a patch registers its own predicate.

        Kept to the SHAPE of the registration (a callable that accepts the
        domain's own verdict JSON and rejects prose), so no domain vocabulary
        is asserted here.
        """
        from ouroboros.core import patch as _patch

        def _detector(text):
            return str(text).lstrip().startswith("{")

        active = _patch.active_patch()
        try:
            _patch.clear()
            _patch.register_addendums("dummy", {}, verdict_detector=_detector)
            detector = _patch.verdict_detector()
            assert callable(detector)
            assert detector('{"label": "A"}') is True
            assert detector("weigh the evidence and then decide") is False
        finally:
            _patch.clear()
            if active is not None:
                _patch.register_addendums(
                    active.name, active.addendums,
                    seed_dir=active.seed_dir,
                    memory_tags_path=active.memory_tags_path,
                    verdict_detector=active.verdict_detector,
                )

    def test_parse_coerces_dict_description(self):
        """Regression (same class as the handoff bug): a dict `description` must
        be serialized to a string rather than crash SubTask(...) and lose the
        entire plan."""
        planner = Planner(llm_client=AsyncMock())
        raw = '[{"description": {"goal": "verify frames"}, "dependencies": []}]'
        subtasks, _kw, _tags, _final = planner._parse_subtasks(raw)
        assert len(subtasks) == 1
        assert isinstance(subtasks[0].description, str)
        assert "verify frames" in subtasks[0].description

    def test_clean_keywords_dedupes_and_trims(self):
        planner = Planner(llm_client=AsyncMock())
        assert planner._clean_keywords([" Foo ", "foo", "", 3, "Bar"]) == ["Foo", "Bar"]
        assert planner._clean_keywords("not a list") == []

    def test_layer_width_preserves_keywords(self):
        planner = Planner(llm_client=AsyncMock())
        planner._max_parallel_subtasks = 0  # cap = 1 (+1 slack): keep first only
        sts = [
            SubTask(description="a", keywords=["k1"]),
            SubTask(description="b", keywords=["k2"]),
        ]
        out = planner._enforce_layer_width(sts)
        # width cap 1 keeps only first; surviving subtask keeps its keywords
        assert out[0].keywords == ["k1"]



class TestSubtaskParallelism:
    """Independent subtasks in one layer run concurrently; layers run in order."""

    async def test_independent_subtasks_run_concurrently(self, mock_judge, mock_manager):
        import asyncio as _asyncio

        planner = AsyncMock(spec=Planner)
        # Two independent subtasks -> one parallel (final) layer.
        planner.plan_next = AsyncMock(return_value=([
            SubTask(description="frames"),
            SubTask(description="search"),
        ], True))
        planner.last_keywords = []
        planner.last_task_tags = {}
        planner.last_sops = []

        # An executor that records max concurrency: increments a counter on
        # entry, sleeps, decrements on exit. If they run in parallel the peak
        # concurrency reaches 2; if serial it stays 1.
        state = {"active": 0, "peak": 0}

        async def exec_side(*args, **kwargs):
            state["active"] += 1
            state["peak"] = max(state["peak"], state["active"])
            await _asyncio.sleep(0.02)
            state["active"] -= 1
            return [AgentStep(step_type=StepType.OBSERVATION, content="ok")], {"start_input": {}, "turns": []}

        executor = AsyncMock(spec=Executor)
        _pin_executor_seams(executor)
        executor.execute = AsyncMock(side_effect=exec_side)

        agg_llm = AsyncMock(spec=LLMClient)
        agg_llm.chat = AsyncMock(return_value=LLMResponse(content="final"))

        loop = Worker(
            llm_client=agg_llm,
            planner=planner,
            executor=executor,
            judge=mock_judge,
            manager=mock_manager,
        )
        await loop.run(Task(query="parallel"))

        assert executor.execute.call_count == 2
        assert state["peak"] == 2, "independent subtasks should run concurrently"

    async def test_dependent_layer_sees_prior_handoff(self, mock_judge, mock_manager):
        """A layer-2 subtask sees layer-1's handoff in context."""
        planner = AsyncMock(spec=Planner)
        planner.plan_next = AsyncMock(side_effect=[
            ([SubTask(description="produce")], False),
            ([SubTask(description="consume")], True),
        ])
        planner.last_keywords = []
        planner.last_task_tags = {}
        planner.last_sops = []

        executor = AsyncMock(spec=Executor)
        _pin_executor_seams(executor)
        executor.execute = AsyncMock(return_value=([
            AgentStep(step_type=StepType.OBSERVATION, content="raw obs"),
        ], {"start_input": {}, "turns": []}))

        handoff = "PRODUCED_ARTIFACT at /tmp/x"
        mock_judge.inspect_subtask = AsyncMock(return_value=SubtaskVerdict(
            subtask_outcome=TaskOutcome.SUCCESS, diagnosis="ok", handoff=handoff,
        ))

        agg_llm = AsyncMock(spec=LLMClient)
        agg_llm.chat = AsyncMock(return_value=LLMResponse(content="final"))

        loop = Worker(
            llm_client=agg_llm,
            planner=planner,
            executor=executor,
            judge=mock_judge,
            manager=mock_manager,
        )
        await loop.run(Task(query="dag"))

        assert executor.execute.call_count == 2
        _, second_kwargs = executor.execute.call_args_list[1]
        assert handoff in (second_kwargs.get("context", "") or "")

    async def test_rolling_final_layer_is_terminal(self, mock_manager):
        """Under rolling planning, ONLY the final (is_final) layer's subtasks run
        as terminal (the decision sink that enforces the adjudication gate);
        earlier evidence-gathering layers do not.

        Also guards contiguity: two rounds of one subtask each produce global
        indices 0,1 with no gaps or duplicate terminals.
        """
        planner = AsyncMock(spec=Planner)
        planner.plan_next = AsyncMock(side_effect=[
            ([SubTask(description="gather")], False),   # layer 1: not final
            ([SubTask(description="decide")], True),    # layer 2: final/decision
        ])
        planner.last_keywords = []
        planner.last_task_tags = {}
        planner.last_sops = []

        judge = MagicMock(spec=Judge)
        judge.inspect_subtask = AsyncMock(return_value=SubtaskVerdict(
            subtask_outcome=TaskOutcome.SUCCESS, diagnosis="d", handoff="h",
        ))
        judge.grade_task = AsyncMock(return_value=TaskVerdict(
            outcome=TaskOutcome.SUCCESS, diagnosis="ok", memory="",
        ))
        judge.build_experience = MagicMock(return_value=Experience(
            task_id="t", trajectory=[], outcome=TaskOutcome.SUCCESS, token_usage=0,
        ))

        # Capture (description, is_terminal) each subtask ran with.
        seen: list[tuple[str, bool]] = []
        orig = Worker._run_one_subtask
        async def spy(self, *a, **kw):
            seen.append((kw.get("subtask").description, bool(kw.get("is_terminal"))))
            return await orig(self, *a, **kw)

        executor = AsyncMock(spec=Executor)
        _pin_executor_seams(executor)
        executor.execute = AsyncMock(return_value=(
            [AgentStep(step_type=StepType.OBSERVATION, content="ok")],
            {"start_input": {}, "turns": []},
        ))
        agg_llm = AsyncMock(spec=LLMClient)
        agg_llm.chat = AsyncMock(return_value=LLMResponse(content="final"))

        loop = Worker(
            llm_client=agg_llm, planner=planner, executor=executor,
            judge=judge, manager=mock_manager,
        )
        with patch.object(Worker, "_run_one_subtask", spy):
            exp = await loop.run(Task(query="rolling-terminal"))

        flags = dict(seen)
        assert flags == {"gather": False, "decide": True}, (
            f"only the final layer should run as terminal; got {seen}"
        )
        # Contiguous, single chain: exactly two subtask records, indices 1 then 2.
        idxs = [r["index"] for r in exp.subtask_records]
        assert idxs == [1, 2], f"non-contiguous subtask indices: {idxs}"

    async def test_terminal_subtask_flags_final_adjudication_to_commit(self, mock_manager):
        """The final (is_final) layer's subtask must call commit_subtask with
        is_final_adjudication=True; earlier layers with False. This cuts the
        synthesis step's success-by-construction feedback downstream.
        """
        planner = AsyncMock(spec=Planner)
        planner.plan_next = AsyncMock(side_effect=[
            ([SubTask(description="gather")], False),
            ([SubTask(description="decide")], True),
        ])
        planner.last_keywords = []
        planner.last_task_tags = {}
        planner.last_sops = []

        judge = MagicMock(spec=Judge)
        judge.inspect_subtask = AsyncMock(return_value=SubtaskVerdict(
            subtask_outcome=TaskOutcome.SUCCESS, diagnosis="d", handoff="h",
        ))
        judge.grade_task = AsyncMock(return_value=TaskVerdict(
            outcome=TaskOutcome.SUCCESS, diagnosis="ok", memory="",
        ))
        judge.build_experience = MagicMock(return_value=Experience(
            task_id="t", trajectory=[], outcome=TaskOutcome.SUCCESS, token_usage=0,
        ))

        executor = AsyncMock(spec=Executor)
        _pin_executor_seams(executor)
        executor.execute = AsyncMock(return_value=(
            [AgentStep(step_type=StepType.OBSERVATION, content="ok")],
            {"start_input": {}, "turns": []},
        ))
        agg_llm = AsyncMock(spec=LLMClient)
        agg_llm.chat = AsyncMock(return_value=LLMResponse(content="final"))

        loop = Worker(
            llm_client=agg_llm, planner=planner, executor=executor,
            judge=judge, manager=mock_manager,
        )
        await loop.run(Task(query="rolling-terminal"))

        seen = {
            c.args[1]: c.kwargs.get("is_final_adjudication")
            for c in mock_manager.commit_subtask.await_args_list
        }
        assert seen == {"gather": False, "decide": True}, seen

    async def test_rolling_layer_respects_parallel_width(self, mock_manager):
        """A layer that emits many independent subtasks must NOT exceed
        max_parallel_subtasks (+1 slack) in the executed layer. The real Planner
        applies per-layer width enforcement in plan_next; here we drive it via a
        stubbed LLM chat returning an over-wide layer."""
        import asyncio as _asyncio
        import json as _json

        planner = Planner(llm_client=AsyncMock())
        planner._max_parallel_subtasks = 2
        # LLM emits 5 independent subtasks in one final layer; width must cap to 3.
        wide = _json.dumps({
            "is_final": True,
            "keywords": [],
            "subtasks": [{"description": f"indep-{k}", "keywords": []} for k in range(5)],
        })
        planner._llm.chat = AsyncMock(return_value=LLMResponse(content=wide))

        judge = MagicMock(spec=Judge)
        judge.inspect_subtask = AsyncMock(return_value=SubtaskVerdict(
            subtask_outcome=TaskOutcome.SUCCESS, diagnosis="d",
        ))
        judge.grade_task = AsyncMock(return_value=TaskVerdict(
            outcome=TaskOutcome.SUCCESS, diagnosis="ok", memory="",
        ))
        judge.build_experience = MagicMock(return_value=Experience(
            task_id="t", trajectory=[], outcome=TaskOutcome.SUCCESS, token_usage=0,
        ))

        state = {"active": 0, "peak": 0}
        async def exec_side(*args, **kwargs):
            state["active"] += 1
            state["peak"] = max(state["peak"], state["active"])
            await _asyncio.sleep(0.01)
            state["active"] -= 1
            return [AgentStep(step_type=StepType.OBSERVATION, content="ok")], {"start_input": {}, "turns": []}
        executor = AsyncMock(spec=Executor)
        _pin_executor_seams(executor)
        executor.execute = AsyncMock(side_effect=exec_side)

        agg_llm = AsyncMock(spec=LLMClient)
        agg_llm.chat = AsyncMock(return_value=LLMResponse(content="final"))

        loop = Worker(
            llm_client=agg_llm, planner=planner, executor=executor,
            judge=judge, manager=mock_manager,
        )
        await loop.run(Task(query="rolling-width"))

        # Width told = 2, hard cut at +1 (=3): peak may reach 3 but never 5.
        assert state["peak"] <= planner._max_parallel_subtasks + 1, \
            f"rolling layer exceeded width cap: peak={state['peak']}"
