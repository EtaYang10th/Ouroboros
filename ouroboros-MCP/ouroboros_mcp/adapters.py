"""Caller payloads -> ouroboros Task / AgentStep / Experience / TaskVerdict."""
from __future__ import annotations

import json
import math
import uuid
from typing import Any, Optional, Union

from ouroboros_mcp._engine.core.schemas import (
    AgentStep, ContentSource, Experience, StepType, Task, TaskOutcome, TaskVerdict, ToolResult,
)

Trajectory = Union[str, dict, list, None]

_STEP_TYPES = {
    "thought": StepType.THOUGHT, "reasoning": StepType.THOUGHT, "assistant": StepType.THOUGHT,
    "action": StepType.ACTION, "tool_call": StepType.ACTION, "tool": StepType.ACTION,
    "observation": StepType.OBSERVATION, "tool_result": StepType.OBSERVATION,
    "user": StepType.OBSERVATION, "reflection": StepType.REFLECTION,
}

_OUTCOMES = {"success": TaskOutcome.SUCCESS, "failure": TaskOutcome.FAILURE,
             "partial": TaskOutcome.PARTIAL}


def parse_outcome(value: Optional[str]) -> Optional[TaskOutcome]:
    if value is None or str(value).strip() == "":
        return None
    key = str(value).strip().lower()
    if key not in _OUTCOMES:
        raise ValueError(f"outcome must be one of {sorted(_OUTCOMES)}, got {value!r}")
    return _OUTCOMES[key]


def _text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, default=str)


def _step(item: Any) -> AgentStep:
    if isinstance(item, str):
        return AgentStep(step_type=StepType.OBSERVATION, content=item,
                         content_source=ContentSource.MODEL_TEXT)
    if not isinstance(item, dict):
        raise ValueError(f"trajectory step must be a string or object, got {type(item).__name__}")
    tool_name = item.get("tool_name") or item.get("tool") or None
    raw_type = str(item.get("type") or item.get("step_type") or "").strip().lower()
    step_type = _STEP_TYPES.get(raw_type) or (StepType.ACTION if tool_name else StepType.OBSERVATION)
    tool_input = item.get("tool_input", item.get("args"))
    if tool_input is not None and not isinstance(tool_input, dict):
        tool_input = {"input": tool_input}
    has_result = any(k in item for k in ("tool_output", "output", "success", "error"))
    result = None
    if tool_name and has_result:
        error = _text(item.get("error"))
        result = ToolResult(
            tool_name=str(tool_name),
            success=bool(item.get("success", not error)),
            output=_text(item.get("tool_output", item.get("output"))),
            error=error,
        )
    content = _text(item.get("content"))
    if not content and tool_name:
        content = f"{tool_name}({_text(tool_input)[:500]})"
    return AgentStep(
        step_type=step_type,
        content=content,
        content_source=ContentSource.TOOL_OUTPUT if raw_type in ("tool_result",) else ContentSource.MODEL_TEXT,
        tool_name=str(tool_name) if tool_name else None,
        tool_input=tool_input,
        tool_result=result,
    )


def to_steps(trajectory: Trajectory) -> list[AgentStep]:
    """A narrated string, one step object, or a list of steps (any mix)."""
    if trajectory is None:
        return []
    if isinstance(trajectory, str):
        return [_step(trajectory)] if trajectory.strip() else []
    if isinstance(trajectory, dict):
        return [_step(trajectory)]
    if isinstance(trajectory, list):
        return [_step(item) for item in trajectory]
    raise ValueError("trajectory must be a string, an object, or a list")


def tool_names_in(steps: list[AgentStep]) -> list[str]:
    return list(dict.fromkeys(s.tool_name for s in steps if s.tool_name))


def make_task(query: str, *, ground_truth: Optional[str] = None, task_id: Optional[str] = None,
              context: Optional[dict] = None) -> Task:
    if not (query or "").strip():
        raise ValueError("task must be a non-empty string")
    gt = ground_truth if ground_truth is not None and str(ground_truth).strip() else None
    return Task(id=task_id or uuid.uuid4().hex, query=query, context=dict(context or {}),
                ground_truth=None if gt is None else str(gt))


def score_record(verifier_score: Optional[dict]) -> Optional[dict]:
    """{score, max_score} -> the flat scored record the framework reads."""
    if not verifier_score:
        return None
    if not isinstance(verifier_score, dict):
        raise ValueError("verifier_score must be an object with score and max_score")
    if "score" not in verifier_score:
        raise ValueError("verifier_score.score is required")
    try:
        score = float(verifier_score["score"])
        max_score = float(verifier_score.get("max_score", 1.0))
    except (TypeError, ValueError) as exc:
        raise ValueError("verifier_score.score and max_score must be numbers") from exc
    if not math.isfinite(score) or not math.isfinite(max_score):
        raise ValueError("verifier_score.score and max_score must be finite")
    if max_score <= 0:
        raise ValueError("verifier_score.max_score must be greater than zero")
    if score < 0 or score > max_score:
        raise ValueError("verifier_score.score must be between zero and max_score")
    return {"status": "scored", "score": score, "max_score": max_score,
            "normalized": max(0.0, min(1.0, score / max_score))}


def make_experience(task: Task, steps: list[AgentStep], outcome: TaskOutcome, *,
                    final_answer: str = "", diagnosis: str = "",
                    verifier_score: Optional[dict] = None) -> Experience:
    """The whole submission is one subtask, so task-level distillers see all of it."""
    exp = Experience(
        task_id=task.id,
        trajectory=[s.model_dump(mode="json") for s in steps],
        outcome=outcome,
        final_answer=final_answer or None,
        diagnosis=diagnosis,
        verifier_score=verifier_score,
        subtask_records=[{"index": 1, "description": task.query,
                          "subtask_outcome": outcome.value, "diagnosis": diagnosis}],
    )
    exp.subtask_steps = {1: steps}
    return exp


def make_verdict(outcome: TaskOutcome, diagnosis: str = "", memory: str = "") -> TaskVerdict:
    return TaskVerdict(outcome=outcome, diagnosis=diagnosis, memory=memory)
