"""Task-level Judge inputs and labels for the asset sources, graded by native verifiers."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

RENDER_VERSION = "native-task-trace-v1"
STEP_INPUT_CHARS = 1500
STEP_OUTPUT_CHARS = 2000
FINAL_ANSWER_CHARS = 4000
QUERY_CHARS = 12000
TRACE_CHARS = 60000
HEAD_SHARE = 1 / 3
REDACTED_TOOLS = {"search_memory"}

NATIVE_OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "subtask_outcome": {"type": "string", "enum": ["success", "failure", "uncertain"]},
        "diagnosis": {"type": "string"},
        "confidence": {"type": "number", "minimum": 0, "maximum": 1},
    },
    "required": ["subtask_outcome", "diagnosis", "confidence"],
    "additionalProperties": False,
}

VERIFIER_KINDS = {
    "appworld": "appworld-db-state-tests",
    "past": "past-bench-grader",
    "lifelong": "lifelongagentbench-offline",
    "skillflow": "skillflow-tests",
    "skillsbench": "skillsbench-tests",
}

PAST_SUCCESS = 1.0
PAST_FAILURE_BELOW = 0.5

_HIDDEN_LINES = re.compile(
    r"^.*(?:DELIVERY CHECK|\[objective verifier\]|\[SkillsBench retry feedback\]|"
    r"failed_checks|recorded_failed_checks|verifier[_ ]score|reward\.txt|/logs/verifier).*$",
    re.IGNORECASE | re.MULTILINE,
)
_HIDDEN_TEXT = re.compile(
    r"(?:\btests=\d+/\d+|test_outputs?\.py::\S+|\bnum_(?:passed|tests)\b\s*[:=]\s*\d+|"
    r"\bchecks_(?:passed|total)\b\s*[:=]\s*\d+)",
    re.IGNORECASE,
)
CONTAMINATION = re.compile(
    r"(?:expectations\.json|grader\.py|verify_skills|verify_skillflow|calc_metrics|"
    r"verifier_adapter|ouroboros-framework/(?:ouroboros|patch|results)/|"
    r"(?:^|[\s'\"/])results/(?:past|skills|skillflow|appworld|lifelong)/|"
    r"past_patch|skills_patch|skillflow_patch|appworld_patch|lifelong_patch|"
    r"verifier_score|/verifier/test\.sh)",
    re.IGNORECASE,
)


def _scrub(text: str, identifiers: list[str]) -> str:
    for identifier in identifiers:
        if identifier:
            text = text.replace(identifier, "source-item")
    text = _HIDDEN_LINES.sub("[grading metadata hidden]", text)
    return _HIDDEN_TEXT.sub("[grading metadata hidden]", text)


def _clip(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    head = limit * 2 // 3
    tail = limit - head
    return f"{text[:head]}\n[... {len(text) - limit} characters omitted ...]\n{text[-tail:]}"


def _as_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def _steps(trajectory: dict[str, Any], identifiers: list[str]) -> list[dict[str, str]]:
    steps = []
    for step in trajectory.get("trajectory") or []:
        if not isinstance(step, dict) or step.get("step_type") != "action":
            continue
        tool = str(step.get("tool_name") or "")
        if not tool:
            continue
        result = step.get("tool_result")
        output = result.get("output") if isinstance(result, dict) else result
        if tool in REDACTED_TOOLS:
            output = "[retrieved memory content hidden]"
        steps.append(
            {
                "tool": tool,
                "input": _clip(_scrub(_as_text(step.get("tool_input")), identifiers), STEP_INPUT_CHARS),
                "output": _clip(_scrub(_as_text(output), identifiers), STEP_OUTPUT_CHARS),
            }
        )
    return steps


def _fit(steps: list[dict[str, str]]) -> tuple[list[dict[str, Any]], dict[str, int]]:
    sizes = [len(json.dumps(step, ensure_ascii=False)) for step in steps]
    if sum(sizes) <= TRACE_CHARS:
        return list(steps), {"total_steps": len(steps), "omitted_steps": 0}
    head_budget = int(TRACE_CHARS * HEAD_SHARE)
    head, used = 0, 0
    while head < len(steps) and used + sizes[head] <= head_budget:
        used += sizes[head]
        head += 1
    tail, used = 0, 0
    while tail < len(steps) - head and used + sizes[-1 - tail] <= TRACE_CHARS - head_budget:
        used += sizes[-1 - tail]
        tail += 1
    omitted = len(steps) - head - tail
    kept = steps[:head] + [{"omitted_steps": omitted}] + (steps[-tail:] if tail else [])
    return kept, {"total_steps": len(steps), "omitted_steps": omitted}


def contaminated(trajectory: dict[str, Any]) -> bool:
    """The agent read benchmark internals, so the trace may encode the grader."""
    for step in trajectory.get("trajectory") or []:
        if isinstance(step, dict) and step.get("step_type") == "action":
            if CONTAMINATION.search(_as_text(step.get("tool_input"))):
                return True
    return False


def native_public_input(trajectory: dict[str, Any]) -> dict[str, Any]:
    identifiers = sorted(
        {str(trajectory.get(key) or "") for key in ("item_id", "task_id")}, key=len, reverse=True
    )
    query = _clip(_scrub(str(trajectory.get("query") or ""), identifiers), QUERY_CHARS)
    steps = _steps(trajectory, identifiers)
    if not query.strip() or not steps:
        raise ValueError("trajectory lacks a task prompt or tool actions")
    kept, truncation = _fit(steps)
    final_answer = _clip(
        _scrub(str(trajectory.get("final_answer") or ""), identifiers), FINAL_ANSWER_CHARS
    )
    trace = json.dumps(kept, ensure_ascii=False, indent=1)
    return {
        "messages": [
            {
                "role": "system",
                "content": (
                    "Judge the recorded agent run. Use the task, the tool calls and their "
                    "observations, and the agent's final answer to decide whether the task as "
                    "specified was completed successfully, failed, or cannot be determined. The "
                    "final answer is the agent's own claim and may be wrong. Explain the "
                    "decision using visible evidence."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Task:\n{query}\n\nRecorded tool trace:\n{trace}\n\n"
                    f"Agent final answer:\n{final_answer or '[empty]'}"
                ),
            },
        ],
        "output_schema": NATIVE_OUTPUT_SCHEMA,
        "visible_asset_ids": [],
        "visible_constraint_ids": [],
        "gt_visible": False,
        "temperature": 0,
        "truncation": {"render_version": RENDER_VERSION, **truncation},
    }


def _scored(verifier: Any) -> dict[str, Any] | None:
    if isinstance(verifier, dict) and verifier.get("status") == "scored":
        return verifier
    return None


def native_label(
    source: str, trajectory: dict[str, Any], metrics: dict[str, Any] | None
) -> tuple[str, float, dict[str, Any]] | None:
    """Return (outcome, native score in [0, 100], verifier result) or None when unlabeled."""
    item_id = str(trajectory.get("item_id") or "")
    if source == "appworld":
        row = (metrics or {}).get("individual", {}).get(item_id)
        if not isinstance(row, dict) or not isinstance(row.get("success"), bool):
            return None
        score = 100.0 * row["num_passed"] / row["num_tests"] if row.get("num_tests") else 0.0
        return (
            "success" if row["success"] else "failure",
            round(score, 4),
            {
                "success": row["success"],
                "num_tests": row.get("num_tests"),
                "num_passed": row.get("num_passed"),
                "difficulty": row.get("difficulty"),
            },
        )
    if source == "lifelong":
        passed = (metrics or {}).get("offline_individual", {}).get(item_id)
        if not isinstance(passed, bool):
            return None
        return ("success" if passed else "failure", 100.0 if passed else 0.0, {"success": passed})
    verifier = _scored(trajectory.get("verifier_score"))
    if verifier is None:
        return None
    normalized = float(verifier.get("normalized", verifier.get("score")))
    result = {
        "normalized": normalized,
        "checks_passed": verifier.get("checks_passed"),
        "checks_total": verifier.get("checks_total"),
    }
    if source == "past":
        if normalized >= PAST_SUCCESS:
            outcome = "success"
        elif normalized < PAST_FAILURE_BELOW:
            outcome = "failure"
        else:
            return None
    elif source in {"skillflow", "skillsbench"}:
        outcome = "success" if normalized >= 1.0 else "failure"
    else:
        raise ValueError(f"unsupported native source: {source}")
    result["success"] = outcome == "success"
    return outcome, round(100.0 * normalized, 4), result


def metrics_trajectory_dir(source: str, metrics: dict[str, Any]) -> str | None:
    """Directory name the offline score file was computed on, when the file records it."""
    if source == "lifelong":
        return Path(str(metrics.get("traj") or "")).name or None
    return None
