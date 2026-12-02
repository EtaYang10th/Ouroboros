"""Build public Judge inputs from recorded ScienceWorld action traces."""

from __future__ import annotations

import json
import re
from typing import Any

HIDDEN_RESULT_KEYS = {
    "backend",
    "completed",
    "completion_status",
    "done",
    "is_complete",
    "max_score",
    "native_done",
    "native_score",
    "normalized",
    "outcome",
    "reward",
    "score",
    "status",
    "success",
    "stop_reason",
    "terminal",
    "task_complete",
    "verifier_id",
    "verifier_score",
}

_HIDDEN_TEXT = re.compile(
    r"(?:raw[_ -]?jvm[_ -]?[a-z0-9_]*|native[_ -]?score|native[_ -]?done|stop[_ -]?reason|terminal|"
    r"completion[_ -]?status|task[_ -]?complete|verifier[_ -]?score)"
    r"\s*[:=]\s*[^,;\n]+",
    re.IGNORECASE,
)

SCIENCEWORLD_OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "subtask_outcome": {
            "type": "string",
            "enum": ["success", "partial", "failure", "uncertain"],
        },
        "diagnosis": {"type": "string"},
        "confidence": {"type": "number", "minimum": 0, "maximum": 1},
    },
    "required": ["subtask_outcome", "diagnosis", "confidence"],
    "additionalProperties": False,
}


def native_score_outcome(score: float) -> str:
    if score == 100:
        return "success"
    if score > 0:
        return "partial"
    return "failure"


def _clean_value(value: Any, item_id: str) -> Any:
    if isinstance(value, dict):
        return {
            key: _clean_value(child, item_id)
            for key, child in value.items()
            if key.lower() not in HIDDEN_RESULT_KEYS
            and not key.lower().startswith("raw_jvm_")
            and key.lower() not in {"item_id", "task_id", "run_id"}
        }
    if isinstance(value, list):
        return [_clean_value(child, item_id) for child in value]
    if isinstance(value, str):
        cleaned = value.replace(item_id, "source-item") if item_id else value
        return _HIDDEN_TEXT.sub("[native completion metadata hidden]", cleaned)
    return value


def _clean_observation(value: Any, item_id: str) -> Any:
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except (ValueError, TypeError):
            return _clean_value(value, item_id)
        return _clean_value(parsed, item_id)
    return _clean_value(value, item_id)


def scienceworld_public_input(trajectory: dict[str, Any]) -> dict[str, Any]:
    """Expose the task and simulator actions/observations, hiding native labels."""
    item_id = str(trajectory.get("item_id") or "")
    query = str(trajectory.get("query") or "")
    if item_id:
        query = query.replace(item_id, "source-item")
    actions = []
    for step in trajectory.get("trajectory") or []:
        if not isinstance(step, dict) or step.get("tool_name") != "scienceworld_action":
            continue
        result = step.get("tool_result") or {}
        actions.append(
            {
                "action": _clean_value(step.get("tool_input") or {}, item_id),
                "observation": _clean_observation(result.get("output"), item_id),
            }
        )
    if not query.strip() or not actions:
        raise ValueError("ScienceWorld trajectory lacks a task prompt or simulator actions")
    trace = json.dumps(actions, ensure_ascii=False, indent=2, sort_keys=True)
    return {
        "messages": [
            {
                "role": "system",
                "content": (
                    "Judge the recorded ScienceWorld run. Use the task objective and simulator "
                    "actions and observations to decide whether the task succeeded, made partial "
                    "progress, failed, or cannot be determined. Do not rely on the agent's final "
                    "claim. Explain the decision using visible evidence."
                ),
            },
            {
                "role": "user",
                "content": f"Task objective:\n{query}\n\nRecorded simulator trace:\n{trace}",
            },
        ],
        "output_schema": SCIENCEWORLD_OUTPUT_SCHEMA,
        "visible_asset_ids": [],
        "visible_constraint_ids": [],
        "gt_visible": False,
        "temperature": 0,
    }
