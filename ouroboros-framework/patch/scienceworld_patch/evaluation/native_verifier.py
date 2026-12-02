"""Adapt the recorded JVM state to Ouroboros's objective scorer interface."""

from __future__ import annotations

import json
import math
import threading
from pathlib import Path
from typing import Any

from ouroboros.core.verifier import VerifierScore, VerifierStatus

from ..config.task_families import canonical_task_name

_STATE_PATHS: dict[tuple[str, str], Path] = {}
_STATE_LOCK = threading.Lock()


def _state_key(context: dict[str, Any]) -> tuple[str, str]:
    return str(context.get("item_id") or ""), str(context.get("run_id") or "")


def register_state(task_context: dict[str, Any], state_path: Path) -> None:
    with _STATE_LOCK:
        _STATE_PATHS[_state_key(task_context)] = Path(state_path)


def unregister_state(task_context: dict[str, Any], state_path: Path) -> None:
    key = _state_key(task_context)
    with _STATE_LOCK:
        if _STATE_PATHS.get(key) == Path(state_path):
            _STATE_PATHS.pop(key, None)


class ScienceWorldVerifier:
    verifier_id = "scienceworld-jvm"

    def score(self, task: Any, final_answer: str | None) -> VerifierScore:
        context = getattr(task, "context", None) or {}
        with _STATE_LOCK:
            state_path = _STATE_PATHS.get(_state_key(context))
        if state_path is None:
            return VerifierScore.errored("no-environment-state", self.verifier_id)
        try:
            state = json.loads(state_path.read_text(encoding="utf-8"))
            if state.get("backend") != self.verifier_id:
                return VerifierScore.errored("non-native-environment", self.verifier_id)
            if not state.get("initialized"):
                return VerifierScore.errored("environment-not-initialized", self.verifier_id)
            if state.get("error"):
                return VerifierScore.errored("environment-error:" + str(state["error"]), self.verifier_id)
            if state.get("item_id") != context.get("item_id"):
                return VerifierScore.errored("state-item-mismatch", self.verifier_id)
            metadata = context.get("scienceworld") or {}
            expected_name = metadata.get("task_name") or context.get("task_name")
            expected_variation = metadata.get("variation_id", context.get("variation"))
            if canonical_task_name(state["task_name"]) != canonical_task_name(expected_name):
                return VerifierScore.errored("state-task-mismatch", self.verifier_id)
            if int(state["variation_id"]) != int(expected_variation):
                return VerifierScore.errored("state-variation-mismatch", self.verifier_id)
            if str(state.get("run_id") or "") != str(context.get("run_id") or ""):
                return VerifierScore.errored("state-run-mismatch", self.verifier_id)
            score = float(state["native_score"])
            if not math.isfinite(score) or not -100 <= score <= 100:
                return VerifierScore.errored("invalid-native-score", self.verifier_id)
        except (OSError, ValueError, TypeError, KeyError) as exc:
            return VerifierScore.errored(f"unreadable-native-state:{type(exc).__name__}:{exc}", self.verifier_id)
        return VerifierScore(
            status=VerifierStatus.SCORED,
            score=score,
            max_score=100.0,
            verifier_id=self.verifier_id,
            detail=json.dumps({
                "native_done": bool(state.get("native_done")),
                "terminal": bool(state.get("terminal")),
                "stop_reason": state.get("stop_reason") or "agent_stopped",
            }),
        )
