"""Supply asset inspection with the native state recorded at its subtask boundary."""

from __future__ import annotations

import json
import math
from dataclasses import replace
from functools import wraps

from ouroboros.core.verifier import VerifierScore, VerifierStatus

from .grounded_memory import native_evidence


ASSET_EVIDENCE_DISCIPLINE = """
== SCIENCEWORLD NATIVE EVIDENCE AT THE SUBTASK BOUNDARY ==
The objective result is the recorded simulator state at the end of this subtask,
not a reference solution or an explanation of why an action worked or failed.
Only native_score=100 AND native_done=true establish native task completion;
a partial score, action limit, or agent stop does not verify a complete solution.
An unavailable score is unknown, not zero and not evidence against an asset.

Evaluate each asset's contribution and amendments against the actual recorded
tool inputs and outputs. Tool success means the call returned; a rejected action
can still return successfully. Thoughts, final prose, prior assets and diagnoses
are claims, not simulator observations. A score cannot prove a failure mechanism,
an unprinted physical effect, or the effectiveness of an unexecuted remedy.
Do not infer a spill, dead battery, automatic temperature report, or other cause
without direct tool evidence. Preserve uncertainty and the observed conditions;
do not turn an incomplete attempt or one device's result into a universal rule.
A final look, wait or activation can coincide with completion without being a
required trigger. A successful rebuild that changes both placement and wiring
does not isolate either change as the cause. Amend assets with the observed
working commands and conditions; do not add untested prerequisites or attribute
success to a single change when several conditions changed together.
"""

_VERIFIER_ID = "scienceworld-jvm"
_STOP_REASONS = {"native_terminal", "action_limit", "model_step_limit", "agent_stopped", "simulator_error"}


def _native_detail(state: dict, source: str) -> str:
    detail = {"evidence_source": source}
    for key in ("native_done", "terminal"):
        if isinstance(state.get(key), bool):
            detail[key] = state[key]
    stop = state.get("stop_reason")
    if isinstance(stop, str) and stop in _STOP_REASONS:
        detail["stop_reason"] = stop
    return json.dumps(detail)


def _supplied_detail(score: VerifierScore) -> dict:
    try:
        detail = json.loads(score.detail)
    except (ValueError, TypeError):
        return {}
    return detail if isinstance(detail, dict) else {}


def _valid_score(score: VerifierScore) -> bool:
    value = score.score
    return (
        score.verifier_id == _VERIFIER_ID
        and score.max_score == 100
        and isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and -100 <= value <= 100
    )


def boundary_verifier_score(steps: list, supplied: VerifierScore | None = None) -> VerifierScore:
    """Use recorded native output only; never query the simulator or a model."""
    if supplied is not None:
        if supplied.status is not VerifierStatus.SCORED:
            return replace(supplied, detail=_native_detail(_supplied_detail(supplied), "supplied-native-verifier"))
        if not _valid_score(supplied):
            return VerifierScore.errored("invalid-native-subtask-verifier", _VERIFIER_ID)

    evidence = native_evidence(steps)
    events = evidence["events"]
    state = evidence["final_native_state"]
    if not events:
        return replace(supplied, detail=_native_detail(_supplied_detail(supplied), "supplied-native-verifier")) \
            if supplied is not None else VerifierScore.errored("no-native-subtask-evidence", _VERIFIER_ID)
    if state.get("error"):
        return VerifierScore.errored("native-subtask-environment-error", _VERIFIER_ID)
    # The latest result must stand on its own; an earlier success is not a fallback.
    event = events[-1]
    if event["tool_success"] is not True or event.get("tool_error"):
        return VerifierScore.errored("native-subtask-tool-error", _VERIFIER_ID)
    output = event["output"]
    if not isinstance(output, dict) or output.get("backend") != _VERIFIER_ID:
        return VerifierScore.errored("non-native-subtask-output", _VERIFIER_ID)
    if any(not isinstance(output.get(key), bool) for key in ("native_done", "terminal")):
        return VerifierScore.errored("invalid-native-subtask-completion", _VERIFIER_ID)
    boundary = VerifierScore(
        status=VerifierStatus.SCORED,
        score=output.get("native_score"),
        max_score=100.0,
        verifier_id=_VERIFIER_ID,
    )
    if not _valid_score(boundary):
        return VerifierScore.errored("invalid-native-subtask-score", _VERIFIER_ID)
    if state.get("native_score") != boundary.score:
        return VerifierScore.errored("native-subtask-summary-score-mismatch", _VERIFIER_ID)
    if any(not isinstance(state.get(key), bool) for key in ("native_done", "terminal")):
        return VerifierScore.errored("invalid-native-subtask-completion", _VERIFIER_ID)
    if supplied is not None:
        if supplied.score != boundary.score:
            return VerifierScore.errored("native-subtask-score-mismatch", _VERIFIER_ID)
        supplied_detail = _supplied_detail(supplied)
        if any(
            key in supplied_detail and supplied_detail[key] != state[key]
            for key in ("native_done", "terminal")
        ):
            return VerifierScore.errored("native-subtask-completion-mismatch", _VERIFIER_ID)
        return replace(supplied, detail=_native_detail(state, "recorded-subtask-native-output"))
    return VerifierScore(
        status=boundary.status,
        score=float(boundary.score),
        max_score=boundary.max_score,
        verifier_id=_VERIFIER_ID,
        detail=_native_detail(state, "recorded-subtask-native-output"),
    )


def install(overrides) -> None:
    from ouroboros.core.config import get_settings
    from ouroboros.runtime import judge

    original_inspect = judge.Judge.inspect_subtask
    original_assets_system = judge.build_judge_subtask_assets_system

    @wraps(original_inspect)
    async def inspect_with_native_boundary(
        self, subtask_desc, subtask_trajectory, assets_in_play=None,
        ground_truth=None, readonly=False, verifier_score=None,
    ):
        if verifier_score is not None or get_settings().verifier.enabled:
            verifier_score = boundary_verifier_score(subtask_trajectory, verifier_score)
        return await original_inspect(
            self, subtask_desc, subtask_trajectory, assets_in_play=assets_in_play,
            ground_truth=ground_truth, readonly=readonly, verifier_score=verifier_score,
        )

    def assets_system_with_native_discipline():
        return original_assets_system() + ASSET_EVIDENCE_DISCIPLINE

    overrides.replace(judge.Judge, "inspect_subtask", inspect_with_native_boundary)
    overrides.replace(judge, "build_judge_subtask_assets_system", assets_system_with_native_discipline)
