"""Ground ScienceWorld memory in complete, actually observed simulator output."""

from __future__ import annotations

import json
import math
from typing import Any

from ouroboros.core.schemas import Experience, Task
from ouroboros.runtime.manager import Manager


DISTILL_DISCIPLINE = """
== SCIENCEWORLD EVIDENCE AND SCOPE ==
Use only the recorded ScienceWorld tool inputs and outputs as empirical evidence.
Task/subtask descriptions are goals; thoughts, prose answers, diagnoses and prior
assets are not observations. The final native score, native_done and stop_reason
state whether the simulator actually completed; only native success establishes
a completed solution. A partial score, action limit or agent stop is not success.

Keep useful lessons from both success and failure: a rejected command followed by
an observed working correction, or a local result actually observed before an
incomplete ending. State the applicable substance, device, command and conditions,
the observed result, and whether the episode succeeded, failed or was incomplete.
An incomplete episode does not verify its proposed remedy or an entire workflow.
Do not turn one substance/device result into a rule for all phase changes or all
heating equipment. Do not infer unprinted temperatures, phase changes, automatic
observation behavior or other effects merely because the overall score reached
100. Write nothing when a claim lacks direct tool evidence; preserve limitations.
Describe a successful action sequence as one observed way to complete the task,
not a necessary or exclusive procedure. A final look, wait or repeated activation
can coincide with completion without proving it is required. If a retry changes
both placement and wiring, its success does not isolate placement as the cause.
Do not generalize a rejected command's exact wording to other command variants,
or a working glass cup to untested containers. Retain the exact working command
and observed conditions rather than inventing prerequisites.
"""

GRADE_DISCIPLINE = DISTILL_DISCIPLINE + """
For a failure memory tip, distinguish the mistake actually observed from a remedy
that was not executed or did not achieve native success. Mark such a remedy as
unverified rather than claiming it works. Keep observed failure and correction
lessons with their applicability conditions; use an empty tip when unsupported.
"""

MERGE_DISCIPLINE = """
== SCIENCEWORLD EVIDENCE AND SCOPE ==
Preserve each input lesson's observed outcome, failure or incomplete/unverified
status, and its substance, device and other applicability conditions. A successful
episode does not verify every claimed mechanism; an incomplete episode cannot
become a proven solution by merging. Do not broaden a specific heating result to
all phase changes, remove a failure boundary, or add automatic observations,
temperature effects or any other mechanism absent from the source lessons.
Do not turn one successful sequence into a necessary or exclusive procedure,
or a command-specific rejection into a prohibition on other command variants.
Keep lessons separate when their conditions or evidence statuses differ.
Preserve existing "Source episode:" markers and their verification disclaimers
verbatim in merged content; never remove them as redundant wording.
"""


def _field(value: Any, key: str, default: Any = None) -> Any:
    return value.get(key, default) if isinstance(value, dict) else getattr(value, key, default)


def _structured(value: Any) -> Any:
    if isinstance(value, str):
        try:
            return json.loads(value)
        except (ValueError, TypeError):
            return value
    return value


def _score(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if math.isfinite(value) and -100 <= value <= 100 else None


def native_evidence(steps: list, verifier_score: dict | None = None) -> dict[str, Any]:
    """Read native ACTION results once; OBSERVATION steps duplicate those results."""
    events = []
    final: dict[str, Any] = {}
    step_calls = 0
    for index, step in enumerate(steps):
        if _field(step, "tool_name") != "scienceworld_action":
            source = _field(step, "content_source")
            if getattr(source, "value", source) == "tool_output":
                output = _structured(_field(step, "content", ""))
                if isinstance(output, dict) and output.get("backend") == "scienceworld-jvm":
                    for key in ("native_score", "native_done", "terminal", "stop_reason", "raw_jvm_score"):
                        if key in output:
                            final[key] = output[key]
            continue
        result = _field(step, "tool_result")
        if result is None:
            continue
        tool_input = _structured(_field(step, "tool_input"))
        output = _structured(_field(result, "output", ""))
        event = {
            "event": index,
            "input": tool_input,
            "tool_success": _field(result, "success", False),
            "output": output,
        }
        error = _field(result, "error", "")
        if error:
            event["tool_error"] = error
        events.append(event)
        if isinstance(tool_input, dict) and tool_input.get("mode", "step") == "step":
            step_calls += 1
        if isinstance(output, dict) and output.get("backend") == "scienceworld-jvm":
            for key in ("native_score", "native_done", "terminal", "stop_reason", "raw_jvm_score"):
                if key in output:
                    final[key] = output[key]
        if isinstance(output, str) and output.startswith("Simulator error:"):
            final["error"] = error or output

    if isinstance(verifier_score, dict) and verifier_score.get("verifier_id") == "scienceworld-jvm":
        if verifier_score.get("status") == "scored" and _score(verifier_score.get("score")) is not None:
            final["native_score"] = verifier_score["score"]
            detail = _structured(verifier_score.get("detail", ""))
            if isinstance(detail, dict):
                for key in ("native_done", "terminal", "stop_reason"):
                    if key in detail:
                        final[key] = detail[key]
        else:
            final["verification_status"] = verifier_score.get("status", "unverified")
            final["verification_reason"] = verifier_score.get("reason", "")

    score = _score(final.get("native_score"))
    if final.get("error") or final.get("verification_status") == "error":
        outcome = "environment_error"
    elif score is None or final.get("verification_status"):
        outcome = "unverified"
    elif score == 100 and final.get("native_done") is True:
        outcome = "success"
    elif score < 0 or final.get("native_done") is True:
        outcome = "failure"
    elif score > 0:
        outcome = "partial"
    else:
        outcome = "incomplete"
    final["outcome"] = outcome
    if not final.get("stop_reason"):
        final["stop_reason"] = "agent_stopped" if events else "no_native_observation"
    return {
        "final_native_state": final,
        "tool_calls": len(events),
        "step_tool_calls": step_calls,
        "read_tool_calls": len(events) - step_calls,
        "events": events,
    }


def format_native_trajectory(steps: list, verifier_score: dict | None = None) -> str:
    evidence = native_evidence(steps, verifier_score)
    summary = {key: value for key, value in evidence.items() if key != "events"}
    lines = [
        "Observed ScienceWorld tool evidence. Counts are tool calls, not simulator moves.",
        "Final native facts: " + json.dumps(summary, ensure_ascii=True),
    ]
    lines.extend(json.dumps(event, ensure_ascii=True) for event in evidence["events"])
    lines.append("Final native facts: " + json.dumps(summary, ensure_ascii=True))
    return "\n".join(lines)


def source_episode_note(state: dict[str, Any]) -> str:
    """Keep incomplete-source status even when the model omits its limitations."""
    outcome = state["outcome"]
    if outcome == "success":
        return ""
    score = _score(state.get("native_score"))
    score_text = f"{score:g}/100" if score is not None else "score unavailable"
    note = f"Source episode: {outcome} ({score_text}; {state['stop_reason']}). "
    if outcome == "environment_error":
        return note + "Native completion and proposed remedies could not be verified because the environment reported an error."
    if outcome == "unverified":
        return note + "Native completion and proposed remedies were not verified by available simulator evidence."
    return note + "Completion of proposed remedies was not verified in this episode."


def _with_source_note(content: str, note: str) -> str:
    return f"{content}\n\n{note}" if note and note not in content else content


class ScienceWorldManager(Manager):
    def _format_trajectory_for_distill(self, steps: list) -> str:
        return format_native_trajectory(steps)

    async def distill_subtask_lessons(self, subtask_desc, subtask_steps, assets_in_play=None):
        lessons = await super().distill_subtask_lessons(subtask_desc, subtask_steps, assets_in_play)
        note = source_episode_note(native_evidence(subtask_steps)["final_native_state"])
        return [
            {**lesson, "content": _with_source_note(lesson["content"], note)}
            for lesson in lessons
        ]

    async def commit(
        self,
        task: Task,
        experience: Experience,
        verdict,
        assets_in_play: dict | None = None,
    ) -> Experience:
        commit_verdict = verdict
        if not self._readonly and not self._freeze.memory:
            tip = getattr(verdict, "memory", "") or ""
            if tip.strip():
                note = source_episode_note(native_evidence(
                    experience.trajectory, experience.verifier_score,
                )["final_native_state"])
                if note:
                    commit_verdict = verdict.model_copy(update={"memory": _with_source_note(tip, note)})
        return await super().commit(task, experience, commit_verdict, assets_in_play=assets_in_play)


def install(overrides) -> None:
    """Use the patch lifecycle for prompt and vault changes; add no model calls."""
    from ouroboros.core import prompts
    from ouroboros.evolution.memory_vault import MemoryVault

    for name, discipline in (
        ("MANAGER_SUBTASK_DISTILL_SYSTEM", DISTILL_DISCIPLINE),
        ("MEMORY_MERGE_SYSTEM", MERGE_DISCIPLINE),
        ("MEMORY_PAIRWISE_MERGE_SYSTEM", MERGE_DISCIPLINE),
    ):
        overrides.replace(prompts, name, getattr(prompts, name) + discipline)

    def format_experience(self, experience):
        return format_native_trajectory(experience.trajectory, experience.verifier_score)

    original_distill = MemoryVault.distill_candidates

    async def distill_observations(self, experience, assets_in_play=None):
        # The core separately renders prose answers/diagnoses outside its formatter.
        evidence = native_evidence(experience.trajectory, experience.verifier_score)
        view = experience.model_copy(update={
            "final_answer": None,
            "diagnosis": "Final native facts: " + json.dumps(evidence["final_native_state"], ensure_ascii=True),
        })
        candidates = await original_distill(self, view, assets_in_play=assets_in_play)
        note = source_episode_note(evidence["final_native_state"])
        return [
            candidate.model_copy(update={"content": _with_source_note(candidate.content, note)})
            for candidate in candidates
        ] if note else candidates

    overrides.replace(MemoryVault, "_format_trajectory", format_experience)
    overrides.replace(MemoryVault, "distill_candidates", distill_observations)
