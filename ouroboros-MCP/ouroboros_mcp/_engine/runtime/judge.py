"""Judge - independent evaluator, split into two decoupled responsibilities.

Role in the three-role architecture: the Judge evaluates execution but NEVER
writes/deletes assets (the Manager executes its rulings). Its two jobs are
ORTHOGONAL and run at different granularities:

1. inspect_subtask()  -- runs at the END OF EACH SUBTASK. Two decoupled LLM
   passes with a hard information barrier:
     5.1 worker-facing (GROUND-TRUTH BLIND): subtask_outcome + diagnosis +
         handoff. Never sees GT, so the answer cannot leak into any field the
         worker/in-task-replan consumes. Correctness is judged from the IN-PLAY
         ASSETS (policies/memories), not from GT.
     5.2 asset hygiene (GT-AWARE on train): asset_verdicts only. GT is allowed
         because its output feeds ONLY the asset lifecycle, never the worker.
   Both passes run under read-only/frozen too (see judge.asset_pass_in_readonly),
   because a frozen run still RECORDS 5.2's contribution markers; what frozen
   blocks is the rest of the asset lifecycle (amend/retire/promote/forge/pack).
   When no GT is supplied, 5.2 degrades to trajectory-only scrutiny.

2. grade_task()       -- runs ONCE at task end. Pure success/failure grade
   against ground_truth (semantic) or independent judgment. Does NOT touch
   assets (cleanup already happened per-subtask).

THE OBJECTIVE ANCHOR (verifier_score)
-------------------------------------
Both entry points optionally take a ``VerifierScore``: the benchmark's own
deterministic score for this episode. Before it existed, every input to the Judge
came from the agent's own trajectory, so the asset-curation loop had no external
reference and a wrong lesson could confirm itself. The score is passed as a
SCALAR only — the expected answer is never read (see ouroboros/core/verifier.py)
— and the prompts state that it outranks the trajectory's self-assessment.

A MISSING score is not a zero. ``VerifierScore`` distinguishes scored /
unjudgeable / error / disabled, and the rendered evidence tells the Judge
explicitly not to read an absent score as a low one. ``verifier_score=None``
reproduces the pre-change trajectory-only behavior exactly, which is what the
ablation switch (``verifier.enabled: false``) produces.

KNOWN LIMITATION — the score reaches grade_task, not inspect_subtask
--------------------------------------------------------------------
``inspect_subtask`` ACCEPTS a score and its prompt uses it, but in the current
Worker loop nothing passes one: the per-subtask passes run DURING the episode,
before the deliverable is complete, so no score exists yet for them. The score
arrives only at task end and therefore anchors ``grade_task`` (and, through the
task grade, the memory the Manager distills). The per-subtask asset rulings
—``contribution`` and ``amendments``— are still trajectory-and-GT based.

This is stated rather than papered over because it bounds the claim: the objective
anchor currently constrains the TASK-LEVEL grade, not every asset ruling. Closing
it needs a task-end asset re-audit, which is deliberately not built here.

SubtaskTrajectory + assets_in_play -> inspect_subtask -> SubtaskVerdict -> Manager
Task + final_answer                -> grade_task      -> TaskVerdict (metric only)
"""

from __future__ import annotations

import json
import logging
from typing import Any, Optional

from ouroboros_mcp._engine.core.clock import now as _clock_now
from ouroboros_mcp._engine.core.config import get_settings
from ouroboros_mcp._engine.core.delivery import DeliveryContract, check_delivery
from ouroboros_mcp._engine.core.llm import LLMClient
from ouroboros_mcp._engine.core.parsing import extract_json
from ouroboros_mcp._engine.core.prompts import (
    JUDGE_SUBTASK_VERIFIER,
    JUDGE_TASK_ASSET_REVIEW,
    build_judge_subtask_assets_system,
    build_judge_subtask_ground_truth,
    build_judge_subtask_system,
    build_judge_task_grade_system,
)
from ouroboros_mcp._engine.core.verifier import VerifierScore, render_for_judge
from ouroboros_mcp._engine.core.schemas import (
    AgentStep,
    AssetAction,
    AssetKind,
    AssetVerdict,
    Experience,
    SubtaskVerdict,
    Task,
    TaskOutcome,
    TaskVerdict,
)

logger = logging.getLogger(__name__)


async def _gather_retry_failed_once(*factories):
    """Run independent requests together, retrying only failed items once.

    Successful results are retained. Cancellation propagates without issuing
    compensation requests.
    """
    import asyncio

    results = list(await asyncio.gather(
        *(factory() for factory in factories), return_exceptions=True
    ))
    for idx, result in enumerate(results):
        if isinstance(result, asyncio.CancelledError):
            raise result
        if not isinstance(result, BaseException):
            continue
        results[idx] = await factories[idx]()
    return results

# =============================================================================
# Constrained-decoding tool schemas (vLLM named-function tool_choice)
# =============================================================================
# These pin the fixed-shape verdict outputs to a JSON schema so vLLM masks
# tokens during decoding — enum/type are enforced at generation time, killing
# the free-text JSON parse failures seen on local Qwen3.5-9B. Prompts still
# describe the expected shape so model intent aligns with the grammar; the
# fallbacks in the _parse_* methods stay as a safety net (constrained decoding
# guarantees VALID JSON, not a correct answer, and ~1/10 turns return empty).

# 5.1 worker-facing subtask verdict (GT-blind): outcome enum + free-text fields.
SUBTASK_VERDICT_TOOL = {
    "type": "function",
    "function": {
        "name": "record_subtask_verdict",
        "description": "Record the worker-facing verdict for one inspected subtask.",
        "parameters": {
            "type": "object",
            "properties": {
                "subtask_outcome": {
                    "type": "string",
                    "enum": ["success", "failure"],
                    "description": "success only if this subtask produced a usable result.",
                },
                "diagnosis": {
                    "type": "string",
                    "description": "What happened; if it failed, the specific cause.",
                },
                "handoff": {
                    "type": "string",
                    "description": "Substantive results the next subtask needs; empty if none.",
                },
            },
            "required": ["subtask_outcome", "diagnosis", "handoff"],
            "additionalProperties": False,
        },
    },
}

# Task-level final grade: outcome enum + diagnosis + optional calibration memory.
TASK_VERDICT_TOOL = {
    "type": "function",
    "function": {
        "name": "record_task_verdict",
        "description": "Record the final success/failure grade for a completed task.",
        "parameters": {
            "type": "object",
            "properties": {
                "outcome": {
                    "type": "string",
                    "enum": ["success", "partial", "failure"],
                    "description": "Grade of the task against the ground truth / independent judgment.",
                },
                "diagnosis": {
                    "type": "string",
                    "description": "Why this grade; if not success, what was missing.",
                },
                "memory": {
                    "type": "string",
                    "description": "One short reusable calibration tip when NOT success; empty string on success.",
                },
            },
            "required": ["outcome", "diagnosis", "memory"],
            "additionalProperties": False,
        },
    },
}


# Tool inputs can be large (a whole script, a table dump). Clip so the evidence
# view stays readable while still showing WHERE the call operated -- the paths are
# near the start, which is the part that matters for attribution.
_MAX_TOOL_INPUT_CHARS = 400


def _clip_tool_input(tool_input) -> str:
    """One-line, clipped rendering of a tool call's arguments."""
    try:
        text = tool_input if isinstance(tool_input, str) else json.dumps(
            tool_input, ensure_ascii=False, default=str
        )
    except Exception:  # noqa: BLE001 - evidence formatting must never fail a grade
        text = str(tool_input)
    text = " ".join(text.split())
    if len(text) > _MAX_TOOL_INPUT_CHARS:
        text = text[:_MAX_TOOL_INPUT_CHARS] + "...[clipped]"
    return text


def _date_anchor() -> str:
    """A current-date preamble for the Judge's LLM calls.

    The Judge reasons about factuality (5.1 handoff, 5.2 asset scrutiny, task
    grading) but its prompts historically carried NO reference date, so it
    inherited the model's training-cutoff intuition and mislabeled recent-but-
    real events (dates in the dataset's 2025-2026 window) as "impossible future
    dates" / hallucinations — overturning a correct executor result. Anchoring
    "now" here mirrors the Executor (worker.py) and closes that gap. The second
    line is the explicit guard against the future-date failure mode.
    """
    today = _clock_now().strftime("%Y-%m-%d")
    return (
        f"Current date: {today}. Judge factuality against THIS date: a date at or "
        f"before it is past/present, NOT a future date. Do NOT treat a recent real "
        f"event, or a tool result reporting one, as fabricated/hallucinated merely "
        f"because it post-dates your training knowledge; only a date strictly after "
        f"{today} is genuinely 'in the future'."
    )


class Judge:
    """Independent evaluator. Two responsibilities, both never writing assets
    (the Manager executes its rulings):
    - inspect_subtask(): per-subtask, two GT-decoupled passes (5.1 worker-facing
      correctness signal + 5.2 asset hygiene).
    - grade_task(): one task-level success/failure grade.
    See the module docstring for the full split.
    """

    def __init__(
        self,
        llm_client: Optional[LLMClient] = None,
    ):
        self._llm = llm_client or LLMClient()
        cfg = get_settings().judge
        self._temperature = cfg.temperature
        self._max_tokens = cfg.max_tokens  # None => model default (reasoning-friendly)
        # Per-phase thinking budget for the Judge's LLM calls (None => model
        # default). Built once into the extra_body shape LLMClient forwards.
        _budget = cfg.thinking_budget_tokens
        self._thinking_extra_body = (
            {"thinking": {"budget_tokens": _budget}} if _budget else None
        )

    # ------------------------------------------------------------------
    # 1. Subtask inspection (two passes: 5.1 GT-blind worker signal +
    #    5.2 GT-aware asset hygiene). No truncation.
    # ------------------------------------------------------------------
    async def inspect_subtask(
        self,
        subtask_desc: str,
        subtask_trajectory: list[AgentStep],
        assets_in_play: Optional[dict[str, list[dict[str, Any]]]] = None,
        ground_truth: Optional[str] = None,
        readonly: bool = False,
        verifier_score: Optional[VerifierScore] = None,
    ) -> SubtaskVerdict:
        """Inspect ONE subtask right after it runs, in TWO decoupled passes.

        Node 5 is split into two independent LLM calls with a hard information
        barrier between them:

        - Pass 5.1 (worker-facing, GROUND-TRUTH BLIND): produces
          `subtask_outcome` + `diagnosis` + `handoff`. These three fields flow
          downstream to the executing agent / in-task replan, so this call is
          NEVER given the ground truth — the answer cannot leak into them by
          construction. Correctness is judged from the IN-PLAY ASSETS
          (policies/memories) and the trajectory evidence, not from GT.
        - Pass 5.2 (asset hygiene, GT-AWARE on train): produces
          `asset_verdicts` (contribution + surgical amendments). Its output
          feeds ONLY the asset lifecycle (governance counters + amend), never
          the worker, so a supplied ground truth is supervision, not leakage.

        The two passes run concurrently. Pass 5.2 runs on read-only / frozen runs
        too, unless ``judge.asset_pass_in_readonly`` is turned off. Under frozen
        the Manager still applies the CONTRIBUTION markers (mirrored into the
        assets' frozen_* counters) but nothing else — no amend, no retire, no
        promotion. When no ground truth is supplied, 5.2 degrades gracefully to
        trajectory-only asset scrutiny.

        Args:
            subtask_desc: The subtask instruction.
            subtask_trajectory: The full step list produced by THIS subtask
                (short; no truncation applied).
            assets_in_play: Assets used this subtask:
                {"memories":[{ref,content,type}...], "skills":[{ref,tools,abstract}...],
                 "tools":[{ref,description,source}...]}. Only these are eligible
                for keep/amend (subtask level never retires).
            ground_truth: Optional task ground truth. Passed ONLY into pass 5.2
                (asset scrutiny). It never reaches pass 5.1, hence never reaches
                a worker-facing field. When None, 5.2 falls back to
                trajectory-only scrutiny.
            verifier_score: Optional objective score for this episode. Like the
                ground truth it goes ONLY into pass 5.2, so it cannot reach a
                worker-facing field — but unlike the ground truth it is a SCALAR
                and reveals no answer. It anchors the asset rulings on what
                actually happened instead of on the trajectory's self-report.
                None (or an unscored status) => trajectory-only scrutiny, and the
                prompt says so explicitly rather than letting silence read as 0.

        Returns:
            SubtaskVerdict(subtask_outcome, diagnosis, asset_verdicts, handoff).
        """
        assets_in_play = assets_in_play or {}
        traj_text = self._format_trajectory(subtask_trajectory)
        assets_text = self._format_assets(assets_in_play)

        # -- Pass 5.1: worker-facing correctness signal (GT-BLIND). --
        worker_user_parts = [
            f"Subtask: {subtask_desc}",
            f"\nSubtask trajectory:\n{traj_text}",
            f"\nAssets in play this subtask:\n{assets_text}",
        ]
        # Constrained decoding for 5.1: the subtask_outcome enum is enforced at
        # decode time (the field that drives replan), so it can never fail to
        # parse. diagnosis/handoff remain free strings within the same call.
        def worker_call():
            return self._llm.constrained_tool_call(
                messages=[
                    {"role": "system",
                     "content": f"{_date_anchor()}\n\n{build_judge_subtask_system()}"},
                    {"role": "user", "content": "\n".join(worker_user_parts)},
                ],
                tool_schema=SUBTASK_VERDICT_TOOL,
                temperature=self._temperature, max_tokens=self._max_tokens,
                phase="judge.inspect_subtask",
                **({"extra_body": dict(self._thinking_extra_body)} if self._thinking_extra_body else {}),
            )

        # -- Pass 5.2: asset hygiene (GT-AWARE on train). Runs under read-only too
        # (judge.asset_pass_in_readonly, on by default): frozen runs record the
        # contribution markers. Degrades to trajectory-only scrutiny when no GT. --
        asset_traj_text, asset_evidence_mode = self._asset_evidence_view(
            subtask_trajectory, assets_in_play
        )
        asset_user_parts = [
            f"Subtask: {subtask_desc}",
            f"\nSubtask trajectory ({asset_evidence_mode} evidence):\n{asset_traj_text}",
            f"\nAssets in play this subtask:\n{assets_text}",
        ]
        asset_system = build_judge_subtask_assets_system()
        # The objective anchor. Rendered into the 5.2 pass ONLY (it never reaches
        # 5.1, so it cannot reach a worker-facing field). The rendering is empty
        # for a DISABLED score, so the ablation path is byte-identical to the
        # pre-change prompt; an UNJUDGEABLE/ERROR status renders an explicit "no
        # score available" so the Judge cannot mistake absence for a zero.
        verifier_evidence = render_for_judge(verifier_score)
        if verifier_evidence:
            asset_user_parts.append(f"\n{verifier_evidence}")
            asset_system += JUDGE_SUBTASK_VERIFIER
        if ground_truth:
            asset_user_parts.append(
                "\nCorrect answer (ground truth) — for memory scrutiny "
                f"ONLY:\n{ground_truth}"
            )
            asset_system += build_judge_subtask_ground_truth()
        def asset_call():
            return self._llm.chat(
                messages=[
                    {"role": "system", "content": f"{_date_anchor()}\n\n{asset_system}"},
                    {"role": "user", "content": "\n".join(asset_user_parts)},
                ],
                temperature=self._temperature, max_tokens=self._max_tokens,
                phase="judge.inspect_subtask_assets",
                **({"extra_body": dict(self._thinking_extra_body)} if self._thinking_extra_body else {}),
            )

        task_end = getattr(get_settings().manager.evolution, "asset_feedback_mode", "subtask") == "task_end"
        run_asset_pass = not task_end and (not readonly or get_settings().judge.asset_pass_in_readonly)
        if run_asset_pass:
            worker_args, asset_resp = await _gather_retry_failed_once(
                worker_call, asset_call
            )
        else:
            worker_args = await worker_call()
            asset_resp = None

        verdict = self._worker_verdict_from_args(worker_args)
        if asset_resp is not None:
            verdict.asset_verdicts = self._parse_asset_verdicts_response(
                asset_resp.content, assets_in_play
            )

        logger.info(
            f"Judge.inspect_subtask: outcome={verdict.subtask_outcome.value}, "
            f"verifier={(verifier_score.status.value if verifier_score else 'none')}, "
            f"asset_verdicts={len(verdict.asset_verdicts)} "
            f"(amend={sum(1 for a in verdict.asset_verdicts if a.action == AssetAction.AMEND)}, "
            f"harmful={sum(1 for a in verdict.asset_verdicts if a.contribution == 'harmful')})"
        )
        return verdict

    async def inspect_task_assets(
        self, task, experience, verdict, *, assets_in_play, candidates,
        verifier_score=None,
    ) -> dict[str, Any]:
        """Review old assets and every candidate with final, authoritative feedback."""
        feedback = getattr(experience, "feedback_score", None) or getattr(experience, "verifier_score", None)
        if verifier_score is not None:
            feedback = verifier_score.as_record() if hasattr(verifier_score, "as_record") else verifier_score
        if not (isinstance(feedback, dict) and feedback.get("status") == "scored") and task.ground_truth is None:
            return {"status": "no_feedback", "asset_verdicts": [],
                    "approved_candidate_ids": [], "candidate_reviews": []}
        visible_feedback = dict(feedback) if isinstance(feedback, dict) else feedback
        if isinstance(visible_feedback, dict):
            visible_feedback.pop("recorded_failed_checks", None)
        prompt = {
            "task": task.query, "final_answer": experience.final_answer,
            "final_outcome": getattr(verdict.outcome, "value", verdict.outcome),
            "final_diagnosis": getattr(verdict, "diagnosis", ""),
            "objective_feedback": visible_feedback, "ground_truth": task.ground_truth,
            "asset_preview_available": bool((experience.asset_review or {}).get("asset_preview_available")),
            "planning": getattr(experience, "planner_records", []) or [],
            "planning_assets": getattr(experience, "planning_assets", {}) or {},
            "trajectory": self._format_trajectory(
                [AgentStep(**step) if isinstance(step, dict) else step for step in experience.trajectory],
                include_tool_output=True,
            ),
            "old_assets": assets_in_play, "new_candidates": candidates,
        }
        try:
            response = await self._llm.chat(
                messages=[{"role": "system", "content": f"{_date_anchor()}\n\n{JUDGE_TASK_ASSET_REVIEW}"},
                          {"role": "user", "content": json.dumps(prompt, ensure_ascii=False, default=str)}],
                temperature=self._temperature, max_tokens=self._max_tokens,
                phase="judge.inspect_task_assets",
                **({"extra_body": dict(self._thinking_extra_body)} if self._thinking_extra_body else {}),
            )
            parsed = json.loads(extract_json(response.content))
            return self._parse_task_asset_review(parsed, assets_in_play, candidates)
        except Exception as exc:
            logger.warning("Task asset review failed: %s", exc)
            return {"status": "review_failed", "asset_verdicts": [],
                    "approved_candidate_ids": [], "candidate_reviews": []}

    def _parse_task_asset_review(self, parsed, assets_in_play, candidates):
        """Malformed, omitted, duplicate, and unknown approvals never authorize writes."""
        rejected = {"status": "review_failed", "asset_verdicts": [],
                    "approved_candidate_ids": [], "candidate_reviews": []}
        if (not isinstance(parsed, dict) or not isinstance(parsed.get("asset_verdicts"), list)
                or not isinstance(parsed.get("candidate_reviews"), list)):
            return rejected
        counts = {}
        for item in parsed["asset_verdicts"]:
            if isinstance(item, dict):
                key = (str(item.get("kind", "")), str(item.get("ref", "")))
                counts[key] = counts.get(key, 0) + 1
        unique = [item for item in parsed["asset_verdicts"] if isinstance(item, dict)
                  and counts[(str(item.get("kind", "")), str(item.get("ref", "")))] == 1]
        verdicts = self._parse_asset_verdicts(unique, assets_in_play)
        candidate_ids = {str(item.get("candidate_id", "")) for item in candidates}
        reviews = {}
        duplicates = set()
        for item in parsed["candidate_reviews"]:
            if not isinstance(item, dict):
                continue
            cid = str(item.get("candidate_id", ""))
            if cid not in candidate_ids:
                continue
            if cid in reviews:
                duplicates.add(cid)
            reviews[cid] = item
        normalized = []
        approved = []
        for cid in sorted(candidate_ids):
            item = reviews.get(cid, {})
            evidence = str(item.get("evidence", "") or "").strip()
            allow = cid not in duplicates and item.get("decision") == "approve" and bool(evidence)
            normalized.append({"candidate_id": cid, "decision": "approve" if allow else "reject",
                               "evidence": evidence or "missing or invalid explicit review"})
            if allow:
                approved.append(cid)
        return {"status": "reviewed", "asset_verdicts": verdicts,
                "approved_candidate_ids": approved, "candidate_reviews": normalized}

    # ------------------------------------------------------------------
    # 2. Task grading (success/failure only, GT optional, no asset rulings)
    # ------------------------------------------------------------------
    async def grade_task(
        self,
        task: Task,
        trajectory: list[AgentStep],
        final_answer: Optional[str] = None,
        subtask_records: Optional[list[dict[str, Any]]] = None,
        verifier_score: Optional[VerifierScore] = None,
    ) -> TaskVerdict:
        """Grade the overall task once at the end (metric + replan signal only).

        ``verifier_score`` supplies the benchmark's own deterministic verdict. It
        is shown as authoritative evidence, and when it carries a real score the
        grade is additionally RECONCILED to it in code (see
        ``_reconcile_with_verifier``) — an LLM told a number is authoritative
        still sometimes argues with it, and the number is the one the benchmark
        will report. An unscored status changes nothing: the LLM grade stands.
        """
        cfg = get_settings().judge
        work_dir = str((task.context or {}).get("work_dir", "") or "")
        compact_text = self._format_task_grade_evidence(
            final_answer, subtask_records or [], trajectory, work_dir=work_dir
        )
        use_compact = bool(cfg.compact_task_grade_evidence and compact_text)
        traj_text = compact_text if use_compact else self._format_trajectory(trajectory)

        # Deterministic delivery findings (missing required fence, required path
        # never touched in the real sandbox). Facts, computed by code: an LLM
        # reading the transcript reliably MISSES these and grades such answers
        # "success", so they are detected mechanically rather than asked for.
        contract = DeliveryContract.from_context(task.context)
        delivery_evidence = ""
        if contract is not None:
            delivery_evidence = check_delivery(
                final_answer, contract, trajectory
            ).as_evidence()

        # Objective score, rendered before the trajectory so it frames the read
        # rather than arriving as an afterthought. Empty string when the reward is
        # not in the loop, which keeps the ablation prompt unchanged.
        verifier_evidence = render_for_judge(verifier_score)

        user_parts = [f"Task: {task.query}"]
        if task.ground_truth:
            user_parts.append(f"\nCorrect answer (ground truth):\n{task.ground_truth}")
        if final_answer:
            user_parts.append(f"\nAgent's final answer:\n{final_answer}")
        if verifier_evidence:
            user_parts.append(f"\n{verifier_evidence}")
        if delivery_evidence:
            user_parts.append(f"\n{delivery_evidence}")
        user_parts.append(f"\nExecution trajectory:\n{traj_text}")

        messages = [
            {"role": "system", "content": f"{_date_anchor()}\n\n{build_judge_task_grade_system()}"},
            {"role": "user", "content": "\n".join(user_parts)},
        ]

        # Constrained decoding: force a schema-valid record_task_verdict call so
        # the outcome enum is guaranteed parseable.
        args = await self._llm.constrained_tool_call(
            messages, TASK_VERDICT_TOOL,
            temperature=self._temperature, max_tokens=self._max_tokens,
            phase="judge.grade_task",
            **({"extra_body": dict(self._thinking_extra_body)} if self._thinking_extra_body else {}),
        )
        verdict = self._task_verdict_from_args(args)
        # A COMPACT verdict may be caused by omitted evidence, so it is re-graded
        # once on the complete trajectory. Both outcome directions get the same
        # second look — see JudgeConfig.recheck_compact_success for why.
        recheck_success = get_settings().judge.recheck_compact_success
        needs_full_recheck = use_compact and (
            verdict.outcome != TaskOutcome.SUCCESS or recheck_success
        )
        if needs_full_recheck:
            full_parts = [f"Task: {task.query}"]
            if task.ground_truth:
                full_parts.append(f"\nCorrect answer (ground truth):\n{task.ground_truth}")
            if final_answer:
                full_parts.append(f"\nAgent's final answer:\n{final_answer}")
            if verifier_evidence:
                # Same reason as the delivery findings below: the retry recovers
                # from OMITTED evidence, so dropping the authoritative score here
                # would make the fallback grade on strictly less information.
                full_parts.append(f"\n{verifier_evidence}")
            if delivery_evidence:
                # Carried into the fallback too: the retry exists to recover from
                # OMITTED evidence, so it must not drop this.
                full_parts.append(f"\n{delivery_evidence}")
            full_parts.append(
                f"\nExecution trajectory (full fallback):\n"
                f"{self._format_trajectory(trajectory)}"
            )
            args = await self._llm.constrained_tool_call(
                [
                    {"role": "system", "content": f"{_date_anchor()}\n\n{build_judge_task_grade_system()}"},
                    {"role": "user", "content": "\n".join(full_parts)},
                ],
                TASK_VERDICT_TOOL,
                temperature=self._temperature, max_tokens=self._max_tokens,
                phase="judge.grade_task_full_fallback",
                **({"extra_body": dict(self._thinking_extra_body)} if self._thinking_extra_body else {}),
            )
            verdict = self._task_verdict_from_args(args)
        verdict = self._reconcile_with_verifier(verdict, verifier_score)
        logger.info(
            f"Judge.grade_task: outcome={verdict.outcome.value}, "
            f"has_memory={bool(verdict.memory)}, has_gt={task.ground_truth is not None}, "
            f"verifier={(verifier_score.status.value if verifier_score else 'none')}"
        )
        return verdict

    @staticmethod
    def _reconcile_with_verifier(
        verdict: TaskVerdict, score: Optional[VerifierScore]
    ) -> TaskVerdict:
        """Force the recorded grade to agree with a REAL objective score.

        The prompt already tells the Judge the score is authoritative, but an LLM
        handed a 0 and a fluent transcript still sometimes grades "success". The
        benchmark will report the number, so the recorded outcome is made to match
        it here, in code, and the override is stated in the diagnosis so a case
        study can see it happened.

        Deliberately inert unless there is a real score: an UNJUDGEABLE / ERROR /
        DISABLED status leaves the LLM grade untouched. Coercing those to FAILURE
        is the exact bug this design exists to avoid — it would punish the agent
        for a harness fault and then feed that punishment into asset curation.
        Disable via ``verifier.override_task_grade: false`` to keep the LLM grade
        as the recorded one while still showing the score to the Judge.
        """
        if score is None or not score.has_score:
            return verdict
        if not get_settings().verifier.override_task_grade:
            return verdict
        norm = score.normalized
        if norm is None:
            return verdict
        if norm >= 1.0:
            forced = TaskOutcome.SUCCESS
        elif norm <= 0.0:
            forced = TaskOutcome.FAILURE
        else:
            forced = TaskOutcome.PARTIAL
        if forced == verdict.outcome:
            return verdict
        logger.info(
            f"Judge.grade_task: objective score {score.score}/{score.max_score} "
            f"overrides the LLM grade {verdict.outcome.value} -> {forced.value}."
        )
        verdict.diagnosis = (
            f"{verdict.diagnosis}\n[objective verifier] score="
            f"{score.score}/{score.max_score}; recorded grade set to "
            f"{forced.value} (LLM had graded {verdict.outcome.value})."
        ).strip()
        verdict.outcome = forced
        # A forced non-success with no tip would silently skip the calibration
        # memory the failure path exists to produce; a forced success must not
        # carry one (the shape the prompt reserves for failures).
        if forced == TaskOutcome.SUCCESS:
            verdict.memory = ""
        return verdict

    def _asset_evidence_view(
        self,
        trajectory: list[AgentStep],
        assets_in_play: dict[str, list[dict[str, Any]]],
    ) -> tuple[str, str]:
        """Select compact asset-related evidence, or conservatively use all."""
        if not get_settings().judge.compact_asset_evidence:
            return self._format_trajectory(trajectory), "full-legacy"
        has_failure = any(
            step.tool_result is not None and not step.tool_result.success
            for step in trajectory
        )
        has_tool_error = any(
            step.tool_result is not None
            and bool(step.tool_result.error or "error" in (step.tool_result.output or "").lower())
            for step in trajectory
        )
        # Evolved/synthesized assets are treated as new/less-established and
        # therefore retain the complete trace. Unknown source also fails safe.
        tools = assets_in_play.get("tools", [])
        has_new_asset = any(
            str(t.get("source", "")).lower() not in {"builtin", "base", "seed"}
            for t in tools
        )
        if has_failure or has_tool_error or has_new_asset:
            return self._format_trajectory(trajectory), "full-fallback"

        asset_refs = {
            str(item.get("ref", "")).casefold()
            for items in assets_in_play.values() for item in items
            if item.get("ref")
        }
        selected: list[AgentStep] = []
        for step in trajectory:
            text = " ".join([
                step.content or "",
                step.tool_name or "",
                json.dumps(step.tool_input or {}, ensure_ascii=False, default=str),
            ]).casefold()
            if step.tool_result is not None or any(ref in text for ref in asset_refs):
                selected.append(step)
        # Include the final model conclusion even when no asset ref is repeated.
        model_steps = [
            step for step in trajectory
            if step.content and step.step_type.value in {"thought", "observation"}
            and step.content_source is not None
            and step.content_source.value == "model_text"
        ]
        if model_steps and model_steps[-1] not in selected:
            selected.append(model_steps[-1])
        if not selected:
            return self._format_trajectory(trajectory), "full-insufficient"
        return self._format_trajectory(selected, include_tool_output=True), "compact"

    @staticmethod
    def _format_task_grade_evidence(
        final_answer: Optional[str],
        subtask_records: list[dict[str, Any]],
        trajectory: list[AgentStep],
        work_dir: str = "",
    ) -> str:
        """Final answer + subtask conclusions + actual tool execution summary.

        Tool lines carry their INPUT as well as their result. Without it the Judge
        cannot tell WHERE a call operated: a tool succeeding on the HOST reads
        identically to one succeeding inside the graded sandbox, and work done in
        the wrong place gets graded as success.
        """
        lines: list[str] = []
        if final_answer:
            lines.append(f"Final answer:\n{final_answer}")
        if work_dir:
            lines.append(
                f"Task scratch dir (NOT the graded environment): {work_dir}\n"
                "Grading inspects the task's own sandbox. Evidence produced anywhere "
                "else does not show the graded environment changed."
            )
        for rec in subtask_records:
            lines.append(
                f"Subtask {rec.get('index', '?')} [{rec.get('subtask_outcome') or 'unknown'}]: "
                f"{rec.get('description', '')}\n"
                f"Conclusion: {rec.get('handoff') or rec.get('result') or '(none)'}\n"
                f"Diagnosis: {rec.get('diagnosis') or '(none)'}"
            )
        tool_lines = []
        for step in trajectory:
            if step.tool_result is None:
                continue
            result = step.tool_result
            status = "OK" if result.success else "FAIL"
            summary = (result.error or result.output or "").strip()
            name = step.tool_name or result.tool_name or "tool"
            call = ""
            if step.tool_input:
                call = f" input={_clip_tool_input(step.tool_input)}"
            tool_lines.append(f"- {name} [{status}]{call}: {summary}")
        if tool_lines:
            lines.append("Actual tool executions:\n" + "\n".join(tool_lines))
        return "\n\n".join(lines)

    # ------------------------------------------------------------------
    # Formatting helpers (NO truncation of inputs fed to the Judge)
    # ------------------------------------------------------------------
    @staticmethod
    def _format_trajectory(
        trajectory: list[AgentStep], include_tool_output: bool = False
    ) -> str:
        """Format a trajectory for the Judge. No step-count or per-step
        character truncation: subtask-level context is short by construction,
        and task grading must see the whole picture."""
        lines = []
        for i, step in enumerate(trajectory):
            prefix = f"Step {i} [{step.step_type.value}]"
            content = step.content
            if step.tool_name:
                prefix += f" (tool: {step.tool_name})"
            if step.tool_result:
                status = "OK" if step.tool_result.success else "FAIL"
                extra = (
                    step.tool_result.error
                    if step.tool_result.error
                    else (step.tool_result.output if include_tool_output else "")
                )
                content += f" -> [{status}] {extra}"
            lines.append(f"{prefix}: {content}")
        return "\n".join(lines)

    @staticmethod
    def _format_assets(assets_in_play: dict[str, list[dict[str, Any]]]) -> str:
        """Render in-play assets so the Judge can rule on each by ref.

        No truncation of asset content: a memory's misleading clause may be
        anywhere in its text, so the Judge must see all of it.
        """
        # Length budget at which an evolved skill becomes eligible for the
        # periodic compaction sweep. Surfaced so the Judge can warn that a near-
        # full skill will trigger an extra compaction if amendments grow it more.
        try:
            trigger_chars = int(get_settings().manager.evolution.skill_compaction.trigger_chars or 0)
        except Exception:
            trigger_chars = 0
        warn_at = int(trigger_chars * 0.95) if trigger_chars > 0 else 0
        # Same treatment for memories: amend is the only way to fix a wrong
        # boundary, so corrections pile onto the body and one entry reached 132k
        # chars over 374 amends. Showing the current size against the ceiling is
        # what lets the Judge choose replace/remove over another append.
        try:
            mem_max_chars = int(
                get_settings().manager.evolution.memory_vault.memory_max_chars or 0
            )
        except Exception:
            mem_max_chars = 0

        lines: list[str] = []
        memories = assets_in_play.get("memories", [])
        skills = assets_in_play.get("skills", [])
        tools = assets_in_play.get("tools", [])

        if memories:
            lines.append("Injected memories:")
            for m in memories:
                # Surface how many times this memory's body was already rewritten
                # in place (only when >=1). A repeatedly-amended entry is likely a
                # broad, easily-recalled memory that different tasks keep bending
                # toward their own case — see the discipline note in the system
                # prompt. Neutral, task-agnostic wording.
                n_amend = int(m.get("amend_count", 0) or 0)
                amend_note = f" (amended {n_amend} times before)" if n_amend >= 1 else ""
                mchars = len(m.get("content", "") or "")
                over = (
                    f" [{mchars} chars, OVER the {mem_max_chars}-char budget: "
                    f"rewrite it shorter with replace/remove; do NOT append]"
                    if mem_max_chars and mchars > mem_max_chars else ""
                )
                lines.append(
                    f"  - [memory] ref={m.get('ref','')} ({m.get('type','')})"
                    f"{amend_note}{over}: {m.get('content','')}"
                )
        try:
            body_chars = int(get_settings().judge.skill_body_chars or 0)
        except Exception:
            body_chars = 0
        if skills:
            lines.append("Injected skills:")
            for s in skills:
                ichars = int(s.get("instructions_chars", 0) or 0)
                near_full = (
                    f" [WARNING: this skill is already {ichars} chars, near the "
                    f"{trigger_chars}-char compaction budget — do NOT grow it with "
                    f"a verbose amendment; a further append will trigger an extra "
                    f"compaction pass. Only add a minimal missing qualifier.]"
                    if warn_at and ichars >= warn_at else ""
                )
                lines.append(
                    f"  - [skill] ref={s.get('ref','')} tools={s.get('tools',[])}: "
                    f"{s.get('abstract','')}{near_full}"
                )
                body = (s.get("instructions") or "").strip()
                if body and body_chars > 0:
                    clipped = body[:body_chars]
                    if len(body) > body_chars:
                        clipped += f"\n    [... {len(body) - body_chars} more chars]"
                    lines.append("    Body:\n    " + clipped.replace("\n", "\n    "))
        if tools:
            lines.append("Tools called:")
            for t in tools:
                lines.append(
                    f"  - [tool] ref={t.get('ref','')} ({t.get('source','')}): "
                    f"{t.get('description','')}"
                )
        return "\n".join(lines) if lines else "(none)"

    # ------------------------------------------------------------------
    # Experience packaging (NO writes)
    # ------------------------------------------------------------------
    def build_experience(
        self,
        task: Task,
        trajectory: list[AgentStep],
        outcome: TaskOutcome,
    ) -> Experience:
        """Build an Experience object from a trajectory (NO writes).

        The Judge does not write any asset — it only packages the raw
        Experience. Manager owns distillation, memory writes, skill packing,
        tool scoring, and asset deletions.
        """
        total_tokens = sum(step.token_usage for step in trajectory)
        return Experience(
            task_id=task.id,
            trajectory=[step.model_dump(mode="json") for step in trajectory],
            outcome=outcome,
            token_usage=total_tokens,
        )

    # ------------------------------------------------------------------
    # Parsing
    # ------------------------------------------------------------------
    def _parse_worker_verdict(self, raw_response: str) -> SubtaskVerdict:
        """Parse the worker-facing pass (5.1): outcome + diagnosis + handoff.

        `subtask_outcome` is a binary success/failure signal. Any legacy
        "partial" (or any non-"success" value) collapses to FAILURE — a subtask
        that did not clearly reach the correct, well-supported conclusion is not
        a success. Unparseable responses fail safe to SUCCESS (no spurious
        replan). Asset verdicts are NOT parsed here — they come from pass 5.2.
        """
        try:
            parsed = json.loads(extract_json(raw_response))
            raw_outcome = str(parsed.get("subtask_outcome", "success")).strip().lower()
            outcome = TaskOutcome.SUCCESS if raw_outcome == "success" else TaskOutcome.FAILURE
            return SubtaskVerdict(
                subtask_outcome=outcome,
                diagnosis=self._coerce_str(parsed.get("diagnosis", "")),
                handoff=self._coerce_str(parsed.get("handoff", "")),
            )
        except (json.JSONDecodeError, KeyError, TypeError, ValueError) as e:
            logger.warning(f"Failed to parse worker subtask verdict: {e}")
            # Fail-safe: assume the subtask was fine and touch nothing.
            return SubtaskVerdict(
                subtask_outcome=TaskOutcome.SUCCESS,
                diagnosis="Failed to parse subtask verdict",
            )

    def _worker_verdict_from_args(self, args: Optional[dict[str, Any]]) -> SubtaskVerdict:
        """Build the 5.1 SubtaskVerdict from a constrained-decoding tool-call dict.

        `subtask_outcome` is enum-constrained to success/failure at decode time,
        so no string coercion of the outcome is needed. When `args` is None (the
        empty-turn quirk survived retries) fall back to SUCCESS — the same
        fail-safe as the legacy text path (no spurious replan).
        """
        if not args:
            logger.warning("inspect_subtask returned no tool_call after retries; assuming success.")
            return SubtaskVerdict(
                subtask_outcome=TaskOutcome.SUCCESS,
                diagnosis="Failed to parse subtask verdict",
            )
        raw_outcome = str(args.get("subtask_outcome", "success")).strip().lower()
        outcome = TaskOutcome.SUCCESS if raw_outcome == "success" else TaskOutcome.FAILURE
        return SubtaskVerdict(
            subtask_outcome=outcome,
            diagnosis=self._coerce_str(args.get("diagnosis", "")),
            handoff=self._coerce_str(args.get("handoff", "")),
        )

    @staticmethod
    def _coerce_str(val: Any) -> str:
        """Coerce a parsed field to a string. Models sometimes emit `handoff` or
        `diagnosis` as a nested JSON object/array instead of a string; serialize
        those rather than letting SubtaskVerdict validation blow up (which would
        null out the whole worker verdict — outcome/diagnosis/handoff all lost)."""
        if val is None:
            return ""
        if isinstance(val, str):
            return val
        if isinstance(val, (dict, list)):
            try:
                return json.dumps(val, ensure_ascii=False)
            except (TypeError, ValueError):
                return str(val)
        return str(val)

    def _parse_asset_verdicts_response(
        self,
        raw_response: str,
        assets_in_play: dict[str, list[dict[str, Any]]],
    ) -> list[AssetVerdict]:
        """Parse the asset-hygiene pass (5.2): {"asset_verdicts": [...]}."""
        try:
            parsed = json.loads(extract_json(raw_response))
            return self._parse_asset_verdicts(
                parsed.get("asset_verdicts", []), assets_in_play
            )
        except (json.JSONDecodeError, KeyError, TypeError) as e:
            logger.warning(f"Failed to parse asset verdicts: {e}")
            return []

    def _task_verdict_from_args(self, args: Optional[dict[str, Any]]) -> TaskVerdict:
        """Build a TaskVerdict from a constrained-decoding tool-call dict.

        `args` is already a schema-valid dict (outcome constrained to the enum),
        so no JSON parsing is needed. When `args` is None (the ~1/10 empty-turn
        that survived retries), fall back to the conservative FAILURE grade —
        same fail-safe as the legacy text path.
        """
        if not args:
            logger.warning("grade_task returned no tool_call after retries; failing safe.")
            return TaskVerdict(outcome=TaskOutcome.FAILURE, diagnosis="Failed to parse task verdict")
        try:
            outcome = TaskOutcome(str(args.get("outcome", "failure")))
        except ValueError:
            outcome = TaskOutcome.FAILURE
        return TaskVerdict(
            outcome=outcome,
            diagnosis=self._coerce_str(args.get("diagnosis", "")),
            memory=str(args.get("memory", "") or "").strip(),
        )

    def _parse_task_verdict(self, raw_response: str) -> TaskVerdict:
        try:
            parsed = json.loads(extract_json(raw_response))
            try:
                outcome = TaskOutcome(parsed.get("outcome", "failure"))
            except ValueError:
                outcome = TaskOutcome.FAILURE
            return TaskVerdict(
                outcome=outcome,
                diagnosis=self._coerce_str(parsed.get("diagnosis", "")),
                memory=str(parsed.get("memory", "") or "").strip(),
            )
        except (json.JSONDecodeError, KeyError, TypeError, ValueError) as e:
            logger.warning(f"Failed to parse task verdict: {e}")
            return TaskVerdict(outcome=TaskOutcome.FAILURE, diagnosis="Failed to parse task verdict")

    @staticmethod
    def _parse_asset_verdicts(
        raw: Any,
        assets_in_play: dict[str, list[dict[str, Any]]],
    ) -> list[AssetVerdict]:
        """Parse asset rulings, enforcing safety invariants:

        1. Only assets actually in play are eligible (a hallucinated ref is
           dropped, so it can never trigger an amend).
        2. `action` is DERIVED, never declared: an entry is AMEND only if it
           carries valid `amendments` (structured diff ops) OR a non-empty
           `amended_content` (legacy fallback); otherwise it is the inert KEEP.
           Subtask-level RETIRE does not exist — removal is governance-only.
        """
        verdicts: list[AssetVerdict] = []
        if not isinstance(raw, list):
            return verdicts

        valid_refs: dict[str, set[str]] = {
            "memory": {str(m.get("ref", "")) for m in assets_in_play.get("memories", [])},
            "skill": {str(s.get("ref", "")) for s in assets_in_play.get("skills", [])},
            "tool": {str(t.get("ref", "")) for t in assets_in_play.get("tools", [])},
        }

        for item in raw:
            if not isinstance(item, dict):
                continue
            try:
                kind = AssetKind(item.get("kind", ""))
            except ValueError:
                continue
            ref = str(item.get("ref", ""))
            if ref not in valid_refs.get(kind.value, set()):
                logger.debug(f"Judge ruled on a not-in-play {kind.value} ref={ref!r}; ignoring")
                continue
            evidence = str(item.get("evidence", "")).strip()

            # Parse structured amendments (new path) with legacy fallback.
            amendments_raw = item.get("amendments")
            amendments: list[dict] = []
            if isinstance(amendments_raw, list):
                for op in amendments_raw:
                    if not isinstance(op, dict):
                        continue
                    op_type = str(op.get("op", "")).strip().lower()
                    if op_type not in ("replace", "append", "remove"):
                        continue
                    parsed_op: dict = {"op": op_type}
                    if op_type in ("replace", "remove"):
                        target = str(op.get("target", "") or "").strip()
                        if not target:
                            continue  # replace/remove without target is useless
                        parsed_op["target"] = target
                    if op_type in ("replace", "append"):
                        content = str(op.get("content", "") or "").strip()
                        if not content:
                            continue  # replace/append without content is useless
                        parsed_op["content"] = content
                    amendments.append(parsed_op)

            amended_content = str(item.get("amended_content", "") or "").strip()
            amendment_target = None
            if kind == AssetKind.TOOL:
                raw_target = item.get("amendment_target")
                if raw_target is not None:
                    raw_target = str(raw_target).strip().lower()
                    if raw_target in ("description", "code"):
                        amendment_target = raw_target
                    else:
                        # An unknown edit surface must not be guessed.
                        amendments = []
                        amended_content = ""

            # Action is DERIVED, not declared: the Judge expresses "needs repair"
            # purely by attaching amendments, so an entry carrying usable
            # amendments (or legacy amended_content) is an AMEND and everything
            # else is the inert KEEP. There is no subtask-level RETIRE — removal is
            # governance-only, see Manager._execute_asset_verdicts.
            if amendments or amended_content:
                action = AssetAction.AMEND
            else:
                action = AssetAction.KEEP

            # CONTRIBUTION attribution (orthogonal to amendments). All three
            # kinds accumulate useful_count/harmful_count that periodic
            # governance reads. For a tool this is the only usefulness signal
            # there is — success_count only says the call did not raise, so a
            # tool that returns clean but task-irrelevant output is invisible
            # without it. A skill's usage_count is the same kind of blind
            # counter: it rises on every injection whether the playbook carried
            # the subtask or steered it wrong. Fail-safe to "neutral" for
            # unknown values.
            contribution = str(item.get("contribution", "neutral") or "neutral").strip().lower()
            # "core" is the pre-rename word for "useful". Kept as an INPUT alias:
            # the model occasionally drifts back to it, and historical
            # trajectories must stay replayable.
            if contribution == "core":
                contribution = "useful"
            if contribution not in ("useful", "harmful", "neutral"):
                contribution = "neutral"

            # WHICH answer a harmful asset pushed toward, in the dataset's own
            # vocabulary. Only meaningful alongside "harmful", so it is dropped
            # otherwise rather than carried as a stale label. The core does not
            # validate the value — it cannot, the vocabulary is the domain's; an
            # unrecognized one simply leaves the weighting at its neutral default.
            contribution_target = str(
                item.get("contribution_target", "") or ""
            ).strip()
            if contribution != "harmful":
                contribution_target = ""

            verdicts.append(AssetVerdict(
                kind=kind, ref=ref, action=action,
                evidence=evidence, amendments=amendments,
                amended_content=amended_content,
                amendment_target=amendment_target,
                contribution=contribution,
                contribution_target=contribution_target,
            ))
        return verdicts
