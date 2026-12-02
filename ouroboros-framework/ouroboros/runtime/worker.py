"""Worker - the execution role (Planner + Executor + orchestration).

Consolidates the three former runtime files into the single Worker role:
- SubTask / Planner: task decomposition + SOP retrieval.
- Executor: LLM native tool-call loop + builtin/synthesized tool execution.
- Worker: orchestrates Plan -> Execute, then hands the
  trajectory to the Judge and lets the Manager commit asset writes.

The Worker only executes; it never writes evolving assets directly.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
import time
import uuid
from datetime import datetime as _dt
from pathlib import Path
from typing import Any, Callable, Optional

from pydantic import BaseModel, Field

from ouroboros.core import patch as _patch
from ouroboros.core.config import get_settings
from ouroboros.core.clock import now_iso
from ouroboros.core.llm import LLMClient
from ouroboros.core.delivery import (
    DeliveryContract,
    absent_required_paths,
    check_delivery,
)
from ouroboros.core.parsing import decode_json_values
from ouroboros.core.prompts import (
    build_aggregator_system,
    build_executor_system,
    build_planner_system,
    build_planner_tag_block,
    build_rolling_round_block,
)
from ouroboros.core.sandbox import Sandbox
from ouroboros.core.task_view import prompt_visible_context
from ouroboros.core.verifier import (
    VerifierPolicy,
    VerifierScore,
    VerifierStatus,
    finalize_task_score,
    preview_task_assets,
    score_task,
)
from ouroboros.core.schemas import (
    AgentStep,
    ContentSource,
    Experience,
    StepType,
    Task,
    TaskOutcome,
    ToolResult,
)
from ouroboros.evolution.memory_vault import MemoryVault
from ouroboros.evolution.skill_packer import SkillPacker
from ouroboros.evolution.tool_forge import ToolForge
from ouroboros.evolution.tool_registry import ToolEntry, ToolRegistry
from ouroboros.observe.state_snapshot import StateSnapshot
from ouroboros.runtime.builtin_tools import BuiltinTools
from ouroboros.runtime.judge import Judge
from ouroboros.runtime.manager import Manager
from ouroboros.runtime.task_feedback import asset_content_fingerprint, asset_content_view
from ouroboros.runtime.synth_tool_runner import SynthToolRunner
from ouroboros.runtime.tool_hooks import (
    declares_cleanup,
    declares_reset,
    resource_key_for,
)

logger = logging.getLogger(__name__)


async def _run_independent_retry_failed_once(*factories):
    """Run independent requests together and retry only failed items once."""
    results = list(await asyncio.gather(
        *(factory() for factory in factories), return_exceptions=True
    ))
    for idx, result in enumerate(results):
        if isinstance(result, asyncio.CancelledError):
            raise result
        if isinstance(result, BaseException):
            try:
                results[idx] = await factories[idx]()
            except asyncio.CancelledError:
                raise
            except Exception as retry_error:
                # Return the failure as a VALUE. Letting it propagate would
                # discard the OTHER legs' successful results too, which is the
                # opposite of what running them independently is for: a healthy
                # Judge verdict was being thrown away because distillation next
                # to it happened to fail twice.
                results[idx] = retry_error
    return results


class SubTask(BaseModel):
    """A decomposed sub-task produced by the Planner."""

    description: str
    dependencies: list[int] = Field(default_factory=list)
    completed: bool = False
    # Keyword/keyphrase set naming the concepts/operations central to THIS
    # subtask. Drives the keyword (full-text) leg of hybrid memory recall at
    # this subtask's deliver(), merged with the plan-level global keywords. The
    # Planner produces these in the same pass as decomposition (no extra LLM
    # call), so per-subtask recall is no longer stuck reusing one global set.
    keywords: list[str] = Field(default_factory=list)
    # Optional SUBTASK-LEVEL classification tags (subset of the memory_tags
    # taxonomy whose axes are declared level="subtask"). Empty when tagging is
    # disabled. Used to bias recall toward same-tag lessons; never gates recall.
    tags: dict[str, list[str]] = Field(default_factory=dict)


class Planner:
    """Decomposes tasks and retrieves relevant SOPs.

    The Planner is the first stage of the runtime loop:
    Task -> Planner -> [SubTask queue] -> Executor
    """

    def __init__(self, llm_client: Optional[LLMClient] = None):
        self._llm = llm_client or LLMClient()
        settings = get_settings()
        self._max_parallel_subtasks = settings.runtime.max_parallel_subtasks
        self._temperature = settings.worker.planner.temperature
        self._max_tokens = settings.worker.planner.max_tokens
        # Char cap on the task content fed into the plan/replan prompt (shares the
        # same budget the Manager uses for scene synthesis, so both see the same
        # bounded slice of the task's material).
        self._task_content_chars = settings.manager.retrieval.task_content_chars
        # Exposes the SOPs retrieved during the most recent plan() call
        self.last_sops: list[str] = []
        # Task-level (global) keywords produced by the most recent plan() call;
        # merged with each subtask's own keywords to drive hybrid memory recall.
        self.last_keywords: list[str] = []
        # Task-level classification tags from the most recent plan() call (subset
        # of the memory_tags taxonomy at axis level="task"). Empty when tagging
        # is disabled. Merged with each subtask's own tags to bias recall.
        self.last_task_tags: dict[str, list[str]] = {}
        self.last_parse_error: str = ""
        self.last_plan_record: dict[str, Any] = {}

    def _render_task_content(self, task: Task) -> str:
        """Render a task's context dict into a compact text block for planning.

        Stringifies every context value (skips empties), capped at
        task_content_chars to bound the prompt. No field is special-cased — any
        dataset's context fields flow through, so this stays task-agnostic.
        Returns "" when there is no usable context (planner degrades to the
        query-only prompt, identical to before).

        Keys the loader declared ``tool_only_keys`` are excluded: they exist for
        opt-in tools (e.g. a table dump run_sql rebuilds from) and would be
        re-billed on every executor turn if rendered."""
        ctx = getattr(task, "context", None) or {}
        if not isinstance(ctx, dict):
            return ""
        ctx = prompt_visible_context(ctx)
        if not get_settings().runtime.compact_task_context:
            rendered = "\n".join(
                f"{key}: {val}" for key, val in ctx.items()
                if val is not None and str(val).strip()
            )
            cap = self._task_content_chars
            return rendered[:cap] if cap and len(rendered) > cap else rendered
        parts: list[str] = []
        query_norm = " ".join((task.query or "").split()).casefold()
        for key, val in ctx.items():
            if val is None:
                continue
            key_norm = str(key).strip().casefold().replace("-", "_")
            # IDs and ordinal counters are audit/routing metadata, not task
            # material. This is schema-shape based and contains no domain names.
            if (key_norm == "id" or key_norm.endswith("_id")
                    or key_norm in {"index", "sample_index", "sequence", "ordinal"}):
                continue
            if isinstance(val, dict):
                continue
            if isinstance(val, list):
                values = [str(x).strip() for x in val if str(x).strip()]
                if not values:
                    continue
                # Path collections are plumbing. Expose bounded examples + count
                # while the complete list remains available through task_context.
                if all("/" in x and "\n" not in x for x in values):
                    sample = values[:3]
                    parts.append(
                        f"{key}: {sample}"
                        + (f" (+{len(values) - len(sample)} more; full list available to tools)"
                           if len(values) > len(sample) else "")
                    )
                continue
            text = (val if isinstance(val, str) else str(val)).strip()
            if not text:
                continue
            text_norm = " ".join(text.split()).casefold()
            if text_norm and text_norm in query_norm:
                continue
            # Skip lone filesystem paths (e.g. video_path) — same rationale.
            if isinstance(val, str) and "/" in text and " " not in text and "\n" not in text:
                continue
            parts.append(f"{key}: {text}")
        rendered = "\n".join(parts)
        cap = self._task_content_chars
        if cap and len(rendered) > cap:
            rendered = rendered[:cap]
        return rendered

    async def plan_next(
        self,
        task: Task,
        completed_layers: Optional[list[list[dict[str, Any]]]] = None,
        round_no: int = 1,
        remaining_depth: int = 1,
        context: Optional[dict[str, Any]] = None,
    ) -> tuple[list[SubTask], bool]:
        """Plan the NEXT layer of a task under rolling / incremental planning.

        Instead of producing the whole dependency DAG up front, the planner emits
        ONE layer per round: a set of mutually-independent sub-tasks that run in
        parallel, plus an ``is_final`` flag self-reporting whether this is the
        decision (terminal) layer. Later rounds see only the CONCISE HANDOFF baton
        of each already-completed sub-task (produced by the Judge), never the full
        trajectory — so context stays bounded no matter how deep the plan goes.

        Args:
            task: The task being solved.
            completed_layers: For round >= 2, the layers already executed. Each
                layer is a list of per-subtask records with keys
                ``index`` / ``description`` / ``subtask_outcome`` / ``diagnosis``
                / ``handoff`` — the full triple the planner needs to know which of
                the last layer succeeded/failed and why. Empty/None on round 1.
            round_no: 1-based planning round (== the layer number being produced).
            remaining_depth: Layers still permitted, THIS one included (the hard
                ``max_plan_depth`` ceiling). When 1, the loop forces a final layer.
            context: Round-1 only. May carry ``plan_assets`` (Manager-curated),
                ``plan_sops``, ``prior_failure`` (task-replan tip), like the old
                first-pass plan did.

        Returns:
            (subtasks, is_final): this layer's sub-tasks (each with empty
            dependencies — layer members are independent) and whether it is the
            terminal decision layer. When ``remaining_depth <= 1`` the returned
            flag is forced True (hard depth ceiling).
        """
        is_first = round_no <= 1
        completed_layers = completed_layers or []

        # Asset context for planning (round 1 only) is curated by the Manager
        # (deliver_for_plan) and passed in via context["plan_assets"].
        if is_first:
            self.last_sops = []
        if context and isinstance(context, dict):
            sops = context.get("plan_sops")
            if isinstance(sops, list):
                self.last_sops = sops

        user_content = f"Task: {task.query}"
        if task.constraints:
            user_content += f"\nConstraints: {', '.join(task.constraints)}"
        # Give the planner the task's ACTUAL content, whatever form the dataset
        # ships it in, not just the instruction template. Task-agnostic: every
        # context field is stringified (no dataset-specific field names).
        task_content = self._render_task_content(task)
        if task_content:
            user_content += (
                "\n\nTask content (the actual material this task is about — "
                "use it to decompose and to choose case-specific keywords):\n"
                + task_content
            )

        if is_first:
            plan_assets = ""
            prior_failure = ""
            if context and isinstance(context, dict):
                plan_assets = str(context.get("plan_assets", "") or "")
                prior_failure = str(context.get("prior_failure", "") or "")
            if plan_assets:
                user_content += "\n\n" + plan_assets
            if prior_failure:
                user_content += (
                    "\n\nA previous attempt at this task FAILED. Reason/tip to act on "
                    f"this time (plan the first layer so it addresses it):\n{prior_failure}"
                )
            if context and isinstance(context, dict):
                extra = {k: v for k, v in context.items()
                         if k not in ("plan_assets", "plan_sops", "prior_failure")}
                if extra:
                    user_content += f"\nAdditional context: {json.dumps(extra)}"
        else:
            # Rolling rounds: feed the SET of handoffs from every completed layer
            # (the full (index, description, outcome, diagnosis, handoff) triple),
            # grouped by layer, so the planner reacts to the whole last layer —
            # including EVERY failure, not just the first.
            user_content += "\n\n" + self._render_completed_layers(completed_layers)

        _round_block = build_rolling_round_block(round_no, remaining_depth, self._max_parallel_subtasks)
        try:
            _planner_tags = build_planner_tag_block(get_settings().memory_tags)
        except Exception:
            _planner_tags = ""
        # Tagging block is a round-1 concern (task-level tags decided once); later
        # rounds still allow subtask-level tags via the same taxonomy block.
        messages = [
            {"role": "system", "content": build_planner_system() + _round_block + _planner_tags},
            {"role": "user", "content": user_content},
        ]

        attempts: list[dict[str, Any]] = []
        self.last_plan_record = {"round": round_no, "attempts": attempts, "status": "pending"}
        for attempt in range(2):
            try:
                response = await self._llm.chat(
                    messages=messages, temperature=self._temperature,
                    max_tokens=self._max_tokens, phase="planner.plan_next",
                )
            except Exception as exc:
                attempts.append({
                    "raw_response": None,
                    "request_error": f"{type(exc).__name__}: {exc}",
                })
                if attempt == 0:
                    self.last_plan_record["status"] = "request_failed"
                    raise
                self.last_parse_error = f"correction request failed: {type(exc).__name__}: {exc}"
                logger.error("Planner correction failed: task_id=%s round=%s error=%s",
                             task.id, round_no, self.last_parse_error)
                break
            if getattr(response, "finish_reason", None) in ("length", "content_filter"):
                subtasks, global_keywords, task_tags, is_final = [], [], {}, False
                self.last_parse_error = f"planner response ended with finish_reason={response.finish_reason}"
            else:
                subtasks, global_keywords, task_tags, is_final = self._parse_subtasks(response.content)
            attempts.append({
                "raw_response": response.content,
                "parse_error": self.last_parse_error,
                "finish_reason": getattr(response, "finish_reason", None),
            })
            if subtasks:
                break
            logger.error(
                "Planner parse failed: task_id=%s round=%s attempt=%s error=%s",
                task.id, round_no, attempt + 1, self.last_parse_error,
            )
            if attempt == 0:
                messages = messages + [
                    {"role": "assistant", "content": response.content or ""},
                    {"role": "user", "content": (
                        "Your plan could not be parsed: " + self.last_parse_error + ". "
                        "Return one complete JSON object only, with is_final as a boolean "
                        "and a nonempty subtasks array. Each subtask must have a nonempty "
                        "description. Preserve the task and planning-round requirements. "
                        "Do not use prose, comments, or multiple top-level objects."
                    )},
                ]
        self.last_plan_record["status"] = "parsed" if subtasks else "fallback"

        # Task-level keywords/tags are decided once (round 1) and reused; a later
        # round only refreshes them if it re-emitted a non-empty set.
        if is_first or global_keywords:
            self.last_keywords = global_keywords
        if is_first or task_tags:
            self.last_task_tags = task_tags

        if not subtasks:
            # Fallback: treat the (remaining) task as a single subtask this layer.
            subtasks = [SubTask(description=task.query)]
            logger.error(
                "Planner using task-query fallback after correction failed: task_id=%s round=%s",
                task.id, round_no,
            )

        # Width budget is judged PER LAYER (never inherited from a stale full
        # plan): cap this layer's fan-out at max_parallel_subtasks (+1 slack,
        # mirroring the historical budget policy). Layer members are independent,
        # so dependencies are cleared here — cross-layer ordering is the loop's job.
        subtasks = self._enforce_layer_width(subtasks)

        # Hard depth ceiling: on the last permitted layer, force terminal.
        if remaining_depth <= 1:
            is_final = True

        self.last_plan_record.update({
            "subtasks": [st.model_dump() for st in subtasks],
            "is_final": is_final,
            "remaining_depth": remaining_depth,
        })

        logger.info(
            f"plan_next round {round_no}: {len(subtasks)} subtask(s), "
            f"is_final={is_final}, remaining_depth={remaining_depth}"
        )
        return subtasks, is_final

    def _enforce_layer_width(self, subtasks: list[SubTask]) -> list[SubTask]:
        """Cap ONE layer's fan-out to the width budget and clear intra-layer deps.

        Width is judged per layer: keep at most ``max_parallel_subtasks`` + 1
        (the historical +1 slack) mutually-independent sub-tasks. Members of a
        single rolling layer are independent by construction, so their
        ``dependencies`` are cleared (cross-layer ordering is enforced by the
        Worker loop feeding earlier layers' handoffs forward).
        """
        width_cap = self._max_parallel_subtasks + 1
        if len(subtasks) > width_cap:
            logger.warning(
                f"Planner layer width {len(subtasks)} > width cap {width_cap}, "
                "truncating fan-out"
            )
            subtasks = subtasks[:width_cap]
        for st in subtasks:
            st.dependencies = []
        return subtasks

    def _render_completed_layers(self, completed_layers: list[list[dict[str, Any]]]) -> str:
        """Render the completed layers' handoff batons for the next planning round.

        Shows, per layer, each sub-task's (index, description, outcome, diagnosis,
        handoff) plus, when tagging is on, the tags it was filed under. This is the
        ONLY view the planner gets of prior work — the concise Judge-refined baton,
        never the full trajectory. The tag line is a plain STATEMENT of what was
        classified, never a judgement about what is still missing: whether an axis
        ought to be exhausted is domain knowledge and belongs in a patch hook."""
        lines = ["== COMPLETED LAYERS SO FAR (handoffs — the concise baton, not the full trace) =="]
        for li, layer in enumerate(completed_layers, start=1):
            lines.append(f"\nLayer {li}:")
            for rec in layer or []:
                idx = rec.get("index")
                desc = (rec.get("description") or "").strip()
                outcome = rec.get("subtask_outcome") or "unknown"
                diagnosis = (rec.get("diagnosis") or "").strip()
                handoff = (rec.get("handoff") or "").strip()
                tag_line = self._render_tag_line(rec.get("tags"))
                lines.append(
                    f"- [subtask {idx}] ({outcome}) {desc}\n"
                    f"  diagnosis: {diagnosis or '(none)'}\n"
                    f"  handoff: {handoff or '(empty)'}"
                    + (f"\n  tags: {tag_line}" if tag_line else "")
                )
        return "\n".join(lines)

    @staticmethod
    def _render_tag_line(tags: Any) -> str:
        """Format a subtask's tags as "axis: v1, v2 | axis2: v3" ("" when empty).

        Pure formatting over whatever the taxonomy happens to contain — no axis
        name or value is known here, so this stays task-agnostic and degrades to
        "" (line omitted) when tagging is disabled.
        """
        if not isinstance(tags, dict):
            return ""
        parts = [
            f"{axis}: {', '.join(str(v) for v in vals if v)}"
            for axis, vals in tags.items()
            if vals and any(vals)
        ]
        return " | ".join(parts)

    def _parse_subtasks(
        self, raw_response: str
    ) -> tuple[list[SubTask], list[str], dict[str, list[str]], bool]:
        """Parse the rolling planner's response into
        (SubTask list, global keywords, task tags, is_final).

        Accepts two shapes:
        - a bare JSON array of subtask objects (no keywords / no is_final), or
        - an object {"is_final": bool, "keywords": [...], "subtasks": [...]}
          carrying the layer flag and task-level global keywords alongside the
          subtask list.
        Each subtask object may carry its own "keywords" list and (when tagging
        is enabled) subtask-level "tags"; the object may carry task-level "tags".
        A subtask's "dependencies" (if the model emits any) are ignored here —
        a rolling layer's members are independent by construction. Tags/keywords
        are best-effort and never break parsing.
        """
        self.last_parse_error = ""
        try:
            values = decode_json_values(raw_response)
            if len(values) == 1:
                parsed = values[0]
            elif all(isinstance(value, dict) and "description" in value
                     and "subtasks" not in value and "sub_tasks" not in value
                     for value in values):
                parsed = values
            else:
                raise ValueError("multiple competing JSON plans")
            global_keywords: list[str] = []
            task_tags: dict[str, list[str]] = {}
            is_final = False
            if isinstance(parsed, dict):
                global_keywords = self._clean_keywords(parsed.get("keywords", []))
                task_tags = self._clean_tags(parsed.get("tags", {}), "task")
                final_flag = parsed.get("is_final", False)
                if isinstance(final_flag, str) and final_flag.strip().lower() in ("true", "false"):
                    final_flag = final_flag.strip().lower() == "true"
                if not isinstance(final_flag, bool):
                    raise ValueError("is_final must be a boolean")
                is_final = final_flag
                items = parsed.get("subtasks", parsed.get("sub_tasks"))
                if items is None and "description" in parsed:
                    items = [parsed]
                elif isinstance(items, dict):
                    items = [items]
            elif isinstance(parsed, list):
                items = parsed
            else:
                raise ValueError("plan must be an object or an array")

            if not isinstance(items, list) or not items:
                raise ValueError("subtasks must be a nonempty array")

            subtasks = []
            for item in items:
                if not isinstance(item, dict):
                    raise ValueError("each subtask must be an object")
                # Coerce description to a string: a model occasionally emits it
                # as a nested object/array, which would make SubTask(...) raise a
                # ValidationError and lose the ENTIRE layer. Serialize instead.
                desc = item.get("description", "")
                if desc is None:
                    raise ValueError("subtask description is null")
                if isinstance(desc, (dict, list)):
                    if not desc:
                        raise ValueError("subtask description is empty")
                    try:
                        desc = json.dumps(desc, ensure_ascii=False)
                    except (TypeError, ValueError):
                        desc = str(desc)
                elif not isinstance(desc, str):
                    raise ValueError("subtask description must be text")
                if not desc.strip():
                    raise ValueError("subtask description is empty")
                subtasks.append(SubTask(
                    description=desc,
                    dependencies=[],  # layer members are independent
                    keywords=self._clean_keywords(item.get("keywords", [])),
                    tags=self._clean_tags(item.get("tags", {}), "subtask"),
                ))
            return (
                subtasks, global_keywords, task_tags,
                self._bind_is_final_to_the_answer(is_final, subtasks),
            )

        except (json.JSONDecodeError, KeyError, TypeError, ValueError) as e:
            self.last_parse_error = str(e)
            logger.warning(f"Failed to parse planner output: {e}")
            return [], [], {}, False

    @staticmethod
    def _bind_is_final_to_the_answer(is_final: bool, subtasks: list[SubTask]) -> bool:
        """Correct a self-reported ``is_final`` against what the layer states.

        The two directions are one rule: emitting the task's answer and being the
        final layer are the same thing. ``is_final: true`` is what makes the sink
        subtask carry the answer, and conversely a layer whose own plan already
        states the answer has nothing left to gather, so it IS final however it
        reported itself. Left uncorrected, the next layer would inherit a verdict
        as a premise rather than reach one from evidence.

        Recognizing an answer requires the benchmark's answer SCHEMA, which is
        domain knowledge, so the predicate comes from the active patch
        (``patch.verdict_detector``). No detector => nothing is corrected and the
        planner's flag stands, byte-for-byte the pre-binding behavior. A detector
        that raises is treated as "no opinion" for the same reason: a buggy
        domain predicate must not be able to reshape a plan.
        """
        if is_final:
            return True
        detector = _patch.verdict_detector()
        if not callable(detector):
            return is_final
        try:
            states_answer = any(
                detector(st.description or "") for st in subtasks
            )
        except Exception as e:  # noqa: BLE001
            logger.warning(f"Patch verdict_detector failed, keeping is_final: {e}")
            return is_final
        if states_answer:
            logger.info(
                "plan layer reported is_final=false but already states the "
                "answer; treating it as the final layer"
            )
            return True
        return is_final

    @staticmethod
    def _clean_tags(raw: Any, level: str) -> dict[str, list[str]]:
        """Sanitize planner-emitted tags to the controlled vocabulary at `level`.

        Keeps only axes whose declared level matches `level`, and only known tag
        values (via MemoryTagsConfig.sanitize_for_level). Returns {} when tagging
        is disabled or on any malformed input — tags are a best-effort recall
        bias and must never break planning."""
        if not isinstance(raw, dict) or not raw:
            return {}
        try:
            memory_tags = get_settings().memory_tags
        except Exception:
            return {}
        if memory_tags is None or not getattr(memory_tags, "enabled", False):
            return {}
        try:
            return memory_tags.sanitize_for_level(raw, level)
        except Exception:
            return {}

    @staticmethod
    def _clean_keywords(raw: Any) -> list[str]:
        """Normalize a keywords field to a list of trimmed non-empty strings."""
        if not isinstance(raw, list):
            return []
        out: list[str] = []
        seen: set[str] = set()
        for k in raw:
            if isinstance(k, str):
                s = k.strip()
                if s and s.lower() not in seen:
                    seen.add(s.lower())
                    out.append(s)
        return out


class Executor:
    """Executes tasks using LLM native tool_call API."""

    def __init__(
        self,
        registry: Optional[ToolRegistry] = None,
        llm_client: Optional[LLMClient] = None,
        sandbox: Optional[Sandbox] = None,
    ):
        self._registry = registry or ToolRegistry()
        self._llm = llm_client or LLMClient()
        self._sandbox = sandbox or Sandbox()
        settings = get_settings()
        self._max_steps = settings.runtime.max_steps
        # Output limits (config-driven). Tune in configs/default.yaml.
        _executor = settings.worker.executor
        self._obs_chars = _executor.observation_chars
        self._tool_msg_chars = _executor.tool_message_chars
        self._observe_tool_result_reuse = _executor.observe_tool_result_reuse
        self._dedupe_tool_results = _executor.dedupe_repeated_tool_results
        self._dedupe_min_chars = _executor.dedupe_min_chars
        # Synthesized calls run in isolated, independently killable workers.
        self._synth_tool_timeout = _executor.synthesized_tool_timeout
        self._synth_global_limit = _executor.synthesized_tool_global_concurrency
        self._synth_task_limit = _executor.synthesized_tool_task_concurrency
        self._synth_terminate_grace = _executor.synthesized_tool_terminate_grace
        self._synth_runner: Optional[SynthToolRunner] = None
        # Builtin tool bodies live behind one seam (network/subprocess/fs I/O).
        # The Executor owns the tool-call LOOP; BuiltinTools owns the tool BODIES.
        self._builtins = BuiltinTools(
            self._sandbox,
            work_dir=self._sandbox.work_dir,
            web_search_count=_executor.web_search_count,
            web_search_timeout=_executor.web_search_timeout,
            web_fetch_timeout=_executor.web_fetch_timeout,
            web_fetch_chars=_executor.web_fetch_chars,
            file_read_chars=_executor.file_read_chars,
            pip_install_timeout=_executor.pip_install_timeout,
        )
        # Per-phase thinking budget for THIS loop only (None => model default).
        # Caps reasoning tokens per executor step to cut latency; built once into
        # the extra_body shape LLMClient forwards verbatim. Other phases keep the
        # model default. See ExecutorConfig.thinking_budget_tokens.
        budget = _executor.thinking_budget_tokens
        self._thinking_extra_body = (
            {"thinking": {"budget_tokens": budget}} if budget else None
        )
        # A truncated executor turn gets one compact continuation request. This
        # is deliberately per-request and does not lower any role's default.
        self._truncation_recovery_max_tokens = 4096
        # Working directory for this executor's file ops / tool outputs.
        self._work_dir: Path = self._sandbox.work_dir
        # Structured, private context of the CURRENT task. Injected only into
        # tools that opt in via a `task_context` parameter (see
        # set_task_context / _exec_synthesized). Empty by default so behaviour
        # for every existing tool is byte-for-byte unchanged.
        self._task_context: dict[str, Any] = {}

    @property
    def tool_registry(self) -> ToolRegistry:
        """The tool registry this executor draws from (public seam).

        Callers (e.g. the Worker) reach the registry through this property
        rather than the private ``_registry`` attribute, so how the executor
        holds its registry can change without breaking them.
        """
        return self._registry

    def get_tool_info(self, name: str) -> Optional[dict]:
        """Return {description, source} for a tool name, or None if unknown.

        A small, stable view onto a registry entry so callers don't reach into
        the registry's internals to build asset attribution. ``source`` is the
        ToolSource enum value (e.g. "builtin"/"synthesized").
        """
        entry = self._registry.get(name)
        if entry is None:
            return None
        return {
            "description": getattr(entry, "description", "") or "",
            "source": getattr(getattr(entry, "source", None), "value", "") or "",
        }

    def get_tool_asset_snapshot(self, name: str) -> Optional[dict]:
        """Capture the tool content used by this call before it executes."""
        entry = self._registry.get(name)
        if entry is None:
            return None
        try:
            item = asset_content_view("tool", entry)
            item["ref"] = name
            item["content_fingerprint"] = asset_content_fingerprint("tool", item)
            return item
        except (OSError, TypeError, ValueError):
            return None

    def set_work_dir(self, work_dir: str | Path) -> Path:
        """Pin the working directory for file ops, sandbox cwd, and tool temp.

        Confines every relative path and tempfile call (in sandboxed code and
        in-process synthesized tools) to an isolated per-task cache directory.
        """
        next_work_dir = Path(work_dir).expanduser()
        if self._synth_runner is not None and next_work_dir != self._work_dir:
            raise RuntimeError("cannot change Executor work_dir after synthesized runner started")
        self._work_dir = next_work_dir
        self._work_dir.mkdir(parents=True, exist_ok=True)
        self._sandbox.set_work_dir(self._work_dir)
        self._builtins.set_work_dir(self._work_dir)
        if self._task_context:
            self._task_context["work_dir"] = str(self._work_dir)
        return self._work_dir

    async def reset_task_workspaces(self) -> None:
        """Drop per-task environment state so a replan retry starts clean.

        A retry that inherits the failed attempt's workspace is not a second
        attempt at the task, it is an attempt at a DIFFERENT task: the required
        output file already exists, so an agent that checks before writing
        concludes the work is done and submits the artifact that just scored
        zero. Which state is stale is the TOOL's declaration
        (:func:`~ouroboros.runtime.tool_hooks.declares_reset`), on the same
        reasoning as ``aclose``: only the tool knows whether its environment is
        a graded submission, a lease, or nothing at all.

        Best-effort and never raises. A reset that fails leaves the retry on the
        old workspace — the behaviour before this hook existed — which is worse
        than a clean start but better than losing the remaining attempt.
        """
        runner = self._synth_runner
        if runner is None or not self._task_context:
            return
        for entry in self._registry.list_all():
            if not declares_reset(entry):
                continue
            try:
                await runner.run(
                    tool_name=entry.name,
                    code_path=str(entry.code_path),
                    tool_input={},
                    task_context=self._task_context,
                    resource_key=self._resource_key(entry),
                    operation="reset",
                )
            except Exception as e:  # noqa: BLE001
                logger.warning(
                    f"Tool '{entry.name}' reset_workspace failed: "
                    f"{type(e).__name__}: {e}. Retry keeps the previous "
                    f"attempt's workspace."
                )

    async def aclose(self) -> None:
        """Clean task-owned resources, then stop the synthesized-tool supervisor.

        Which tools own something to tear down is THEIR declaration, not a name
        the core knows: every registered tool answering
        :func:`~ouroboros.runtime.tool_hooks.declares_cleanup` gets its hook run
        once. A leased environment server, a rootfs, a database — whatever the
        tool holds per task is released here or not at all, since the runtime has
        no other task-end moment.

        This runs in the task boundary's ``finally`` and must not raise, and one
        tool's teardown must not silence another's: a failure there is logged and
        the loop continues, so the pool a second tool holds is still handed back
        and the supervisor still stops. Cleanup is dispatched THROUGH the runner,
        so with no runner nothing ever ran and there is nothing to undo.
        """
        runner, self._synth_runner = self._synth_runner, None
        if runner is None:
            return
        if self._task_context:
            for entry in self._registry.list_all():
                if not declares_cleanup(entry):
                    continue
                try:
                    await runner.run(
                        tool_name=entry.name,
                        code_path=str(entry.code_path),
                        tool_input={},
                        task_context=self._task_context,
                        resource_key=self._resource_key(entry),
                        operation="cleanup",
                    )
                except Exception as e:  # noqa: BLE001
                    logger.warning(
                        f"Tool '{entry.name}' cleanup_workspace failed: "
                        f"{type(e).__name__}: {e}"
                    )
        await runner.aclose()

    def set_task_context(self, ctx: dict[str, Any]) -> None:
        """Pin the structured context of the current task.

        This is a task-AGNOSTIC seam: the dict is injected into a synthesized
        tool's ``run()`` ONLY when that tool declares a ``task_context``
        parameter (opt-in, see ``_exec_synthesized``). Tools that don't declare
        it never see it, so their behaviour is byte-for-byte unchanged. The core
        stays domain-neutral — it forwards whatever the loader put in
        ``Task.context`` without interpreting any field.
        """
        self._task_context = dict(ctx or {})
        # ``work_dir`` is runner-owned context, not dataset content. Supplying it
        # here keeps direct Executor users and Worker-driven tasks on the same
        # persistent-workspace contract.
        self._task_context["work_dir"] = str(self._work_dir)

    # -- Terminal-answer hooks (the patch.executor_class seam) -----------------
    # A benchmark whose sink answer has a required delivery FORM overrides these
    # in an Executor subclass shipped by its own patch. The core knows only that
    # such a form may exist, never what it is: both hooks are "" by default, so
    # every dataset without a subclass runs the loop byte-for-byte as before.

    def terminal_instruction(self) -> str:
        """Extra system-prompt block for the terminal subtask ("" => none)."""
        return ""

    def current_date_line(self) -> str:
        """The "Current date: ..." preamble for the Executor's system prompt.

        The core prints the wall clock. A domain whose environment runs under a
        pinned or simulated time overrides this to anchor the agent to that
        clock instead, so date-relative reasoning ("this year", "last month")
        matches what the APIs it is about to call actually return.
        """
        return f"Current date: {_dt.now().strftime('%Y-%m-%d')}."

    def final_answer_retries(self) -> int:
        """How many times a rejected terminal answer may be bounced back.

        0 disables the bounce entirely, which is what the core does: with no
        delivery form to state, there is nothing to reject an answer against.
        """
        return 0

    def reject_final_answer(self, answer: str) -> str:
        """Corrective message if ``answer`` is not deliverable ("" => accept).

        Called only on a terminal subtask's text turn, and only while the bounce
        budget lasts. The returned string is sent verbatim as the next user turn,
        so the wording — like the judgement — belongs entirely to the subclass.
        """
        return ""

    async def execute(
        self,
        query: str,
        context: str = "",
        available_tools: Optional[list[str]] = None,
        on_step: Optional[Callable[[Any], Any]] = None,
        search_memory: Optional[Callable[[str, list], Any]] = None,
        is_terminal: bool = False,
        extra_steps: int = 0,
    ) -> tuple[list[AgentStep], dict[str, Any]]:
        """Execute a query using LLM native tool calling.

        Args:
            query: The task to execute.
            context: Additional context (e.g., retrieved memories).
            available_tools: Override tool list. If None, uses all from registry.
            search_memory: Optional async callback the search_memory builtin tool
                routes to: search_memory(query, keywords) -> rendered lessons str.
                A missing callback degrades the tool to "no memory search available".
            on_step: Optional callback invoked with each AgentStep as it is
                produced (must be cheap and must not raise).
            is_terminal: Whether this subtask is the sink that must carry the
                task's deliverable. Only these consult the terminal hooks
                (`terminal_instruction` / `reject_final_answer`), which a patch
                Executor subclass overrides to state and enforce its own
                delivery form. Both are no-ops on the core Executor.
            extra_steps: Additional turns for THIS call on top of max_steps. Used
                to give the deliverable-emitting subtask its own headroom instead
                of letting exploration consume the whole flat budget.

        Returns:
            (steps, raw_io) where `steps` is the list of execution steps and
            `raw_io` is the INCREMENTAL training-grade record of the raw LLM I/O
            for this subtask. raw_io is NOT a per-turn cumulative snapshot (that
            would be O(n^2) duplicated text); it stores the start input ONCE plus,
            per LLM turn, only that turn's NEW assistant output and tool results.
            Reconstruct the prompt the model saw at turn k by concatenating
            start_input + turns[0..k-1]. Shape:
              {"start_input": {"system", "user"},
               "turns": [{"assistant_content", "tool_calls", "finish_reason",
                          "prompt_tokens", "completion_tokens",
                          "tool_results": [{"tool_call_id", "name", "content"}],
                          "images_presented": int}]}
        """
        # Restrict the schema to the Manager's curated tool subset when provided;
        # available_tools=None exposes the full set (never an empty ruling).
        tools_schema = self._registry.get_openai_tools_schema(names=available_tools)

        logger.info(f"Executor: {len(tools_schema)} tools available: {[t['function']['name'] for t in tools_schema]}")

        # Terminal-step delivery block. "" on the core Executor; a patch subclass
        # returns its own domain text, so no delivery vocabulary enters the core.
        terminal_block = self.terminal_instruction() if is_terminal else ""

        system_prompt = (
            f"{build_executor_system()}\n"
            f"{self.current_date_line()}"
            + (f"\n\n{terminal_block}" if terminal_block else "")
        )
        steps: list[AgentStep] = []
        messages = [{"role": "system", "content": system_prompt}]
        # Budget for bouncing a terminal answer back for a re-answer. 0 on the
        # core Executor, so the loop below is inert unless a subclass raises it.
        final_retries_left = self.final_answer_retries() if is_terminal else 0

        # Record a step locally AND stream it to the live callback (if any).
        def _record(step: AgentStep) -> None:
            steps.append(step)
            if on_step is not None:
                try:
                    on_step(step)
                except Exception as e:
                    logger.debug(f"on_step callback failed (non-critical): {e}")

        user_msg = query
        if context:
            user_msg = f"Context:\n{context}\n\nTask: {query}"
        messages.append({"role": "user", "content": user_msg})

        # Training-grade raw I/O capture (incremental, no cumulative snapshots).
        # Record the start input ONCE here; each LLM turn appends only its NEW
        # assistant output + tool results below. Unconditional — the full
        # trajectory record is core, not opt-in.
        raw_io: dict[str, Any] = {
            "start_input": {"system": system_prompt, "user": user_msg},
            "turns": [],
            "truncation_recovery_attempted": False,
            "truncation_recovery_failed": False,
        }
        sink_turns: list = raw_io["turns"]

        tool_call_count = 0
        # Image data URLs a tool asked to surface to the model (e.g. view_images);
        # flushed as a follow-up user turn with image_url blocks.
        pending_image_urls: list[str] = []
        truncation_recovery_attempted = False
        recovery_active = False
        executed_tool_results: dict[str, ToolResult] = {}
        tool_result_observations: list[dict[str, Any]] = []
        # Tool-result body -> the turn number whose message carries it in full.
        # Scoped to THIS execute() call so a pointer always refers to a message
        # the model can still see. See _dedupe_tool_body.
        sent_tool_bodies: dict[str, int] = {}

        step_budget = self._max_steps + max(0, extra_steps)
        for i in range(step_budget):
            chat_kwargs: dict[str, Any] = {
                "messages": messages,
                "tools": tools_schema if tools_schema else None,
                "phase": "executor",
            }
            # Per-phase thinking cap (executor loop only); None => model default.
            if self._thinking_extra_body is not None:
                chat_kwargs["extra_body"] = dict(self._thinking_extra_body)
            # The compact budget and the tool-result reuse below belong to the ONE
            # turn that answers the recovery prompt. Consumed here so the flag
            # cannot outlive that turn: with no reset point it stayed on for the
            # rest of the subtask, permanently capping the model AND replaying
            # cached tool results, so the agent could never observe new
            # environment state again.
            recovery_turn = recovery_active
            recovery_active = False
            if recovery_turn:
                chat_kwargs["max_tokens"] = self._truncation_recovery_max_tokens
            response = await self._llm.chat(**chat_kwargs)
            response_reference_text = (
                (response.content or "") + "\n"
                + json.dumps(response.tool_calls or [], ensure_ascii=False, default=str)
            )
            if self._observe_tool_result_reuse:
                for observation in tool_result_observations:
                    observation["repeat_sends"] += 1
                    if observation["original_chars"] > 1500:
                        observation["candidate_saved_tokens"] += (
                            observation["original_chars"] - 1500
                        ) // 4
                    if any(
                        candidate in response_reference_text
                        for candidate in observation.get("_reference_candidates", [])
                    ):
                        observation["later_reference_count"] += 1

            logger.info(
                f"Executor step {i+1}: finish_reason={response.finish_reason}, "
                f"tool_calls={len(response.tool_calls)}, "
                f"content_len={len(response.content)}"
            )

            # A length-truncated body is never accepted as an answer or exposed
            # to downstream Judge/distillation/memory. Preserve the existing
            # message/tool-result context and ask once for only the concise
            # completion or next *new* tool call.
            if response.finish_reason == "length":
                sink_turns.append({
                    "assistant_content": "",
                    "discarded_truncated_chars": len(response.content or ""),
                    "tool_calls": [],
                    "finish_reason": response.finish_reason,
                    "prompt_tokens": response.prompt_tokens,
                    "completion_tokens": response.completion_tokens,
                    "reasoning_tokens": response.reasoning_tokens,
                    "cached_prompt_tokens": response.cached_prompt_tokens,
                    "tool_results": [],
                    "images_presented": 0,
                })
                if not truncation_recovery_attempted:
                    truncation_recovery_attempted = True
                    recovery_active = True
                    raw_io["truncation_recovery_attempted"] = True
                    messages.append({
                        "role": "user",
                        "content": (
                            "Your previous response was truncated and its body was discarded. "
                            "Continue this same subtask using the tool results and artifacts "
                            "already present above. Do not repeat any tool call already executed. "
                            "Use at most one new tool call if essential; otherwise give only a "
                            "short final answer."
                        ),
                    })
                    continue
                raw_io["truncation_recovery_failed"] = True
                _record(AgentStep(
                    step_type=StepType.OBSERVATION,
                    content=(
                        "Executor failed: the one allowed compact recovery was "
                        "also truncated; discarded both truncated bodies."
                    ),
                    content_source=ContentSource.MODEL_TEXT,
                ))
                break

            # Case 1: LLM wants to call tool(s)
            if response.tool_calls:
                # Capture this turn's NEW assistant output (incremental record).
                turn: dict = {
                    "assistant_content": response.content or "",
                    "tool_calls": [
                        {
                            "name": tc["function"]["name"],
                            "arguments": tc["function"]["arguments"],
                        }
                        for tc in response.tool_calls
                    ],
                    "finish_reason": response.finish_reason,
                    "prompt_tokens": response.prompt_tokens,
                    "completion_tokens": response.completion_tokens,
                    "reasoning_tokens": response.reasoning_tokens,
                    "cached_prompt_tokens": response.cached_prompt_tokens,
                    "tool_results": [],
                    "images_presented": 0,
                }
                sink_turns.append(turn)
                # Record the assistant message with tool calls
                assistant_msg: dict[str, Any] = {"role": "assistant", "content": response.content or ""}
                assistant_msg["tool_calls"] = []
                for tc in response.tool_calls:
                    tc_msg: dict[str, Any] = {
                        "id": tc["id"],
                        "type": "function",
                        "function": {
                            "name": tc["function"]["name"],
                            "arguments": json.dumps(tc["function"]["arguments"])
                            if isinstance(tc["function"]["arguments"], dict)
                            else tc["function"]["arguments"],
                        },
                    }
                    # Echo Gemini 3.x's per-tool-call thought signature back
                    # verbatim (required by the gateway, else the next turn is
                    # rejected). Absent on non-Gemini backends => omitted, no-op.
                    if tc.get("signature"):
                        tc_msg["signature"] = tc["signature"]
                    assistant_msg["tool_calls"].append(tc_msg)
                messages.append(assistant_msg)

                # Reasoning emitted alongside this turn's tool calls. Recorded
                # once per TURN (the text is the turn's, not each call's) and on
                # every turn: the trajectory is the only input the Judge and the
                # distiller receive, so text dropped here is text no downstream
                # stage can ever see.
                if response.content:
                    _record(AgentStep(
                        step_type=StepType.THOUGHT,
                        content=response.content,
                        content_source=ContentSource.MODEL_TEXT,
                    ))

                # Execute each tool call
                for tc in response.tool_calls:
                    tool_name = tc["function"]["name"]
                    tool_args = tc["function"]["arguments"]
                    if isinstance(tool_args, str):
                        try:
                            tool_args = json.loads(tool_args)
                        except json.JSONDecodeError:
                            tool_args = {"raw": tool_args}

                    signature = json.dumps(
                        [tool_name, tool_args], sort_keys=True, ensure_ascii=False,
                        default=str,
                    )
                    # During the one recovery turn, never repeat a side effect.
                    # Reuse the prior result so the model can still finish.
                    if recovery_turn and signature in executed_tool_results:
                        tool_result = executed_tool_results[signature]
                    else:
                        if get_settings().manager.evolution.asset_feedback_mode == "task_end":
                            asset_snapshot = self.get_tool_asset_snapshot(tool_name)
                            if asset_snapshot is not None:
                                raw_io.setdefault("tool_assets", []).append(asset_snapshot)
                        tool_result = await self.execute_tool(
                            tool_name, tool_args, search_memory=search_memory
                        )
                        executed_tool_results[signature] = tool_result
                        if self._observe_tool_result_reuse:
                            tool_result_observations.append({
                                "tool_name": tool_name,
                                "original_chars": len(tool_result.output or ""),
                                "repeat_sends": 0,
                                "candidate_saved_tokens": 0,
                                "later_reference_count": 0,
                                "_reference_candidates": self._reference_candidates(
                                    tool_result.output or ""
                                ),
                            })
                    tool_call_count += 1

                    _record(AgentStep(
                        step_type=StepType.ACTION,
                        content=f"{tool_name}({json.dumps(tool_args)})",
                        tool_name=tool_name,
                        tool_input=tool_args,
                        tool_result=tool_result,
                    ))

                    obs_step = AgentStep(
                        step_type=StepType.OBSERVATION,
                        content=tool_result.output[:self._obs_chars],
                        content_source=ContentSource.TOOL_OUTPUT,
                    )
                    _record(obs_step)

                    # Add tool result to messages for next iteration. Truncate
                    # first, then de-duplicate, so the comparison is against what
                    # the model was actually shown.
                    sent_content = self._dedupe_tool_body(
                        tool_result.output[:self._tool_msg_chars],
                        tool_name, sent_tool_bodies, i + 1,
                    )
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tc["id"],
                        "content": sent_content,
                    })

                    # Capture the tool result EXACTLY as fed back to the model
                    # (same truncation and de-duplication), so a reconstructed
                    # prompt is faithful.
                    turn["tool_results"].append({
                        "tool_call_id": tc["id"],
                        "name": tool_name,
                        "content": sent_content,
                    })

                    # If the tool produced images for the model to SEE (e.g.
                    # view_images), queue them for a follow-up multimodal turn,
                    # then drop the base64 off the tool_result so the persisted
                    # trajectory isn't bloated.
                    if getattr(tool_result, "image_data_urls", None):
                        n_imgs = len(tool_result.image_data_urls)
                        pending_image_urls.extend(tool_result.image_data_urls)
                        tool_result.image_data_urls = []
                        obs_step.content = (obs_step.content or "") + (
                            f"\n[vision] {n_imgs} image(s) queued for direct viewing."
                        )

                # Flush any tool-produced images as a follow-up multimodal user
                # turn so the model SEES them on the next step.
                if pending_image_urls:
                    content_blocks: list[dict[str, Any]] = [{
                        "type": "text",
                        "text": "Here are the image(s) you requested to view. Inspect them directly.",
                    }]
                    for url in pending_image_urls:
                        content_blocks.append({"type": "image_url", "image_url": {"url": url}})
                    messages.append({"role": "user", "content": content_blocks})
                    _record(AgentStep(
                        step_type=StepType.THOUGHT,
                        content=f"[vision] {len(pending_image_urls)} image(s) presented to the model for direct viewing.",
                    ))
                    if turn is not None:
                        turn["images_presented"] = len(pending_image_urls)
                    pending_image_urls = []

            # Case 2: LLM gives a text response (no tool call) = final answer
            elif response.content:
                sink_turns.append({
                    "assistant_content": response.content,
                    "tool_calls": [],
                    "finish_reason": response.finish_reason,
                    "prompt_tokens": response.prompt_tokens,
                    "completion_tokens": response.completion_tokens,
                    "reasoning_tokens": response.reasoning_tokens,
                    "cached_prompt_tokens": response.cached_prompt_tokens,
                    "tool_results": [],
                    "images_presented": 0,
                })

                # -- Terminal-answer bounce: ask the subclass whether this final
                # answer is deliverable. A rejection is bounced back for a
                # re-answer while the (bounded) budget lasts, then accepted
                # as-is so a stubborn model can never loop forever. Inert on the
                # core Executor, whose hook always returns "".
                if final_retries_left > 0:
                    rejection = self.reject_final_answer(response.content)
                    if rejection:
                        final_retries_left -= 1
                        messages.append({
                            "role": "assistant", "content": response.content
                        })
                        messages.append({"role": "user", "content": rejection})
                        _record(AgentStep(
                            step_type=StepType.THOUGHT,
                            content=(
                                "[terminal_answer] rejected as not deliverable; "
                                "requesting re-answer."
                            ),
                        ))
                        continue  # re-request; do not accept this turn as final

                _record(AgentStep(
                    step_type=StepType.OBSERVATION,
                    content=response.content,
                    content_source=ContentSource.MODEL_TEXT,
                ))
                break

            # Case 3: Empty response (shouldn't happen but handle gracefully)
            else:
                logger.warning("Executor: empty response from LLM")
                break

        else:
            # STEP BUDGET EXHAUSTED while the model was still calling tools, so it
            # never produced a text turn. That silently defeats the terminal
            # contract: Case 2 (the only place the adjudication card is checked)
            # is never reached, and the caller's answer extraction falls back to
            # the LAST OBSERVATION -- i.e. a raw tool payload gets submitted as the
            # final answer, which the verifier then scores as a malformed answer.
            #
            # So spend ONE extra, tool-free turn asking for the deliverable. Tools
            # are withheld (tool_choice="none" equivalent: no tools passed) so the
            # model cannot keep exploring, and the terminal block is restated.
            # Only for terminal subtasks: a mid-plan subtask legitimately ends on a
            # tool result, which becomes its handoff.
            if is_terminal:
                _record(AgentStep(
                    step_type=StepType.THOUGHT,
                    content=("[executor_meta] step budget exhausted before a final "
                             "answer; requesting the deliverable with tools withheld."),
                ))
                messages.append({
                    "role": "user",
                    "content": (
                        "You have run out of steps for exploration. Do NOT call any "
                        "more tools. Using only what you have already observed, "
                        "write your FINAL answer now, in exactly the required form."
                        + (f"\n\n{terminal_block}" if terminal_block else "")
                    ),
                })
                try:
                    final_kwargs: dict[str, Any] = {
                        "messages": messages,
                        "phase": "executor.forced_final",
                    }
                    if self._thinking_extra_body:
                        final_kwargs["extra_body"] = dict(self._thinking_extra_body)
                    forced = await self._llm.chat(**final_kwargs)
                    if forced and (forced.content or "").strip():
                        _record(AgentStep(
                            step_type=StepType.OBSERVATION,
                            content=forced.content,
                            content_source=ContentSource.MODEL_TEXT,
                        ))
                        sink_turns.append({
                            "assistant_content": forced.content,
                            "tool_calls": [],
                            "finish_reason": forced.finish_reason,
                            "prompt_tokens": forced.prompt_tokens,
                            "completion_tokens": forced.completion_tokens,
                            "reasoning_tokens": forced.reasoning_tokens,
                            "cached_prompt_tokens": forced.cached_prompt_tokens,
                            "tool_results": [],
                            "images_presented": 0,
                            "forced_final": True,
                        })
                except Exception as e:  # noqa: BLE001 - never fail the subtask here
                    logger.warning(f"Executor: forced final answer failed: {e}")

        if self._observe_tool_result_reuse:
            for observation in tool_result_observations:
                observation.pop("_reference_candidates", None)
            raw_io["tool_result_observations"] = tool_result_observations
        return steps, raw_io

    def _dedupe_tool_body(
        self, body: str, tool_name: str, seen: dict[str, int], turn_no: int
    ) -> str:
        """Collapse a repeat of an identical tool body into a pointer.

        Agents re-run the same inspection command (``ls -l /backup``, a table
        snapshot) to re-check state, and each identical body is then resent on
        every later turn. The FIRST occurrence is always returned verbatim and
        recorded in ``seen``; later identical bodies become a one-line pointer back
        to it, which the model can follow because that earlier message is still in
        the same conversation.

        Short bodies are left alone (the pointer would not be cheaper). ``seen``
        maps body -> the turn its full text was sent on, and is owned by one
        ``execute`` call so pointers never cross conversations.
        """
        if not self._dedupe_tool_results or len(body) < self._dedupe_min_chars:
            return body
        first_turn = seen.get(body)
        if first_turn is None:
            seen[body] = turn_no
            return body
        return (
            f"[identical to the earlier `{tool_name}` result in this conversation "
            f"(turn {first_turn}); {len(body)} chars unchanged, not repeated. "
            "Scroll up to that result to re-read it.]"
        )

    @staticmethod
    def _reference_candidates(output: str) -> list[str]:
        """Extract bounded path/ID/key-value probes without storing raw output."""
        probes: list[str] = []
        patterns = (
            r"(?:^|\s)(/[^\s,;]{5,})",
            r"\b(?:id|key|token|path|file)\s*[:=]\s*([^\s,;]{4,})",
            r"\b[a-f0-9]{12,}\b",
        )
        for pattern in patterns:
            for match in re.finditer(pattern, output, flags=re.IGNORECASE | re.MULTILINE):
                value = match.group(1) if match.lastindex else match.group(0)
                value = value.strip("'\"()[]{}")
                if value and value not in probes:
                    probes.append(value)
                if len(probes) >= 16:
                    return probes
        return probes

    async def execute_tool(
        self,
        tool_name: str,
        tool_input: dict[str, Any],
        search_memory: Optional[Callable[[str, list], Any]] = None,
    ) -> ToolResult:
        """Execute a tool by name with given input."""
        # Builtin tools: dispatched behind the BuiltinTools seam.
        if self._builtins.handles(tool_name):
            return await self._builtins.execute(tool_name, tool_input, search_memory)

        # Synthesized tools: load from registry
        tool_entry = self._registry.get(tool_name)
        if tool_entry and getattr(tool_entry, "run_via", ""):
            return await self._exec_via_seed(tool_entry, tool_input, search_memory)
        if tool_entry and tool_entry.code_path:
            return await self._exec_synthesized(tool_entry, tool_input)

        return ToolResult(
            output=f"Error: Unknown tool '{tool_name}'",
            success=False,
        )

    # -------------------------------------------------------------------------
    # Builtin tool bodies moved to ouroboros/runtime/builtin_tools.py (BuiltinTools).
    # execute_tool() dispatches to self._builtins for the engine-native tools.
    # -------------------------------------------------------------------------

    async def _exec_synthesized(
        self, tool_entry: ToolEntry, tool_input: dict[str, Any]
    ) -> ToolResult:
        """Execute a synthesized tool in a call-scoped process group."""
        code_path = Path(tool_entry.code_path)
        if not code_path.exists():
            return ToolResult(output=f"Error: tool code not found at {code_path}", success=False)
        if self._synth_runner is None:
            self._synth_runner = SynthToolRunner(
                self._work_dir,
                timeout=self._synth_tool_timeout,
                global_limit=self._synth_global_limit,
                per_task_limit=self._synth_task_limit,
                terminate_grace=self._synth_terminate_grace,
            )
        # Resource-level serialization is opt-in per tool: ordinary synth calls
        # remain parallel, while calls a tool reports as sharing one resource are
        # FIFO-serialized by the supervisor.
        resource_key = self._resource_key(tool_entry)
        result = await self._synth_runner.run(
            tool_name=tool_entry.name,
            code_path=str(code_path),
            tool_input=tool_input,
            task_context=self._task_context,
            resource_key=resource_key,
            isolate=getattr(tool_entry, "provenance", "evolved") != "base",
        )
        return ToolResult(**result)

    async def _exec_via_seed(
        self, tool_entry: ToolEntry, tool_input: dict[str, Any],
        search_memory: Optional[Callable[[str, list], Any]] = None,
    ) -> ToolResult:
        """Run an evolved tool inside the task environment via its seed tool."""
        from ouroboros.core import patch as _patch_mod
        from ouroboros.runtime import run_via

        seed = tool_entry.run_via
        adapter = _patch_mod.tool_runner(seed)
        if adapter is None or self._registry.get(seed) is None:
            return ToolResult(
                tool_name=tool_entry.name, success=False,
                output=f"Error: '{tool_entry.name}' runs through '{seed}', which is "
                       f"not available here.",
                error=f"no runner for {seed}",
            )
        try:
            source = Path(tool_entry.code_path).read_text(encoding="utf-8")
            allowed, why = adapter.vet(source)
            if not allowed:
                return ToolResult(tool_name=tool_entry.name, success=False,
                                  output=f"Error: '{tool_entry.name}' refused by {seed}: {why}",
                                  error=why)
            seed_input = adapter.wrap(
                run_via.program(source, dict(tool_input or {}), extra_globals=adapter.extra_globals)
            )
        except (OSError, TypeError, ValueError) as exc:
            return ToolResult(tool_name=tool_entry.name, success=False,
                              output=f"Error preparing '{tool_entry.name}': {exc}", error=str(exc))
        result = await self.execute_tool(seed, seed_input, search_memory)
        record = run_via.parse(result.output)
        if record is None:
            return ToolResult(
                tool_name=tool_entry.name, success=False, output=result.output,
                error=result.error or f"'{tool_entry.name}' did not run in the task environment",
            )
        ok = bool(record.get("ok"))
        return ToolResult(
            tool_name=tool_entry.name, success=ok,
            output=json.dumps(record.get("result"), default=str, ensure_ascii=False)
            if not isinstance(record.get("result"), str) else record["result"],
            error="" if ok else (record.get("error") or "tool reported failure"),
        )

    def _resource_key(self, tool_entry: ToolEntry) -> Optional[str]:
        """Serialization key for concurrent calls that share one task resource.

        Calls returning the same key are run one at a time; None means "no shared
        resource, safe to run in parallel".

        The key comes from the TOOL (see
        :mod:`ouroboros.runtime.tool_hooks`), because only it knows what its
        resource is: one rootfs per task, one leased environment server per
        (item, run), one database. The core naming any of those would protect
        exactly one patch's tool and let every other patch's single-writer
        resource take concurrent writers.
        """
        return resource_key_for(tool_entry, self._task_context)


class Worker:
    """Orchestrates the Plan-Execute-Judge-Memorize cycle.

    Usage:
        worker = Worker()
        experience = await worker.run(task)
    """

    def __init__(
        self,
        llm_client: Optional[LLMClient] = None,
        memory_vault: Optional[MemoryVault] = None,
        manager: Optional["Manager"] = None,
        planner: Optional[Planner] = None,
        executor: Optional[Executor] = None,
        judge: Optional[Judge] = None,
        snapshot: Optional[StateSnapshot] = None,
        tool_forge: Optional[ToolForge] = None,
        skill_packer: Optional[SkillPacker] = None,
        max_task_replans: Optional[int] = None,
        verifier: Optional[Any] = None,
        verifier_policy: Optional[VerifierPolicy] = None,
    ):
        llm = llm_client or LLMClient()
        self._llm = llm
        self._memory_vault = memory_vault
        # The Manager is the asset-lifecycle hub. Honor an injected manager (e.g.
        # a test mock) when it exposes deliver/commit; otherwise build a real one.
        self._manager = self._build_manager(
            manager, llm, memory_vault, skill_packer,
            (executor.tool_registry if executor is not None else None), tool_forge,
        )
        self._planner = planner or Planner(llm_client=llm)
        self._executor = executor or self._build_executor(llm)
        self._judge = judge or Judge(llm_client=llm)
        self._snapshot = snapshot or StateSnapshot()
        self._tool_forge = tool_forge
        self._skill_packer = skill_packer
        self._snapshot.bind_components(
            memory_vault=memory_vault,
            tool_registry=self._executor.tool_registry,
            skill_packer=skill_packer,
        )
        self._max_task_replans = (
            max_task_replans
            if max_task_replans is not None
            else get_settings().runtime.max_task_replans
        )
        # Snapshotted per Worker so a mid-run config change cannot make two
        # subtasks of the SAME task run under different budgets.
        self._terminal_extra_steps = get_settings().runtime.terminal_subtask_extra_steps
        # The dataset's objective scorer and the resolved decision about whether
        # its reward may enter the loop for THIS run. Both None => the Judge is
        # trajectory-only, which is the pre-feature behavior and the ablation.
        # The policy is what gates execution, so a run can carry a scorer without
        # ever invoking it (a frozen run, or an excluded split).
        self._verifier = verifier
        self._verifier_policy = verifier_policy
        # Optional observability sink: called with (task, experience) for each
        # attempt about to be discarded by a replan retry. None => no-op.
        self.on_attempt_complete = None
        self._work_dir = None
        self._workspace_id = uuid.uuid4().hex
        #: True when THIS Worker is a replan retry rather than the first attempt.
        #: Only a retry self-persists at the end of the chain: attempt 1 of a
        #: one-shot task is already written by the caller under its own name, and
        #: writing it again as `.attempt1.json` would duplicate every trajectory
        #: on disk.
        self._is_retry_attempt = False

    @staticmethod
    def _build_executor(llm) -> "Executor":
        """Construct this run's Executor, honoring the patch seam.

        A domain may supply an Executor SUBCLASS when its terminal answer has a
        delivery form the core must not learn. The signature is the core's, so
        this call is identical either way; no patch => the core Executor.
        """
        cls = _patch.executor_class() or Executor
        if cls is not Executor:
            logger.info(f"Using patch-supplied Executor: {cls.__name__}")
        return cls(llm_client=llm)

    @staticmethod
    def _build_manager(manager, llm, memory_vault, skill_packer, tool_registry, tool_forge):
        """Resolve the Manager.

        - If `manager` is already a Manager, use it.
        - If `manager` is a (mock) object exposing `deliver`/`commit`, trust it.
        - Otherwise construct a real Manager (the default path).
        """
        if isinstance(manager, Manager):
            return manager
        if manager is not None and hasattr(manager, "deliver") and hasattr(manager, "commit"):
            return manager
        return Manager(
            llm_client=llm,
            memory_vault=memory_vault,
            skill_packer=skill_packer,
            tool_registry=tool_registry,
            tool_forge=tool_forge,
        )

    async def _score_episode(
        self,
        task: Task,
        final_answer: Optional[str],
        delivery_report,
    ) -> Optional[VerifierScore]:
        """The objective score for this episode, or None when it is out of loop.

        None (rather than a DISABLED score) is returned when the reward is not in
        the loop, because None is what the Judge's ``verifier_score`` parameter
        reads as "grade from the trajectory alone" — the ablation and the frozen
        run must be indistinguishable from the pre-feature behavior.

        A missing container short-circuits before the scorer runs: nothing was
        executed, so there is no workspace to grade, and a 0 from a scorer pointed
        at an empty rootfs would be recorded as the agent's failure. That is
        UNJUDGEABLE, and it also saves the grading cost on an episode that cannot
        produce a number.
        """
        policy = self._verifier_policy
        if policy is None or not policy.in_loop:
            return None
        if delivery_report is not None and delivery_report.environment_missing:
            return VerifierScore.unjudgeable(
                "container-never-built",
                verifier_id=str(getattr(self._verifier, "verifier_id", "") or ""),
            )
        cfg = get_settings().verifier
        return await score_task(
            self._verifier, task, final_answer,
            policy=policy,
            timeout_sec=cfg.timeout_sec,
            expose_failed_check_names=cfg.expose_failed_check_names,
        )

    @staticmethod
    def _aggregate_assets_in_play(subtask_records: list) -> dict:
        """Aggregate (de-duped) memories/skills delivered across all subtasks.

        Reads each subtask record's `injected_memories` / `injected_skills`
        (already populated at deliver time — no extra retrieval) and merges them
        into one {"memories": [...], "skills": [...]} dict for the task-level
        distiller's "do not duplicate" guard. Memories de-dup by content, skills
        by name. Never raises — returns {} on any malformed input.
        """
        memories: list[dict] = []
        skills: list[dict] = []
        seen_mem: set = set()
        seen_skill: set = set()
        try:
            for rec in subtask_records or []:
                if not isinstance(rec, dict):
                    continue
                for m in rec.get("injected_memories", []) or []:
                    if not isinstance(m, dict):
                        continue
                    content = (m.get("content") or "").strip()
                    if not content or content in seen_mem:
                        continue
                    seen_mem.add(content)
                    memories.append({"content": content, "type": m.get("type", "")})
                for s in rec.get("injected_skills", []) or []:
                    if not isinstance(s, dict):
                        continue
                    name = (s.get("name") or "").strip()
                    if not name or name in seen_skill:
                        continue
                    seen_skill.add(name)
                    skills.append({"name": name, "abstract": s.get("abstract", "")})
        except Exception:
            return {}
        return {"memories": memories, "skills": skills}

    @staticmethod
    def _aggregate_task_asset_audit(subtask_records: list) -> dict:
        """Retain content versions, actual excerpts, and call sources for review."""
        result = {"memories": [], "skills": [], "tools": []}
        for plural in result:
            grouped = {}
            for record in subtask_records:
                for item in record.get("assets_in_play", {}).get(plural, []):
                    ref = item.get("ref")
                    if not ref:
                        continue
                    previous = grouped.get(ref)
                    if previous is None:
                        grouped[ref] = dict(item)
                    elif previous.get("content_fingerprint") != item.get("content_fingerprint"):
                        # One attempt saw multiple versions. No single version
                        # can safely receive this attempt's attribution or edit.
                        previous["content_fingerprint"] = "multiple-observed-versions"
                    elif plural == "skills":
                        if previous.get("usage_scope", "execution") != item.get("usage_scope", "execution"):
                            previous["usage_scope"] = "planning_and_execution"
                        observed = item.get("observed_instructions", "")
                        if len(observed) > len(previous.get("observed_instructions", "")):
                            previous["observed_instructions"] = observed
            result[plural] = list(grouped.values())
        return result

    async def _run_one_subtask(
        self,
        task: Task,
        orig_index: int,
        subtask: "SubTask",
        completed_results: dict[int, dict[str, Any]],
        scene: str,
        layer_num: int,
        keywords: Optional[list[str]] = None,
        task_tags: Optional[dict] = None,
        is_terminal: bool = False,
        cross_layer_deps: Optional[list[int]] = None,
    ) -> dict[str, Any]:
        """Run ONE subtask end-to-end: deliver -> execute -> inspect -> commit.

        Self-contained so a whole layer can run concurrently via asyncio.gather.
        It only READS the shared `completed_results` snapshot (earlier layers) to
        build dependency context — it never mutates parent state. Snapshot updates
        are keyed by the GLOBAL subtask index (1-based).

        ``is_terminal`` marks a sink node (no other subtask depends on it): the
        decision-carrying step. Only these enforce the adjudication-card gate.

        ``cross_layer_deps`` are the 0-based GLOBAL indices of the PRIOR layer's
        subtasks — the layer-to-layer causal edge already used in-memory for sink
        detection/aggregation. It is persisted onto the saved record's
        ``dependencies`` (and the snapshot meta) so the offline DAG is faithful,
        WITHOUT touching runtime scheduling: intra-layer ``subtask.dependencies``
        stays ``[]`` (which is what drives context-feeding and the width/depth
        budgets). Layer-1 subtasks receive ``[]`` (no prior layer).

        Returns a dict the parent uses to merge results.
        """
        # Persisted cross-layer edge (0-based global prior-layer indices), kept
        # SEPARATE from subtask.dependencies so execution/context-feeding is
        # byte-for-byte unchanged. This is metadata for the saved DAG only.
        persisted_deps = list(cross_layer_deps or [])
        idx = orig_index
        sub_no = idx + 1  # 1-based index used by snapshot + records
        logger.info(
            f"[layer {layer_num}] subtask {sub_no}: {subtask.description[:60]}..."
        )

        # Per-subtask in-play assets (isolated so the Judge inspects ONLY what
        # this subtask used). ref -> detail dict.
        sub_assets: dict[str, dict[str, dict[str, Any]]] = {
            "memories": {}, "skills": {}, "tools": {}
        }
        injected_memory_items: list[dict[str, Any]] = []
        injected_skill_items: list[dict[str, Any]] = []
        toolforge_events: list[dict[str, Any]] = []

        # Build dependency context from completed subtasks. Layer members are
        # independent (``subtask.dependencies`` is always cleared), so every
        # already-completed result is fed in.
        prior_context = ""
        if completed_results:
            prior_parts = [
                f"[Sub-task {j+1}] {completed_results[j]['subtask']}\n"
                f"Result: {completed_results[j]['result'] or '(no result)'}"
                for j in sorted(completed_results)
            ]
            prior_context = "Results from prior steps:\n" + "\n\n".join(prior_parts)

        # Manager deliver: coarse-screen + one LLM curation pass -> memory /
        # skills / tools relevant to THIS subtask.
        memory_context = ""
        skill_context = ""
        injected_memory_ids: list[str] = []
        injected_tool_names: Optional[list[str]] = None
        raw_tool_names: Any = None
        tool_fallback_reason = ""
        curation_reasoning = ""
        curation_fallback = False
        # Merge task-level (global) keywords with THIS subtask's own keywords so
        # the hybrid-recall keyword leg is tailored to the subtask (e.g. an
        # exemption-check subtask contributes "exemption" even if the global set
        # omitted it). De-dup case-insensitively, preserving order.
        merged_keywords = list(keywords or [])
        _seen_kw = {k.lower() for k in merged_keywords}
        for kw in (subtask.keywords or []):
            if kw and kw.lower() not in _seen_kw:
                _seen_kw.add(kw.lower())
                merged_keywords.append(kw)
        # Merge task-level tags (e.g. category, decided once) with THIS subtask's
        # own tags (e.g. layer, decided per step) into one {axis: [values]} map
        # that biases recall toward same-tag lessons. Values union per axis.
        merged_tags: dict[str, list[str]] = {}
        for src in (task_tags or {}, subtask.tags or {}):
            for axis, vals in (src or {}).items():
                if not vals:
                    continue
                bucket = merged_tags.setdefault(axis, [])
                for v in vals:
                    if v and v not in bucket:
                        bucket.append(v)
        try:
            delivered = await self._manager.deliver(
                subtask.description, task.query, scene=scene, keywords=merged_keywords,
                tags=merged_tags or None,
                # What this subtask's prompt states regardless. A memory that only
                # repeats the delivery contract written there is not rendered.
                already_stated=task.query,
                # Only a dataset that DECLARED a delivery contract has the form
                # mechanically enforced; only then is a memory restating that form
                # genuinely redundant. Datasets without one keep every memory (a
                # SkillsBench task.md often contains ``` code blocks as part of the
                # problem statement, which must not be mistaken for a contract).
                contract_enforced=DeliveryContract.from_context(task.context) is not None,
            )
        except Exception as e:
            logger.warning(f"Manager.deliver failed: {e}")
            delivered = None

        skills_used_this_task: list[str] = []
        if delivered is not None:
            memory_context = delivered.memory_context
            skill_context = delivered.skill_context
            injected_memory_items = delivered.memory_items
            injected_skill_items = [
                {k: v for k, v in item.items() if k != "instructions"}
                for item in delivered.skill_items
            ]
            injected_memory_ids = delivered.memory_ids
            injected_tool_names = delivered.tool_names
            raw_tool_names = getattr(delivered, "raw_tool_names", None)
            tool_fallback_reason = getattr(delivered, "tool_fallback_reason", "")
            curation_reasoning = delivered.curation_reasoning
            curation_fallback = getattr(delivered, "curation_fallback", False)
            if curation_fallback:
                logger.warning(
                    f"Subtask {sub_no}: memory injected via CURATION FALLBACK "
                    f"(not a curated pick): {curation_reasoning}"
                )
            for mid, mitem in zip(delivered.memory_ids, delivered.memory_items):
                sub_assets["memories"][mid] = {
                    **mitem,
                    "ref": mid,
                    "content": mitem.get("content", ""),
                    "type": mitem.get("type", ""),
                    # Repeated-rewrite signal for the Judge's asset-hygiene pass.
                    "amend_count": int(mitem.get("amend_count", 0) or 0),
                }
            if delivered.skill_items:
                skills_used_this_task = [s["name"] for s in delivered.skill_items]
                for sitem in delivered.skill_items:
                    sub_assets["skills"][sitem["name"]] = {
                        **sitem,
                        "ref": sitem["name"],
                        "tools": sitem.get("tools", []),
                        "abstract": sitem.get("abstract", ""),
                        "instructions": sitem.get("full_instructions", sitem.get("instructions", "")),
                        "observed_instructions": sitem.get("instructions", ""),
                        "instructions_chars": sitem.get("instructions_chars", 0),
                        "provenance": sitem.get("provenance", "evolved"),
                    }
            # FLOOR: never curate away the tool the task is graded through. (Read
            # from the SAME delivery contract the step-8.5 check uses, so the floor
            # and the check can never disagree; empty for datasets with no contract,
            # leaving curation fully in charge.)
            # Curation may legitimately return [] ("no tool needed"), and that is
            # usually harmless — the model still writes its script from what it
            # already observed. But when the DATASET's contract says the answer is
            # only credible if it was executed in the task's own environment,
            # removing that tool leaves the subtask unable to produce ANY evidence:
            # the agent executes nothing and submits an empty answer. Narrowing the
            # tool set is still allowed; erasing the floor is not.
            _contract_for_floor = DeliveryContract.from_context(
                getattr(task, "context", None)
            )
            required = list(_contract_for_floor.sandbox_tools) if _contract_for_floor else []
            if required and injected_tool_names is not None:
                missing_floor = [t for t in required if t not in injected_tool_names]
                if missing_floor:
                    injected_tool_names = list(injected_tool_names) + missing_floor
                    logger.info(
                        f"Subtask {sub_no}: re-added contract tool(s) {missing_floor} "
                        f"that curation dropped (delivery contract requires execution "
                        f"in the task environment)."
                    )
            logger.info(
                f"Manager delivered {len(delivered.skill_items)} skill(s), "
                f"{len(delivered.memory_items)} memory item(s), "
                f"tools={'ALL' if injected_tool_names is None else injected_tool_names}"
            )

        # Combine context (overall goal + task metadata + work_dir env + deps + skills + memory)
        # Carry the FULL original task query as a context anchor. A subtask is
        # ONE decomposition step of the task; without the overall objective it
        # loses the task's allowed outputs and decision baseline (e.g. a
        # "default-approve, only flag above threshold" stance) and drifts. This
        # is framework-level and task-agnostic — every dataset benefits — NOT a
        # per-task prompt patch. Marked context-only so the subtask still
        # executes its own step rather than answering the whole task here.
        task_goal_str = (
            "OVERALL TASK (context only — you are executing ONE sub-step of it, "
            "shown below as 'Task:'; do NOT try to solve the whole task here):\n"
            f"{task.query}"
        )
        task_context_str = ""
        if task.context:
            if get_settings().runtime.compact_task_context:
                rendered_context = self._planner._render_task_content(task)
            else:
                # tool_only_keys are dropped here too: this block is part of the
                # executor's start_input, which is resent on EVERY tool-calling
                # turn, so a rendered table dump is billed once per turn.
                rendered_context = "\n".join(
                    f"{k}: {v}"
                    for k, v in prompt_visible_context(task.context).items()
                )
            if rendered_context:
                task_context_str = "Task metadata:\n" + "\n".join(
                    f"  {line}" for line in rendered_context.splitlines()
                )
        if self._work_dir is not None:
            env_line = (
                f"  work_dir: {self._work_dir}  "
                "(scratch space for intermediate files; relative paths resolve here)"
            )
            task_context_str = (
                (task_context_str + "\n" + env_line) if task_context_str
                else "Task metadata:\n" + env_line
            )
        combined_context = "\n\n".join(
            part for part in [task_goal_str, task_context_str, prior_context, skill_context, memory_context] if part
        ) or None

        # -- Snapshot: subtask started (keyed by global index + its layer).
        assets_observed_at = now_iso()
        self._snapshot.start_subtask(
            sub_no,
            subtask.description,
            dependencies=persisted_deps,
            injected_memories=injected_memory_items,
            injected_skills=injected_skill_items,
            injected_tools=injected_tool_names,
            curation_reasoning=curation_reasoning,
            curation_fallback=curation_fallback,
            layer=layer_num,
            keywords=merged_keywords,
            tags=merged_tags,
            **({"assets_observed_at": assets_observed_at} if get_settings().manager.evolution.asset_feedback_mode == "task_end" else {}),
        )

        # Stream each step into the snapshot AS produced, keyed by THIS subtask's
        # global index so concurrent siblings never write to each other's slot.
        def _on_step(step, _idx=sub_no):
            self._snapshot.record_step({
                "step_type": step.step_type.value,
                "content": step.content[:500],
                "tool_name": step.tool_name,
                "subtask_index": _idx,
            })

        # Wrap the Manager's memory search so each Worker-initiated pull is
        # recorded onto THIS subtask's meta (query + keywords + gated lessons).
        # Pure observability; the result text passed back is unchanged.
        search_memory_events: list[dict[str, Any]] = []

        async def _search_memory_recorded(query, keywords, _idx=sub_no):
            observed = []
            if get_settings().manager.evolution.asset_feedback_mode == "task_end":
                response = await self._manager.search_memory_for_worker(
                    query, keywords, return_snapshot=True,
                )
                # Collaborators that still return the legacy text remain usable.
                if isinstance(response, tuple) and len(response) == 2:
                    result, observed = response
                else:
                    result = response
                for item in observed:
                    ref = item.get("ref")
                    if not ref:
                        continue
                    previous = sub_assets["memories"].get(ref)
                    if previous is None:
                        sub_assets["memories"][ref] = dict(item)
                    elif previous.get("content_fingerprint") != item.get("content_fingerprint"):
                        previous["content_fingerprint"] = "multiple-observed-versions"
            else:
                result = await self._manager.search_memory_for_worker(query, keywords)
            search_observed_at = now_iso()
            try:
                search_memory_events.append({
                    "query": query or "",
                    "keywords": list(keywords or []),
                    "result": (result or "")[:1500],
                    "memories": observed,
                    "timestamp": search_observed_at,
                })
                self._snapshot.record_search_memory(
                    query=query, keywords=keywords, result=result or "",
                    subtask_index=_idx,
                    **({"memories": observed, "timestamp": search_observed_at}
                       if get_settings().manager.evolution.asset_feedback_mode == "task_end" else {}),
                )
            except Exception:
                pass
            return result

        # Training-grade incremental raw LLM I/O for this subtask (start input
        # once + per-turn deltas), returned by execute() and persisted on the
        # subtask record. Reconstruct prompt at turn k = start_input + turns[:k].
        steps, raw_io = await self._executor.execute(
            query=subtask.description,
            context=combined_context,
            available_tools=injected_tool_names,
            search_memory=_search_memory_recorded,
            on_step=_on_step,
            is_terminal=is_terminal,
            extra_steps=self._terminal_extra_steps if is_terminal else 0,
        )
        subtask.completed = True

        # Extract subtask result from last observation
        subtask_answer = None
        if steps:
            last_obs = [s for s in steps if s.step_type == StepType.OBSERVATION]
            if last_obs:
                subtask_answer = last_obs[-1].content

        # Accumulate tools called this subtask as in-play assets.
        for item in raw_io.get("tool_assets", []):
            ref = item.get("ref")
            if ref:
                previous = sub_assets["tools"].get(ref)
                if previous and previous.get("content_fingerprint") != item.get("content_fingerprint"):
                    previous["content_fingerprint"] = "multiple-observed-versions"
                elif previous is None:
                    sub_assets["tools"][ref] = dict(item)
        for step in steps:
            tname = step.tool_name
            if not tname or tname in sub_assets["tools"]:
                continue
            info = self._executor.get_tool_info(tname)
            if not isinstance(info, dict):
                # Not a registered tool (a hallucinated name): nothing to credit.
                continue
            sub_assets["tools"][tname] = {
                "ref": tname,
                "description": info["description"] if info else "",
                "source": info["source"] if info else "",
            }

        sub_assets_lists = {
            "memories": list(sub_assets["memories"].values()),
            "skills": list(sub_assets["skills"].values()),
            "tools": list(sub_assets["tools"].values()),
        }

        # -- JUDGE + MANAGER DISTILL (parallel): asset hygiene and experience
        # extraction run concurrently. Distillation is skipped when memory is
        # frozen (no wasted LLM call); Judge inspection always runs.
        sub_verdict = None
        distilled_lessons: list[dict] = []
        freeze_memory = get_settings().manager.evolution.freeze_assets.memory
        # Read-only (test) mode: commit_subtask will write nothing, so skip the
        # distill LLM call entirely (same reasoning as the freeze skip — no
        # wasted call). Judge inspection still runs for the handoff/diagnosis.
        task_end_feedback = get_settings().manager.evolution.asset_feedback_mode == "task_end"
        skip_distill = task_end_feedback or freeze_memory or self._manager.is_readonly
        try:
            def judge_call():
                return self._judge.inspect_subtask(
                    subtask.description, steps, assets_in_play=sub_assets_lists,
                    ground_truth=task.ground_truth or task.asset_ground_truth,
                    readonly=self._manager.is_readonly,
                )
            if skip_distill:
                sub_verdict = await judge_call()
            else:
                def distill_call():
                    return self._manager.distill_subtask_lessons(
                        subtask.description, steps,
                        assets_in_play=sub_assets_lists,
                    )
                sub_verdict, distilled_lessons = await _run_independent_retry_failed_once(
                    judge_call, distill_call
                )
                if isinstance(sub_verdict, BaseException):
                    sub_verdict = None
                if isinstance(distilled_lessons, BaseException):
                    distilled_lessons = []
        except Exception as e:
            logger.warning(f"inspect_subtask/distill parallel failed: {e}")

        # A TERMINAL subtask whose required artifact the sandbox tool reported
        # absent cannot be a success, whatever the Judge concluded — the same rule
        # the task-level gate applies after grade_task, moved to where it still
        # changes something: this verdict gates lesson distillation, so leaving it
        # at SUCCESS writes lessons out of a subtask that did not deliver.
        # Mechanical evidence only, and only for the sink node — an exploratory
        # subtask is not expected to have written the deliverable yet.
        if (
            is_terminal
            and sub_verdict is not None
            and sub_verdict.subtask_outcome == TaskOutcome.SUCCESS
        ):
            absent = absent_required_paths(
                steps, DeliveryContract.from_context(task.context)
            )
            if absent:
                logger.warning(
                    f"Subtask {sub_no}: Judge graded SUCCESS but the required "
                    f"artifact(s) {absent} are absent from the graded environment; "
                    f"downgrading to failure."
                )
                sub_verdict.subtask_outcome = TaskOutcome.FAILURE
                note = ", ".join(absent)
                sub_verdict.diagnosis = (
                    f"{sub_verdict.diagnosis}\n[delivery] required artifact(s) "
                    f"absent from the graded environment: {note}"
                ).strip()

        full_handoff_text = (
            sub_verdict.handoff
            if (sub_verdict is not None and sub_verdict.handoff)
            else subtask_answer
        )
        handoff_text = self._protect_handoff(full_handoff_text or "")

        # -- MANAGER (per subtask): execute the Judge's rulings + write lessons.
        # Asset writes are serialized by the Manager's own asset lock.
        commit_report: dict[str, Any] = {}
        try:
            commit_report = await self._manager.commit_subtask(
                task, subtask.description, steps, subtask_answer,
                verdict=sub_verdict, injected_memory_ids=injected_memory_ids,
                distilled_lessons=distilled_lessons,
                keywords=merged_keywords,
                # Structural signal: this subtask belongs to the FINAL decision
                # layer and is a sink (no downstream subtask depends on it) — the
                # terminal synthesis/adjudication step. `is_terminal` is set by
                # the planner loop (is_final layer) and is the same flag that
                # gates the adjudication-card requirement, so it is the robust
                # structural identifier (not a keyword guess). Its
                # subtask_outcome is success-by-construction, so its "success"
                # must not feed downstream rewards/asset creation.
                is_final_adjudication=is_terminal,
            )
        except Exception as e:
            logger.warning(f"commit_subtask failed: {e}")

        executed_this_sub = commit_report.get("executed_retirements", []) if commit_report else []
        forged = commit_report.get("forged_tool") if commit_report else None
        packed_skills = commit_report.get("packed_skills", []) if commit_report else []
        distilled_lessons_written = commit_report.get("distilled_lessons", []) if commit_report else []
        if forged:
            toolforge_events.append(forged)
            self._snapshot.record_toolforge_event(forged, subtask_index=sub_no)

        record = {
            "index": sub_no,
            "layer": layer_num,
            "description": subtask.description,
            # Cross-layer causal edge (0-based global prior-layer indices) so the
            # saved DAG matches the layer chain used internally for sink
            # detection. Layer-1 records keep []. Intra-layer members remain
            # independent (this is NOT subtask.dependencies, which stays []).
            "dependencies": persisted_deps,
            "injected_memories": injected_memory_items,
            "injected_skills": injected_skill_items,
            "injected_tools": injected_tool_names,
            "assets_in_play": sub_assets_lists if task_end_feedback else {},
            **({"assets_observed_at": assets_observed_at} if task_end_feedback else {}),
            "raw_tool_selection": raw_tool_names,
            "tool_fallback_reason": tool_fallback_reason,
            "curation_reasoning": curation_reasoning,
            # True => memory was pushed via the curation FAIL-SAFE fallback (LLM/
            # parse failure), not a curated pick. Explicit trajectory marker.
            "curation_fallback": curation_fallback,
            # Merged (task + subtask level) recall signals actually used for this
            # subtask's delivery; persisted for offline analysis of tag-biased recall.
            "keywords": merged_keywords,
            "tags": merged_tags,
            "toolforge_events": toolforge_events,
            "result": subtask_answer,
            # Existing trajectory is the sole full-text audit copy. Downstream
            # receives the bounded baton below; no extra plaintext artifact is
            # written into the task directory.
            "handoff": full_handoff_text,
            "downstream_handoff": handoff_text,
            "step_count": len(steps),
            "subtask_outcome": sub_verdict.subtask_outcome.value if sub_verdict else None,
            "diagnosis": sub_verdict.diagnosis if sub_verdict else "",
            "asset_verdicts": [
                v.model_dump(mode="json") for v in sub_verdict.asset_verdicts
            ] if sub_verdict else [],
            "executed_retirements": executed_this_sub,
            "retire_counts": commit_report.get("retire_counts", {}) if commit_report else {},
            "packed_skills": packed_skills,
            "distilled_lessons": distilled_lessons_written,
            "search_memory_events": search_memory_events,
            # Training-grade incremental raw LLM I/O (start input + per-turn
            # deltas). Reconstruct the prompt at turn k = start_input + turns[:k].
            "raw_io": raw_io,
        }
        if "distillation_candidates" in commit_report:
            record["distillation_candidates"] = commit_report["distillation_candidates"]
            record["memory_write_status"] = commit_report["memory_write_status"]
        if "pending_memory_amendments" in commit_report:
            record["pending_memory_amendments"] = commit_report["pending_memory_amendments"]
            record["memory_amendment_status"] = commit_report["memory_amendment_status"]

        # -- Snapshot: subtask finished (keyed by global index).
        self._snapshot.end_subtask(
            result=subtask_answer, step_count=len(steps), subtask_index=sub_no
        )
        if sub_verdict is not None:
            self._snapshot.record_subtask_judgement(
                subtask_outcome=sub_verdict.subtask_outcome.value,
                diagnosis=sub_verdict.diagnosis,
                executed_retirements=executed_this_sub,
                asset_verdicts=[v.model_dump(mode="json") for v in sub_verdict.asset_verdicts],
                handoff=handoff_text or "",
                subtask_index=sub_no,
            )
        # -- Snapshot: what the Manager PRODUCED for this subtask (6.1 / 6.3).
        if packed_skills or distilled_lessons_written:
            self._snapshot.record_subtask_production(
                packed_skills=packed_skills,
                distilled_lessons=distilled_lessons_written,
                subtask_index=sub_no,
            )

        return {
            "orig_index": idx,
            "description": subtask.description,
            "subtask_obj": subtask,
            "steps": steps,
            "handoff": handoff_text,
            "record": record,
            "executed_retirements": executed_this_sub,
            "forged": forged,
            "packed_skills": packed_skills,
            "skills_used": skills_used_this_task,
            "failed": (
                sub_verdict is not None
                and sub_verdict.subtask_outcome == TaskOutcome.FAILURE
            ),
            "diagnosis": sub_verdict.diagnosis if sub_verdict else "",
        }

    @staticmethod
    def _protect_handoff(text: str) -> str:
        """Return a bounded downstream baton without creating another raw copy."""
        cfg = get_settings().runtime
        if not cfg.protect_handoff or len(text) <= cfg.handoff_max_chars:
            return text
        limit = max(256, int(cfg.handoff_max_chars))
        digest = hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()[:16]
        marker = (
            f"\n\n[handoff protected: original_chars={len(text)} "
            f"sha256={digest}; full text remains in the task's existing audit trajectory]"
        )
        # Preserve both the conclusion-leading prefix and unresolved tail.
        separator = "\n...\n"
        body_budget = max(64, limit - len(marker) - len(separator))
        prefix_len = (body_budget * 3) // 4
        suffix_len = body_budget - prefix_len
        protected = text[:prefix_len] + separator + text[-suffix_len:] + marker
        return protected[:limit]

    async def run(self, task: Task, prior_failure: str = "", prior_scene: str = "") -> Experience:
        """Run the full agent loop on a task.

        Args:
            task: The task to solve.
            prior_failure: On a replan retry, the Judge's reusable tip from the
                failed attempt, surfaced to the Planner.
            prior_scene: On a replan retry, the scene from the previous attempt's
                deliver_for_plan; reused as-is (scene depends only on task content).

        Returns:
            Experience object capturing the full trajectory and outcome.
        """
        start_time = time.monotonic()
        task_end_feedback = get_settings().manager.evolution.asset_feedback_mode == "task_end"
        attempt_id = uuid.uuid4().hex
        if task_end_feedback:
            task.context["_asset_attempt_id"] = attempt_id
            task.context["tool_only_keys"] = list(dict.fromkeys([
                *(task.context.get("tool_only_keys") or []), "_asset_attempt_id",
            ]))
        logger.info(f"Worker starting task: {task.query[:80]}... (id={task.id[:8]})")

        # Tag every LLM call made while running THIS task with its task_id so
        # per-phase attribution survives task-level concurrency (the ContextVar
        # is per-coroutine-tree). Replan retries reuse the same task_id.
        from ouroboros.core.llm import reset_current_task_id, set_current_task_id
        _task_tok = set_current_task_id(task.id)
        from ouroboros.evolution.asset_events import set_task as _set_asset_task
        _set_asset_task(task.id)
        refresh = getattr(self._manager, "refresh_stores", None)
        if callable(refresh):
            refresh()
        # Fallback attribution anchor into call_log. Pure observability.
        llm_call_offset = self._llm.logged_call_count()

        # Confine all intermediate files to an isolated per-task cache dir.
        self._setup_work_dir(task)

        # -- Snapshot: task started
        self._snapshot.start_task(task.id, task.query, task.context)

        # 1. Plan — the Manager curates which assets should inform decomposition,
        # then the Planner decomposes with that view.
        plan_context: Optional[dict[str, Any]] = None
        planning_assets = {"memories": [], "skills": [], "tools": []}
        scene = prior_scene  # reuse from prior attempt if available, else synthesized below
        try:
            plan_assets = await self._manager.deliver_for_plan(task, prior_scene=prior_scene)
            scene = getattr(plan_assets, "scene", "") or scene
            assets_text = self._render_plan_assets(plan_assets)
            if task_end_feedback:
                plan_observed_at = now_iso()
                planning_assets["memories"] = [
                    {**item, "ref": ref, "usage_scope": "planning", "observed_at": plan_observed_at}
                    for ref, item in zip(plan_assets.memory_ids, plan_assets.memory_items)
                ]
                planning_assets["skills"] = [
                    {**item, "ref": item["name"],
                     "instructions": item.get("full_instructions", item.get("instructions", "")),
                     "observed_instructions": "", "usage_scope": "planning_name_only",
                     "observed_at": plan_observed_at}
                    for item in plan_assets.skill_items
                ]
                self._snapshot.record_planning_assets(planning_assets)
            if assets_text:
                plan_context = {
                    "plan_assets": assets_text,
                    "plan_sops": [m.get("content", "") for m in plan_assets.memory_items],
                }
        except Exception as e:
            logger.warning(f"Manager.deliver_for_plan failed: {e}")

        # If this is a replan retry, surface the prior attempt's failure tip.
        if prior_failure:
            plan_context = plan_context or {}
            plan_context["prior_failure"] = prior_failure

        # 2. Execute — ROLLING / INCREMENTAL layer-by-layer planning.
        # Rather than producing the whole DAG up front, each ROUND the planner
        # emits ONLY the next layer (mutually-independent subtasks run in
        # parallel via asyncio.gather) and self-reports whether that layer is the
        # final decision layer. After a layer runs, its concise per-subtask
        # HANDOFF batons (Judge-refined, never the full trajectory) feed the next
        # round's plan_next so the planner reacts to what just happened —
        # including every failure in the layer, not just the first. Serial depth
        # is hard-capped at max_plan_depth (on reaching it a final layer is
        # forced); per-layer fan-out at max_parallel_subtasks.
        full_trajectory: list[AgentStep] = []
        subtask_steps: dict[int, list[AgentStep]] = {}
        self._skills_used_accumulator: list[str] = []
        self._tools_synthesized_accumulator: list[dict[str, Any]] = []
        self._skills_packed_accumulator: list[dict[str, Any]] = []
        # 6.1 subtask-level distilled lessons (so the dashboard "New Memory" card
        # reflects the real write volume, not just the 11 task-level distill).
        self._lessons_distilled_accumulator: list[dict[str, Any]] = []
        subtask_records: list[dict[str, Any]] = []
        planner_records: list[dict[str, Any]] = []
        # Aggregated across all subtasks: everything the Manager actually retired.
        executed_retirements_all: list[dict[str, Any]] = []

        max_plan_depth = get_settings().runtime.max_plan_depth

        # Flat, GLOBAL-indexed list of every subtask executed so far (global
        # 0-based index == position). Rolling layers append here, so indices stay
        # contiguous.
        all_subtasks: list[SubTask] = []
        # Completed-subtask results keyed by GLOBAL 0-based index. Downstream
        # layers read ALL prior handoffs (rolling: later work benefits from every
        # earlier layer). `dependencies` here is a synthesized layer CHAIN used
        # ONLY by aggregation to recognize the final layer as the decision sink.
        completed_results: dict[int, dict[str, Any]] = {}
        # The handoff feed for plan_next: one entry per completed layer, each a
        # list of {index, description, subtask_outcome, diagnosis, handoff}.
        completed_layers_feed: list[list[dict[str, Any]]] = []

        keywords: list[str] = []
        task_tags: dict[str, list[str]] = {}
        round_no = 0
        layer_display = 0            # 1-based layer number shown on the dashboard
        prev_layer_global: list[int] = []  # previous layer's 0-based global indices
        is_final = False

        while True:
            round_no += 1
            # Layers still permitted, THIS one included (hard max_plan_depth
            # ceiling). When it hits 1, plan_next forces a final decision layer.
            remaining_depth = max(1, max_plan_depth - (round_no - 1))
            round_ctx = plan_context if round_no == 1 else None
            layer_subtasks, is_final = await self._planner.plan_next(
                task,
                completed_layers=completed_layers_feed,
                round_no=round_no,
                remaining_depth=remaining_depth,
                context=round_ctx,
            )
            plan_record = getattr(self._planner, "last_plan_record", None)
            if isinstance(plan_record, dict) and plan_record:
                planner_records.append(plan_record.copy())
            if round_no == 1:
                keywords = getattr(self._planner, "last_keywords", []) or []
                task_tags = getattr(self._planner, "last_task_tags", {}) or {}

            # Assign contiguous GLOBAL indices to this layer and register them.
            layer_global = list(range(len(all_subtasks), len(all_subtasks) + len(layer_subtasks)))
            all_subtasks.extend(layer_subtasks)
            layer_display += 1

            # -- Snapshot: record this layer's plan. Round 1 initializes the plan
            # (with scene/keywords); later rounds APPEND so index/layer stay
            # contiguous across the rolling rounds.
            self._snapshot.record_plan(
                [
                    # Persist the cross-layer causal edge (0-based global indices
                    # of the PRIOR layer) so the dashboard's plan view shows the
                    # layer chain too. Layer 1 -> []. Intra-layer members stay
                    # independent (runtime scheduling is unchanged).
                    {"description": st.description, "dependencies": list(prev_layer_global),
                     "keywords": st.keywords, "tags": st.tags, "layer": layer_display}
                    for st in layer_subtasks
                ],
                sops=getattr(self._planner, "last_sops", []),
                scene=scene or "",
                keywords=keywords,
                task_tags=task_tags,
                append=(round_no > 1),
            )

            logger.info(
                f"Executing layer {layer_display} (round {round_no}): "
                f"{len(layer_global)} subtask(s) "
                f"{'in PARALLEL' if len(layer_global) > 1 else 'serial'} -> "
                f"global indices {layer_global}, is_final={is_final}"
            )

            # Run every subtask in this layer concurrently. Each _run_one_subtask
            # is self-contained and only READS completed_results (all earlier
            # layers, already finished), so siblings never race. Only the FINAL
            # (decision) layer's subtasks enforce the adjudication-card gate.
            coros = [
                self._run_one_subtask(
                    task=task,
                    orig_index=gidx,
                    subtask=all_subtasks[gidx],
                    completed_results=completed_results,
                    scene=scene,
                    keywords=keywords,
                    task_tags=task_tags,
                    layer_num=layer_display,
                    is_terminal=is_final,
                    # Persist the layer-to-layer causal edge onto each record:
                    # every subtask in THIS layer depends on ALL subtasks of the
                    # previous layer (0-based global indices). Layer 1 -> [].
                    # Mirrors the synthesized chain used for sink detection.
                    cross_layer_deps=prev_layer_global,
                )
                for gidx in layer_global
            ]
            layer_results = await asyncio.gather(*coros)

            # Merge results in global-index order so shared accumulators and the
            # final answer are deterministic regardless of completion order.
            layer_feed: list[dict[str, Any]] = []
            for res in sorted(layer_results, key=lambda r: r["orig_index"]):
                idx = res["orig_index"]
                full_trajectory.extend(res["steps"])
                subtask_steps[idx + 1] = list(res["steps"])
                completed_results[idx] = {
                    "index": idx,
                    "subtask": res["description"],
                    # `result` carries the Judge-refined handoff (concise baton
                    # for downstream context). `answer` carries the subtask's
                    # ACTUAL full output (incl. whatever terminal artifact the
                    # task requires) — so aggregation can keep the decision
                    # layer's result verbatim.
                    "result": res["handoff"],
                    "answer": (res["record"].get("result") if res.get("record") else None)
                              or res["handoff"],
                    # Synthesized layer-chain edge (each layer depends on the
                    # previous one). Rolling layers are otherwise independent;
                    # this chain lets _aggregate_results recognize the LAST layer
                    # as the sole decision sink (deepest, depended-on by nobody).
                    "dependencies": list(prev_layer_global),
                }
                subtask_records.append(res["record"])
                self._skills_used_accumulator.extend(res["skills_used"])
                if res["forged"]:
                    self._tools_synthesized_accumulator.append({
                        "name": res["forged"].get("tool_name"),
                        "description": res["forged"].get("tool_description", ""),
                        "source": "forged",
                    })
                for pk in res.get("packed_skills", []) or []:
                    self._skills_packed_accumulator.append({
                        "name": pk.get("name", ""),
                        "tools": pk.get("tools", []),
                    })
                # 6.1: accumulate the lessons this subtask actually wrote.
                for lesson in (res["record"].get("distilled_lessons") or []):
                    self._lessons_distilled_accumulator.append({
                        "content": lesson.get("content", ""),
                        "type": lesson.get("type", "subtask"),
                    })
                for r in res["executed_retirements"]:
                    executed_retirements_all.append({**r, "subtask_index": idx + 1})
                # Feed record for the next plan_next round: the full triple the
                # planner needs to know which subtask succeeded/failed and why.
                layer_feed.append({
                    "index": idx + 1,  # 1-based (matches snapshot/records)
                    "description": res["description"],
                    "subtask_outcome": (res["record"].get("subtask_outcome")
                                        if res.get("record") else None),
                    "diagnosis": res.get("diagnosis", ""),
                    "handoff": res.get("handoff", ""),
                    # The subtask-level tags this step was filed under. Carried so
                    # the next round's planner can SEE its own earlier
                    # classifications instead of re-deriving them from the
                    # descriptions; what (if anything) to do about them is the
                    # domain's business, not the core's.
                    "tags": dict(all_subtasks[idx].tags or {}),
                })

            completed_layers_feed.append(layer_feed)
            prev_layer_global = layer_global

            # Terminate when the planner reports the decision layer OR the hard
            # depth ceiling is reached (remaining_depth==1 forced is_final too).
            if is_final or round_no >= max_plan_depth:
                break

        # Assemble subtask_results for aggregation in stable global-index order.
        subtask_results: list[dict[str, Any]] = [
            completed_results[idx] for idx in sorted(completed_results)
        ]

        # 3. Aggregate: synthesize task-level final answer from subtask results
        final_answer = await self._aggregate_results(task, subtask_results)

        # 3a. Domain review of the answer, BEFORE anything reads it. A dataset can
        # only catch some wrong-answer shapes once the answer exists, and doing it
        # after grading would change nothing: the grade, the objective score and
        # the replan decision all read final_answer. No registered reviewer (every
        # dataset by default) leaves the aggregated answer untouched.
        #
        # Handed subtask_RECORDS, not the aggregator's subtask_results: the records
        # carry the full per-subtask trajectory (raw_io, injected assets), while
        # subtask_results is the trimmed baton the aggregator needs (index/subtask/
        # result/answer/dependencies). A reviewer that has to re-judge the answer
        # needs the evidence the run actually gathered, which only the records hold.
        final_answer = await self._review_final_answer(
            task, final_answer, subtask_records
        )
        self._snapshot.record_final_answer(final_answer)

        # 3b. Deterministic delivery check on the answer that will actually be
        # graded. Runs here rather than inside the Executor because this is the
        # first point where the FINAL artifact exists (aggregation can return a
        # subtask observation verbatim). Logged and snapshotted; the Judge receives
        # the same findings as evidence. A contract violation makes the outcome
        # non-success, which is what feeds the replan loop below.
        delivery_report = None
        _contract = DeliveryContract.from_context(task.context)
        if _contract is not None:
            delivery_report = check_delivery(final_answer, _contract, full_trajectory)
            if not delivery_report.ok or delivery_report.unverified_paths:
                logger.warning(
                    f"Delivery contract findings for task {task.id}: "
                    f"violations={delivery_report.violations} "
                    f"unverified_paths={delivery_report.unverified_paths} "
                    f"sandbox_tool_calls={delivery_report.sandbox_tool_calls}"
                )
            self._snapshot.record_delivery_check({
                "violations": list(delivery_report.violations),
                "unverified_paths": list(delivery_report.unverified_paths),
                "sandbox_tool_calls": delivery_report.sandbox_tool_calls,
                "ok": delivery_report.ok,
                "environment_missing": delivery_report.environment_missing,
                "env_missing_calls": delivery_report.env_missing_calls,
            })

        # 3c. Objective score. Runs AFTER the deliverable exists and BEFORE the
        # Judge, because the Judge is the consumer: the score is the external
        # anchor its asset rulings are checked against, not a post-hoc metric.
        if task_end_feedback:
            self._snapshot.save()
        verifier_score = await self._score_episode(task, final_answer, delivery_report)

        # 4. JUDGE (task level, once): grade success/failure ONLY. Uses
        # ground_truth (semantic) when present, else independent. On a non-success
        # grade it also returns a short reusable tip (verdict.memory).
        self._snapshot.set_status("reflecting")
        grade = await self._judge.grade_task(
            task, full_trajectory, final_answer, subtask_records=subtask_records,
            verifier_score=verifier_score,
        )
        reflection = grade  # alias: downstream uses .outcome / .diagnosis / .memory

        # A hard delivery violation cannot be a success, whatever the Judge says.
        # The required artifact is mechanically absent, so the grader has nothing to
        # replay and the item scores zero regardless. Downgrading to PARTIAL keeps
        # the distinction from a wrong answer (the work may be sound, the delivery
        # is not) and, since != SUCCESS, triggers the replan below so the agent gets
        # a chance to re-emit the artifact in the required form.
        # NOTE: only ``violations`` (artifact absent/malformed) force this.
        # ``unverified_paths`` is heuristic path-matching evidence, so it informs the
        # Judge but never overrides it -- a false positive there must not fail a
        # genuinely correct run.
        if delivery_report is not None and not delivery_report.ok:
            if reflection.outcome == TaskOutcome.SUCCESS:
                logger.warning(
                    f"Task {task.id}: Judge graded SUCCESS but the delivery contract "
                    f"is violated ({delivery_report.violations}); downgrading to "
                    f"partial. The graded artifact is absent, so this would score 0."
                )
                reflection.outcome = TaskOutcome.PARTIAL
                note = "; ".join(delivery_report.violations)
                reflection.diagnosis = (
                    f"{reflection.diagnosis}\n[delivery contract] {note}".strip()
                )

        # No container at all is a HARNESS fault, so it is separated from the
        # partial downgrade above: nothing the agent did was observable, so the
        # episode is a FAILURE and is labelled as infrastructure so offline
        # reporting can hold it apart from a wrong answer. The Judge's tip is
        # dropped for the same reason — a "lesson" distilled from an episode that
        # never ran would enter the shared pool as task knowledge.
        if delivery_report is not None and delivery_report.environment_missing:
            reflection.outcome = TaskOutcome.FAILURE
            reflection.diagnosis = (
                f"{reflection.diagnosis}\n[infrastructure] this task's container "
                f"never existed ({delivery_report.env_missing_calls} sandbox call(s) "
                f"reported no environment); nothing ran, so this is not an agent "
                f"error."
            ).strip()
            reflection.memory = ""

        # The scorer could not produce a number, so a replan would be chosen by an
        # unanchored Judge. Abandon instead of spending the budget (opt-in: whether
        # this is right depends on what an attempt COSTS the dataset).
        abandoned = (
            verifier_score is not None
            and verifier_score.status is VerifierStatus.ERROR
            and get_settings().verifier.abandon_on_verifier_error
        )
        if abandoned:
            logger.warning(
                f"Task {task.id}: the objective scorer produced no score "
                f"({verifier_score.reason}); abandoning instead of replanning under "
                f"an unanchored Judge."
            )
            reflection.outcome = TaskOutcome.FAILURE
            reflection.diagnosis = (
                f"{reflection.diagnosis}\n[abandoned] the objective scorer produced "
                f"no score ({verifier_score.reason}), so a retry would be chosen by "
                f"a Judge with no anchor; not scored 0."
            ).strip()
            reflection.memory = ""

        self._snapshot.record_reflection({
            "outcome": reflection.outcome.value,
            "diagnosis": reflection.diagnosis,
            "memory": reflection.memory,
            "has_ground_truth": task.ground_truth is not None,
        })

        # 5. Memorize: the Judge builds the raw Experience (no writes); the
        # Manager's task-level commit distills reusable memory + records outcome.
        self._snapshot.set_status("memorizing")
        experience = self._judge.build_experience(
            task, full_trajectory, reflection.outcome
        )
        if task_end_feedback:
            experience.id = attempt_id
        # Attach observability records.
        experience.final_answer = final_answer
        experience.subtask_records = subtask_records
        experience.subtask_steps = subtask_steps
        experience.planner_records = planner_records
        experience.planning_assets = planning_assets
        experience.diagnosis = reflection.diagnosis
        if delivery_report is not None:
            experience.delivery_check = {
                "ok": delivery_report.ok,
                "violations": list(delivery_report.violations),
                "unverified_paths": list(delivery_report.unverified_paths),
                "sandbox_tool_calls": delivery_report.sandbox_tool_calls,
                # The real observations of the graded environment, kept apart
                # from the heuristic fields above so a case study can tell "no
                # container" from "wrong answer" without re-running the grader.
                "environment_missing": delivery_report.environment_missing,
                "environment_verified": delivery_report.environment_verified,
                "env_missing_calls": delivery_report.env_missing_calls,
                "absent_paths": list(delivery_report.absent_paths),
                "confirmed_paths": list(delivery_report.confirmed_paths),
                "ok_calls": delivery_report.ok_calls,
                "failed_calls": delivery_report.failed_calls,
            }
        if verifier_score is not None:
            experience.verifier_score = verifier_score.as_record()
            experience.feedback_score = verifier_score.as_record()
        # pass@1: THIS attempt's grade. A replan overwrites `outcome` with the
        # retry's result but must leave this alone, so upstream's no-retry number
        # stays reportable from the same run.
        experience.first_attempt_outcome = reflection.outcome.value
        experience.attempts = 1
        experience.scene = scene or ""
        experience.keywords = keywords or []
        experience.task_tags = task_tags or {}
        experience.grade_memory = getattr(reflection, "memory", "") or ""
        experience.executed_retirements = executed_retirements_all
        # Aggregate the memories/skills that were in front of the agent across
        # all of this task's subtasks (de-duped) so the task-level distill can
        # look before writing — same "do not duplicate" discipline as 6.1. No
        # extra retrieval: these are already recorded on each subtask record.
        task_assets_in_play = self._aggregate_assets_in_play(subtask_records)
        if task_end_feedback:
            preview_callback = None
            policy = self._verifier_policy
            verifier_cfg = get_settings().verifier
            if (policy is not None and policy.in_loop
                    and callable(getattr(self._verifier, "preview_assets", None))):
                async def preview_callback(drafts, approved_ids, exp):
                    return await preview_task_assets(
                        self._verifier, task, final_answer, exp, drafts,
                        approved_ids=approved_ids, policy=policy,
                        timeout_sec=verifier_cfg.timeout_sec,
                        expose_failed_check_names=verifier_cfg.expose_failed_check_names,
                    )
            try:
                experience = await self._manager.commit_task_asset_feedback(
                    task, experience, reflection, self._judge,
                    self._aggregate_task_asset_audit([
                        {"assets_in_play": planning_assets}, *subtask_records,
                    ]),
                    verifier_score=verifier_score, preview_callback=preview_callback,
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.exception("Task asset review failed")
                experience.asset_drafts = []
                experience.asset_review.update(status="review_failed", error=str(exc)[:300])
            if (policy is not None and policy.in_loop
                    and not (delivery_report is not None and delivery_report.environment_missing)):
                settled = await finalize_task_score(
                    self._verifier, task, final_answer, experience,
                    feedback_score=verifier_score, policy=policy,
                    timeout_sec=verifier_cfg.timeout_sec,
                    expose_failed_check_names=verifier_cfg.expose_failed_check_names,
                )
                if settled is not verifier_score:
                    verifier_score = settled
                    experience.verifier_score = settled.as_record() if settled else None
                    reflection = Judge._reconcile_with_verifier(reflection, settled)
                    if settled is None or not settled.has_score:
                        reflection.outcome = TaskOutcome.FAILURE
                        reflection.memory = ""
                        reflection.diagnosis += "\n[asset finalization] no official score available"
                    if delivery_report is not None and not delivery_report.ok:
                        if reflection.outcome == TaskOutcome.SUCCESS:
                            reflection.outcome = TaskOutcome.PARTIAL
                    abandoned = (settled is not None
                                 and settled.status is VerifierStatus.ERROR
                                 and verifier_cfg.abandon_on_verifier_error)
                    experience.outcome = reflection.outcome
                    experience.first_attempt_outcome = reflection.outcome.value
                    experience.diagnosis = reflection.diagnosis
                    experience.grade_memory = reflection.memory
                    self._snapshot.record_reflection({
                        "outcome": reflection.outcome.value,
                        "diagnosis": reflection.diagnosis,
                        "memory": reflection.memory,
                        "has_ground_truth": task.ground_truth is not None,
                    })
            self._snapshot.record_asset_review(
                experience.asset_review, experience.feedback_score, experience.verifier_score,
            )
        else:
            experience = await self._manager.commit(
                task, experience, reflection, assets_in_play=task_assets_in_play
            )
        for record in experience.subtask_records:
            if record.get("memory_amendment_status") in ("committed", "not_applied"):
                self._snapshot.record_subtask_judgement(
                    subtask_outcome=record.get("subtask_outcome") or "",
                    diagnosis=record.get("diagnosis", ""),
                    executed_retirements=record.get("executed_retirements", []),
                    asset_verdicts=record.get("asset_verdicts", []),
                    handoff=record.get("downstream_handoff", ""),
                    subtask_index=record.get("index"),
                )
            if record.get("memory_write_status") == "committed":
                self._snapshot.record_subtask_production(
                    distilled_lessons=record.get("distilled_lessons", []),
                    subtask_index=record.get("index"),
                )
        experience.duration_seconds = time.monotonic() - start_time

        # 5b. Post-hoc pairwise memory merge (Mode A): review only the memories
        # THIS task wrote (scope by source_task_id) and merge redundant pairs.
        # Skipped when memory is frozen OR the Manager is read-only (test mode).
        if (not task_end_feedback
                and not get_settings().manager.evolution.freeze_assets.memory
                and not self._manager.is_readonly):
            try:
                merge_report = await self._manager.merge_memory_pairs(scope_task_ids={task.id})
                if merge_report.get("merged"):
                    mode_a_event = {
                        "kind": "pairwise_merge", "mode": "A",
                        "pairs_reviewed": merge_report.get("pairs_reviewed", 0),
                        "merged": merge_report.get("merged", 0),
                        "kept": merge_report.get("kept", 0),
                        "merged_events": merge_report.get("merged_events", []),
                    }
                    self._snapshot.record_governance_event(mode_a_event)
                    experience.governance_events.append(mode_a_event)
            except Exception as e:
                logger.warning(f"Mode A pairwise merge failed (non-critical): {e}")

        # -- LLM latency profiling: extract THIS task's calls from the shared
        # client's log, filtered by task_id (concurrency-safe). The offset
        # separates this attempt from a later replan retry of the same task.
        try:
            recent = self._llm.recent_calls(llm_call_offset)
            task_calls = [c for c in recent if c.get("task_id") == task.id] or recent
            experience.llm_calls = task_calls
            experience.llm_phase_stats = LLMClient.aggregate_calls(task_calls)
            self._log_phase_breakdown(experience.llm_phase_stats)
        except Exception as e:
            logger.warning(f"LLM phase profiling failed (non-critical): {e}")

        # -- Snapshot: what the Manager ACTUALLY retired (executed rulings).
        self._snapshot.record_retirements(experience.executed_retirements)

        # -- Token accounting: the real usage lives in the LLM call log
        # (aggregated into llm_phase_stats._all.total_tokens), not on
        # AgentStep.token_usage. Fall back to the step sum only if profiling failed.
        total_tokens = (experience.llm_phase_stats or {}).get("_all", {}).get("total_tokens", 0)
        if not total_tokens:
            total_tokens = sum(getattr(s, "token_usage", 0) for s in full_trajectory)
        experience.token_usage = total_tokens
        all_cost = (experience.llm_phase_stats or {}).get("_all", {})
        experience.prompt_tokens = int(all_cost.get("prompt_tokens", 0) or 0)
        experience.completion_tokens = int(all_cost.get("completion_tokens", 0) or 0)
        experience.reasoning_tokens = int(all_cost.get("reasoning_tokens", 0) or 0)
        experience.accounted_tokens = int(
            all_cost.get(
                "accounted_tokens",
                experience.prompt_tokens
                + experience.completion_tokens
                + experience.reasoning_tokens,
            ) or 0
        )
        current_attempt_cost = {
            "prompt_tokens": experience.prompt_tokens,
            "completion_tokens": experience.completion_tokens,
            "reasoning_tokens": experience.reasoning_tokens,
            "accounted_tokens": experience.accounted_tokens,
            "legacy_total_tokens": experience.token_usage,
        }
        experience.attempt_costs = [current_attempt_cost]
        experience.all_attempt_prompt_tokens = experience.prompt_tokens
        experience.all_attempt_completion_tokens = experience.completion_tokens
        experience.all_attempt_reasoning_tokens = experience.reasoning_tokens
        experience.all_attempt_accounted_tokens = experience.accounted_tokens
        self._snapshot.set_token_usage(total_tokens)
        # "New Memory" reflects BOTH write paths so the count matches real growth:
        #   6.1 = per-subtask distilled lessons;
        #   11  = task-level distilled principles + failure tip.
        new_memories = [
            {"content": l.get("content", ""), "type": f"6.1 {l.get('type', 'subtask')}"}
            for record in experience.subtask_records
            for l in (record.get("distilled_lessons") or [])
            if l.get("content")
        ] + [
            {"content": p, "type": "11 task"}
            for p in (experience.distilled_principles or [])
        ]
        production = getattr(experience, "asset_production", None) or {}
        for item in production.get("skills", []) or []:
            self._skills_packed_accumulator.append(
                {"name": item.get("name", ""), "tools": item.get("tools", [])}
            )
        for item in production.get("tools", []) or []:
            self._tools_synthesized_accumulator.append({
                "name": item.get("tool_name", item.get("ref", item.get("name", ""))),
                "description": item.get("tool_description", item.get("description", "")),
                "source": "forged",
            })
        self._snapshot.record_distilled(
            memories=new_memories,
            skills=getattr(self, "_skills_packed_accumulator", []),
            tools=getattr(self, "_tools_synthesized_accumulator", []),
        )

        # -- Snapshot: task ended
        tools_used_list = [
            step.tool_name for step in full_trajectory
            if step.tool_name is not None
        ]
        self._snapshot.end_task(
            outcome=reflection.outcome.value,
            duration=experience.duration_seconds,
            tools_used=tools_used_list,
            principles=experience.distilled_principles,
            skills_used=getattr(self, '_skills_used_accumulator', []),
        )

        self._snapshot.save()

        # 7. Replan if the task was not solved (limited attempts). The retry
        # receives the Judge's reusable tip so it plans WITH the reason it failed.
        if (reflection.outcome != TaskOutcome.SUCCESS
                and self._max_task_replans > 0
                and not abandoned):
            # Observability hook: hand the just-finished (failed) attempt to an
            # optional sink BEFORE the replan retry discards it. Never raises.
            sink = getattr(self, "on_attempt_complete", None)
            if sink is not None:
                try:
                    sink(task, experience)
                except Exception as e:
                    logger.debug(f"on_attempt_complete sink failed (non-critical): {e}")

            logger.info("Task not solved; replanning retry with the failure tip...")
            # Ordered AFTER the sink above: the sink persists this attempt's
            # trajectory, and the reset is what makes the next attempt a real
            # second try instead of an inspection of this one's leftovers.
            await self._executor.reset_task_workspaces()
            self._snapshot.set_replan_triggered(True)
            retry_worker = Worker(
                llm_client=self._llm,
                planner=self._planner,
                executor=self._executor,
                judge=self._judge,
                manager=self._manager,
                memory_vault=self._memory_vault,
                snapshot=self._snapshot,
                tool_forge=self._tool_forge,
                skill_packer=self._skill_packer,
                max_task_replans=self._max_task_replans - 1,
                # A replan only happens on a non-success, so the attempts that
                # most need the anchor are these. Omitting them here left every
                # attempt after the first graded by an unanchored Judge.
                verifier=self._verifier,
                verifier_policy=self._verifier_policy,
            )
            # The retry reuses this Executor and its already-started tool process.
            retry_worker._workspace_id = self._workspace_id
            # Propagate the observability sink to nested replan attempts.
            if sink is not None:
                retry_worker.on_attempt_complete = sink
            # Marks the child as a retry, so the LAST link of the chain persists
            # itself (the sink above never sees it — it only fires before a
            # replan, and the last link does not replan).
            retry_worker._is_retry_attempt = True
            retry_experience = await retry_worker.run(
                task,
                prior_failure=(reflection.memory or reflection.diagnosis or ""),
                prior_scene=scene,
            )
            all_attempt_costs = (
                list(experience.attempt_costs) + list(retry_experience.attempt_costs)
            )
            retry_experience.attempt_costs = all_attempt_costs
            retry_experience.all_attempt_prompt_tokens = sum(
                int(c.get("prompt_tokens", 0) or 0) for c in all_attempt_costs
            )
            retry_experience.all_attempt_completion_tokens = sum(
                int(c.get("completion_tokens", 0) or 0) for c in all_attempt_costs
            )
            retry_experience.all_attempt_reasoning_tokens = sum(
                int(c.get("reasoning_tokens", 0) or 0) for c in all_attempt_costs
            )
            retry_experience.all_attempt_accounted_tokens = sum(
                int(c.get("accounted_tokens", 0) or 0) for c in all_attempt_costs
            )
            # pass@1 belongs to attempt 1 wherever the chain ends, so the retry
            # inherits THIS attempt's grade rather than reporting its own.
            retry_experience.first_attempt_outcome = experience.first_attempt_outcome
            retry_experience.attempts = experience.attempts + retry_experience.attempts
            experience.attempts = retry_experience.attempts
            experience.attempt_costs = all_attempt_costs
            experience.all_attempt_prompt_tokens = retry_experience.all_attempt_prompt_tokens
            experience.all_attempt_completion_tokens = retry_experience.all_attempt_completion_tokens
            experience.all_attempt_reasoning_tokens = retry_experience.all_attempt_reasoning_tokens
            experience.all_attempt_accounted_tokens = retry_experience.all_attempt_accounted_tokens
            # Adopt the better attempt, not only a winning one. Ranked by
            # objective verifier score first, then outcome rank as a tie-break
            # (the only signal when the dataset ships no verifier). An equal
            # score keeps the earlier attempt so pass@1 stays attributable.
            if self._prefer_retry(experience, retry_experience):
                reset_current_task_id(_task_tok)
                return retry_experience

        else:
            # Persist the deepest attempt of a chain: the sink above only fires
            # for an attempt that is about to be replanned, so the last link
            # (max_task_replans == 0) reaches this branch instead. Guarded on
            # being a retry, so a plain one-shot task is written once by run_eval
            # under its own name.
            sink = getattr(self, "on_attempt_complete", None)
            if sink is not None and self._is_retry_attempt:
                try:
                    sink(task, experience)
                except Exception as e:
                    logger.debug(f"on_attempt_complete sink failed (non-critical): {e}")

        logger.info(
            f"Worker finished: outcome={reflection.outcome.value}, "
            f"steps={len(full_trajectory)}, "
            f"duration={experience.duration_seconds:.1f}s"
        )
        reset_current_task_id(_task_tok)
        return experience

    #: Outcome ranking used to compare two attempts when no objective score can
    #: separate them. Only an ORDER, so a dataset without a verifier still gets
    #: "a partial beats a failure" rather than "anything beats nothing".
    _OUTCOME_RANK = {
        TaskOutcome.FAILURE.value: 0,
        TaskOutcome.PARTIAL.value: 1,
        TaskOutcome.SUCCESS.value: 2,
    }

    @classmethod
    def _attempt_rank(cls, exp: Experience) -> tuple[float, float, int]:
        """(score, check fraction, outcome rank) for comparing two attempts.

        Three levels, coarsest first, because on a BINARY-reward benchmark the
        score alone cannot separate two failing attempts: every failure scores
        exactly 0.0, so a score-only comparison is correct but inert and would
        always keep attempt 1.

        ``check fraction`` (checks_passed / checks_total, from the scorer's own
        ctrf diagnostic) is the tie-breaker that does move: it is what actually
        differs between attempts, and it is already non-revealing — a count, not
        a name or an expected value, so it crosses no boundary that the score has
        not already crossed. It is NOT a score and never becomes one: it only
        orders two attempts of the SAME item, and nothing is reported from it.

        An UNJUDGEABLE / ERROR / missing score contributes -1.0 so it never
        outranks a real 0.0 — "not gradeable" is not "wrong", and promoting it
        would replace a measured attempt with an unmeasured one.
        """
        rank = cls._OUTCOME_RANK.get(
            getattr(exp.outcome, "value", exp.outcome), 0
        )
        record = exp.verifier_score if isinstance(exp.verifier_score, dict) else {}
        score = -1.0
        fraction = -1.0
        if record.get("status") == VerifierStatus.SCORED.value:
            normalized = record.get("normalized")
            if isinstance(normalized, (int, float)):
                score = float(normalized)
            passed, total = record.get("checks_passed"), record.get("checks_total")
            if isinstance(passed, int) and isinstance(total, int) and total > 0:
                fraction = passed / total
        return score, fraction, rank

    @classmethod
    def _prefer_retry(cls, current: Experience, retry: Experience) -> bool:
        """Whether the retry's result should replace this attempt's.

        STRICTLY better only, compared on (score, check fraction, outcome rank) in
        that order. An equal pair keeps the EARLIER attempt, so a retry that
        changed nothing cannot overwrite the record it failed to improve on, and
        pass@1's provenance does not move for free.

        Ordering by "how much of the task verifiably works" is also what makes a
        regression visible instead of silently adopted: measured on the skills
        run, `reserves-at-risk-calc` went 3/5 -> 1/5 on its retry, so a
        "latest attempt wins" rule would have reported the WORSE of the two.
        """
        return cls._attempt_rank(retry) > cls._attempt_rank(current)

    @staticmethod
    def _log_phase_breakdown(phase_stats: dict[str, Any]) -> None:
        """Log a compact per-phase latency breakdown (slowest phase first).

        Pure observability: prints which role dominated wall time this task so a
        human can see it in the run log without opening the trajectory file.
        """
        if not phase_stats:
            return
        rows = [(p, s) for p, s in phase_stats.items() if p != "_all"]
        rows.sort(key=lambda x: x[1].get("total_s", 0.0), reverse=True)
        all_row = phase_stats.get("_all", {})
        parts = [
            f"{p}: {s.get('total_s', 0.0)}s "
            f"({s.get('count', 0)}x, avg {s.get('avg_s', 0.0)}s, max {s.get('max_s', 0.0)}s)"
            for p, s in rows
        ]
        logger.info(
            f"LLM latency by phase [total {all_row.get('total_s', 0.0)}s over "
            f"{all_row.get('count', 0)} calls]: " + " | ".join(parts)
        )

    def _render_plan_assets(self, ctx) -> str:
        """Render Manager-curated plan assets into a planner-facing text block.

        Surfaces relevant skills, available tools, and memory lessons so the
        Planner decomposes against the agent's ACTUAL capabilities. Returns ""
        when nothing relevant was curated.
        """
        parts: list[str] = []
        skill_items = getattr(ctx, "skill_items", []) or []
        if skill_items:
            lines = [f"- {s['name']} (tools: {', '.join(s.get('tools', []))})" for s in skill_items]
            parts.append("Existing skills that may accomplish part of this task:\n" + "\n".join(lines))
        tool_names = getattr(ctx, "tool_names", None)
        if tool_names:
            parts.append("Tools available that may simplify steps:\n" + ", ".join(tool_names))
        mem_items = getattr(ctx, "memory_items", []) or []
        if mem_items:
            lines = [f"- {m['content']}" for m in mem_items]
            parts.append("Lessons from past runs relevant to planning:\n" + "\n".join(lines))
        if not parts:
            return ""
        return "Planning context (from past experience and current capabilities):\n\n" + "\n\n".join(parts)

    def _setup_work_dir(self, task: Task):
        """Create and pin a per-task scratch directory under the cache root.

        Layout: <cache root>/tasks/<item>/<task id>/<worker id>/. Pinning it on the
        executor confines the sandbox cwd/TMPDIR and all builtin file ops here.
        """
        from pathlib import Path

        from ouroboros.core.sandbox import _SANDBOX_CACHE_DIR

        cache_root = Path(_SANDBOX_CACHE_DIR).expanduser()
        item_id = ""
        if isinstance(task.context, dict):
            item_id = str(task.context.get("item_id", "") or "")
        slug = item_id or f"task_{task.id[:8]}"
        # sanitize slug -> filesystem-safe
        slug = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in slug) or "task"
        task_slug = hashlib.sha256(task.id.encode("utf-8")).hexdigest()[:24]
        work_dir = cache_root / "tasks" / slug / task_slug / self._workspace_id
        work_dir.mkdir(parents=True, exist_ok=True)
        self._work_dir = work_dir

        executor = getattr(self, "_executor", None)
        if executor is not None and hasattr(executor, "set_work_dir"):
            executor.set_work_dir(work_dir)
        # Forward the task's structured context to the executor so opt-in tools
        # (those declaring a `task_context` param) can build a per-case
        # environment. Task-agnostic: the core does not read any field here.
        if executor is not None and hasattr(executor, "set_task_context"):
            task_context = dict(task.context) if isinstance(task.context, dict) else {}
            task_context["work_dir"] = str(work_dir)
            executor.set_task_context(task_context)
        logger.info(f"Task work_dir: {work_dir}")
        return work_dir

    async def _review_final_answer(
        self,
        task: Task,
        answer: str,
        subtask_results: list[dict[str, Any]],
    ) -> str:
        """Hand the aggregated answer to the active patch's reviewer, if any.

        Fails OPEN: any error keeps the original answer. A reviewer that breaks
        must not lose a run that already completed, and silently grading the
        unreviewed answer is the same outcome as having no reviewer at all.
        """
        reviewer = _patch.answer_reviewer()
        if not callable(reviewer):
            return answer
        try:
            revised = await reviewer(task, answer, subtask_results)
        except Exception as e:  # noqa: BLE001
            logger.warning(f"Patch answer_reviewer failed, keeping answer: {e}")
            return answer
        if not isinstance(revised, str) or not revised.strip():
            return answer
        if revised != answer:
            logger.info(f"Patch answer_reviewer revised the answer for task {task.id}")
        return revised

    async def _aggregate_results(
        self,
        task: Task,
        subtask_results: list[dict[str, Any]],
    ) -> str:
        """Aggregate subtask results into a task-level final answer.

        The plan is a DAG: upstream subtasks gather evidence, and the
        TERMINAL subtask(s) (sink nodes with no dependents) carry the actual
        decision. Aggregation must respect that topology — a mid-graph
        analysis step must never override the decision layer's conclusion
        (observed bug: an early upstream analysis label overriding the
        terminal decision step's ruling).

        - single subtask: return it directly.
        - single terminal subtask: return it VERBATIM (deterministic, no LLM),
          so the decision layer is authoritative.
        - multiple terminal subtasks: LLM synthesis, but the prompt marks the
          terminal results as the ruling and upstream ones as support.
        """
        def _ans(r: dict[str, Any]) -> str:
            # Prefer the subtask's full ACTUAL output (keeps any required JSON
            # verdict); fall back to the handoff for older snapshots.
            return r.get("answer") or r.get("result") or ""

        # Single subtask: no aggregation needed
        if len(subtask_results) == 1:
            return _ans(subtask_results[0])

        # Identify terminal (sink) subtasks: indices that no other subtask
        # depends on. These carry the task's decision; upstream nodes are
        # supporting evidence. Falls back to "all are terminal" when edge metadata
        # is missing.
        indices = [r.get("index") for r in subtask_results if r.get("index") is not None]
        has_edges = any("dependencies" in r for r in subtask_results)
        # A self-edge does not make a node its own dependent (mirrors the sink
        # detection in run(): a stray self-reference must never mask a true sink).
        depended_on: set[int] = set()
        for r in subtask_results:
            own = r.get("index")
            for d in (r.get("dependencies") or []):
                if d != own:
                    depended_on.add(d)
        if has_edges and indices:
            terminals = [r for r in subtask_results
                         if r.get("index") is not None and r["index"] not in depended_on]
        else:
            terminals = []

        # Collapse multiple sinks to the DEEPEST one(s): a plan often leaves
        # several nodes with no dependents (a shallow analysis step nobody
        # consumed AND the real end-of-chain decision step). Treating them all
        # as co-equal "rulings" lets a shallow sink dilute the true decision
        # layer during synthesis. Keep only sinks at the maximum dependency
        # depth (end of the longest chain = most-informed layer). Purely
        # topological — no domain semantics. Config-gated + fail-safe.
        if len(terminals) > 1 and get_settings().worker.aggregator.collapse_multi_sink_to_deepest:
            by_index = {r["index"]: r for r in subtask_results if r.get("index") is not None}
            _depth_cache: dict[tuple[int, frozenset], int] = {}

            def _depth(ix: int, seen: frozenset = frozenset()) -> int:
                # Longest dependency chain ending at node ix (0 = no deps).
                # `seen` guards against cyclic/self edges (degrade to 0).
                #
                # Keyed on (node, seen) because `seen` prunes cycle members, so a
                # depth is only valid for the PATH it was computed on. Memoising
                # by node alone leaked one branch's pruned value into the other:
                # two co-equal sinks behind a cycle measured differently
                # depending on walk order, and the shallower-looking one was
                # collapsed away — silently dropping a ruling from the answer.
                key = (ix, seen)
                if key in _depth_cache:
                    return _depth_cache[key]
                r = by_index.get(ix)
                deps = [d for d in (r.get("dependencies") or [])
                        if d != ix and d in by_index and d not in seen] if r else []
                d = 0 if not deps else 1 + max(_depth(x, seen | {ix}) for x in deps)
                _depth_cache[key] = d
                return d

            max_depth = max(_depth(r["index"]) for r in terminals)
            deepest = [r for r in terminals if _depth(r["index"]) == max_depth]
            if deepest and len(deepest) < len(terminals):
                logger.info(
                    f"Aggregation: collapsed {len(terminals)} sinks to "
                    f"{len(deepest)} deepest (depth={max_depth})"
                )
                terminals = deepest

        # Exactly one terminal node -> its result IS the final answer,
        # verbatim. No LLM call: the decision layer is authoritative and must
        # not be re-synthesized.
        if len(terminals) == 1:
            logger.info("Aggregation: single terminal subtask is authoritative "
                        "(no LLM synthesis)")
            return _ans(terminals[0])

        # Multiple (or unknown) terminals: LLM synthesis. Mark which results
        # are the ruling vs. supporting evidence so conflicts resolve toward
        # the terminal layer.
        ruling = terminals if terminals else subtask_results
        support = [r for r in subtask_results if r not in ruling]

        def _block(rs: list[dict[str, Any]], full: bool = False) -> str:
            return "\n".join(
                f"Sub-task {i+1}: {r['subtask']}\n"
                f"Result: {(_ans(r) if full else (r.get('result') or '(no result)'))}\n"
                for i, r in enumerate(rs)
            )

        parts = []
        if support:
            parts.append("SUPPORTING EVIDENCE (upstream steps):\n" + _block(support))
        parts.append("DECISION (terminal step(s) — authoritative):\n"
                     + _block(ruling, full=True))
        results_text = "\n\n".join(parts)

        messages = [
            {"role": "system", "content": build_aggregator_system()},
            {"role": "user", "content": f"Task: {task.query}\n\nSub-task results:\n{results_text}"},
        ]

        # Aggregator shares the Planner's temperature (both are Worker generation
        # steps); aggregator.temperature=None falls back to planner.temperature.
        _agg_temp = get_settings().worker.aggregator.temperature
        if _agg_temp is None:
            _agg_temp = get_settings().worker.planner.temperature
        response = await self._llm.chat(
            messages=messages,
            temperature=_agg_temp,
            max_tokens=get_settings().worker.aggregator.max_tokens,
            phase="aggregator",
        )
        logger.info("Aggregated subtask results into final answer")
        return response.content
