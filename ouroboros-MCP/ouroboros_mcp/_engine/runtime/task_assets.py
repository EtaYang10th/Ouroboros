"""Skills and tools are created once per task, after the task passed.

A subtask's "success" is the Judge's opinion of one step (and on SkillsBench R2
91 of 210 "successful" subtasks had simply run out of turns), so neither assets
type is created per subtask any more. When the task passes its objective check
(verifier score, else ground truth, else the Judge's task grade), the Manager:

- distills at most one skill from the WHOLE trajectory, merging it into an
  existing skill when one already covers the same procedure;
- forges tools from code that ran cleanly in that trajectory, skipping steps the
  Judge marked harmful and steps whose output shows the code did not work.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from typing import Any, Optional

from ouroboros_mcp._engine.core import patch as _patch
from ouroboros_mcp._engine.core.config import get_settings
from ouroboros_mcp._engine.core.embeddings import cosine_similarity
from ouroboros_mcp._engine.core.schemas import AssetKind, Task, TaskOutcome

logger = logging.getLogger(__name__)

_NAME_RE = re.compile(r"^[a-z][a-z0-9_]{2,63}$")
_SECTIONS = ("when_to_use", "preconditions", "steps", "known_failures")

SKILL_FIELDS = {
    "abstract": {"type": "string"},
    "when_to_use": {"type": "string"},
    "preconditions": {"type": "array", "items": {"type": "string"}},
    "steps": {"type": "array", "items": {"type": "string"}},
    "known_failures": {"type": "array", "items": {"type": "string"}},
    "tools": {"type": "array", "items": {"type": "string"}},
}

SKILL_DISTILL_TOOL = {
    "type": "function",
    "function": {
        "name": "record_skill",
        "description": "Record one reusable skill distilled from the trajectory, or decline.",
        "parameters": {
            "type": "object",
            "properties": {
                "write_skill": {"type": "boolean"},
                "name": {"type": "string"},
                **SKILL_FIELDS,
                "reasoning": {"type": "string"},
            },
            "required": ["write_skill", "reasoning"],
        },
    },
}

SKILL_MERGE_TOOL = {
    "type": "function",
    "function": {
        "name": "record_merged_skill",
        "description": "The merged skill.",
        "parameters": {
            "type": "object",
            "properties": SKILL_FIELDS,
            "required": list(SKILL_FIELDS),
        },
    },
}


def _clip(text: Any, limit: int) -> str:
    text = text if isinstance(text, str) else json.dumps(text, ensure_ascii=False, default=str)
    if limit <= 0 or len(text) <= limit:
        return text
    half = max(1, limit // 2)
    return f"{text[:half]}\n...[{len(text) - limit} chars cut]...\n{text[-half:]}"


def render_instructions(fields: dict[str, Any]) -> str:
    """The markdown body of a skill from its structured fields."""
    def bullets(items):
        return "\n".join(f"- {i}" for i in items) or "- (none)"

    steps = "\n".join(f"{n}. {s}" for n, s in enumerate(fields.get("steps") or [], 1))
    return (
        f"## When to Use\n{(fields.get('when_to_use') or '').strip()}\n\n"
        f"## Preconditions\n{bullets(fields.get('preconditions') or [])}\n\n"
        f"## Steps\n{steps}\n\n"
        f"## Known Failures\n{bullets(fields.get('known_failures') or [])}"
    )


def validate_skill(
    fields: dict[str, Any], *, live_tools: set[str], task: Task, max_chars: int,
    require_name: bool = True,
) -> Optional[str]:
    """Why a distilled skill is unusable, or None if it passes."""
    name = str(fields.get("name") or "")
    if require_name:
        if not _NAME_RE.match(name):
            return f"bad name {name!r}"
        if name in live_tools:
            return f"name {name!r} is a tool name"
    if not str(fields.get("abstract") or "").strip():
        return "empty abstract"
    if not str(fields.get("when_to_use") or "").strip():
        return "empty when_to_use"
    for key in ("steps", "known_failures"):
        if not [s for s in fields.get(key) or [] if str(s).strip()]:
            return f"empty {key}"
    tools = [str(t) for t in fields.get("tools") or []]
    unknown = [t for t in tools if t not in live_tools]
    if unknown:
        return f"unknown tools {unknown}"
    body = render_instructions(fields)
    if max_chars and len(body) > max_chars:
        return f"body {len(body)} chars > {max_chars}"
    text = " ".join([body, str(fields.get("abstract") or ""), name]).lower()
    ids = {str(task.id)} | {
        str(v) for k, v in (task.context or {}).items()
        if k in ("item_id", "task_id", "family", "task_name") and v
    }
    leaked = [i for i in ids if len(i) >= 6 and i.lower() in text]
    if leaked:
        return f"mentions task identifiers {leaked}"
    gt = str(task.ground_truth or "").strip()
    if len(gt) >= 12 and gt.lower() in text:
        return "contains the ground truth"
    return None


class TaskAssetsMixin:
    """Task-level skill distillation and tool forging for Manager."""

    # ------------------------------------------------------------------
    # Gate
    # ------------------------------------------------------------------
    def _task_passed(self, task: Task, experience, verdict) -> bool:
        """The task's objective result: verifier first, then GT, then Judge."""
        cfg = get_settings().manager.evolution.skill_distill
        score = getattr(experience, "verifier_score", None)
        if isinstance(score, dict) and score.get("status") == "scored":
            try:
                return float(score.get("normalized", 0.0) or 0.0) >= cfg.pass_score
            except (TypeError, ValueError):
                return False
        return getattr(verdict, "outcome", None) == TaskOutcome.SUCCESS

    async def create_task_assets(self, task: Task, experience, verdict) -> dict[str, Any]:
        """Distill a skill and forge tools from a passed task. Never raises."""
        report: dict[str, Any] = {"passed": False, "skills": [], "tools": [], "skipped": []}
        if self._readonly:
            return report
        if get_settings().manager.evolution.asset_feedback_mode == "task_end":
            report["skipped"].append({"reason": "task_end requires explicit final asset review"})
            return report
        report["passed"] = self._task_passed(task, experience, verdict)
        if not report["passed"]:
            return report
        jobs = []
        if self._skill_packer is not None and not self._freeze.skills:
            jobs.append(self.distill_task_skill(task, experience))
        if self._tool_forge is not None and not self._freeze.tools:
            jobs.append(self.forge_task_tools(task, experience))
        for result in await asyncio.gather(*jobs, return_exceptions=True):
            if isinstance(result, asyncio.CancelledError):
                raise result
            if isinstance(result, BaseException):
                logger.warning(f"Manager.create_task_assets: {result}")
                report["skipped"].append({"reason": str(result)[:200]})
                continue
            for key in ("skills", "tools", "skipped"):
                report[key].extend(result.get(key, []))
        return report

    # ------------------------------------------------------------------
    # Skills
    # ------------------------------------------------------------------
    def format_task_trajectory(self, task: Task, experience) -> str:
        """Task, then each subtask's steps: call, input, output, outcome."""
        cfg = get_settings().manager.evolution.skill_distill
        steps_by_subtask = getattr(experience, "subtask_steps", None) or {}
        records = list(getattr(experience, "subtask_records", []) or [])

        def render(in_chars: int, out_chars: int) -> str:
            parts = [f"TASK:\n{_clip(task.query, 4000)}"]
            for rec in records:
                idx = rec.get("index")
                parts.append(
                    f"\n=== Subtask {idx} [{rec.get('subtask_outcome') or 'unknown'}]: "
                    f"{rec.get('description', '')}"
                )
                for step in steps_by_subtask.get(idx, []):
                    name = getattr(step, "tool_name", None)
                    if not name:
                        continue
                    res = getattr(step, "tool_result", None)
                    status = "OK" if res is not None and res.success and not res.error else "FAIL"
                    out = ""
                    if res is not None:
                        out = res.error if res.error else res.output
                    parts.append(
                        f"- {name} [{status}] input: {_clip(getattr(step, 'tool_input', {}) or {}, in_chars)}"
                        f"\n  output: {_clip(out or '', out_chars)}"
                    )
                if rec.get("diagnosis"):
                    parts.append(f"Judge: {_clip(rec['diagnosis'], 600)}")
            if getattr(experience, "final_answer", None):
                parts.append(f"\nFINAL ANSWER:\n{_clip(experience.final_answer, 2000)}")
            return "\n".join(parts)

        in_chars, out_chars = cfg.step_input_chars, cfg.step_output_chars
        text = render(in_chars, out_chars)
        while len(text) > cfg.trajectory_chars and in_chars > 200:
            in_chars, out_chars = in_chars // 2, out_chars // 2
            text = render(in_chars, out_chars)
        return _clip(text, cfg.trajectory_chars)

    def _live_tool_names(self) -> set[str]:
        if self._tool_registry is None:
            return set()
        return {t.name for t in self._tool_registry.list_all()}

    async def distill_task_skill(self, task: Task, experience, *, prepare_only: bool = False) -> dict[str, Any]:
        """At most one new or merged skill from this task's trajectory."""
        from ouroboros_mcp._engine.core.prompts import SKILL_DISTILL_SYSTEM
        from ouroboros_mcp._engine.evolution.skill_packer import SkillEntry

        out: dict[str, Any] = {"skills": [], "skipped": []}
        if not prepare_only and get_settings().manager.evolution.asset_feedback_mode == "task_end":
            out["skipped"].append({"kind": "skill", "reason": "task_end requires explicit final asset review"})
            return out
        cfg = get_settings().manager.evolution.skill_distill
        live = self._live_tool_names()
        tools_block = "\n".join(
            f"- {t.name}: {(t.description or '')[:200]}"
            for t in (self._tool_registry.list_all() if self._tool_registry else [])
        )
        existing = "\n".join(
            f"- {s.name}: {s.abstract}" for s in self._skill_packer.list_skills()
        ) or "(none)"
        user_prompt = (
            f"AVAILABLE TOOLS:\n{tools_block}\n\nEXISTING SKILLS:\n{existing}\n\n"
            f"TRAJECTORY:\n{self.format_task_trajectory(task, experience)}"
        )
        system = SKILL_DISTILL_SYSTEM + (_patch.get("skill_distill_rules") or "")
        try:
            parsed = await self._llm.constrained_tool_call(
                messages=[{"role": "system", "content": system},
                          {"role": "user", "content": user_prompt}],
                tool_schema=SKILL_DISTILL_TOOL,
                temperature=self._aux_temperature,
                phase="manager.distill_skill",
                **self._aux_kwargs(),
            )
        except Exception as e:  # noqa: BLE001
            self._emit("skill", "", "fail", reason=f"distill call failed: {e}")
            out["skipped"].append({"kind": "skill", "reason": "distill call failed"})
            return out
        if not parsed or not parsed.get("write_skill"):
            reason = (parsed or {}).get("reasoning", "no skill") if parsed else "no tool call"
            self._emit("skill", "", "skip", reason=str(reason)[:300])
            out["skipped"].append({"kind": "skill", "reason": str(reason)[:300]})
            return out
        problem = validate_skill(parsed, live_tools=live, task=task,
                                 max_chars=cfg.max_instruction_chars)
        if problem:
            self._emit("skill", str(parsed.get("name", "")), "skip", reason=f"rejected: {problem}")
            out["skipped"].append({"kind": "skill", "reason": problem})
            return out

        entry = SkillEntry(
            id=__import__("uuid").uuid4().hex[:8],
            name=str(parsed["name"]),
            description=str(parsed.get("when_to_use", "")).strip()[:300],
            tools=[str(t) for t in parsed.get("tools") or []],
            instructions=render_instructions(parsed),
            abstract=str(parsed["abstract"]).strip(),
            provenance="evolved",
            source_task_ids=[str(task.id)],
        )
        prepared = await self._skill_packer.prepare_create(entry)
        twin, score = self._nearest_skill(prepared.entry.abstract_embedding)
        if twin is not None and score >= cfg.merge_cosine:
            return await self._merge_into_skill(twin, parsed, task, live, out, prepare_only=prepare_only)
        entry.name = self._skill_packer.free_name(entry.name)
        prepared = await self._skill_packer.prepare_create(entry)
        if prepare_only:
            out["drafts"] = [{"kind": "skill", "action": "create", "ref": entry.name,
                              "name": entry.name, "instructions": entry.instructions,
                              "abstract": entry.abstract, "tools": list(entry.tools),
                              "prepared": prepared}]
            return out
        result = await self._skill_packer.apply_prepared_create(
            prepared, reason=f"distilled from task {task.id}"
        )
        if result.value is not None:
            out["skills"].append({"name": entry.name, "action": "create", "tools": entry.tools})
        else:
            out["skipped"].append({"kind": "skill", "reason": "create lost a race"})
        return out

    def _nearest_skill(self, vec) -> tuple[Any, float]:
        best, best_score = None, -1.0
        if not vec:
            return None, best_score
        for skill in self._skill_packer.list_skills():
            other = getattr(skill, "abstract_embedding", None)
            if not other:
                continue
            score = cosine_similarity(vec, other)
            if score > best_score:
                best, best_score = skill, score
        return best, best_score

    async def _merge_into_skill(self, twin, fresh: dict, task: Task, live: set, out: dict, *, prepare_only: bool = False):
        from ouroboros_mcp._engine.core.prompts import SKILL_MERGE_SYSTEM
        from ouroboros_mcp._engine.runtime.task_feedback import asset_content_fingerprint

        cfg = get_settings().manager.evolution.skill_distill
        expected = asset_content_fingerprint("skill", twin) if prepare_only else ""
        user_prompt = (
            f"EXISTING SKILL '{twin.name}' (tools {twin.tools}):\n{twin.abstract}\n"
            f"{twin.instructions}\n\nNEW SKILL (tools {fresh.get('tools')}):\n"
            f"{fresh.get('abstract')}\n{render_instructions(fresh)}"
        )
        try:
            merged = await self._llm.constrained_tool_call(
                messages=[{"role": "system", "content": SKILL_MERGE_SYSTEM},
                          {"role": "user", "content": user_prompt}],
                tool_schema=SKILL_MERGE_TOOL,
                temperature=self._aux_temperature,
                phase="manager.merge_skill",
                **self._aux_kwargs(),
            )
        except Exception as e:  # noqa: BLE001
            merged = None
            logger.warning(f"Manager: skill merge call failed: {e}")
        problem = "no merge result" if not merged else validate_skill(
            merged, live_tools=live, task=task, max_chars=cfg.max_instruction_chars,
            require_name=False,
        )
        if problem:
            self._emit("skill", twin.name, "skip", reason=f"merge rejected: {problem}")
            out["skipped"].append({"kind": "skill", "reason": f"merge: {problem}"})
            return out
        prepared = await self._skill_packer.prepare_amend(
            twin.name, render_instructions(merged), abstract=str(merged["abstract"]),
            **({"expected_fingerprint": expected} if expected else {}),
        )
        if prepared is None:
            out["skipped"].append({"kind": "skill", "reason": "merge source changed or disappeared"})
            return out
        prepared.entry.tools = sorted(set(merged.get("tools") or []) & live)
        if str(task.id) not in prepared.entry.source_task_ids:
            prepared.entry.source_task_ids.append(str(task.id))
        if prepare_only:
            entry = prepared.entry
            out["drafts"] = [{"kind": "skill", "action": "merge", "ref": entry.name,
                              "name": entry.name, "source_ref": twin.name,
                              "source_content": {"instructions": twin.instructions,
                                                 "abstract": twin.abstract, "tools": list(twin.tools)},
                              "instructions": entry.instructions, "abstract": entry.abstract,
                              "tools": list(entry.tools), "prepared": prepared}]
            return out
        result = await self._skill_packer.apply_prepared_amend(
            prepared, reason=f"merged distillation of task {task.id}"
        )
        if result.value is not None:
            out["skills"].append({"name": result.value.name, "action": "merge",
                                  "into": twin.name})
        else:
            out["skipped"].append({"kind": "skill", "reason": "merge lost a race"})
        return out

    # ------------------------------------------------------------------
    # Tools
    # ------------------------------------------------------------------
    def forge_source_steps(self, step) -> list[tuple[str, str]]:
        """(code, run_via) pairs this executed step offers for forging.

        Default: python_executor code, run on the host. Patches whose agents
        work through a shell in the task environment register their own.
        """
        custom = _patch.forge_source()
        if callable(custom):
            return list(custom(step) or [])
        if getattr(step, "tool_name", None) != "python_executor":
            return []
        tool_input = getattr(step, "tool_input", None) or {}
        code = tool_input.get("code", "") if isinstance(tool_input, dict) else ""
        return [(code, "")] if code else []

    def _step_worked(self, step) -> bool:
        res = getattr(step, "tool_result", None)
        if res is None or not res.success or res.error:
            return False
        markers = get_settings().manager.evolution.tool_forge_source.failure_markers
        output = res.output or ""
        if re.search(r"exit code:\s*[1-9]", output[:200]):
            return False
        return not any(m.lower() in output.lower() for m in markers)

    def forge_candidates(self, experience) -> list[tuple[str, str, str]]:
        """(code, run_via, subtask description), longest first, one per subtask."""
        steps_by_subtask = getattr(experience, "subtask_steps", None) or {}
        out = []
        for rec in getattr(experience, "subtask_records", []) or []:
            harmful = {
                v.get("ref") for v in rec.get("asset_verdicts") or []
                if v.get("kind") == AssetKind.TOOL.value and v.get("contribution") == "harmful"
            }
            best = None
            for step in steps_by_subtask.get(rec.get("index"), []):
                if getattr(step, "tool_name", None) in harmful or not self._step_worked(step):
                    continue
                for code, run_via in self.forge_source_steps(step):
                    if len(code.strip()) < 120:
                        continue
                    if best is None or len(code) > len(best[0]):
                        best = (code, run_via, rec.get("description", ""))
            if best is not None:
                out.append(best)
        out.sort(key=lambda c: len(c[0]), reverse=True)
        return out

    async def forge_task_tools(self, task: Task, experience, *, prepare_only: bool = False) -> dict[str, Any]:
        out: dict[str, Any] = {"tools": [], "skipped": []}
        if not prepare_only and get_settings().manager.evolution.asset_feedback_mode == "task_end":
            out["skipped"].append({"kind": "tool", "reason": "task_end requires explicit final asset review"})
            return out
        for code, run_via, context in self.forge_candidates(experience)[:2]:
            event = await self._forge_from_candidate(code, run_via, context, prepare_only=prepare_only)
            if prepare_only and event and "prepared" in event:
                out.setdefault("drafts", []).append(event)
                continue
            if event and event.get("status") == "success":
                out["tools"].append(event)
            elif event:
                out["skipped"].append(event)
        return out

    async def _forge_from_candidate(self, code: str, run_via: str, context: str, *, prepare_only: bool = False) -> Optional[dict]:
        try:
            prepared = await self._tool_forge.prepare_from_code(
                code, context=context, run_via=run_via
            )
        except Exception as e:  # noqa: BLE001
            self._emit("tool", "", "fail", reason=f"forge failed: {e}")
            return {"status": "failed", "reason": str(e)[:200]}
        if prepared is None:
            self._emit("tool", "", "skip", reason="forge produced no usable tool")
            return {"status": "skipped", "reason": "no usable tool"}
        if await self._tool_already_covered(
            prepared.entry.description, exclude_name=prepared.entry.name
        ):
            self._emit("tool", prepared.entry.name, "skip", reason="capability already covered")
            return {"status": "skipped", "tool_name": prepared.entry.name,
                    "reason": "already covered"}
        if prepare_only:
            return {"kind": "tool", "action": "create", "ref": prepared.entry.name,
                    "name": prepared.entry.name, "description": prepared.entry.description,
                    "code": prepared.code, "run_via": run_via,
                    "input_schema": prepared.entry.input_schema,
                    "output_schema": prepared.entry.output_schema,
                    "dependencies": list(prepared.entry.dependencies),
                    "validation": {"kind": "syntax_and_adapter" if run_via else "isolated_import_and_metadata",
                                   "passed": True, "functional_execution": False}, "prepared": prepared}
        result = await self._tool_registry.apply_prepared_tool(prepared)
        if result.value is None:
            return {"status": "skipped", "tool_name": prepared.entry.name, "reason": "lost a race"}
        return {"status": "success", "tool_name": result.value.name,
                "tool_description": result.value.description, "run_via": run_via,
                "source": "forged"}
