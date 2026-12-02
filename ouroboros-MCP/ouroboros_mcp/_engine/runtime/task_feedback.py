"""Task-end review of existing assets and prepared candidates, before any writes."""
from __future__ import annotations

import asyncio
import logging
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from ouroboros_mcp._engine.core import text_patch
from ouroboros_mcp._engine.core.config import get_settings
from ouroboros_mcp._engine.core.schemas import AssetKind, AssetAction, Memory, MemoryType, MemoryUsageMode
from ouroboros_mcp._engine.runtime.asset_writes import asset_fingerprint

logger = logging.getLogger(__name__)


def _value(value):
    return getattr(value, "value", value)


def asset_content_view(kind: str, item: Any) -> dict:
    """Content-only revision shared by delivery snapshots and the final apply."""
    if not isinstance(item, dict):
        if callable(getattr(type(item), "to_dict", None)):
            item = item.to_dict()
        elif callable(getattr(type(item), "model_dump", None)):
            item = item.model_dump(mode="json")
        else:
            item = dict(vars(item))
        if not isinstance(item, dict):
            raise TypeError("asset did not return a concrete content snapshot")
    if kind == "memory":
        keys = ("content", "type", "provenance")
    elif kind == "skill":
        keys = ("instructions", "abstract", "tools", "provenance")
    elif kind == "tool":
        keys = ("description", "source", "code", "run_via", "provenance",
                "input_schema", "output_schema", "dependencies")
        item = dict(item)
        if "code" not in item and item.get("code_path"):
            item["code"] = Path(item["code_path"]).read_text(encoding="utf-8")
    else:
        raise ValueError(f"unknown asset kind: {kind}")
    if not any(key in item for key in keys):
        raise TypeError("asset has no content fields")
    defaults = {"tools": [], "dependencies": [], "input_schema": {}, "output_schema": {}}
    return {key: _value(item.get(key, defaults.get(key, ""))) for key in keys}


def asset_content_fingerprint(kind: str, item: Any) -> str:
    return asset_fingerprint(asset_content_view(kind, item))


def draft_view(draft: dict) -> dict:
    """The reviewable candidate; prepared store objects never enter prompts/logs."""
    return {key: value for key, value in draft.items() if key != "prepared"}


def _score_passed(record) -> bool:
    if not isinstance(record, dict) or record.get("status") != "scored":
        return False
    try:
        score = float(record.get("normalized", 0.0) or 0.0)
        return math.isfinite(score) and score >= get_settings().manager.evolution.skill_distill.pass_score
    except (TypeError, ValueError):
        return False


class TaskFeedbackMixin:
    def _task_end_feedback(self) -> bool:
        return getattr(get_settings().manager.evolution, "asset_feedback_mode", "subtask") == "task_end"

    async def _current_asset(self, kind: str, ref: str):
        if kind == "memory":
            return await self._memory_vault.get(ref) if self._memory_vault is not None else None
        if kind == "skill":
            return self._skill_packer.get_skill(ref) if self._skill_packer is not None else None
        return self._tool_registry.get(ref) if self._tool_registry is not None else None

    async def _asset_unchanged(self, kind: str, item: dict) -> bool:
        try:
            current = await self._current_asset(kind, str(item["ref"]))
            if current is None:
                return False
            expected = item.get("content_fingerprint") or asset_content_fingerprint(kind, item)
            return expected == asset_content_fingerprint(kind, current)
        except (OSError, ValueError, TypeError, KeyError):
            return False

    async def prepare_task_asset_candidates(self, task, experience, verdict, *, allow_unpassed: bool = False):
        """Prepare opaque drafts without creating, merging, or amending assets."""
        if self._readonly:
            return []
        drafts = []
        if self._memory_vault is not None and not self._freeze.memory:
            try:
                memories = await self._memory_vault.distill_candidates(
                    experience, assets_in_play=getattr(experience, "asset_review", {}).get("assets_in_play")
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning("task memory distillation failed: %s", exc)
                memories = []
            tip = (getattr(verdict, "memory", "") or "").strip()
            if tip and not any(m.content == tip for m in memories):
                memories.append(Memory(type=MemoryType.STRATEGIC, content=tip,
                                       source_task_id=task.id, usage_mode=MemoryUsageMode.ON_DEMAND))
            for memory in memories:
                try:
                    prepared = await self._memory_vault.prepare_store_deduped(memory)
                    if prepared.decision == "discard":
                        continue
                    result = prepared.result if prepared.decision == "merge" else prepared.fresh
                    draft = {"kind": "memory", "action": "merge" if prepared.decision == "merge" else "create",
                             "ref": result.id, "id": result.id, "content": result.content,
                             "type": result.type.value, "prepared": prepared}
                    if prepared.decision == "merge":
                        source = await self._memory_vault.get(prepared.target_id or result.id)
                        if source is None:
                            continue
                        draft["source_content"] = asset_content_view("memory", source)
                    drafts.append(draft)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    logger.warning("task memory preparation failed: %s", exc)
        if allow_unpassed or self._task_passed(task, experience, verdict):
            jobs = []
            if self._skill_packer is not None and not self._freeze.skills:
                jobs.append(self.distill_task_skill(task, experience, prepare_only=True))
            if self._tool_forge is not None and not self._freeze.tools:
                jobs.append(self.forge_task_tools(task, experience, prepare_only=True))
            for result in await asyncio.gather(*jobs, return_exceptions=True):
                if isinstance(result, asyncio.CancelledError):
                    raise result
                if isinstance(result, BaseException):
                    logger.warning("task asset preparation failed: %s", result)
                else:
                    drafts.extend(result.get("drafts", []))
        for index, draft in enumerate(drafts):
            draft["candidate_id"] = f"{draft['kind']}:{index}:{draft['ref']}"
        experience.asset_drafts = drafts
        return drafts

    async def commit_task_asset_feedback(
        self, task, experience, verdict, judge, assets_in_play,
        verifier_score=None, preview_callback=None,
    ):
        """Review a completed attempt once, then apply only explicitly approved writes."""
        previous = getattr(experience, "asset_review", {}) or {}
        if previous.get("completed"):
            return experience
        report = {"attempt_id": experience.id, "status": "skipped", "completed": False, "executed_actions": [],
                  "candidate_reviews": [], "candidates": [], "stale_assets": [],
                  "asset_preview_available": preview_callback is not None}
        experience.asset_review = report
        if self._readonly:
            report.update(status="readonly", completed=True)
            return experience
        feedback = getattr(experience, "feedback_score", None) or getattr(experience, "verifier_score", None) or {}
        if verifier_score is not None:
            feedback = verifier_score.as_record() if hasattr(verifier_score, "as_record") else verifier_score
        reliable = isinstance(feedback, dict) and feedback.get("status") == "scored"
        if not reliable and task.ground_truth is None:
            report.update(status="no_feedback", completed=True)
            return experience
        feedback_passed = (_score_passed(feedback) if reliable
                           else _value(getattr(verdict, "outcome", None)) == "success")
        report["feedback_passed"] = feedback_passed

        self.refresh_stores()
        eligible = {"memories": [], "skills": [], "tools": []}
        for plural, kind in (("memories", "memory"), ("skills", "skill"), ("tools", "tool")):
            seen = set()
            for item in (assets_in_play or {}).get(plural, []):
                ref = str(item.get("ref", ""))
                if not ref or ref in seen:
                    continue
                seen.add(ref)
                if await self._asset_unchanged(kind, item):
                    eligible[plural].append(item)
                else:
                    report["stale_assets"].append({"kind": kind, "ref": ref})
        # The distiller receives the final scored outcome, never provisional subtask grades.
        report["assets_in_play"] = eligible
        try:
            drafts = await self.prepare_task_asset_candidates(
                task, experience, verdict,
                allow_unpassed=preview_callback is not None or feedback_passed,
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning("task candidate preparation failed: %s", exc)
            drafts = []
        report["candidates"] = [draft_view(d) for d in drafts]
        try:
            review = await judge.inspect_task_assets(
                task, experience, verdict, assets_in_play=eligible,
                candidates=report["candidates"], verifier_score=verifier_score,
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            report.update(status="review_failed", error=str(exc)[:300], completed=True)
            experience.asset_drafts = []
            return experience
        if not isinstance(review, dict) or review.get("status") != "reviewed":
            report.update(status="review_failed", completed=True)
            experience.asset_drafts = []
            return experience
        report["candidate_reviews"] = review.get("candidate_reviews", [])
        approved = set(review.get("approved_candidate_ids", []))
        asset_verdicts = []
        seen = set()
        snapshots = {(kind, item["ref"]): item
                     for plural, kind in (("memories", "memory"), ("skills", "skill"), ("tools", "tool"))
                     for item in eligible[plural]}
        for av in review.get("asset_verdicts", []):
            key = (av.kind.value, av.ref)
            if key in seen or key not in snapshots:
                continue
            seen.add(key)
            if await self._asset_unchanged(key[0], snapshots[key]):
                expected = snapshots[key].get("content_fingerprint") or asset_content_fingerprint(key[0], snapshots[key])
                asset_verdicts.append(av.model_copy(update={"expected_content_fingerprint": expected}))
            else:
                report["stale_assets"].append({"kind": key[0], "ref": key[1]})

        # Preview includes approved repairs, so benchmarks can inspect the planned library.
        preview_drafts = list(drafts)
        for av in asset_verdicts:
            if av.kind != AssetKind.SKILL or av.action != AssetAction.AMEND:
                continue
            snapshot = snapshots[("skill", av.ref)]
            instructions, applied = text_patch.apply_op_diff(snapshot.get("instructions", ""), av.amendments)
            if not applied:
                continue
            name = f"{av.ref}_amended" if snapshot.get("provenance") == "base" else av.ref
            candidate_id = f"amend:skill:{av.ref}"
            preview_drafts.append({"candidate_id": candidate_id, "kind": "skill", "action": "amend",
                                   "ref": name, "name": name, "source_ref": av.ref,
                                   "instructions": instructions, "abstract": snapshot.get("abstract", ""),
                                   "tools": snapshot.get("tools", [])})
            approved.add(candidate_id)
        preview_passed = feedback_passed
        if preview_callback is not None:
            try:
                preview = await preview_callback(preview_drafts, sorted(approved), experience)
                record = preview.as_record() if hasattr(preview, "as_record") else preview
                report["preview_score"] = record
                preview_passed = _score_passed(record)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                report["preview_error"] = str(exc)[:300]
                preview_passed = False

        # A benchmark preview may take minutes; its source snapshots can expire.
        current_verdicts = []
        for av in asset_verdicts:
            key = (av.kind.value, av.ref)
            if await self._asset_unchanged(key[0], snapshots[key]):
                current_verdicts.append(av)
            else:
                report["stale_assets"].append({"kind": key[0], "ref": key[1]})
        asset_verdicts = current_verdicts
        reviewed_verdict = SimpleNamespace(asset_verdicts=asset_verdicts)
        await self._record_tool_contributions_async(reviewed_verdict)
        await self._record_skill_contributions_async(reviewed_verdict)
        contributions = self._memory_contributions(reviewed_verdict, task)
        await self.record_memory_feedback(list(contributions), False, contributions,
                                          record_outcome=False, contribution_only=True)
        executed = report["executed_actions"]
        await self._execute_asset_verdicts(reviewed_verdict, executed, task=task)
        for event in executed:
            event["status"] = "applied" if event.get("action") in {
                "amended", "amended_fork_base", "amended_fork_base_update",
            } else "skipped"
            if event["status"] == "applied":
                field = {"memory": "content", "skill": "instructions", "tool": "description"}[event["kind"]]
                if field not in event:
                    event["content_unavailable"] = True
        experience.executed_retirements.extend(executed)
        amended_targets = {(event["kind"], event["ref"]) for event in executed
                           if event.get("status") == "applied"}
        production = {"memories": [], "skills": [], "tools": [], "skipped": []}
        for draft in drafts:
            reason = None
            if draft["candidate_id"] not in approved:
                reason = "not explicitly approved"
            elif draft["kind"] in ("skill", "tool") and not preview_passed:
                reason = "preview did not pass" if preview_callback is not None else "final feedback did not pass"
            elif (draft["kind"], draft.get("source_ref", draft["ref"])) in amended_targets:
                reason = "target already repaired by final review"
            if reason:
                production["skipped"].append({**draft_view(draft), "status": "skipped", "reason": reason})
                continue
            try:
                prepared = draft["prepared"]
                if draft["kind"] == "memory":
                    result = await self._memory_vault.apply_prepared_write(prepared)
                elif draft["kind"] == "skill":
                    if draft["action"] == "merge":
                        result = await self._skill_packer.apply_prepared_amend(prepared, reason="approved task distillation")
                    else:
                        result = await self._skill_packer.apply_prepared_create(prepared, reason="approved task distillation")
                else:
                    result = await self._tool_registry.apply_prepared_tool(prepared)
                if result.value is None:
                    production["skipped"].append({**draft_view(draft), "status": "skipped", "reason": "store rejected stale draft"})
                    continue
                item = {**draft_view(draft), "status": "applied"}
                applied = result.value
                if draft["kind"] == "tool":
                    applied = {**applied.model_dump(mode="json"), "code": prepared.code}
                item.update(asset_content_view(draft["kind"], applied))
                production[{"memory": "memories", "skill": "skills", "tool": "tools"}[draft["kind"]]].append(item)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                production["skipped"].append({**draft_view(draft), "status": "failed", "reason": str(exc)[:200]})
        experience.asset_production = production
        experience.distilled_principles = [item["content"] for item in production["memories"]]
        experience.asset_drafts = []
        report.update(status="reviewed", completed=True,
                      asset_verdicts=[av.model_dump(mode="json") for av in asset_verdicts])
        return experience
