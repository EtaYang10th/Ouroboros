"""The two places where an external caller differs from the native Worker.

1. The caller's tools live outside ouroboros. A skill distilled from its
   trajectory may name them, so skill distillation sees them as available and an
   asset that names them stays deliverable.
2. Task-end asset review without the candidate half: labeling only rules on the
   assets that were pushed, and new assets come from ``ouro_distill``.
"""
from __future__ import annotations

import contextvars
from types import SimpleNamespace
from typing import Any, Iterable, Optional

from ouroboros_mcp._engine.evolution.tool_registry import ToolEntry, ToolRegistry, ToolSource
from ouroboros_mcp._engine.runtime.manager import Manager

_external_tools: contextvars.ContextVar[tuple[ToolEntry, ...]] = contextvars.ContextVar(
    "ouro_mcp_external_tools", default=()
)


def external_tools(names: Iterable[str], descriptions: Optional[dict[str, str]] = None):
    """Make the caller's tools visible to skill distillation in this context."""
    descriptions = descriptions or {}
    entries = tuple(
        ToolEntry(id=f"external:{n}", name=n, description=descriptions.get(n, "caller-side tool"),
                  source=ToolSource.USER, provenance="external")
        for n in dict.fromkeys(names) if n
    )
    return _external_tools.set(entries)


def reset_external_tools(token) -> None:
    _external_tools.reset(token)


class McpToolRegistry(ToolRegistry):
    """Registry whose listing also shows the caller's tools during a distill call."""

    def list_all(self) -> list[ToolEntry]:
        own = super().list_all()
        names = {t.name for t in own}
        return own + [t for t in _external_tools.get() if t.name not in names]


class McpManager(Manager):
    def _skill_deliverable(self, skill) -> bool:
        return True

    def _memory_deliverable(self, mem) -> bool:
        return True

    async def review_task_assets(self, task, experience, verdict, judge, assets_in_play) -> dict[str, Any]:
        """``commit_task_asset_feedback`` with no new candidates (task_feedback.py:148)."""
        report: dict[str, Any] = {"status": "skipped", "stale_assets": [], "asset_verdicts": [],
                                  "executed_actions": []}
        if self._readonly:
            report["status"] = "readonly"
            return report
        self.refresh_stores()
        eligible: dict[str, list[dict]] = {"memories": [], "skills": [], "tools": []}
        for plural, kind in (("memories", "memory"), ("skills", "skill"), ("tools", "tool")):
            for item in (assets_in_play or {}).get(plural, []):
                if await self._asset_unchanged(kind, item):
                    eligible[plural].append(item)
                else:
                    report["stale_assets"].append({"kind": kind, "ref": item["ref"]})
        if not any(eligible.values()):
            report["status"] = "no_assets"
            return report
        review = await judge.inspect_task_assets(
            task, experience, verdict, assets_in_play=eligible, candidates=[],
        )
        if not isinstance(review, dict) or review.get("status") != "reviewed":
            report["status"] = (review or {}).get("status", "review_failed")
            return report
        snapshots = {(kind, item["ref"]): item
                     for plural, kind in (("memories", "memory"), ("skills", "skill"), ("tools", "tool"))
                     for item in eligible[plural]}
        verdicts = []
        for av in review.get("asset_verdicts", []):
            key = (av.kind.value, av.ref)
            if key not in snapshots:
                continue
            if await self._asset_unchanged(key[0], snapshots[key]):
                verdicts.append(av.model_copy(update={
                    "expected_content_fingerprint": snapshots[key]["content_fingerprint"]}))
            else:
                report["stale_assets"].append({"kind": key[0], "ref": key[1]})
        reviewed = SimpleNamespace(asset_verdicts=verdicts)
        await self._record_tool_contributions_async(reviewed)
        await self._record_skill_contributions_async(reviewed)
        contributions = self._memory_contributions(reviewed, task)
        await self.record_memory_feedback(list(contributions), False, contributions,
                                          record_outcome=False, contribution_only=True)
        executed: list[dict] = []
        await self._execute_asset_verdicts(reviewed, executed, task=task)
        report.update(status="reviewed", executed_actions=executed,
                      asset_verdicts=[av.model_dump(mode="json") for av in verdicts])
        return report
