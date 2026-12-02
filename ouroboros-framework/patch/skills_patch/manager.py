"""SkillsBench-specific Manager: carry verifier feedback into the retry tip."""

from __future__ import annotations

import json
import logging
from typing import Optional

from ouroboros.core.schemas import Experience, Task, TaskOutcome
from ouroboros.runtime.manager import Manager as _CoreManager

logger = logging.getLogger(__name__)


class SkillsManager(_CoreManager):
    """Skills are created by the core only after the verifier passes the task."""

    def _task_passed(self, task, experience, verdict) -> bool:
        """Only a scored verifier pass counts; the Judge alone does not."""
        score = getattr(experience, "verifier_score", None) or {}
        if not (isinstance(score, dict) and score.get("status") == "scored"):
            return False
        return super()._task_passed(task, experience, verdict)

    async def commit(
        self,
        task: Task,
        experience: Experience,
        verdict,
        assets_in_play: Optional[dict] = None,
    ) -> Experience:
        self._attach_retry_feedback(experience, verdict)
        return await super().commit(task, experience, verdict, assets_in_play=assets_in_play)

    async def commit_task_asset_feedback(
        self, task, experience, verdict, judge, assets_in_play,
        verifier_score=None, preview_callback=None,
    ) -> Experience:
        self._attach_retry_feedback(experience, verdict)
        return await super().commit_task_asset_feedback(
            task, experience, verdict, judge, assets_in_play,
            verifier_score=verifier_score, preview_callback=preview_callback,
        )

    @staticmethod
    def _attach_retry_feedback(experience: Experience, verdict) -> None:
        """Keep observed failures in the tip the next attempt actually receives."""
        score = experience.verifier_score or {}
        delivery = experience.delivery_check or {}
        normalized = score.get("normalized") if isinstance(score, dict) else None
        if (
            getattr(verdict, "outcome", None) not in (TaskOutcome.FAILURE, TaskOutcome.PARTIAL)
            or score.get("status") != "scored"
            or not isinstance(normalized, (int, float))
            or normalized >= 1.0
            or delivery.get("environment_missing")
        ):
            return
        paths = [
            value.strip() for value in delivery.get("absent_paths", [])
            if isinstance(value, str) and value.strip()
        ]
        # Only the names the verifier deliberately exposed to this evolving run.
        checks = [
            value.strip() for value in score.get("failed_checks", [])
            if isinstance(value, str) and value.strip()
        ]
        if not paths and not checks:
            return
        lines = ["[SkillsBench retry feedback]"]
        if paths:
            lines.extend([
                "missing_required_paths: " + json.dumps(paths, ensure_ascii=False),
                "Use run_task_bash to write these files in the task environment, "
                "then verify that they exist and are readable before finishing.",
            ])
        if checks:
            lines.extend([
                "failed_checks: " + json.dumps(checks, ensure_ascii=False),
                "Repair the failed checks in the current deliverable before finishing.",
            ])
        feedback = "\n".join(lines)
        original = (getattr(verdict, "memory", "") or "").strip()
        verdict.memory = original if feedback in original else (original + "\n" + feedback).strip()
        experience.grade_memory = verdict.memory


__all__ = ["SkillsManager"]
