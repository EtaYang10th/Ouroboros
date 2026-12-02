"""Evaluation metrics for the Ouroboros framework.

Metrics tracked:
- SR (Success Rate): task completion rate
- T (Token Consumption): efficiency metric
- EGL (Emergent Growth Level): new_tool_creation_rate / total_tool_invocations
- K_SR (Knowledge-augmented SR): SR improvement from memory retrieval
- Retention: capability preservation over evolution cycles
"""

from __future__ import annotations

import csv
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class EvalMetrics:
    """Container for evaluation metrics."""

    success_rate: float = 0.0
    total_tasks: int = 0
    successful_tasks: int = 0
    total_tokens: int = 0
    avg_tokens_per_task: float = 0.0
    egl: float = 0.0  # Emergent Growth Level
    tool_creation_count: int = 0
    tool_invocation_count: int = 0
    retrieval_invocation_count: int = 0
    retrieval_rate: float = 0.0  # fraction of steps that triggered retrieval
    retention_score: float = 1.0


class MetricsTracker:
    """Tracks and computes evaluation metrics across task executions.

    Usage:
        tracker = MetricsTracker()
        tracker.record({"success": True, "tokens": 1500, ...})
        metrics = tracker.compute()
        tracker.export_csv("results.csv")
    """

    def __init__(self):
        self._results: list[dict[str, Any]] = []

    def record(self, task_result: dict[str, Any]) -> None:
        """Record a single task execution result.

        Expected keys:
            - success: bool
            - tokens: int (total tokens consumed)
            - retrieval_invocations: int (number of experience retrievals)
            - tools_created: int (new tools synthesized, 0 for Phase 1)
            - tool_invocations: int (total tool calls)
            - duration: float (seconds)
            - task_id: str (optional)

        Args:
            task_result: Dict with execution metrics.
        """
        self._results.append(task_result)

    def compute(self) -> EvalMetrics:
        """Compute aggregate metrics from recorded results.

        Returns:
            EvalMetrics with computed values.
        """
        if not self._results:
            return EvalMetrics()

        total = len(self._results)
        successes = sum(1 for r in self._results if r.get("success", False))
        total_tokens = sum(r.get("tokens", 0) for r in self._results)
        total_retrievals = sum(r.get("retrieval_invocations", 0) for r in self._results)
        total_tool_creations = sum(r.get("tools_created", 0) for r in self._results)
        total_tool_invocations = sum(r.get("tool_invocations", 0) for r in self._results)

        sr = successes / total if total > 0 else 0.0
        avg_tokens = total_tokens / total if total > 0 else 0.0
        egl = (
            total_tool_creations / total_tool_invocations
            if total_tool_invocations > 0
            else 0.0
        )
        retrieval_rate = total_retrievals / total if total > 0 else 0.0

        return EvalMetrics(
            success_rate=sr,
            total_tasks=total,
            successful_tasks=successes,
            total_tokens=total_tokens,
            avg_tokens_per_task=avg_tokens,
            egl=egl,
            tool_creation_count=total_tool_creations,
            tool_invocation_count=total_tool_invocations,
            retrieval_invocation_count=total_retrievals,
            retrieval_rate=retrieval_rate,
        )

    def export_csv(self, path: str | Path) -> None:
        """Export raw results to CSV for analysis.

        Args:
            path: Output file path.
        """
        if not self._results:
            logger.warning("No results to export")
            return

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        # Collect all keys across results
        all_keys = set()
        for r in self._results:
            all_keys.update(r.keys())
        fieldnames = sorted(all_keys)

        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for r in self._results:
                writer.writerow(r)

        logger.info(f"Exported {len(self._results)} results to {path}")

    def export(self) -> list[dict[str, Any]]:
        """Export raw results for analysis."""
        return self._results.copy()

    def summary(self) -> str:
        """Return a human-readable summary string."""
        m = self.compute()
        return (
            f"Tasks: {m.total_tasks} | SR: {m.success_rate:.1%} | "
            f"Avg Tokens: {m.avg_tokens_per_task:.0f} | "
            f"Retrieval Rate: {m.retrieval_rate:.1%} | "
            f"EGL: {m.egl:.3f}"
        )
