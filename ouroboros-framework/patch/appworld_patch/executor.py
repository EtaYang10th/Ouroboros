"""AppWorld's Executor: anchor the date prompt to the task's simulated clock.

The core Executor prepends "Current date: <wall clock>" to every system prompt.
AppWorld pins the world with freezegun to ``specs.json["datetime"]`` (e.g.
2023-05-18T12:00:00), so that line is wrong for every task in this domain: it
tells the agent today is the real today while every API it calls runs under
the pinned date. Measured on the GPT run: 12/147 training trajectories used the
wall-clock 2026 in their code, and 6 of those failed — the agent answered a
"this year" question from 2026 records that do not exist in the world.

The loader supplies ``appworld_datetime``. If it is missing or invalid, the
executor falls back to the core's date.
"""

from __future__ import annotations

from datetime import datetime

from ouroboros.runtime.worker import Executor


def _world_date(ctx: dict) -> str:
    raw = str((ctx or {}).get("appworld_datetime") or "").strip()
    if not raw:
        return ""
    try:
        return datetime.fromisoformat(raw).date().isoformat()
    except ValueError:
        return ""


class AppWorldExecutor(Executor):
    """Executor whose date prompt follows the task's simulated clock."""

    def current_date_line(self, task_context: dict | None = None) -> str:
        world = _world_date(self._task_context if task_context is None else task_context)
        return f"Current date: {world}." if world else super().current_date_line()
