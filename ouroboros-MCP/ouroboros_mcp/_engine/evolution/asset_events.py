"""Append-only log of every change to the asset pool.

One line per event in ``.sea/<dataset>/events.jsonl``. Without it a tool that
vanished from the registry could not be traced to the sweep, dashboard click or
cross-process overwrite that removed it.

Counter updates (usage, contribution markers) are not events; they are evidence
that later events cite.
"""

from __future__ import annotations

import contextvars
import json
import logging
import os
from pathlib import Path
from typing import Any, Optional

from ouroboros_mcp._engine.core.clock import now_iso
from ouroboros_mcp._engine.core.store_file import cross_process_lock

logger = logging.getLogger(__name__)

ACTIONS = frozenset({
    "create", "amend", "retire", "promote", "merge", "restore", "skip", "fail",
    "flag",
})

_task_id: contextvars.ContextVar[str] = contextvars.ContextVar("ouro_asset_task", default="")
_logs: dict[str, "AssetEventLog"] = {}


def set_task(task_id: str) -> contextvars.Token:
    """Tag events emitted from this context with ``task_id``."""
    return _task_id.set(str(task_id or ""))


def reset_task(token: contextvars.Token) -> None:
    _task_id.reset(token)


class AssetEventLog:
    """Writer for one dataset's ``events.jsonl``."""

    def __init__(self, path: str | os.PathLike):
        self.path = Path(path)

    def emit(
        self,
        kind: str,
        name: str,
        action: str,
        reason: str = "",
        evidence: Optional[dict[str, Any]] = None,
        cascade: Optional[list[dict[str, str]]] = None,
        **extra: Any,
    ) -> None:
        """Append one event. Never raises: a lost log line must not fail a run."""
        if action not in ACTIONS:
            raise ValueError(f"unknown asset event action: {action}")
        record = {
            "ts": now_iso(),
            "pid": os.getpid(),
            "task_id": _task_id.get(),
            "kind": kind,
            "name": str(name),
            "action": action,
            "reason": reason,
            "evidence": evidence or {},
            "cascade": cascade or [],
        }
        record.update(extra)
        line = json.dumps(record, ensure_ascii=False, default=str) + "\n"
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with cross_process_lock(self.path):
                with self.path.open("a", encoding="utf-8") as fh:
                    fh.write(line)
        except OSError as e:
            logger.warning(f"asset_events: could not append to {self.path}: {e}")

    def read(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        out = []
        for raw in self.path.read_text(encoding="utf-8").splitlines():
            try:
                out.append(json.loads(raw))
            except ValueError:
                continue
        return out


def log_for(dataset_root: str | os.PathLike) -> AssetEventLog:
    """The shared log of the dataset whose stores live under ``dataset_root``."""
    key = os.path.realpath(str(dataset_root))
    log = _logs.get(key)
    if log is None:
        log = AssetEventLog(Path(key) / "events.jsonl")
        _logs[key] = log
    return log
