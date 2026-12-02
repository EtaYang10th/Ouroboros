"""What was pushed under each delivery_id, so a later label call can rebuild assets_in_play."""
from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from ouroboros_mcp._engine.core.store_file import cross_process_lock
from ouroboros_mcp._engine.runtime.task_feedback import asset_content_fingerprint


def memory_snapshot(item: dict) -> dict:
    """Same shape the worker hands the Judge (worker.py sub_assets['memories'])."""
    return {
        "ref": item["id"], "content": item.get("content", ""), "type": item.get("type", ""),
        "provenance": item.get("provenance") or "evolved",
        "amend_count": int(item.get("amend_count", 0) or 0),
        "content_fingerprint": item.get("content_fingerprint") or asset_content_fingerprint("memory", item),
    }


def skill_snapshot(skill: Any) -> dict:
    instructions = getattr(skill, "instructions", "") or ""
    return {
        "ref": skill.name, "name": skill.name, "tools": list(getattr(skill, "tools", []) or []),
        "abstract": getattr(skill, "abstract", "") or "",
        "instructions": instructions, "instructions_chars": len(instructions),
        "provenance": getattr(skill, "provenance", "evolved"),
        "content_fingerprint": asset_content_fingerprint("skill", skill),
    }


class DeliveryLog:
    """Append-only ``deliveries.jsonl`` plus an in-process index."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._index: dict[str, dict] = {}
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                try:
                    rec = json.loads(line)
                    self._index[rec["delivery_id"]] = rec
                except (ValueError, KeyError):
                    continue

    def record(self, *, kind: str, query: str, memories: list[dict], skills: list[dict],
               scene: str = "", keywords: Iterable[str] = ()) -> str:
        rec = {
            "delivery_id": uuid.uuid4().hex[:16], "kind": kind,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "query": query, "scene": scene, "keywords": list(keywords),
            "memories": memories, "skills": skills,
        }
        line = json.dumps(rec, ensure_ascii=False, default=str) + "\n"
        with cross_process_lock(self.path):
            with self.path.open("a", encoding="utf-8") as f:
                f.write(line)
        self._index[rec["delivery_id"]] = rec
        return rec["delivery_id"]

    def keywords(self, delivery_ids: Iterable[str]) -> list[str]:
        """The retrieval keywords of these deliveries, first-seen order, without repeats."""
        out: dict[str, None] = {}
        for did in dict.fromkeys(delivery_ids or []):
            for kw in (self._index.get(did) or {}).get("keywords") or []:
                if isinstance(kw, str) and kw.strip():
                    out.setdefault(kw, None)
        return list(out)

    def assets_in_play(self, delivery_ids: Iterable[str]) -> tuple[dict, list[str]]:
        """Union of the deliveries' assets, first snapshot of each ref wins."""
        out: dict[str, list[dict]] = {"memories": [], "skills": [], "tools": []}
        seen: set[tuple[str, str]] = set()
        unknown: list[str] = []
        for did in dict.fromkeys(delivery_ids or []):
            rec = self._index.get(did)
            if rec is None:
                unknown.append(did)
                continue
            for plural in ("memories", "skills"):
                for item in rec.get(plural, []):
                    key = (plural, item["ref"])
                    if key not in seen:
                        seen.add(key)
                        out[plural].append(item)
        return out, unknown
