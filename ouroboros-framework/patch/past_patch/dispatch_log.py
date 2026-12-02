"""One episode's record of the service calls it actually made.

WHY A FILE, AND WHY THIS FILE
-----------------------------
Upstream's grader takes ``dispatches: list[ToolDispatch]`` and reads two things
from them that exist nowhere else:

- ``compute_robustness`` scores recovery from ``response_status >= 400``;
- ``_first_write_dispatch`` takes the timestamp of the first call to a WRITE
  endpoint, which is how ``retrieval_before_first_update`` decides whether the
  agent consulted memory before it started mutating.

Neither is recoverable from the final answer, and neither is reachable from the
verifier: ``Worker.run`` calls the verifier at worker.py:2210, before it builds
the ``Experience`` at 2293, and ``TaskVerifier.score`` is handed only
``(task, final_answer)``. The tool that makes the calls runs in a per-call
subprocess whose ``task_context`` is a JSON copy, so it cannot hand anything back
in memory either.

That leaves shared storage keyed by something both sides know. (item_id, run_id)
is that key — the same pair the service lease uses.

WHY APPEND-ONLY JSONL
---------------------
Concurrent subtasks can call the tool for the SAME episode. They are serialized
by the tool's ``workspace_resource_key``, but the file is written from a
short-lived subprocess that may be killed mid-run, so the format has to survive a
torn tail: one JSON object per line means a truncated final line costs exactly the
last call rather than the whole log. A single JSON array rewritten per call would
lose everything to one bad write, and would also be a read-modify-write race if
the serialization guarantee ever changed.

Corrupt lines are SKIPPED on read rather than raising. A log that cannot be parsed
at all yields an empty dispatch list, which the verifier treats as "no calls
recorded" — and it distinguishes that from "no file" so a missing log is reported
as a harness fault instead of being scored as an episode that did nothing.

WHY /tmp
--------
Same constraint as the lease directory: this is run-scoped state belonging to the
box, not an artifact. It also has to be on a filesystem that behaves, and the
network mount here is the one that returns ENOSYS on ``flock``.
"""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Any, Optional

#: Root for dispatch logs. Overridable so tests do not write into a shared dir.
DIR_ENV = "OURO_PAST_DISPATCH_DIR"
_DEFAULT_DIR = Path("/tmp/sea/past_dispatches")

#: Cap on one recorded response body. The log is read back in full by the
#: verifier, and a ``/notes/list`` over a large fixture would otherwise make the
#: file grow without bound. Upstream's grader reads the AUDIT log for response
#: contents (``_latest_note_snapshots``), so the body here is diagnostic only —
#: which is why truncating it is safe and dropping it would not be.
_MAX_BODY_CHARS = 4000


def log_dir() -> Path:
    raw = os.environ.get(DIR_ENV, "").strip()
    return Path(raw) if raw else _DEFAULT_DIR


def _slug(value: str) -> str:
    """A filesystem-safe key fragment.

    item_ids here are ``<family>__<episode>``, which is already safe. The
    substitution is unconditional anyway so a future id shape cannot steer the
    write: separators become ``_``, and runs of dots are collapsed so no name can
    contain a ``..`` component even in a path joined by something else later.
    """
    slug = re.sub(r"[^A-Za-z0-9_.-]", "_", str(value or ""))
    return re.sub(r"\.{2,}", "_", slug) or "unknown"


def log_path(item_id: str, run_id: str = "") -> Path:
    return log_dir() / f"{_slug(item_id)}__{_slug(run_id)}.jsonl"


def record(
    *,
    item_id: str,
    run_id: str = "",
    tool_name: str,
    endpoint_url: str,
    request_body: Optional[dict[str, Any]] = None,
    response_status: int = 200,
    response_body: Any = None,
    latency_ms: float = 0.0,
) -> None:
    """Append one dispatch. Never raises.

    Called from inside the tool's normal path, so a logging failure must not fail
    the agent's call: the worst case is a verifier that reports missing evidence,
    which is a recoverable ERROR, whereas an exception here would fail an episode
    that actually worked.
    """
    body = response_body
    if isinstance(body, str) and len(body) > _MAX_BODY_CHARS:
        body = body[:_MAX_BODY_CHARS] + "...[truncated]"
    elif body is not None and not isinstance(body, (str, int, float, bool)):
        try:
            rendered = json.dumps(body, ensure_ascii=False)
        except (TypeError, ValueError):
            body = str(body)[:_MAX_BODY_CHARS]
        else:
            if len(rendered) > _MAX_BODY_CHARS:
                body = rendered[:_MAX_BODY_CHARS] + "...[truncated]"

    entry = {
        "tool_name": str(tool_name or ""),
        "endpoint_url": str(endpoint_url or ""),
        "request_body": request_body if isinstance(request_body, dict) else {},
        "response_status": int(response_status or 0),
        "response_body": body,
        "latency_ms": round(float(latency_ms or 0.0), 3),
        # ISO-8601 with an explicit offset: upstream parses this with
        # `datetime.fromisoformat` and compares dispatch times to internal-call
        # times, so a naive timestamp would raise on the comparison.
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime()) + "+00:00",
    }
    path = log_path(item_id, run_id)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except (OSError, TypeError, ValueError):
        return


def read(item_id: str, run_id: str = "") -> tuple[Optional[list[dict[str, Any]]], str]:
    """This episode's dispatches, or ``(None, reason)`` when there is no log.

    The None-vs-empty distinction is the point. An empty list means "the tool ran
    and recorded nothing", which is a real (bad) episode. None means the log is
    absent, which is a harness fault — the verifier must report ERROR for it
    rather than grading an episode as having taken no action.
    """
    path = log_path(item_id, run_id)
    try:
        raw = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None, f"no dispatch log at {path}"
    except (OSError, UnicodeDecodeError) as exc:
        return None, f"dispatch log unreadable: {exc}"

    entries: list[dict[str, Any]] = []
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            # A torn final line costs that one call, not the whole log.
            continue
        if isinstance(item, dict):
            entries.append(item)
    return entries, ""


def clear(item_id: str, run_id: str = "") -> bool:
    """Drop this episode's log. True when a file was removed.

    Used by a replan: ``Worker.run`` builds a NEW Worker for the retry with the
    same item_id and run_id, and the retry's dispatches would otherwise be
    appended to the first attempt's, so robustness would be scored over both
    attempts and the "first write" would be the abandoned attempt's.
    """
    try:
        log_path(item_id, run_id).unlink()
        return True
    except OSError:
        return False
