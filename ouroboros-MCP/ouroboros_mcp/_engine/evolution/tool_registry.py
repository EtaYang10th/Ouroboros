"""ToolRegistry - Unified tool management for builtin, user, and synthesized tools.

Manages three categories of tools in a single registry:
1. Builtin tools: system-provided, always available (python_executor, web_search, etc.)
2. User tools: registered via config or API (business-specific)
3. Synthesized tools: created by ToolForge during agent execution

Storage: local directory + metadata JSON + embedding index for semantic search.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Optional

from pydantic import BaseModel, Field

from ouroboros_mcp._engine.core.clock import now_iso
from ouroboros_mcp._engine.core.store_file import merge_write_json, read_json
from ouroboros_mcp._engine.evolution.asset_events import log_for

logger = logging.getLogger(__name__)

# How many usage records may accumulate in memory before they are flushed to
# disk. Counters are advisory statistics (they bias retrieval, they are not
# correctness state), so batching trades exact-on-every-call durability for O(1)
# writes per batch. Flushing per call would rewrite the ENTIRE registry on the
# hottest IO path and widen the window for a cross-process overwrite.
_USAGE_FLUSH_THRESHOLD = 25


class ToolSource(str, Enum):
    """Origin of a tool."""
    BUILTIN = "builtin"
    USER = "user"
    SYNTHESIZED = "synthesized"


class ToolEntry(BaseModel):
    """A registered tool entry with metadata."""
    id: str
    name: str
    description: str
    source: ToolSource
    # base = pre-registered seed (from base_SOP/), evolved = runtime-synthesized.
    # Distinct from `source`: a tool can be source=USER yet provenance=BASE (a
    # human seed tool), or source=SYNTHESIZED + provenance=EVOLVED (ToolForge).
    # builtin tools are seeds too, so they default to BASE via register_builtins.
    provenance: str = "evolved"
    input_schema: dict[str, Any] = Field(default_factory=dict)
    output_schema: dict[str, Any] = Field(default_factory=dict)
    code_path: Optional[str] = None
    dependencies: list[str] = Field(default_factory=list)
    # Opt-in: this tool keeps ONE writable environment per task, so its calls
    # must be serialized and it may want a teardown at task end. The core reads
    # the actual key/teardown from the tool's own module (see
    # ouroboros.runtime.tool_hooks); this flag only says "ask it". Honored for
    # provenance=base seeds only — ToolForge never sets it on evolved tools.
    workspace_scoped: bool = False
    # Seed tool through which this tool runs inside the task environment
    # (e.g. "run_task_bash"). Empty = runs on the host via SynthToolRunner.
    run_via: str = ""
    # Times the tool was delivered to a subtask (offered), whether or not called.
    injected_count: int = 0
    usage_count: int = 0
    success_count: int = 0
    failure_count: int = 0
    # Judge CONTRIBUTION attribution, accumulated across tasks (mirrors
    # Memory.useful_count / harmful_count). Orthogonal to success/failure_count,
    # which only record whether the CALL raised: a tool can return cleanly every
    # time (failure_count ~ 0) while its payload is irrelevant to the task, and
    # that usefulness dimension is invisible to success/failure alone. These two
    # give governance the signal it needs. Default 0 keeps older registry.json
    # rows (written before these fields existed) loadable.
    useful_count: int = 0               # times Judge marked its output decisive-positive
    harmful_count: int = 0              # times Judge marked its output decisive-negative
    # Frozen-run subset of the two counters above (see Memory.frozen_useful_count).
    frozen_useful_count: int = 0
    frozen_harmful_count: int = 0
    created_at: str = Field(default_factory=now_iso)
    updated_at: str = Field(default_factory=now_iso)
    tags: list[str] = Field(default_factory=list)

    @property
    def success_rate(self) -> float:
        total = self.success_count + self.failure_count
        return self.success_count / total if total > 0 else 0.0


@dataclass(frozen=True)
class PreparedTool:
    """Validated code and metadata awaiting one short registry write."""

    code: str
    entry: ToolEntry
    target_revision: Any
    source_name: Optional[str] = None
    source_revision: Any = None
    source_disposition: str = "none"


class ToolRegistry:
    """Unified registry for all tool types.

    Tools are persisted as:
    - registry.json: metadata for all tools
    - tools/: directory containing synthesized tool code files
    """

    _USAGE_FIELDS = ("usage_count", "success_count", "failure_count", "injected_count")
    _MARKER_FIELDS = (
        "useful_count", "harmful_count", "frozen_useful_count", "frozen_harmful_count",
    )
    _CONTENT_FIELDS = (
        "description", "input_schema", "output_schema", "code_path", "run_via",
        "provenance", "source", "dependencies",
    )

    def __init__(self, data_dir: Optional[str] = None):
        self._data_dir = Path(data_dir or ".sea/tools").resolve()
        self._data_dir.mkdir(parents=True, exist_ok=True)
        self._tools_code_dir = self._data_dir / "code"
        self._tools_code_dir.mkdir(parents=True, exist_ok=True)
        self._registry_path = self._data_dir / "registry.json"
        self._tools: dict[str, ToolEntry] = {}
        self._write_lock = asyncio.Lock()
        # Names this process has written or removed since the last flush. Writes
        # are scoped to these so a stale in-memory snapshot can never delete an
        # entry another process registered (see core/store_file.py docstring).
        self._dirty: set[str] = set()
        self._deleted: set[str] = set()
        # Names whose upsert may INSERT a row (explicit register). Every other
        # dirty name only updates a row still on disk, so a stale counter update
        # cannot resurrect a tool another process removed.
        self._created: set[str] = set()
        # name -> reason, for removals not yet flushed.
        self._delete_reasons: dict[str, str] = {}
        self._tombstones: dict[str, dict[str, Any]] = {}
        self._events = log_for(self._data_dir.parent)
        self._pending_usage = 0
        # Subset of ``_dirty`` marked ONLY by buffered raw usage counters.
        # discard_pending_usage drops exactly these, so dropping the buffer
        # cannot leave a mark that a later _save() flushes anyway.
        self._usage_dirty: set[str] = set()
        # Subset of ``_dirty`` marked by a Judge CONTRIBUTION (a marker). Markers
        # are supervision evidence, not an advisory counter: they survive both
        # discard_pending_usage and frozen mode, so they are tracked apart from
        # ``_usage_dirty``.
        self._contrib_dirty: set[str] = set()
        # When True, RAW USAGE counters stay in memory and never reach disk
        # (frozen/read-only eval runs). Markers still persist — a frozen run is
        # no longer byte-identical, see set_usage_readonly.
        self._usage_readonly = False
        # name -> counter values last read from / written to disk. A save adds
        # (local - baseline) to whatever the file holds, so counters recorded by
        # other processes meanwhile are kept, and so is their content.
        self._baseline: dict[str, dict[str, int]] = {}
        self._load()

    def set_usage_readonly(self, enabled: bool) -> None:
        """Suppress persistence of RAW USAGE counters (frozen/read-only runs).

        Judge CONTRIBUTION counters are deliberately NOT suppressed: a frozen
        run still records markers (plus their frozen_* mirror) so the pool keeps
        an auditable record of what the assets did. Frozen therefore means "the
        pool does not evolve", not "the pool is byte-identical".
        """
        self._usage_readonly = bool(enabled)

    def discard_pending_usage(self) -> None:
        """Drop buffered RAW USAGE counters without writing them out.

        Also clears the dirty marks those counters alone produced: leaving them
        behind let the next unrelated _save() persist the very counters this
        call was asked to discard. Names carrying a marker keep their mark.
        """
        self._pending_usage = 0
        for name in self._usage_dirty:
            tool = self._tools.get(name)
            if tool is not None:
                base = self._baseline.setdefault(name, {})
                for key in self._USAGE_FIELDS:
                    base[key] = int(getattr(tool, key, 0) or 0)
        self._dirty -= (self._usage_dirty - self._contrib_dirty)
        self._usage_dirty.clear()

    def _rebase(self, name: str, record: Optional[dict]) -> None:
        if record is None:
            self._baseline.pop(name, None)
            return
        self._baseline[name] = {
            k: int(record.get(k, 0) or 0) for k in (*self._USAGE_FIELDS, *self._MARKER_FIELDS)
        }

    def content_view(self, entry: Optional[ToolEntry]) -> Optional[dict]:
        """What a prepared write races on (counters excluded)."""
        return self._content(entry)

    @property
    def write_lock(self) -> asyncio.Lock:
        """Return this registry's unique, lazily-created shared write lock."""
        from ouroboros_mcp._engine.runtime.asset_writes import store_write_lock

        return store_write_lock(self)

    @property
    def events(self):
        """This dataset's asset event log."""
        return self._events

    def is_tombstoned(self, name: str) -> bool:
        """True if ``name`` was deliberately removed (by any process)."""
        return name in self._tombstones

    def _resolve_code_path(self, value: str) -> str:
        """Use absolute in-memory paths while accepting portable registry paths."""
        path = Path(value).expanduser()
        if not path.is_absolute():
            return str((self._data_dir / path).resolve())
        if not path.is_file():
            bundled = self._tools_code_dir / path.name
            if bundled.is_file():
                return str(bundled.resolve())
        return str(path.resolve())

    def _entry_from_record(self, record: dict) -> ToolEntry:
        data = dict(record)
        if data.get("code_path"):
            data["code_path"] = self._resolve_code_path(data["code_path"])
        return ToolEntry(**data)

    def _stored_record(self, record: dict) -> dict:
        """Keep paths inside this registry relative to its tools directory."""
        data = dict(record)
        if data.get("code_path"):
            path = Path(self._resolve_code_path(data["code_path"]))
            try:
                data["code_path"] = path.relative_to(self._data_dir).as_posix()
            except ValueError:
                data["code_path"] = str(path)
        return data

    def _load(self) -> None:
        """Load registry from disk."""
        data = read_json(self._registry_path, default=None)
        if not isinstance(data, dict):
            return
        self._tombstones = dict(data.get("tombstones") or {})
        for entry_data in data.get("tools", []):
            try:
                entry = self._entry_from_record(entry_data)
            except Exception as e:  # noqa: BLE001 - one bad row must not kill the pool
                logger.warning(f"Skipping malformed registry row: {e}")
                continue
            self._tools[entry.name] = entry
            self._rebase(entry.name, entry_data)
        logger.info(f"Loaded {len(self._tools)} tools from registry")

    def refresh_from_disk(self) -> int:
        """Re-read the registry so this process sees other processes' changes.

        Adopts entries added or rewritten elsewhere and DROPS entries removed
        elsewhere. Names this process changed but has not flushed keep their
        local state. Returns the number of names whose state changed.
        """
        data = read_json(self._registry_path, default=None)
        if not isinstance(data, dict):
            return 0
        self._tombstones = dict(data.get("tombstones") or {})
        on_disk: dict[str, dict] = {}
        for entry_data in data.get("tools", []):
            name = entry_data.get("name") if isinstance(entry_data, dict) else None
            if isinstance(name, str):
                on_disk[name] = entry_data
        changed = 0
        pending = self._dirty | self._deleted
        for name in list(self._tools):
            if name in pending or name in on_disk:
                continue
            del self._tools[name]
            self._rebase(name, None)
            changed += 1
        for name, entry_data in on_disk.items():
            if name in pending:
                continue
            try:
                entry = self._entry_from_record(entry_data)
            except Exception:  # noqa: BLE001
                continue
            current = self._tools.get(name)
            if current is None or current.model_dump(mode="json") != entry.model_dump(mode="json"):
                self._tools[name] = entry
                self._rebase(name, entry_data)
                changed += 1
        if changed:
            logger.info(f"ToolRegistry: refreshed {changed} tool(s) from disk")
        return changed

    def _save(self) -> None:
        """Persist THIS process's changes, preserving everyone else's.

        Never writes a full snapshot of the in-memory pool: that silently erases
        whatever a sibling process registered meanwhile (see core/store_file.py).
        Only names in ``_dirty`` / ``_deleted`` are applied, on top of whatever
        the file holds right now, under a cross-process lock. A dirty name that
        is gone from disk is only written back if this process registered it.
        """
        if not self._dirty and not self._deleted:
            return
        upserts = {
            name: self._stored_record(self._tools[name].model_dump())
            for name in self._dirty
            if name in self._tools
        }
        counter_keys = (() if self._usage_readonly else self._USAGE_FIELDS) + self._MARKER_FIELDS
        deltas = {}
        for name, record in upserts.items():
            base = self._baseline.get(name, {})
            deltas[name] = {
                k: int(record.get(k, 0) or 0) - int(base.get(k, 0) or 0) for k in counter_keys
            }
        deletions = set(self._deleted)
        created = set(self._created)
        reasons = dict(self._delete_reasons)
        dropped: set[str] = set()

        def _mutate(current: Any) -> Any:
            merged = dict(current) if isinstance(current, dict) else {}
            records = [
                r for r in (merged.get("tools") or []) if isinstance(r, dict)
            ]
            tombstones = dict(merged.get("tombstones") or {})
            out, seen = [], set()
            for record in records:
                name = record.get("name")
                if not isinstance(name, str) or name in deletions or name in seen:
                    continue
                seen.add(name)
                if name not in upserts:
                    out.append(record)
                elif name in created:
                    fresh = dict(upserts[name])
                    for k, d in deltas[name].items():
                        fresh[k] = max(0, int(record.get(k, 0) or 0) + d)
                    if self._usage_readonly:
                        for k in self._USAGE_FIELDS:
                            fresh[k] = int(record.get(k, 0) or 0)
                    out.append(fresh)
                else:
                    # Only counters move; content stays whatever disk holds.
                    kept = dict(record)
                    for k, d in deltas[name].items():
                        kept[k] = max(0, int(record.get(k, 0) or 0) + d)
                    if any(deltas[name].values()):
                        kept["updated_at"] = upserts[name].get("updated_at", kept.get("updated_at"))
                    out.append(kept)
            for name, record in upserts.items():
                if name in seen or name in deletions:
                    continue
                if name in created:
                    out.append(record)
                else:
                    dropped.add(name)
            for name in created:
                tombstones.pop(name, None)
            for name in deletions:
                tombstones[name] = {"at": now_iso(), "reason": reasons.get(name, "")}
            merged["tools"] = [self._stored_record(record) for record in out]
            merged["tombstones"] = tombstones
            return merged

        try:
            merged = merge_write_json(self._registry_path, _mutate, default={})
        except OSError as e:
            logger.warning(f"ToolRegistry: failed to persist registry: {e}")
            return
        self._tombstones = dict(merged.get("tombstones") or {})
        written = {r.get("name"): r for r in merged.get("tools", []) if isinstance(r, dict)}
        for name in upserts:
            if name in written and name not in dropped:
                self._rebase(name, written[name])
                if name not in created:
                    try:
                        self._tools[name] = self._entry_from_record(written[name])
                    except Exception:  # noqa: BLE001
                        pass
        for name in deletions:
            self._rebase(name, None)
        for name in dropped:
            self._tools.pop(name, None)
            self._rebase(name, None)
            logger.info(f"ToolRegistry: '{name}' was removed by another process; dropped")
        self._dirty.clear()
        self._usage_dirty.clear()
        self._contrib_dirty.clear()
        self._deleted.clear()
        self._created.clear()
        self._delete_reasons.clear()
        self._pending_usage = 0

    def flush(self) -> None:
        """Force any buffered usage counters out to disk."""
        self._save()

    def _content(self, entry: Optional[ToolEntry]) -> Optional[dict]:
        if entry is None:
            return None
        dumped = entry.model_dump(mode="json")
        dumped = self._stored_record(dumped)
        view = {k: dumped.get(k) for k in self._CONTENT_FIELDS}
        if entry.code_path:
            try:
                view["code_sha256"] = hashlib.sha256(
                    Path(self._resolve_code_path(entry.code_path)).read_bytes()
                ).hexdigest()
            except OSError:
                view["code_sha256"] = "unreadable"
        return view

    def register(self, entry: ToolEntry, reason: str = "") -> None:
        """Register a tool. Overwrites if same name exists.

        Clears a tombstone on the name: registering is an explicit decision to
        have the tool. Emits ``create``/``amend`` when the content changed.
        """
        if entry.code_path:
            entry.code_path = self._resolve_code_path(entry.code_path)
        prior = self._tools.get(entry.name)
        self._tools[entry.name] = entry
        self._dirty.add(entry.name)
        self._created.add(entry.name)
        # A real metadata change outranks a buffered counter mark, so this name
        # must survive discard_pending_usage.
        self._usage_dirty.discard(entry.name)
        self._deleted.discard(entry.name)
        self._save()
        logger.info(f"Registered tool: {entry.name} (source={entry.source})")
        if self._content(prior) != self._content(entry):
            self._events.emit(
                "tool", entry.name, "amend" if prior is not None else "create",
                reason=reason, provenance=entry.provenance,
            )

    async def apply_prepared_tool(self, prepared: PreparedTool):
        """Write validated code and registry metadata if the name is unchanged."""
        from ouroboros_mcp._engine.runtime.asset_writes import MutationResult

        async with self.write_lock:
            try:
                self._save()
                applied = None

                def apply_if_current(data):
                    nonlocal applied
                    rows = data.get("tools") or []
                    entries = {row["name"]: self._entry_from_record(row) for row in rows if isinstance(row, dict)}
                    if prepared.entry.name in (data.get("tombstones") or {}):
                        return data
                    if not prepared.target_revision.matches(self._content(entries.get(prepared.entry.name))):
                        return data
                    if prepared.source_name:
                        if (prepared.source_disposition != "preserve"
                                or prepared.source_revision is None
                                or not prepared.source_revision.matches(self._content(entries.get(prepared.source_name)))):
                            return data
                    code_path = self._tools_code_dir / f"{prepared.entry.name}.py"
                    code_path.write_text(prepared.code)
                    applied = prepared.entry.model_copy(update={"code_path": str(code_path)})
                    data["tools"] = [self._stored_record(row) for row in rows if row.get("name") != applied.name] + [self._stored_record(applied.model_dump(mode="json"))]
                    return data

                merge_write_json(self._registry_path, apply_if_current, default={})
                self.refresh_from_disk()
                if applied is None:
                    return MutationResult.skipped()
                self._tools[applied.name] = applied
                self._events.emit("tool", applied.name, "create", provenance=applied.provenance)
                return MutationResult.applied(applied)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning(f"ToolRegistry prepared tool apply failed: {exc}")
                return MutationResult.failed(exc)

    async def amend_description_async(self, name: str, description: str, expected_fingerprint: str):
        """Change only reviewed guidance if the persisted tool is still current."""
        from ouroboros_mcp._engine.runtime.asset_writes import MutationResult
        from ouroboros_mcp._engine.runtime.task_feedback import asset_content_fingerprint

        async with self.write_lock:
            try:
                self._save()
                applied = None

                def apply_if_current(data):
                    nonlocal applied
                    for row in data.get("tools", []):
                        if not isinstance(row, dict) or row.get("name") != name:
                            continue
                        if asset_content_fingerprint("tool", self._entry_from_record(row)) != expected_fingerprint:
                            return data
                        if row.get("source") != "synthesized" or row.get("provenance") == "base":
                            return data
                        row.update(description=description, updated_at=now_iso())
                        applied = self._entry_from_record(row)
                        row.update(self._stored_record(row))
                    return data

                merge_write_json(self._registry_path, apply_if_current, default={})
                self.refresh_from_disk()
                if applied is None:
                    return MutationResult.skipped()
                self._events.emit("tool", name, "amend", provenance=applied.provenance)
                return MutationResult.applied(applied)
            except Exception as exc:
                return MutationResult.failed(exc)

    def unregister(
        self, name: str, reason: str = "", evidence: Optional[dict] = None,
        cascade: Optional[list[dict]] = None,
    ) -> bool:
        """Remove a tool by name and tombstone it. Returns True if removed.

        Callers that must cascade to skills and memories go through
        ``ouroboros.evolution.asset_lifecycle.retire_tool`` instead.
        """
        if name in self._tools:
            entry = self._tools.pop(name)
            # Deletion must be EXPLICIT: the merge writer keeps anything it was
            # not told about, so "absent from memory" alone would never remove it.
            self._deleted.add(name)
            self._delete_reasons[name] = reason
            self._dirty.discard(name)
            self._created.discard(name)
            self._usage_dirty.discard(name)
            self._contrib_dirty.discard(name)
            self._save()
            self._events.emit(
                "tool", name, "retire", reason=reason,
                evidence=evidence or {
                    "usage": entry.usage_count, "success": entry.success_count,
                    "failure": entry.failure_count, "useful": entry.useful_count,
                    "harmful": entry.harmful_count, "injected": entry.injected_count,
                },
                cascade=cascade, provenance=entry.provenance,
            )
            return True
        return False

    def record_injection(self, names: list[str]) -> None:
        """Count one delivery of each named tool to a subtask (buffered)."""
        if self._usage_readonly:
            return
        for name in names or []:
            tool = self._tools.get(name)
            if tool is None:
                continue
            tool.injected_count += 1
            self._dirty.add(name)
            self._usage_dirty.add(name)
            self._pending_usage += 1
        if self._pending_usage >= _USAGE_FLUSH_THRESHOLD:
            self._save()

    def get(self, name: str) -> Optional[ToolEntry]:
        """Get a tool by exact name."""
        return self._tools.get(name)

    def list_all(self) -> list[ToolEntry]:
        """List all registered tools."""
        return list(self._tools.values())

    def record_usage(self, name: str, success: bool) -> None:
        """Record a tool usage outcome, flushing in batches.

        Counters are advisory retrieval statistics, so they are buffered rather
        than triggering a write per tool call (the previous behaviour rewrote the
        whole registry thousands of times per eval).
        """
        tool = self._tools.get(name)
        if tool:
            tool.usage_count += 1
            if success:
                tool.success_count += 1
            else:
                tool.failure_count += 1
            tool.updated_at = now_iso()
            if self._usage_readonly:
                # Must not mark dirty either: any LATER write (register /
                # unregister / flush) applies _dirty wholesale, which would
                # persist these counters after all.
                return
            self._dirty.add(name)
            self._usage_dirty.add(name)
            self._pending_usage += 1
            if self._pending_usage >= _USAGE_FLUSH_THRESHOLD:
                self._save()

    async def record_usage_async(self, name: str, success: bool) -> None:
        """Record one usage outcome under this registry's short write lock."""
        async with self.write_lock:
            self.record_usage(name, success)

    def record_contribution(
        self, name: str, contribution: str, frozen: bool = False
    ) -> None:
        """Accumulate the Judge's CONTRIBUTION attribution for one tool.

        Mirrors ``Memory.record_contribution``: only "useful"/"harmful" move a
        counter, "neutral"/unknown is a no-op. Persistence goes through the same
        batched path as ``record_usage``, but is NOT suppressed by
        ``_usage_readonly``: a marker is supervision evidence and a frozen run
        records it (``frozen=True`` additionally bumps the frozen_* mirror).
        """
        if contribution not in ("useful", "harmful"):
            return
        tool = self._tools.get(name)
        if tool is None:
            return
        if contribution == "useful":
            tool.useful_count += 1
            if frozen:
                tool.frozen_useful_count += 1
        else:
            tool.harmful_count += 1
            if frozen:
                tool.frozen_harmful_count += 1
        tool.updated_at = now_iso()
        self._dirty.add(name)
        self._contrib_dirty.add(name)
        self._pending_usage += 1
        if self._pending_usage >= _USAGE_FLUSH_THRESHOLD:
            self._save()

    async def record_contribution_async(
        self, name: str, contribution: str, frozen: bool = False,
        expected_fingerprint: str = "",
    ) -> None:
        """Record one contribution attribution under this registry's write lock."""
        async with self.write_lock:
            if expected_fingerprint:
                from ouroboros_mcp._engine.runtime.task_feedback import asset_content_fingerprint
                self._save()
                if contribution not in ("useful", "harmful"):
                    return

                def apply_if_current(data):
                    for row in data.get("tools", []):
                        if not isinstance(row, dict) or row.get("name") != name:
                            continue
                        try:
                            if asset_content_fingerprint("tool", self._entry_from_record(row)) != expected_fingerprint:
                                continue
                        except (OSError, ValueError, TypeError):
                            continue
                        key = "useful_count" if contribution == "useful" else "harmful_count"
                        row[key] = int(row.get(key, 0) or 0) + 1
                        if frozen:
                            row["frozen_" + key] = int(row.get("frozen_" + key, 0) or 0) + 1
                        row["updated_at"] = now_iso()
                        row.update(self._stored_record(row))
                    return data

                merge_write_json(self._registry_path, apply_if_current, default={})
                self.refresh_from_disk()
                return
            self.record_contribution(name, contribution, frozen=frozen)

    def get_openai_tools_schema(self, names: Optional[list[str]] = None) -> list[dict[str, Any]]:
        """Get tools in OpenAI function calling format for native tool_call API.

        Args:
            names: Optional all-list of tool names to include. When provided,
                only tools whose name is in `names` are emitted (used by the
                Manager's per-subtask tool curation). Unknown names are ignored.
                When None, all registered tools are emitted (default).
        """
        name_filter = set(names) if names is not None else None
        tools = []
        for tool in self._tools.values():
            if name_filter is not None and tool.name not in name_filter:
                continue
            parameters = self._build_parameters_schema(tool.input_schema)
            tools.append({
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": parameters,
                },
            })
        return tools

    @staticmethod
    def _build_parameters_schema(input_schema: dict[str, Any]) -> dict[str, Any]:
        """Build an OpenAI `parameters` JSON Schema from a tool's input_schema.

        Two input_schema conventions coexist and BOTH must be emitted correctly:
        - Full JSON Schema (synthesized/forged tools whose __TOOL_META__ nests
          {"type":"object","properties":{...},"required":[...]}): pass through.
        - Flat shorthand (builtins: {param_name: "type - description"}): convert
          each entry into a typed property; non-"optional" entries are required.
        """
        if not isinstance(input_schema, dict):
            return {"type": "object", "properties": {}, "required": []}
        # Already a full JSON Schema object -> pass through (normalize lightly).
        if input_schema.get("type") == "object" and "properties" in input_schema:
            props = input_schema.get("properties", {}) or {}
            required = input_schema.get("required", []) or []
            # Gemini 3.x rejects any array property missing an `items` schema
            # (400 "...properties[x].items: missing field"). Ensure every array
            # (at any nesting depth) declares items so a forged tool's loose
            # schema still validates.
            props = {k: ToolRegistry._ensure_array_items(v) for k, v in props.items()}
            return {"type": "object", "properties": props, "required": list(required)}
        # Flat shorthand -> derive typed properties.
        properties: dict[str, Any] = {}
        required: list[str] = []
        for param_name, param_desc in input_schema.items():
            desc_str = str(param_desc)
            low = desc_str.lower()
            if "bool" in low:
                param_type = "boolean"
            elif "int" in low:
                param_type = "integer"
            elif "list" in low:
                param_type = "array"
            elif "dict" in low:
                param_type = "object"
            else:
                param_type = "string"
            prop: dict[str, Any] = {"type": param_type, "description": desc_str}
            # Array params need an `items` schema for Gemini 3.x. The flat
            # shorthand carries no element type, so default to string items
            # (the builtin array params — view_images `paths`, etc. — are all
            # lists of strings).
            if param_type == "array":
                prop["items"] = {"type": "string"}
            properties[param_name] = prop
            if "optional" not in low:
                required.append(param_name)
        return {"type": "object", "properties": properties, "required": required}

    #: The only type names the Gemini function-calling schema accepts. A forged
    #: tool writes its own schema, so anything outside this set has to be mapped
    #: before it reaches the API.
    _JSON_SCHEMA_TYPES = frozenset(
        {"string", "number", "integer", "boolean", "array", "object", "null"}
    )
    #: Python/loose spellings a synthesized tool plausibly emits -> JSON Schema.
    _TYPE_ALIASES = {
        "str": "string", "int": "integer", "float": "number", "bool": "boolean",
        "list": "array", "dict": "object", "none": "null", "text": "string",
    }

    @staticmethod
    def _ensure_array_items(schema: Any) -> Any:
        """Recursively normalize a forged tool's schema into one Gemini accepts.

        Two fixes, both from real 400s on this API:

        * every ``type: array`` node must carry an ``items`` schema, else
          "...properties[x].items: missing field";
        * every ``type`` must be a JSON Schema type name. A synthesized tool wrote
          ``"type": "any"`` for a spreadsheet cell value and Gemini answered
          ``400 Invalid value at 'tools[0].function_declarations[1].parameters
          .properties[3].value.items.properties[1].value.type'``. That 400 is
          terminal and not retriable, so it killed 4 tasks of the 87-task skills
          run outright -- and it recurs on every call that offers the tool, i.e.
          one bad forged schema poisons every task that curates it in.

        A third fix, same family: ``type`` may be a LIST. JSON Schema allows a
        union (``"type": ["integer", "string", "null"]``) and a synthesized tool
        duly wrote one, but Gemini's schema is a protobuf where ``type`` is a
        single enum, so it answered ``400 Invalid JSON payload received. Unknown
        name "type" at 'tools[0].function_declarations[2].parameters.properties[0]
        .value.items': Proto field is not repeating, cannot start list``. Measured:
        2 of 49 registered tools carried a union
        (``optimize_schedule_local_search``, ``iterative_wadati_dbscan_association``)
        and, because the rejection is terminal and recurs on every call that offers
        the tool, one such schema kills every task that curates it in.

        The union collapses to its first NON-null member ("null" in a union means
        optional, which JSON Schema expresses through ``required`` anyway, so
        picking it would throw the real type away).

        An unmappable type degrades to ``string`` rather than being dropped: the
        parameter stays visible to the model (losing it silently would change the
        tool's contract), and a string is the one type any JSON value can carry.
        """
        if not isinstance(schema, dict):
            return schema
        out = dict(schema)
        declared = out.get("type")
        # Union type -> a single type name. Done BEFORE the string check so the
        # collapsed value still gets alias-mapped and validated below.
        if isinstance(declared, list):
            candidates = [
                str(t) for t in declared
                if isinstance(t, str) and t.lower() not in ("null", "none")
            ]
            declared = candidates[0] if candidates else "string"
            out["type"] = declared
        if isinstance(declared, str) and declared not in ToolRegistry._JSON_SCHEMA_TYPES:
            out["type"] = ToolRegistry._TYPE_ALIASES.get(declared.lower(), "string")
        if out.get("type") == "array" and "items" not in out:
            out["items"] = {"type": "string"}
        # Recurse into nested schema-bearing keys.
        if isinstance(out.get("items"), dict):
            out["items"] = ToolRegistry._ensure_array_items(out["items"])
        if isinstance(out.get("properties"), dict):
            out["properties"] = {
                k: ToolRegistry._ensure_array_items(v)
                for k, v in out["properties"].items()
            }
        return out

    def register_builtins(self) -> None:
        """Register the builtin tools so they appear in OpenAI tools schema.

        Builtins are seed (provenance=base) capabilities: they are human-provided
        and present from cold start. Their *specs* are mirrored in
        base_SOP/tools/*.py (native=True) for a single browsable source of truth,
        but the authoritative registration stays here so the engine always has
        its native tools even if base_SOP is absent. SeedRegistrar's load of the
        same native specs is an idempotent overwrite.
        """
        builtins = [
            ToolEntry(
                id="builtin_python_executor",
                name="python_executor",
                description="Execute Python code in a sandboxed environment. Use for computation, data processing, file manipulation, or installing packages via subprocess.",
                source=ToolSource.BUILTIN,
                provenance="base",
                input_schema={"code": "str - Python code to execute"},
                tags=["base", "builtin"],
            ),
            ToolEntry(
                id="builtin_web_search",
                name="web_search",
                description="Search the web for information. Returns top results with titles, snippets, and URLs.",
                source=ToolSource.BUILTIN,
                provenance="base",
                input_schema={"query": "str - Search query"},
                tags=["base", "builtin"],
            ),
            ToolEntry(
                id="builtin_web_fetch",
                name="web_fetch",
                description="Fetch the content of a web page by URL. Returns the page text (truncated to a configured length).",
                source=ToolSource.BUILTIN,
                provenance="base",
                input_schema={"url": "str - URL to fetch"},
                tags=["base", "builtin"],
            ),
            ToolEntry(
                id="builtin_pip_install",
                name="pip_install",
                description="Install a Python package using pip. Use when you need a library that isn't available.",
                source=ToolSource.BUILTIN,
                provenance="base",
                input_schema={"package": "str - Package name (e.g. 'requests', 'pandas')"},
                tags=["base", "builtin"],
            ),
            ToolEntry(
                id="builtin_file_read",
                name="file_read",
                description="Read the contents of a file at the given path.",
                source=ToolSource.BUILTIN,
                provenance="base",
                input_schema={"path": "str - Absolute file path to read"},
                tags=["base", "builtin"],
            ),
            ToolEntry(
                id="builtin_file_write",
                name="file_write",
                description=(
                    "Write content to a file inside your working directory. Creates "
                    "parent directories if needed. Writes are confined to your working "
                    "area; to change files inside a task environment, use that "
                    "environment's own shell tool instead."
                ),
                source=ToolSource.BUILTIN,
                provenance="base",
                input_schema={
                    "path": (
                        "str - Path to write. Prefer a RELATIVE path (resolved against "
                        "your working directory). An absolute path is only accepted if "
                        "it is inside your working area or /tmp."
                    ),
                    "content": "str - Content to write",
                },
                tags=["base", "builtin"],
            ),
            ToolEntry(
                id="builtin_view_images",
                name="view_images",
                description="LOOK at one or more local images with your own vision. Pass a list of image file paths; they are stitched into a single sheet and shown to you directly on the next turn, so you can read any text in them and see what they depict. Use this instead of running a local captioning/OCR model when you need to understand what an image shows.",
                source=ToolSource.BUILTIN,
                provenance="base",
                input_schema={"paths": "list - Image file paths to view (local paths)"},
                tags=["base", "builtin", "vision"],
            ),
            ToolEntry(
                id="builtin_search_memory",
                name="search_memory",
                description="Search your own accumulated lessons from past runs (memory). Provide a 'query' describing what you need help with (e.g. a goal, a situation, or an error you hit) and optionally a list of 'keywords' naming the key concepts/entities/terms. Returns the most relevant past lessons. Use this when you hit a problem, are unsure how to proceed, or want to check whether past experience already covers the situation.",
                source=ToolSource.BUILTIN,
                provenance="base",
                input_schema={
                    "query": "str - What you need help with (goal, situation, or error text)",
                    "keywords": "list - Optional key terms/concepts to match exactly",
                },
                tags=["base", "builtin", "memory"],
            ),
        ]
        for entry in builtins:
            if entry.name not in self._tools and entry.name not in self._tombstones:
                self._tools[entry.name] = entry
                self._dirty.add(entry.name)
                self._created.add(entry.name)
                self._deleted.discard(entry.name)
        self._save()
        logger.info(f"Registered {len(builtins)} builtin tools")

    def get_code_dir(self) -> Path:
        """Get the directory where synthesized tool code is stored."""
        return self._tools_code_dir

    def stats(self) -> dict[str, Any]:
        """Get registry statistics."""
        tools = self.list_all()
        return {
            "total": len(tools),
            "builtin": len([t for t in tools if t.source == ToolSource.BUILTIN]),
            "user": len([t for t in tools if t.source == ToolSource.USER]),
            "synthesized": len([t for t in tools if t.source == ToolSource.SYNTHESIZED]),
            "total_usage": sum(t.usage_count for t in tools),
        }

    def export_snapshot(self) -> list[dict[str, Any]]:
        """Export all tools as dicts for state snapshot."""
        return [
            {
                "id": t.id,
                "name": t.name,
                "description": t.description,
                "source": t.source,
                "provenance": getattr(t, "provenance", "evolved"),
                "code_path": t.code_path,
                "usage_count": t.usage_count,
                "injected_count": t.injected_count,
                "run_via": t.run_via,
                # Unified score field across all asset snapshots (memory/skill/
                # tool all expose `score` to the dashboard). For tools this is
                # the success rate; `success_rate` is kept as an alias for any
                # external reader.
                "score": t.success_rate,
                "success_rate": t.success_rate,
                # Judge usefulness attribution, distinct from success_rate (which
                # only reflects whether calls raised).
                "useful_count": t.useful_count,
                "harmful_count": t.harmful_count,
                "frozen_useful_count": t.frozen_useful_count,
                "frozen_harmful_count": t.frozen_harmful_count,
                "tags": t.tags,
                "created_at": t.created_at,
            }
            for t in self._tools.values()
        ]
