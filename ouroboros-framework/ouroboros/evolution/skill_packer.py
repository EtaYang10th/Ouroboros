"""Skill store: long-lived playbooks for a class of tasks.

Skills are distilled by the Manager from whole successful task trajectories
(see Manager.distill_task_skill). This module only stores, retrieves, counts and
retires them.

Layout::

  skills/<skill_name>/
    meta.json
    instructions.md
    tools.json (tool names the skill relies on)
  skills/tombstones.json   names deliberately removed, with reasons

Several processes share one directory (one per family in a SkillFlow sweep), so
every write re-reads the skill from disk under a cross-process lock: a process
holding a stale copy can neither resurrect a removed skill nor overwrite another
process's amend.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import random
import shutil
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

from ouroboros.core.clock import now_iso
from ouroboros.core.embeddings import EmbeddingClient, cosine_similarity
from ouroboros.core.llm import LLMClient
from ouroboros.core.store_file import (
    atomic_write_json,
    atomic_write_text,
    cross_process_lock,
    read_json,
)
from ouroboros.evolution.asset_events import log_for

logger = logging.getLogger(__name__)

_CONTENT_KEYS = ("name", "description", "tools", "instructions", "abstract", "provenance")


def _content_view(entry: Optional["SkillEntry"]) -> Any:
    """The fields an amend/create races on; counters are deliberately excluded."""
    if entry is None:
        return None
    data = entry.to_dict()
    return {k: data.get(k) for k in _CONTENT_KEYS}


@dataclass(frozen=True)
class PreparedSkillCreate:
    """A distilled skill awaiting one short write.

    ``target_revision`` fingerprints whatever currently holds ``entry.name``
    (None when the name is free), so a concurrent writer makes the apply skip.
    """

    entry: "SkillEntry"
    target_revision: Any


@dataclass(frozen=True)
class PreparedSkillAmend:
    """An embedded amend guarded by source and carrier revisions."""

    source_name: str
    entry: "SkillEntry"
    source_revision: Any
    carrier_revision: Any = None


def _unwrap_paragraphs(md: str) -> str:
    """Collapse *intra-paragraph* hard line breaks into spaces, leaving
    paragraph/list/heading/code-fence structure intact.

    Skill instructions arrive hand- or LLM-authored with ~90-char hard wraps,
    which render as stray mid-sentence breaks. This normalizes them at the
    single write boundary (SkillEntry construction) so the .md file, meta.json
    and the in-memory entry all agree.

    It is NOT "strip all newlines": blank lines (paragraph separators),
    headings, list items, blockquotes, tables and fenced code blocks keep their
    own lines — only continuation lines *within* one paragraph are joined.
    """
    if not md or "\n" not in md:
        return md
    import re

    def is_block_start(s: str) -> bool:
        s = s.lstrip()
        if not s:
            return False
        if s.startswith(("#", ">", "|", "<title>", "```")):
            return True
        if s == "---":
            return True
        if re.match(r"(-|\*|\+)\s", s):
            return True
        if re.match(r"\d+\.\s", s):
            return True
        return False

    out: list[str] = []
    buf: Optional[str] = None
    in_code = False

    def flush() -> None:
        nonlocal buf
        if buf is not None:
            out.append(buf)
            buf = None

    for raw in md.split("\n"):
        if raw.lstrip().startswith("```"):
            flush()
            in_code = not in_code
            out.append(raw)
            continue
        if in_code:
            out.append(raw)
            continue
        line = raw.rstrip()
        if line.strip() == "":
            flush()
            out.append("")
            continue
        if is_block_start(line):
            flush()
            buf = line
        elif buf is None:
            buf = line
        else:
            buf = buf.rstrip() + " " + line.strip()
    flush()
    return "\n".join(out)


class SkillEntry:
    """One playbook: when to use it, the steps, and how it fails."""

    def __init__(
        self,
        id: str,
        name: str,
        description: str,
        tools: list[str],
        instructions: str = "",
        created_at: str = "",
        usage_count: int = 0,
        provenance: str = "evolved",
        abstract: str = "",
        abstract_embedding: Optional[list[float]] = None,
        useful_count: int = 0,
        harmful_count: int = 0,
        frozen_useful_count: int = 0,
        frozen_harmful_count: int = 0,
        recent_harm_notes: Optional[list[str]] = None,
        retrieved_count: int = 0,
        source_task_ids: Optional[list[str]] = None,
        updated_at: str = "",
        **_ignored: Any,
    ):
        self.id = id
        self.name = name
        self.description = description
        self.tools = list(tools or [])
        # Normalize intra-paragraph hard wraps at the single construction
        # boundary, so the .md file, meta.json and in-memory copy all agree and
        # never carry stray mid-sentence line breaks. Paragraph/list/code
        # structure is preserved (see _unwrap_paragraphs).
        self.instructions = _unwrap_paragraphs(instructions)
        self.created_at = created_at or now_iso()
        self.updated_at = updated_at or self.created_at
        # Times injected into a subtask prompt.
        self.usage_count = usage_count
        # Times it entered a candidate pool (whether or not curation picked it).
        self.retrieved_count = retrieved_count
        # base = pre-registered seed skill (from base_SOP/), evolved = distilled
        # at runtime from successful task trajectories.
        self.provenance = provenance
        # One-sentence summary used as the retrieval corpus and shown to the
        # curator; abstract_embedding caches its vector.
        self.abstract = abstract
        self.abstract_embedding = abstract_embedding
        # Judge CONTRIBUTION attribution, mirroring Memory / ToolEntry.
        self.useful_count = useful_count
        self.harmful_count = harmful_count
        self.frozen_useful_count = frozen_useful_count
        self.frozen_harmful_count = frozen_harmful_count
        # Ring buffer of the Judge's harm evidence, so a later sweep knows WHERE
        # the playbook misfired instead of only that it did. Capped.
        self.recent_harm_notes = list(recent_harm_notes or [])
        # Tasks whose trajectories this skill was distilled or merged from.
        self.source_task_ids = list(source_task_ids or [])

    def record_contribution(
        self, contribution: str, note: str = "", frozen: bool = False
    ) -> None:
        """Accumulate one Judge attribution. "neutral"/unknown is a no-op."""
        if contribution == "useful":
            self.useful_count += 1
            if frozen:
                self.frozen_useful_count += 1
        elif contribution == "harmful":
            self.harmful_count += 1
            if frozen:
                self.frozen_harmful_count += 1
            note = (note or "").strip()
            if note:
                self.recent_harm_notes.append(note)
                if len(self.recent_harm_notes) > 3:
                    self.recent_harm_notes = self.recent_harm_notes[-3:]

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "description": self.description,
            "tools": self.tools,
            "instructions": self.instructions,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "usage_count": self.usage_count,
            "retrieved_count": self.retrieved_count,
            "provenance": self.provenance,
            "abstract": self.abstract,
            "abstract_embedding": self.abstract_embedding,
            "useful_count": self.useful_count,
            "harmful_count": self.harmful_count,
            "frozen_useful_count": self.frozen_useful_count,
            "frozen_harmful_count": self.frozen_harmful_count,
            "recent_harm_notes": self.recent_harm_notes,
            "source_task_ids": self.source_task_ids,
        }


class SkillPacker:
    """The skill store (name kept for its many callers)."""

    def __init__(
        self,
        data_dir: Optional[str] = None,
        llm_client: Optional[LLMClient] = None,
        embedding_client: Optional[EmbeddingClient] = None,
        **_legacy: Any,
    ):
        self._data_dir = Path(data_dir or ".sea/skills")
        self._data_dir.mkdir(parents=True, exist_ok=True)
        self._llm = llm_client or LLMClient()
        # Shared embedding client (pass the same instance used by MemoryVault to
        # avoid loading the sentence-transformers model twice). Lazy default.
        self._embedding = embedding_client
        self._skills: dict[str, SkillEntry] = {}
        self._mtimes: dict[str, float] = {}
        self._tombstones_path = self._data_dir / "tombstones.json"
        self._write_lock = asyncio.Lock()
        self._readonly = False
        self._events = log_for(self._data_dir.parent)
        self._load()

    @property
    def embedding_client(self):
        """The shared embedding client, or None if not yet resolved (public seam).

        SkillPacker resolves its client lazily (see ``_embed_text``), so this may
        be None until the first embed. Callers wiring a single shared client read
        this instead of probing the private ``_embedding`` attribute.
        """
        return self._embedding

    @property
    def write_lock(self) -> asyncio.Lock:
        """Return this packer's unique, lazily-created shared write lock."""
        from ouroboros.runtime.asset_writes import store_write_lock

        return store_write_lock(self)

    @property
    def events(self):
        return self._events

    def set_readonly(self, enabled: bool) -> None:
        """Frozen/held-out runs: retrieval works, nothing is written."""
        self._readonly = bool(enabled)

    # ------------------------------------------------------------------
    # Disk state
    # ------------------------------------------------------------------
    def _meta_path(self, name: str) -> Path:
        return self._data_dir / name / "meta.json"

    def _read_entry(self, name: str) -> Optional[SkillEntry]:
        meta = read_json(self._meta_path(name), default=None)
        if not isinstance(meta, dict) or "name" not in meta:
            return None
        try:
            return SkillEntry(**meta)
        except Exception:  # noqa: BLE001 - one bad file must not kill the pool
            return None

    def _mtime(self, name: str) -> float:
        try:
            return self._meta_path(name).stat().st_mtime
        except OSError:
            return 0.0

    def _load(self) -> None:
        for skill_dir in self._data_dir.iterdir():
            if not skill_dir.is_dir():
                continue
            entry = self._read_entry(skill_dir.name)
            if entry is not None:
                self._skills[entry.name] = entry
                self._mtimes[entry.name] = self._mtime(entry.name)

    def refresh_from_disk(self) -> int:
        """Adopt skills added, changed or removed by other processes."""
        changed = 0
        try:
            names = {p.name for p in self._data_dir.iterdir() if (p / "meta.json").exists()}
        except OSError:
            return 0
        for name in list(self._skills):
            if name not in names:
                del self._skills[name]
                self._mtimes.pop(name, None)
                changed += 1
        for name in names:
            mtime = self._mtime(name)
            if name in self._skills and self._mtimes.get(name) == mtime:
                continue
            entry = self._read_entry(name)
            if entry is None:
                continue
            self._skills[name] = entry
            self._mtimes[name] = mtime
            changed += 1
        return changed

    def tombstones(self) -> dict[str, Any]:
        data = read_json(self._tombstones_path, default={})
        return data if isinstance(data, dict) else {}

    def is_tombstoned(self, name: str) -> bool:
        return name in self.tombstones()

    def _set_tombstone(self, name: str, reason: str) -> None:
        data = self.tombstones()
        data[name] = {"at": now_iso(), "reason": reason}
        atomic_write_json(self._tombstones_path, data)

    def _clear_tombstone(self, name: str) -> None:
        data = self.tombstones()
        if data.pop(name, None) is not None:
            atomic_write_json(self._tombstones_path, data)

    def _persist_complete_skill(self, entry: SkillEntry) -> None:
        """Persist all files forming one skill (caller holds the disk lock)."""
        skill_dir = self._data_dir / entry.name
        skill_dir.mkdir(parents=True, exist_ok=True)
        atomic_write_json(skill_dir / "meta.json", entry.to_dict())
        atomic_write_text(skill_dir / "instructions.md", entry.instructions)
        atomic_write_json(skill_dir / "tools.json", list(entry.tools))
        self._mtimes[entry.name] = self._mtime(entry.name)

    def _update(
        self, name: str, mutate: Callable[[SkillEntry], None], content: bool = False,
        allow_readonly: bool = False,
    ) -> Optional[SkillEntry]:
        """Re-read ``name`` from disk, mutate it, write it back.

        Returns None (and forgets the local copy) when another process removed
        the skill: a counter update must never recreate it. ``allow_readonly``
        lets a frozen run's contribution marker through a read-only packer.
        """
        if self._readonly and not allow_readonly:
            return self._skills.get(name)
        with cross_process_lock(self._tombstones_path):
            fresh = self._read_entry(name)
            if fresh is None:
                self._skills.pop(name, None)
                self._mtimes.pop(name, None)
                return None
            mutate(fresh)
            skill_dir = self._data_dir / name
            atomic_write_json(skill_dir / "meta.json", fresh.to_dict())
            if content:
                atomic_write_text(skill_dir / "instructions.md", fresh.instructions)
                atomic_write_json(skill_dir / "tools.json", list(fresh.tools))
            self._skills[name] = fresh
            self._mtimes[name] = self._mtime(name)
            return fresh

    # ------------------------------------------------------------------
    # Embeddings
    # ------------------------------------------------------------------
    async def _embed_text(self, text: str) -> Optional[list[float]]:
        """Embed a piece of text; lazily create a default client. None on failure."""
        if not (text or "").strip():
            return None
        if self._embedding is None:
            self._embedding = EmbeddingClient()
        try:
            return await self._embedding.embed_single(text)
        except Exception as e:  # embedding must never break retrieval
            logger.warning(f"SkillPacker embedding failed: {e}")
            return None

    async def _ensure_embedding(self, skill: SkillEntry) -> Optional[list[float]]:
        """Return a skill's abstract embedding, computing+backfilling it lazily."""
        if skill.abstract_embedding:
            return skill.abstract_embedding
        corpus = skill.abstract or f"{skill.name.replace('_', ' ')} {' '.join(skill.tools)}"
        vec = await self._embed_text(corpus)
        if vec is not None:
            skill.abstract_embedding = vec

            def _set(entry: SkillEntry) -> None:
                entry.abstract_embedding = vec

            self._update(skill.name, _set)
        return vec

    @staticmethod
    def _entry_snapshot(entry: Optional[SkillEntry]) -> Any:
        return _content_view(entry)

    # ------------------------------------------------------------------
    # Create (distilled skills)
    # ------------------------------------------------------------------
    async def prepare_create(self, entry: SkillEntry) -> PreparedSkillCreate:
        """Embed a new skill; no state changes."""
        from ouroboros.runtime.asset_writes import PreparedRevision

        if entry.abstract_embedding is None:
            entry.abstract_embedding = await self._embed_text(entry.abstract)
        return PreparedSkillCreate(
            entry=entry,
            target_revision=PreparedRevision.capture(
                _content_view(self._read_entry(entry.name))
            ),
        )

    async def apply_prepared_create(self, prepared: PreparedSkillCreate, reason: str = ""):
        """Write a prepared skill if nothing else claimed its name meanwhile."""
        from ouroboros.runtime.asset_writes import MutationResult

        if self._readonly:
            return MutationResult.skipped()
        async with self.write_lock:
            try:
                with cross_process_lock(self._tombstones_path):
                    current = self._read_entry(prepared.entry.name)
                    if not prepared.target_revision.matches(_content_view(current)):
                        return MutationResult.skipped()
                    self._persist_complete_skill(prepared.entry)
                    self._clear_tombstone(prepared.entry.name)
                self._skills[prepared.entry.name] = prepared.entry
                self._events.emit(
                    "skill", prepared.entry.name, "create", reason=reason,
                    evidence={"tools": prepared.entry.tools,
                              "source_task_ids": prepared.entry.source_task_ids},
                )
                return MutationResult.applied(prepared.entry)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning(f"SkillPacker create failed: {exc}")
                return MutationResult.failed(exc)

    def free_name(self, base: str) -> str:
        """``base`` or ``base_2``, ``base_3``... whichever no skill uses or used.

        Retired names are skipped too: a new playbook must not inherit the
        retired one's history in the event log.
        """
        name, n = base, 2
        retired = self.tombstones()
        while name in self._skills or name in retired or self._meta_path(name).exists():
            name = f"{base}_{n}"
            n += 1
        return name

    def get_skill(self, name: str) -> Optional[SkillEntry]:
        """Get a skill by name."""
        return self._skills.get(name)

    # ------------------------------------------------------------------
    # Counters
    # ------------------------------------------------------------------
    @staticmethod
    def _carry_contribution(prior) -> dict[str, Any]:
        """Attribution counters to carry onto a rewritten entry.

        An amend edits the text; it does not reset the track record. Dropping
        these would let a harmful playbook launder its history on every rewrite.
        """
        if prior is None:
            return {}
        return {
            "useful_count": int(getattr(prior, "useful_count", 0) or 0),
            "harmful_count": int(getattr(prior, "harmful_count", 0) or 0),
            "frozen_useful_count": int(getattr(prior, "frozen_useful_count", 0) or 0),
            "frozen_harmful_count": int(getattr(prior, "frozen_harmful_count", 0) or 0),
            "recent_harm_notes": list(getattr(prior, "recent_harm_notes", []) or []),
            "retrieved_count": int(getattr(prior, "retrieved_count", 0) or 0),
            "source_task_ids": list(getattr(prior, "source_task_ids", []) or []),
        }

    def record_contribution(
        self, name: str, contribution: str, note: str = "", frozen: bool = False,
        expected_fingerprint: str = "",
    ) -> None:
        """Accumulate the Judge's attribution for one injected skill. Never raises."""
        if contribution not in ("useful", "harmful"):
            return
        def update(entry):
            if expected_fingerprint:
                from ouroboros.runtime.task_feedback import asset_content_fingerprint
                if asset_content_fingerprint("skill", entry) != expected_fingerprint:
                    return
            entry.record_contribution(contribution, note, frozen=frozen)
        try:
            self._update(name, update, allow_readonly=frozen)
        except Exception as e:  # noqa: BLE001
            logger.warning(f"SkillPacker: contribution for '{name}' failed: {e}")

    async def record_contribution_async(
        self, name: str, contribution: str, note: str = "", frozen: bool = False,
        expected_fingerprint: str = "",
    ) -> None:
        """Record one attribution under this packer's write lock."""
        async with self._write_lock:
            self.record_contribution(name, contribution, note, frozen=frozen,
                                     expected_fingerprint=expected_fingerprint)

    def reset_harm_evidence(self, name: str) -> bool:
        """Clear the harm counters/notes once a sweep has acted on them.

        The counters are evidence about a specific WORDING; after governance
        rewrites it they no longer describe the text. ``useful_count`` is kept.
        """
        def _reset(entry: SkillEntry) -> None:
            entry.harmful_count = 0
            entry.frozen_harmful_count = 0
            entry.recent_harm_notes = []

        try:
            return self._update(name, _reset) is not None
        except Exception as e:  # noqa: BLE001
            logger.warning(f"SkillPacker: harm reset for '{name}' failed: {e}")
            return False

    def record_skill_usage(self, names: list[str]) -> None:
        """Count one injection of each named skill. Never raises."""
        for name in names or []:
            try:
                self._update(name, lambda e: setattr(e, "usage_count", int(e.usage_count or 0) + 1))
            except Exception as e:  # noqa: BLE001
                logger.warning(f"SkillPacker: usage count for '{name}' failed: {e}")

    def record_retrievals(self, names: list[str]) -> None:
        """Count one candidate-pool appearance of each named skill. Never raises."""
        for name in names or []:
            try:
                self._update(
                    name, lambda e: setattr(e, "retrieved_count", int(e.retrieved_count or 0) + 1)
                )
            except Exception as e:  # noqa: BLE001
                logger.warning(f"SkillPacker: retrieval count for '{name}' failed: {e}")

    # ------------------------------------------------------------------
    # Seeds and amends
    # ------------------------------------------------------------------
    def register_seed(
        self,
        name: str,
        tools: list[str],
        instructions: str,
        description: str = "",
        skill_id: str = "",
        abstract: str = "",
    ) -> SkillEntry:
        """Pre-register a human-provided seed skill (provenance=base).

        Re-registering an existing seed keeps its counters. Its embedding is
        computed lazily on first search.
        """
        if not (abstract or "").strip():
            abstract = next(
                (ln.strip() for ln in (instructions or "").splitlines() if ln.strip()),
                "",
            )
        prior = self._read_entry(name)
        entry = SkillEntry(
            id=skill_id or (prior.id if prior else str(uuid.uuid4())[:8]),
            name=name,
            description=description or f"Seed skill: {', '.join(tools)}",
            tools=list(tools),
            instructions=instructions,
            provenance="base",
            abstract=abstract,
            usage_count=prior.usage_count if prior else 0,
            **self._carry_contribution(prior),
        )
        with cross_process_lock(self._tombstones_path):
            self._persist_complete_skill(entry)
        self._skills[name] = entry
        if _content_view(prior) != _content_view(entry):
            self._events.emit("skill", name, "amend" if prior else "create",
                              reason="seed registration", provenance="base")
        logger.info(f"Registered seed skill: {name} (tools: {sorted(tools)})")
        return entry

    async def prepare_amend(
        self, name: str, instructions: str, abstract: str = "",
        expected_fingerprint: str = "",
    ) -> Optional[PreparedSkillAmend]:
        """Prepare an embedded amend without changing registry state or files.

        Evolved skills are overwritten in place. Base skills remain immutable
        and produce (or update) one evolved ``{name}_amended`` carrier.
        """
        from ouroboros.runtime.asset_writes import PreparedRevision

        existing = self._skills.get(name)
        if existing is None:
            return None
        if expected_fingerprint:
            from ouroboros.runtime.task_feedback import asset_content_fingerprint
            if asset_content_fingerprint("skill", existing) != expected_fingerprint:
                return None
        instructions = (instructions or "").strip()
        if not instructions:
            return None
        if not (abstract or "").strip():
            abstract = (existing.abstract or "").strip() or next(
                (ln.strip() for ln in instructions.splitlines() if ln.strip()), ""
            )
        abstract_embedding = await self._embed_text(abstract)
        is_base = getattr(existing, "provenance", "evolved") == "base"
        prior = None
        if is_base:
            target_name = f"{name}_amended"
            prior = self._skills.get(target_name)
            entry = SkillEntry(
                id=prior.id if prior is not None else str(uuid.uuid4())[:8],
                name=target_name,
                description=existing.description,
                tools=list(existing.tools),
                instructions=instructions,
                provenance="evolved",
                abstract=abstract,
                abstract_embedding=abstract_embedding,
                usage_count=prior.usage_count if prior is not None else 0,
                **self._carry_contribution(prior),
            )
        else:
            entry = SkillEntry(
                id=existing.id,
                name=name,
                description=existing.description,
                tools=list(existing.tools),
                instructions=instructions,
                provenance="evolved",
                abstract=abstract,
                abstract_embedding=abstract_embedding,
                usage_count=existing.usage_count,
                created_at=existing.created_at,
                **self._carry_contribution(existing),
            )
        return PreparedSkillAmend(
            source_name=name,
            entry=entry,
            source_revision=PreparedRevision.capture(_content_view(existing)),
            carrier_revision=(
                PreparedRevision.capture(_content_view(prior)) if is_base else None
            ),
        )

    async def apply_prepared_amend(self, prepared: PreparedSkillAmend, reason: str = ""):
        """Apply an amend if its source/base carrier still matches prepare."""
        async with self.write_lock:
            return self._apply_prepared_amend_unlocked(prepared, reason=reason)

    def _apply_prepared_amend_unlocked(self, prepared: PreparedSkillAmend, reason: str = ""):
        """Apply an amend while a coordinator already holds ``write_lock``.

        Counters are taken from disk at apply time, so increments recorded by
        other processes since prepare are kept.
        """
        from ouroboros.runtime.asset_writes import MutationResult

        if self._readonly:
            return MutationResult.skipped()
        try:
            with cross_process_lock(self._tombstones_path):
                source = self._read_entry(prepared.source_name)
                if source is None or not prepared.source_revision.matches(_content_view(source)):
                    return MutationResult.skipped()
                target_disk = self._read_entry(prepared.entry.name)
                if prepared.carrier_revision is not None:
                    if not prepared.carrier_revision.matches(_content_view(target_disk)):
                        return MutationResult.skipped()
                entry = prepared.entry
                if target_disk is not None:
                    sources = list(entry.source_task_ids)
                    for key, value in self._carry_contribution(target_disk).items():
                        setattr(entry, key, value)
                    entry.source_task_ids = list(dict.fromkeys(entry.source_task_ids + sources))
                    entry.usage_count = target_disk.usage_count
                entry.updated_at = now_iso()
                self._persist_complete_skill(entry)
            self._skills[entry.name] = entry
            self._events.emit(
                "skill", entry.name,
                "amend" if target_disk is not None else "create",
                reason=reason or "amend", source=prepared.source_name,
            )
            return MutationResult.applied(entry)
        except Exception as exc:
            logger.warning(f"SkillPacker prepared amend failed: {exc}")
            return MutationResult.failed(exc)

    async def amend(
        self, name: str, instructions: str, abstract: str = "", reason: str = ""
    ) -> Optional[SkillEntry]:
        """Prepare-and-apply amend wrapper."""
        prepared = await self.prepare_amend(name, instructions, abstract)
        if prepared is None:
            return None
        result = await self.apply_prepared_amend(prepared, reason=reason)
        return result.value

    def unregister(
        self, name: str, reason: str = "", evidence: Optional[dict] = None,
        cascade: Optional[list[dict]] = None,
    ) -> bool:
        """Remove a skill and tombstone its name. Returns True if removed.

        Callers that must cascade (memories promoted into it) go through
        ``ouroboros.evolution.asset_lifecycle.retire_skill``.
        """
        entry = self._skills.pop(name, None)
        self._mtimes.pop(name, None)
        if self._readonly:
            return False
        skill_dir = self._data_dir / name
        with cross_process_lock(self._tombstones_path):
            if entry is None:
                entry = self._read_entry(name)
            if entry is None:
                return False
            if skill_dir.exists():
                try:
                    shutil.rmtree(skill_dir)
                except OSError as e:
                    logger.warning(f"Failed to remove skill dir {skill_dir}: {e}")
            self._set_tombstone(name, reason)
        self._events.emit(
            "skill", name, "retire", reason=reason,
            evidence=evidence or {
                "usage": entry.usage_count, "retrieved": entry.retrieved_count,
                "useful": entry.useful_count, "harmful": entry.harmful_count,
            },
            cascade=cascade, provenance=entry.provenance,
        )
        logger.info(f"Unregistered skill: {name}")
        return True

    def skills_referencing_tool(self, tool_name: str) -> list[SkillEntry]:
        """Return all skills whose tool list includes the given tool."""
        return [s for s in self._skills.values() if tool_name in s.tools]

    def list_skills(self) -> list[SkillEntry]:
        """List all registered skills."""
        return list(self._skills.values())

    # ------------------------------------------------------------------
    # Retrieval
    # ------------------------------------------------------------------
    def search_token_overlap(self, query: str, top_k: int) -> list[SkillEntry]:
        """Rank skills by token overlap against name+tools+abstract+instructions.

        Dependency-free fallback used when embeddings are unavailable. Returns
        only positively-scoring skills, ranked, capped at top_k.
        """
        all_skills = self.list_skills()
        if not all_skills:
            return []
        query_tokens = set((query or "").lower().split())
        if not query_tokens:
            return []
        scored = []
        for skill in all_skills:
            haystack = " ".join([
                skill.name.replace("_", " "),
                " ".join(getattr(skill, "tools", [])),
                getattr(skill, "abstract", "") or "",
                getattr(skill, "instructions", "") or "",
            ]).lower()
            overlap = len(query_tokens & set(haystack.split()))
            if overlap > 0:
                scored.append((overlap, skill))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [s for _, s in scored[:top_k]]

    @staticmethod
    def _quality_rank(
        scored: list[tuple[float, SkillEntry]], k: int, temperature: float
    ) -> list[SkillEntry]:
        """Gumbel-top-k over cosine plus a Beta(1+useful, 1+harmful) draw.

        temperature <= 0 is plain cosine top-k. The quality draw lets a proven
        playbook beat a slightly closer one and lets a repeatedly harmful one
        sink, the same evidence memory retrieval uses.
        """
        if temperature <= 0 or len(scored) <= k:
            return [s for _, s in sorted(scored, key=lambda x: x[0], reverse=True)[:k]]
        keys = []
        for cos, skill in scored:
            theta = random.betavariate(
                1.0 + max(0, int(skill.useful_count or 0)),
                1.0 + max(0, int(skill.harmful_count or 0)),
            )
            gumbel = -math.log(-math.log(random.random() + 1e-12) + 1e-12)
            key = (cos + math.log(max(theta, 1e-12)) * 0.1) / max(temperature, 1e-6) + gumbel
            keys.append((key, cos, skill))
        keys.sort(key=lambda t: t[0], reverse=True)
        chosen = keys[:k]
        chosen.sort(key=lambda t: t[1], reverse=True)
        return [s for _, _, s in chosen]

    async def search_semantic(
        self,
        query: str,
        top_k: int = 5,
        min_score: float = 0.0,
        keep: Optional[Callable[[SkillEntry], bool]] = None,
        temperature: float = 0.0,
    ) -> list[SkillEntry]:
        """Skills whose abstract is close to ``query``, quality-sampled to top_k.

        ``keep`` drops candidates before ranking (e.g. skills relying on a
        retired tool). Candidates are counted in ``retrieved_count``. Falls back
        to token overlap when the query cannot be embedded.
        """
        all_skills = [s for s in self.list_skills() if keep is None or keep(s)]
        if not all_skills or not (query or "").strip():
            return []
        query_vec = await self._embed_text(query)
        if query_vec is None:
            return self.search_token_overlap(query, top_k)
        scored: list[tuple[float, SkillEntry]] = []
        for skill in all_skills:
            vec = await self._ensure_embedding(skill)
            if vec is None:
                continue
            score = cosine_similarity(query_vec, vec)
            if score >= min_score:
                scored.append((score, skill))
        picked = self._quality_rank(scored, top_k, temperature)
        if picked and not self._readonly:
            self.record_retrievals([s.name for s in picked])
        return picked

    def stats(self) -> dict[str, Any]:
        """Get store statistics."""
        return {
            "total_skills": len(self._skills),
            "evolved_skills": sum(1 for s in self._skills.values() if s.provenance != "base"),
        }

    def export_snapshot(self) -> list[dict[str, Any]]:
        """Export all skills for state snapshot."""
        return [s.to_dict() for s in self._skills.values()]
