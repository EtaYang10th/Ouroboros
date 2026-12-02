"""Manager - the Manager role in the three-role architecture.

The single hub with write/delete authority over the three evolving asset layers
(tools / skills / memory). One class, mirroring the Worker / Judge shape: the
read side (retrieval + curation + injection) and the write side (post-verdict
asset lifecycle + periodic governance) live together here rather than being
split across separate modules.

Responsibilities:
- deliver(): before execution, coarse-screen + curate the memory / skills /
  tools relevant to THIS subtask and return them for injection.
- deliver_for_plan(): before decomposition, curate assets that should inform
  how the task is planned (and name the scene).
- search_memory_for_worker(): answer the Worker's on-demand memory searches.
- record_memory_feedback(): close the delivery loop (access/score write-back).
- commit_subtask(): per-subtask asset lifecycle — score tools, execute the
  Judge's keep/amend, write attribution lessons, pack a skill on success, and
  consolidate working ad-hoc code into a reusable tool (post-hoc forging).
- commit(): after the task-level verdict, distill reusable memories.
- merge_memory_pairs() / govern_memory_assets() / compact_skills(): periodic
  governance sweeps over the accumulated asset pool.

The Worker calls deliver_for_plan() (plan stage), then per subtask deliver()
and commit_subtask(), then commit() at task end; it never touches asset writes
directly.

Concurrency: reads and slow prepare work (LLM, embedding, diffing, and sandbox
checks) are lock-free. Memory, skill, and tool stores own their short write
locks; cross-store writes acquire them in the fixed memory -> skill -> tool
order and apply revision-checked prepared mutations. READ-ONLY mode
(``readonly=True``, set by test/eval runs) gates EVERY evolution path; retrieval
stays active. Read-only runs do not write retrieval or contribution counters:
held-out feedback must not affect later retrievals from the same pool.
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional

from ouroboros.core.config import get_settings
from ouroboros.core.clock import now_iso
from ouroboros.core.embeddings import cosine_similarity
from ouroboros.core.keyword_pack import keyword_words
from ouroboros.core.llm import LLMClient
from ouroboros.core.parsing import loads_json_object
from ouroboros.core.task_view import prompt_visible_context
from ouroboros.core import patch as _patch
from ouroboros.core import text_patch
from ouroboros.core.prompts import (
    DELIVER_CURATION_SYSTEM,
    build_deliver_plan_curation_system,
)
from ouroboros.core.schemas import (
    AssetAction,
    AssetKind,
    AssetVerdict,
    Experience,
    Memory,
    MemoryType,
    MemoryUsageMode,
    Provenance,
    Task,
    TaskOutcome,
)
from ouroboros.evolution.memory_vault import MemoryVault
from ouroboros.evolution import asset_lifecycle
from ouroboros.evolution.skill_packer import SkillPacker
from ouroboros.evolution.tool_forge import ToolForge
from ouroboros.evolution.tool_registry import ToolEntry, ToolRegistry
from ouroboros.runtime.asset_writes import (
    MutationResult,
    MutationStatus,
    asset_write_guard,
    store_write_lock,
)
from ouroboros.runtime.task_feedback import TaskFeedbackMixin, asset_content_fingerprint, asset_content_view

# Re-exported for backward-compatible imports (`from ouroboros.runtime.manager import
# InjectedContext`). The canonical home is ouroboros.runtime.injected_context.
from ouroboros.runtime.injected_context import InjectedContext
from ouroboros.runtime.task_assets import TaskAssetsMixin

logger = logging.getLogger(__name__)

# =============================================================================
# Constrained-decoding tool schemas (vLLM named-function tool_choice)
# =============================================================================
# Curation has no enum fields (ids/names are dynamic), but pinning the output to
# a function schema still forces vLLM to emit well-formed JSON arrays of strings
# at decode time — eliminating the ~25% free-text JSON parse failures on local
# Qwen3.5-9B. Prompts still describe the shape; the None-return fallbacks stay.

_CURATION_BASE_PROPS = {
    "selected_memory_ids": {
        "type": "array", "items": {"type": "string"},
        "description": "EXACT ids of the memories to deliver (may be empty).",
    },
    "selected_skill_names": {
        "type": "array", "items": {"type": "string"},
        "description": "EXACT names of the skills to deliver (may be empty).",
    },
    "selected_tool_names": {
        "type": "array", "items": {"type": "string"},
        "description": "EXACT names of the tools to keep (may be empty for no tools).",
    },
    "reasoning": {
        "type": "string",
        "description": "One or two sentences on why this subset.",
    },
}

# Subtask-delivery curation (no scene synthesis).
CURATION_TOOL = {
    "type": "function",
    "function": {
        "name": "record_curation",
        "description": "Record which memories/skills/tools to deliver for this subtask.",
        "parameters": {
            "type": "object",
            "properties": dict(_CURATION_BASE_PROPS),
            "required": [
                "selected_memory_ids", "selected_skill_names",
                "selected_tool_names", "reasoning",
            ],
            "additionalProperties": False,
        },
    },
}

# Plan-stage curation: adds the `scene` + `keywords` in the same pass.
PLAN_CURATION_TOOL = {
    "type": "function",
    "function": {
        "name": "record_plan_curation",
        "description": "Name the task's scene and select assets that inform planning.",
        "parameters": {
            "type": "object",
            "properties": {
                "scene": {
                    "type": "string",
                    "description": (
                        "One sentence naming what this task must accomplish or decide."
                    ),
                },
                "keywords": {
                    "type": "array", "items": {"type": "string"},
                    "description": "Salient keywords characterizing the task (may be empty).",
                },
                **_CURATION_BASE_PROPS,
            },
            "required": [
                "scene", "keywords", "selected_memory_ids",
                "selected_skill_names", "selected_tool_names", "reasoning",
            ],
            "additionalProperties": False,
        },
    },
}

# Worker-initiated search_memory gate: only picks relevant lesson ids.
SEARCH_MEMORY_GATE_TOOL = {
    "type": "function",
    "function": {
        "name": "record_memory_gate",
        "description": "Select which candidate lessons genuinely bear on the agent's request.",
        "parameters": {
            "type": "object",
            "properties": {
                "selected_memory_ids": {
                    "type": "array", "items": {"type": "string"},
                    "description": "EXACT ids of relevant lessons (empty if none relevant).",
                },
                "reasoning": {
                    "type": "string",
                    "description": "One sentence on why this subset.",
                },
            },
            "required": ["selected_memory_ids", "reasoning"],
            "additionalProperties": False,
        },
    },
}


def _resolve_embedding_client(memory_vault, skill_packer):
    """Resolve the shared EmbeddingClient from the vault or skill packer.

    Used only at construction to seed the client when one is not passed in
    explicitly. Reads the public ``embedding_client`` seam rather than probing a
    private attribute. Returns None if unavailable (never raises).
    """
    for store in (memory_vault, skill_packer):
        if store is None:
            continue
        ec = getattr(store, "embedding_client", None)
        if ec is not None:
            return ec
    return None


class Manager(TaskFeedbackMixin, TaskAssetsMixin):
    """The Manager role: sole read+write authority over the three asset layers.

    Composes retrieval/curation (deliver*) and the post-verdict asset lifecycle
    (commit* + governance sweeps) in one class. Constructed with the shared
    stores (registry / skill_packer / vault / forge) that all concurrent tasks
    share; mutations use store-owned short write locks. Reads its knobs from
    ``get_settings()`` (single source
    of truth). The embedding client is resolved once at construction (injected
    wins, else derived from the vault / skill packer's public seam).
    """

    def __init__(
        self,
        llm_client: Optional[LLMClient] = None,
        memory_vault: Optional[MemoryVault] = None,
        skill_packer: Optional[SkillPacker] = None,
        tool_registry: Optional[ToolRegistry] = None,
        tool_forge: Optional[ToolForge] = None,
        embedding_client: Any = None,
        deliver_top_k_skill: Optional[int] = None,
        readonly: bool = False,
    ):
        self._llm = llm_client or LLMClient()
        self._memory_vault = memory_vault
        self._skill_packer = skill_packer
        self._tool_registry = tool_registry
        self._tool_forge = tool_forge
        # READ-ONLY (test/eval) mode: one hard gate over EVERY asset mutation
        # path. Retrieval/delivery stay fully active (pure reads).
        self._readonly = bool(readonly)
        # Resolve the shared embedding client ONCE (injected wins; else derive
        # from the vault / skill packer's public seam). Read + write paths reuse
        # it instead of loading the model twice.
        self._embedding_client = embedding_client or _resolve_embedding_client(
            memory_vault, skill_packer
        )

        settings = get_settings()
        retrieval = settings.manager.retrieval
        # --- retrieval knobs (read side) ---
        self._deliver_top_k_skill = (
            deliver_top_k_skill if deliver_top_k_skill is not None else retrieval.skill_top_k
        )
        self._skill_min_cosine = retrieval.skill_min_cosine
        self._memory_min_cosine = retrieval.memory_min_cosine
        self._candidate_budget_strategic = (
            retrieval.candidate_budget_strategic
            if retrieval.candidate_budget_strategic is not None
            else retrieval.candidate_budget_default
        )
        self._candidate_budget_procedural = (
            retrieval.candidate_budget_procedural
            if retrieval.candidate_budget_procedural is not None
            else retrieval.candidate_budget_default
        )
        self._candidate_budget_tool = (
            retrieval.candidate_budget_tool
            if retrieval.candidate_budget_tool is not None
            else retrieval.candidate_budget_default
        )
        self._candidate_budget_base = (
            retrieval.candidate_budget_base
            if retrieval.candidate_budget_base is not None
            else retrieval.candidate_budget_default
        )
        self._max_inject_memory = retrieval.max_inject_memory
        # Cap for the FAIL-SAFE fallback (curation LLM/parse failure), distinct
        # from a successful curation. A failure means NO relevance signal, so
        # injecting the full max_inject_memory set is the worst outcome: it dilutes
        # context and contradicts "few & precise". Inject a small fixed budget of
        # raw recall candidates instead: top-4 of the merged list. Never exceeds
        # max_inject_memory.
        self._fallback_inject_memory = min(4, self._max_inject_memory)
        self._task_content_chars = retrieval.task_content_chars
        # --- shared aux-LLM knobs (both sides) ---
        self._aux_temperature = settings.manager.evolution.aux_temperature
        _mgr_budget = settings.manager.evolution.thinking_budget_tokens
        self._thinking_extra_body = (
            {"thinking": {"budget_tokens": _mgr_budget}} if _mgr_budget else None
        )
        # --- write-side knobs ---
        # Asset-freeze switches: a frozen kind stops the creation of NEW evolved
        # assets of that kind. amend / scoring / retirement stay active.
        self._freeze = settings.manager.evolution.freeze_assets

        self._skill_temperature = float(getattr(retrieval, "skill_temperature", 0.0) or 0.0)
        self._wire_stores()

        if self._readonly:
            logger.info(
                "Manager: READ-ONLY mode — asset evolution is disabled "
                "(retrieval/delivery active; asset state is not written)."
            )

    def _wire_stores(self) -> None:
        """Share one event log and the tool-name list across the stores."""
        registry, packer, vault = self._tool_registry, self._skill_packer, self._memory_vault
        events = getattr(registry, "events", None) or getattr(packer, "events", None)
        self._events = events
        if self._readonly and hasattr(packer, "set_readonly"):
            packer.set_readonly(True)
        if vault is not None and hasattr(vault, "set_event_log") and events is not None:
            vault.set_event_log(events)
        if vault is not None and hasattr(vault, "set_tool_names") and registry is not None:
            vault.set_tool_names(lambda: [t.name for t in registry.list_all()])

    def refresh_stores(self) -> None:
        """Adopt other processes' tool/skill changes (called per task)."""
        for store in (self._tool_registry, self._skill_packer):
            refresh = getattr(store, "refresh_from_disk", None)
            if callable(refresh):
                try:
                    refresh()
                except Exception as e:  # noqa: BLE001
                    logger.warning(f"Manager.refresh_stores failed: {e}")

    def _emit(self, kind: str, name: str, action: str, reason: str = "", **extra) -> None:
        if self._events is not None and not self._readonly:
            self._events.emit(kind, name, action, reason=reason, **extra)

    def _memory_deliverable(self, mem) -> bool:
        return asset_lifecycle.deliverable_memory(self._tool_registry, mem)

    def _skill_deliverable(self, skill) -> bool:
        return asset_lifecycle.deliverable_skill(self._tool_registry, skill)

    @property
    def is_readonly(self) -> bool:
        """Whether this Manager is in READ-ONLY (test/eval) mode.

        Public seam so callers (e.g. the Worker deciding whether to distill)
        don't probe the private ``_readonly`` attribute.
        """
        return self._readonly

    def _aux_kwargs(self) -> dict:
        """Per-call kwargs carrying the shared thinking budget (if any)."""
        return (
            {"extra_body": dict(self._thinking_extra_body)}
            if self._thinking_extra_body else {}
        )

    def _get_embedding_client(self):
        """Return the resolved shared embedding client (None if unavailable)."""
        return self._embedding_client

    # ------------------------------------------------------------------
    # READ SIDE — retrieval + curation + injection (lock-free).
    # ------------------------------------------------------------------
    async def deliver(
        self, subtask_desc: str, task_query: str = "", scene: str = "",
        keywords: Optional[list[str]] = None, tags: Optional[dict] = None,
        already_stated: str = "", contract_enforced: bool = False,
    ) -> InjectedContext:
        """Curate + deliver relevant memory / skills / tools for a subtask.

        Two stages: (1) cheap embedding/token coarse-screen produces candidates
        (memory retrieved PER-TYPE); (2) one LLM curation pass picks the subset
        relevant to THIS subtask. On any failure it falls back to the screened
        candidates; tools fall back to the FULL set.

        `scene` is concatenated onto the memory-retrieval query so
        judgement/strategy memories become reachable (empty => subtask_desc only).
        `keywords` drives the keyword (full-text) leg of hybrid recall
        (empty => semantic-only). `tags` ({axis: [values]}) softly re-ranks recall
        toward same-tag lessons within the recalled pool (empty/None => no bias;
        never gates recall).

        `already_stated` is the prompt text the subtask will receive anyway. A
        recalled memory that only restates the delivery contract written there is
        not rendered, when the active patch registers a ``memory_filter``. Omitting it
        renders everything, as before.
        """
        ctx = InjectedContext()

        # 1. Coarse-screen candidates (cheap): memory per-type, skills, tools.
        mem_candidates = await self._screen_memory_candidates(subtask_desc, scene, keywords, boost_tags=tags)
        skill_candidates = await self._screen_skill_candidates(subtask_desc, task_query)
        tool_candidates = await self._screen_tool_candidates(subtask_desc)

        # 2. One LLM curation pass (when enabled) picks the relevant subset;
        #    otherwise identity selection. Fail-safe handled inside.
        selection = await self._curate_delivery(
            subtask_desc, mem_candidates, skill_candidates, tool_candidates,
            scene=scene,
        )

        # 3. Materialize the curated selection into the InjectedContext.
        self._fill_memory_context(
            ctx, selection["memories"], already_stated=already_stated,
            contract_enforced=contract_enforced,
        )
        self._fill_skill_context(ctx, selection["skills"], count_usage=True)
        ctx.tool_names = selection["tool_names"]
        if ctx.tool_names is not None:
            for skill in selection["skills"]:
                for tool in getattr(skill, "tools", []) or []:
                    if tool not in ctx.tool_names and self._tool_registry is not None \
                            and self._tool_registry.get(tool) is not None:
                        ctx.tool_names.append(tool)
        if not self._readonly and self._tool_registry is not None and ctx.tool_names:
            record = getattr(self._tool_registry, "record_injection", None)
            if callable(record):
                record(list(ctx.tool_names))
        ctx.raw_tool_names = selection.get("raw_tool_names")
        ctx.tool_fallback_reason = selection.get("tool_fallback_reason", "")
        ctx.curation_reasoning = selection["reasoning"]
        ctx.curation_fallback = bool(selection.get("curation_fallback", False))
        return ctx

    async def deliver_for_plan(self, task: Task, prior_scene: str = "") -> InjectedContext:
        """Curate assets that should INFORM task decomposition (plan stage).

        In ONE LLM pass the plan-stage curator both (A) synthesizes a one-sentence
        "scene" from the task's actual CONTENT and (B) selects the
        assets that should shape decomposition. The scene is carried out on
        InjectedContext.scene so the Worker can reuse it as the retrieval anchor
        for every subtask's deliver().

        When `prior_scene` is provided, it is reused directly (replan retries keep
        the same task content => same scene), skipping scene synthesis.

        Same two-stage pipeline as deliver(), keyed on the TASK query and framed
        for planning. Tools/skills surfaced here are advisory context for the
        planner, not a tool ruling for execution.
        """
        ctx = InjectedContext()
        if prior_scene:
            scene = prior_scene
            logger.info("Manager.deliver_for_plan: reusing prior_scene (skip synthesis)")
            ctx.scene = scene
            query = f"{task.query} {scene}".strip()
            mem_candidates = await self._screen_memory_candidates(query)
            skill_candidates = await self._screen_skill_candidates(query, "")
            tool_candidates = await self._screen_tool_candidates(query)
            task_content = ""
        else:
            # Coarse screening uses task.query alone (scene not known yet); the
            # curation LLM both NAMES the scene and selects assets in ONE pass.
            mem_candidates = await self._screen_memory_candidates(task.query)
            skill_candidates = await self._screen_skill_candidates(task.query, "")
            tool_candidates = await self._screen_tool_candidates(task.query)
            query = task.query
            task_content = self._render_task_content(task)

        selection = await self._curate_delivery(
            query, mem_candidates, skill_candidates, tool_candidates,
            system_prompt=build_deliver_plan_curation_system(), header="Task",
            task_content=task_content, want_scene=not prior_scene,
        )
        if not prior_scene:
            ctx.scene = selection.get("scene", "") or ""
        ctx.keywords = selection.get("keywords", []) or []
        self._fill_memory_context(ctx, selection["memories"])
        self._fill_skill_context(ctx, selection["skills"], count_usage=self._task_end_feedback())
        if self._task_end_feedback() and ctx.memory_ids:
            await self.record_memory_feedback(ctx.memory_ids, False, {}, record_outcome=False)
        ctx.tool_names = selection["tool_names"]
        ctx.raw_tool_names = selection.get("raw_tool_names")
        ctx.tool_fallback_reason = selection.get("tool_fallback_reason", "")
        ctx.curation_reasoning = selection["reasoning"]
        ctx.curation_fallback = bool(selection.get("curation_fallback", False))
        return ctx

    def _render_task_content(self, task: Task) -> str:
        """Render a task's context dict into a compact text block for scene
        synthesis. Stringifies every context value (skips empties), capped at
        task_content_chars to bound the prompt. No field is special-cased — any
        dataset's context fields flow through (task-agnostic). Keys the loader
        declared ``tool_only_keys`` are excluded (tool-visible, not prompt-visible;
        see ouroboros.core.task_view)."""
        ctx = prompt_visible_context(task.context)
        parts: list[str] = []
        for key, val in ctx.items():
            if val is None:
                continue
            text = val if isinstance(val, str) else str(val)
            text = text.strip()
            if text:
                parts.append(f"{key}: {text}")
        rendered = "\n".join(parts)
        cap = self._task_content_chars
        if cap and len(rendered) > cap:
            rendered = rendered[:cap]
        return rendered

    async def _screen_memory_candidates(
        self, subtask_desc: str, scene: str = "", keywords: Optional[list[str]] = None,
        boost_tags: Optional[dict] = None,
    ) -> list:
        """Coarse-screen memory candidates into 4 buckets (never raises).

        Buckets so a dominant slice cannot crowd out the candidate pool: evolved
        memories split by type (strategic / procedural / tool) + base (seed)
        memories as a SINGLE bucket. Each bucket retrieves its own per-bucket
        top-k; results are de-duplicated by id.

        Recall is HYBRID: semantic cosine UNION keyword full-text. Query is
        `subtask_desc + " " + scene`; `keywords` drives the keyword leg. Empty
        scene/keywords degrade to semantic recall on subtask_desc only.
        """
        if self._memory_vault is None:
            return []
        query = f"{subtask_desc} {scene}".strip() if scene else subtask_desc
        try:
            out, seen = [], set()

            async def _take(mems):
                for m in mems:
                    if not self._memory_deliverable(m):
                        continue
                    if m.id not in seen:
                        seen.add(m.id)
                        out.append(m)

            # Buckets 1-3: evolved memories, split by type (each its own top-k).
            # A budget of 0 means ZERO for that bucket: skip the recall entirely.
            # This must be explicit — the qdrant vector leg treats limit=0 as
            # "no limit" (returns everything), so a 0 budget would otherwise leak
            # the full bucket in unless the sampling truncation happens to clip it.
            for mt, k in (
                (MemoryType.STRATEGIC, self._candidate_budget_strategic),
                (MemoryType.PROCEDURAL, self._candidate_budget_procedural),
                (MemoryType.TOOL, self._candidate_budget_tool),
            ):
                if k <= 0:
                    continue
                await _take(await self._memory_vault.retrieve_sampled(
                    query, keywords=keywords, memory_type=mt, top_k=k,
                    min_score=self._memory_min_cosine, provenance="evolved",
                    boost_tags=boost_tags,
                ))
            # Bucket 4: base (seed) memories, all types together. Budget 0 => off.
            if self._candidate_budget_base > 0:
                await _take(await self._memory_vault.retrieve_sampled(
                    query, keywords=keywords, top_k=self._candidate_budget_base,
                    min_score=self._memory_min_cosine, provenance="base",
                    boost_tags=boost_tags,
                ))
            # Even counters can change quality-weighted sampling, so held-out
            # frozen runs keep the pool static.
            if not self._readonly:
                await self._record_retrievals(out)
            return out
        except Exception as e:  # retrieval must never break execution
            logger.warning(f"Manager.deliver memory screen failed: {e}")
            return []

    async def _record_retrievals(self, candidates: list) -> None:
        """Bump retrieved_count for a candidate batch (best-effort, never raises)."""
        if self._memory_vault is None or not candidates:
            return
        if not self._supports_store_seam(self._memory_vault, "record_retrievals"):
            return
        try:
            await self._memory_vault.record_retrievals([m.id for m in candidates])
        except asyncio.CancelledError:
            raise
        except Exception as e:  # noqa: BLE001
            logger.warning(f"Manager: record_retrievals failed: {e}")

    async def _screen_tool_candidates(self, query: str) -> list:
        """Coarse-screen tools by embedding cosine similarity (never raises).

        When the tool pool exceeds tool_top_k, ranks all tools by cosine
        similarity of their description embedding against the query and returns
        the top-k above tool_min_cosine. When the pool is small (<=tool_top_k) or
        no embedding client is available, returns the full list.

        Fail-safe: any error returns the full tool list.
        """
        if self._tool_registry is None:
            return []
        try:
            all_tools = self._tool_registry.list_all()
        except Exception as e:
            logger.warning(f"Manager.deliver tool listing failed: {e}")
            return []

        settings = get_settings()
        top_k = settings.manager.retrieval.tool_top_k
        min_score = settings.manager.retrieval.tool_min_cosine

        # Skip screening when pool is small or top_k is 0 (disabled).
        if not top_k or len(all_tools) <= top_k:
            return all_tools

        # Need the embedding client for ranking.
        embedding_client = self._get_embedding_client()
        if embedding_client is None:
            return all_tools

        try:
            query_vec = await embedding_client.embed_single(query)

            # Rank tools by cosine similarity of their description.
            scored: list[tuple[float, Any]] = []
            descs = []
            tool_indices = []
            for i, t in enumerate(all_tools):
                desc = (getattr(t, "description", "") or "").strip()
                if desc:
                    descs.append(desc)
                    tool_indices.append(i)
                else:
                    # Tools without descriptions always pass through.
                    scored.append((1.0, t))

            if descs:
                desc_vecs = await embedding_client.embed(descs)
                for idx, vec in zip(tool_indices, desc_vecs):
                    cosine = cosine_similarity(query_vec, vec)
                    if cosine >= min_score:
                        scored.append((cosine, all_tools[idx]))

            scored.sort(key=lambda x: x[0], reverse=True)
            result = [t for _, t in scored[:top_k]]

            if len(result) < len(all_tools):
                logger.info(
                    f"Manager: tool screen {len(all_tools)} -> {len(result)} candidates "
                    f"(top_k={top_k}, min_score={min_score})"
                )
            return result
        except Exception as e:
            logger.warning(f"Manager._screen_tool_candidates embedding failed: {e}; returning all")
            return all_tools

    @staticmethod
    def _split_fallback_memories(mem_candidates: list, total: int) -> list:
        """Pick the top-`total` fallback memories from the merged recall list.

        De-duped by id, order-preserving; never exceeds `total`.
        """
        chosen, seen = [], set()
        for m in mem_candidates:
            if len(chosen) >= total:
                break
            if m.id not in seen:
                chosen.append(m); seen.add(m.id)
        return chosen

    def _curation_fallback(
        self, mem_candidates: list, skill_candidates: list,
        tool_candidates: list, cause: str,
    ) -> dict[str, Any]:
        """Build the fail-safe selection when curation fails, with an explicit
        trajectory-visible marker (curation_fallback=True + human-readable
        reasoning) so an inspector can tell this was a manager fallback, NOT a
        curated pick. `cause` distinguishes LLM-call vs JSON-parse failure.
        """
        mems = self._split_fallback_memories(
            mem_candidates, self._fallback_inject_memory
        )
        split_desc = "top-N of merged recall, leg origin not tracked"
        reasoning = (
            f"CURATION FALLBACK: {cause}; no relevance signal from the curator. "
            f"Injected {len(mems)} recall candidate(s) ({split_desc}) WITHOUT "
            f"curation. This is a manager-push fallback, NOT a curated selection."
        )
        return {
            "memories": mems,
            "skills": skill_candidates,
            # A failed curator falls back to the already coarse-screened
            # candidates, not the whole registry.
            "tool_names": [
                getattr(t, "name", "") for t in tool_candidates
                if getattr(t, "name", "")
            ],
            "raw_tool_names": None,
            "tool_fallback_reason": cause,
            "reasoning": reasoning,
            "scene": "",
            "keywords": [],
            "curation_fallback": True,
        }

    async def _curate_delivery(
        self, subtask_desc: str, mem_candidates: list, skill_candidates: list,
        tool_candidates: list, system_prompt: str = DELIVER_CURATION_SYSTEM,
        header: str = "Subtask", task_content: str = "", want_scene: bool = False,
        scene: str = "",
    ) -> dict[str, Any]:
        """Pick the subset of candidates relevant to THIS subtask via one LLM pass.

        Returns a dict: {memories, skills, tool_names: list|None, reasoning,
        scene}. Fail-safe: no candidates / LLM / parse failure => memory+skill
        fall back to coarse-screen candidates (capped at max_inject_memory)
        and tool_names falls back to None (Worker uses ALL tools).

        `system_prompt`/`header` are parametrized so the same pipeline serves both
        per-subtask delivery and plan-stage curation. When `want_scene` is set
        (plan stage), `task_content` is included and the parsed `scene` key is
        surfaced in the result.

        `scene` (subtask path) is the task-level scene synthesized once
        at plan stage; when non-empty it is shown in the curation prompt so the
        curator sees the same task-level framing the planner used. It is a
        pass-through only (no recompute); "" leaves the prompt unchanged. Distinct
        from `want_scene`/`task_content`, which drive plan-stage scene synthesis.
        """
        # Benign no-candidate path: nothing to curate is NOT a curation failure,
        # so it is NOT marked as a fallback (empty result, no scary trace).
        if not (mem_candidates or skill_candidates or tool_candidates):
            return {
                "memories": [], "skills": skill_candidates, "tool_names": [],
                "raw_tool_names": [],
                "tool_fallback_reason": "",
                "reasoning": "", "scene": "", "keywords": [],
                "curation_fallback": False,
            }

        user_prompt = self._build_curation_prompt(
            subtask_desc, mem_candidates, skill_candidates, tool_candidates, header,
            task_content=task_content if want_scene else "",
            scene=scene,
        )
        # Constrained decoding: pin the curation output to a function schema so
        # vLLM emits well-formed JSON at decode time (kills the free-text parse
        # failures). Plan stage uses the scene-carrying schema; the fallback on a
        # None return (empty turn survived retries) is unchanged.
        tool_schema = PLAN_CURATION_TOOL if want_scene else CURATION_TOOL
        try:
            parsed = await self._llm.constrained_tool_call(
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                tool_schema=tool_schema,
                temperature=self._aux_temperature,
                phase="manager.curate",
                **self._aux_kwargs(),
            )
        except Exception as e:
            logger.warning(
                f"Manager.curate CURATION FALLBACK (LLM call failed): {e}; "
                f"injecting recall candidates WITHOUT curation"
            )
            return self._curation_fallback(
                mem_candidates, skill_candidates, tool_candidates,
                cause="curation LLM call failed"
            )

        if parsed is None:
            logger.warning(
                "Manager.curate CURATION FALLBACK (no tool_call): "
                "injecting recall candidates WITHOUT curation"
            )
            return self._curation_fallback(
                mem_candidates, skill_candidates, tool_candidates,
                cause="curation returned no tool_call"
            )

        sel_mem_ids = set(parsed.get("selected_memory_ids", []) or [])
        sel_skill_names = set(parsed.get("selected_skill_names", []) or [])
        sel_tool_names = parsed.get("selected_tool_names", None)

        chosen_mems = [m for m in mem_candidates if m.id in sel_mem_ids]
        chosen_mems = chosen_mems[: self._max_inject_memory]
        chosen_skills = [s for s in skill_candidates if s.name in sel_skill_names]

        # Tool semantics are three-way: [] is an intentional no-tool ruling;
        # unknown names fall back to coarse candidates; call/parse failure is
        # handled above and is separately observable.
        valid_tool_names = {getattr(t, "name", None) for t in tool_candidates}
        tool_fallback_reason = ""
        if isinstance(sel_tool_names, list):
            tool_names = [t for t in sel_tool_names if t in valid_tool_names]
            invalid = [t for t in sel_tool_names if t not in valid_tool_names]
            if invalid:
                tool_names = [
                    getattr(t, "name", "") for t in tool_candidates
                    if getattr(t, "name", "")
                ]
                tool_fallback_reason = (
                    "curator selected unknown tool name(s): " + ", ".join(map(str, invalid))
                )
        else:
            tool_names = [
                getattr(t, "name", "") for t in tool_candidates
                if getattr(t, "name", "")
            ]
            tool_fallback_reason = "curator tool selection was not a list"

        # Scene (plan stage only): the curator names the scene in the
        # same JSON. Normalize defensively (one line, no quotes); "" when absent.
        scene = ""
        keywords: list[str] = []
        if want_scene:
            raw_scene = str(parsed.get("scene", "") or "").strip().strip('"').strip()
            scene = " ".join(raw_scene.split())
            if scene:
                logger.info(f"Manager.deliver_for_plan scene: {scene[:120]}")
            # Keywords enumerated in the same pass (normalize to clean str list).
            raw_kws = parsed.get("keywords", []) or []
            if isinstance(raw_kws, list):
                for kw in raw_kws:
                    s = str(kw or "").strip()
                    if s:
                        keywords.append(s)

        reasoning = str(parsed.get("reasoning", ""))[:500]
        # Observability: the curation prompt now asks the curator to keep the
        # delivered memory set small and free of mutually-conflicting
        # conclusions, recording any conflict trade-off in `reasoning`. Surface a
        # hint so that decision is auditable offline (task-agnostic keywords).
        if reasoning and any(
            k in reasoning.lower() for k in ("conflict", "contradict", "opposite", "tension")
        ):
            logger.info(
                f"Manager.curate resolved conflicting past experiences "
                f"(kept {len(chosen_mems)} memory item(s)): {reasoning[:200]}"
            )

        return {
            "memories": chosen_mems,
            "skills": chosen_skills,
            "tool_names": tool_names,
            "raw_tool_names": sel_tool_names,
            "tool_fallback_reason": tool_fallback_reason,
            "reasoning": reasoning,
            "scene": scene,
            "keywords": keywords,
            "curation_fallback": False,  # normal curated path
        }

    @staticmethod
    def _build_curation_prompt(
        subtask_desc: str, mem_candidates: list, skill_candidates: list,
        tool_candidates: list, header: str = "Subtask", task_content: str = "",
        scene: str = "",
    ) -> str:
        """Render candidates into a compact prompt body for the curation LLM.

        When `task_content` is non-empty (plan stage), the task's actual content
        is included so the plan curator can also synthesize the scene.

        When `scene` is non-empty (subtask path), the pre-synthesized task-level
        scene is shown right after the header line so the curator picks
        candidates against the same framing the planner used. `scene` and
        `task_content` are orthogonal: the former is the finished one-liner, the
        latter is raw content used to derive it. On the subtask path only `scene`
        is set; at plan stage only `task_content` is set — they don't collide, but
        if both were ever present each renders on its own clearly-labelled line.
        """
        parts = [f"{header}: {subtask_desc}"]
        if scene:
            parts.append(f"Scene: {scene}")
        parts.append("")
        if task_content:
            parts.append("Task content (for naming the scene):")
            parts.append(task_content)
            parts.append("")
        parts.append("Candidate MEMORIES (id | type | track-record | content):")
        if mem_candidates:
            for m in mem_candidates:
                # Surface a proven track record so a niche-but-critical memory is
                # protected from being dropped at the borderline.
                try:
                    useful = int(getattr(m, "useful_count", 0) or 0)
                except (TypeError, ValueError):
                    useful = 0
                track = f"PROVEN(useful={useful})" if useful > 0 else "-"
                parts.append(f"- {m.id} | {m.type.value} | {track} | {m.content}")
        else:
            parts.append("(none)")
        parts.append("")
        parts.append("Candidate SKILLS (name | abstract | tools):")
        if skill_candidates:
            for s in skill_candidates:
                tools = ", ".join(getattr(s, "tools", []) or [])
                abstract = (getattr(s, "abstract", "") or "").strip()
                parts.append(f"- {s.name} | {abstract} | {tools}")
        else:
            parts.append("(none)")
        parts.append("")
        parts.append("Available TOOLS (name | description):")
        if tool_candidates:
            for t in tool_candidates:
                desc = getattr(t, "description", "") or ""
                parts.append(f"- {t.name} | {desc}")
        else:
            parts.append("(none)")
        return "\n".join(parts)

    def _fill_memory_context(
        self, ctx: InjectedContext, memories: list, already_stated: str = "",
        contract_enforced: bool = False,
    ) -> None:
        """Populate memory fields on the InjectedContext from chosen memories.

        Records the memory `id` and `tags` alongside content/type/score so the
        trajectory is self-auditable: one can check post-hoc whether recalled
        memories share the case's tags (i.e. whether tag-affinity re-ranking is
        surfacing same-tag lessons). Purely additive to the snapshot payload.

        ``already_stated`` is prompt text the model receives anyway (the task query
        and, when active, the adjudication card). A memory whose content is fully
        covered by it is dropped from the RENDERED block — it would tell the model
        something the same prompt already says two paragraphs up. In practice the
        common case is a lesson that merely restates the delivery contract.

        This filters by CONTENT only. The number of memories curation may inject is
        untouched, and every candidate still appears in ``memory_items`` (so the
        snapshot, scoring, and the Judge's asset pass see the full picture) — only
        the prompt text shrinks.
        """
        for m in memories:
            prov = getattr(m, "provenance", None)
            ctx.memory_items.append(
                {"id": m.id, "content": m.content, "type": m.type.value,
                 "score": m.score, "tags": dict(getattr(m, "tags", {}) or {}),
                 # Repeated-rewrite signal, surfaced to the Judge's asset pass.
                 "amend_count": int(getattr(m, "amend_count", 0) or 0),
                 # base (seed) vs evolved: without it a candidate-budget ablation
                 # can only read a total accuracy, never which memories went
                 # missing. Snapshot-only — never rendered into any prompt.
                 "provenance": getattr(prov, "value", prov),
                 "useful_count": int(getattr(m, "useful_count", 0) or 0),
                 "harmful_count": int(getattr(m, "harmful_count", 0) or 0)}
            )
            if self._task_end_feedback():
                ctx.memory_items[-1]["content_fingerprint"] = asset_content_fingerprint("memory", m)
            ctx.memory_ids.append(m.id)
        # Optional DOMAIN-OWNED render filter (patch.memory_filter). Judging that a
        # lesson merely restates the prompt needs the domain's own delivery
        # vocabulary — which fence languages it grades, what its card already says —
        # so the predicate lives in the patch and the core only calls it. No filter
        # declared (or the filter raising) => render everything, which is the safe
        # direction: an over-eager filter silently deletes real lessons.
        renderable = ctx.memory_items
        drop_filter = _patch.memory_filter() if contract_enforced else None
        if callable(drop_filter):
            try:
                renderable = [
                    m for m in ctx.memory_items
                    if not drop_filter(m.get("content", ""), already_stated)
                ]
            except Exception as e:  # noqa: BLE001
                logger.warning(f"Manager: memory_filter failed, rendering all: {e}")
                renderable = ctx.memory_items
        dropped = len(ctx.memory_items) - len(renderable)
        if dropped:
            logger.info(
                f"Manager: {dropped} injected memory item(s) restated the prompt's "
                "own delivery contract and were not rendered (content de-dup)."
            )
        if renderable:
            ctx.memory_context = "Relevant memories (lessons from past runs):\n" + "\n".join(
                f"- {m['content']}" for m in renderable
            )

    def _fill_skill_context(
        self, ctx: InjectedContext, skills: list, count_usage: bool = False
    ) -> None:
        """Populate skill fields from chosen skills.

        Injects abstract + instructions (the full structured playbook) + tool
        descriptions. The configured limit applies independently to each
        skill's instructions; every selected skill remains present.
        """
        from ouroboros.core.config import get_settings
        cfg = get_settings()
        max_tokens = getattr(cfg.manager.retrieval, "skill_inject_max_tokens", 1500)
        max_chars = max(0, int(max_tokens or 0) * 4)

        skill_parts = []
        for skill in skills:
            abstract = (getattr(skill, "abstract", "") or "").strip()
            instructions = (getattr(skill, "instructions", "") or "").strip()
            full_instructions = instructions
            tools = list(getattr(skill, "tools", []))
            if max_chars and len(instructions) > max_chars:
                instructions = instructions[:max_chars]
            ctx.skill_items.append({
                "name": skill.name,
                "tools": tools,
                "abstract": abstract,
                "instructions": instructions,
                "instructions_chars": len(instructions),
                "provenance": getattr(skill, "provenance", "evolved"),
            })
            if self._task_end_feedback():
                ctx.skill_items[-1].update(
                    full_instructions=full_instructions,
                    content_fingerprint=asset_content_fingerprint("skill", skill),
                )
            lines = [f"=== Skill: {skill.name} ==="]
            if abstract:
                lines.append(abstract)
            if instructions and isinstance(instructions, str):
                lines.append(instructions)
            tool_lines = self._render_tool_functions(tools)
            if tool_lines:
                lines.append("Tools:")
                lines.extend(tool_lines)
            skill_parts.append("\n".join(lines))

        if count_usage and skills and self._skill_packer is not None and not self._readonly:
            try:
                self._skill_packer.record_skill_usage(
                    [s.name for s in skills]
                )
            except Exception as e:  # noqa: BLE001 — reporting must not break delivery
                logger.warning(f"Manager: skill usage counting failed: {e}")
        if skill_parts:
            ctx.skill_context = (
                ("Relevant skills:\n\n" if self._task_end_feedback()
                 else "Relevant skills (proven workflows from SUCCESSFUL past runs):\n\n")
                + "\n\n".join(skill_parts)
            )

    def _render_tool_functions(self, tool_names: list) -> list:
        """Render '- name: description' lines for a skill's tools (best-effort)."""
        lines = []
        for name in tool_names:
            desc = ""
            if self._tool_registry is not None:
                try:
                    entry = self._tool_registry.get(name)
                    desc = getattr(entry, "description", "") if entry else ""
                except Exception:
                    desc = ""
            lines.append(f"- {name}: {desc}" if desc else f"- {name}")
        return lines

    async def _screen_skill_candidates(self, subtask_desc: str, task_query: str) -> list:
        """Coarse-screen skill candidates via semantic (abstract) similarity.

        Delegates to SkillPacker.search_semantic (token-overlap fallback inside).
        Never raises.
        """
        if self._skill_packer is None:
            return []
        query = f"{subtask_desc} {task_query}".strip()
        try:
            return await self._skill_packer.search_semantic(
                query, top_k=self._deliver_top_k_skill, min_score=self._skill_min_cosine,
                keep=self._skill_deliverable, temperature=self._skill_temperature,
            )
        except Exception as e:  # retrieval must never break execution
            logger.warning(f"Manager.deliver skill screen failed: {e}")
            return []

    async def record_memory_feedback(
        self,
        memory_ids: list[str],
        was_useful: bool,
        contributions: Optional[dict[str, dict]] = None,
        record_outcome: bool = True,
        frozen: bool = False,
        contribution_only: bool = False,
    ) -> None:
        """Close the loop: update access/score + accumulated counters for the
        memories that were injected into this subtask.

        ``contributions`` maps memory id -> {"label": "useful|harmful|neutral",
        "note": "<harm evidence>", "severity": <float>}; absent ids default to
        neutral/no-note/1.0. ``severity`` only sharpens a harmful attribution's
        score penalty and is supplied by a domain subclass through
        ``_contribution_severity`` — the core rates every harm the same.

        ``record_outcome`` gates the outcome-based scoring leg (access/score/
        success/failure). When False, only the Judge's GT-aware useful/harmful
        attribution is applied — used for a terminal synthesis subtask whose
        ``subtask_outcome`` is success-by-construction and therefore not a
        trustworthy usefulness signal for the recalled memories.

        ``frozen`` mirrors attribution into frozen_* counters. A read-only
        Manager only gets here through the frozen marker leg, so it requires
        ``frozen=True``; every other read-only call is a no-op.
        """
        if self._memory_vault is None:
            return
        if self._readonly and not frozen:
            return
        contributions = contributions or {}
        for mid in memory_ids:
            try:
                attr = contributions.get(mid) or {}
                if self._supports_store_seam(
                    self._memory_vault,
                    "prepare_score_update",
                    "apply_prepared_feedback",
                ):
                    prepared = await self._memory_vault.prepare_score_update(
                        mid, was_useful,
                        attr.get("label", ""), attr.get("note", ""),
                        record_outcome=record_outcome, frozen=frozen,
                        severity=float(attr.get("severity", 1.0) or 1.0),
                        **({"contribution_only": True} if contribution_only else {}),
                        **({"expected_fingerprint": attr["expected_fingerprint"]} if attr.get("expected_fingerprint") else {}),
                    )
                    if prepared is not None:
                        await self._memory_vault.apply_prepared_feedback(prepared)
                else:
                    await self._memory_vault.update_scores(
                        mid, was_useful,
                        attr.get("label", ""), attr.get("note", ""),
                        record_outcome=record_outcome, frozen=frozen,
                        severity=float(attr.get("severity", 1.0) or 1.0),
                        **({"contribution_only": True} if contribution_only else {}),
                        **({"expected_fingerprint": attr["expected_fingerprint"]} if attr.get("expected_fingerprint") else {}),
                    )
            except asyncio.CancelledError:
                raise
            except Exception as e:
                logger.warning(f"Manager.record_memory_feedback failed for {mid}: {e}")

    @staticmethod
    def _supports_store_seam(store: Any, *names: str) -> bool:
        """True for concrete methods or explicitly-installed test doubles."""
        attrs = object.__getattribute__(store, "__dict__")
        return all(
            callable(getattr(type(store), name, None))
            or (name in attrs and callable(attrs[name]))
            for name in names
        )

    # ------------------------------------------------------------------
    # search_memory_for_worker: Worker-initiated on-demand memory retrieval
    # ------------------------------------------------------------------
    async def search_memory_for_worker(
        self, query: str, keywords: Optional[list[str]] = None, *,
        return_snapshot: bool = False,
    ) -> str | tuple[str, list[dict[str, Any]]]:
        """Answer a Worker's search_memory tool call with relevant past lessons.

        Runs the same hybrid coarse-screen as deliver() keyed on the Worker's
        query+keywords, then one cheap LLM relevance gate keeps only the lessons
        that genuinely bear on the query, rendered as a compact bullet list.
        Content comes STRICTLY from stored memories. The optional snapshot
        describes exactly the rendered set, isolated to this call. In task-end
        mode searches record exposure; usefulness waits for task feedback.
        """
        empty = ("", []) if return_snapshot else ""
        if self._memory_vault is None or not ((query or "").strip() or keywords):
            return empty
        try:
            candidates = await self._screen_memory_candidates(
                query, scene="", keywords=keywords
            )
        except Exception as e:  # noqa: BLE001
            logger.warning(f"search_memory_for_worker screen failed: {e}")
            return empty
        if not candidates:
            return empty
        result, snapshots = await self._gate_search_memory(
            query, keywords or [], candidates, return_snapshot=True,
        )
        if snapshots and self._task_end_feedback():
            await self.record_memory_feedback(
                list(dict.fromkeys(item["ref"] for item in snapshots)),
                False, {}, record_outcome=False,
            )
        return (result, snapshots) if return_snapshot else result

    async def _gate_search_memory(
        self, query: str, keywords: list[str], candidates: list, *,
        return_snapshot: bool = False,
    ) -> str | tuple[str, list[dict[str, Any]]]:
        """One cheap LLM pass: keep only lessons relevant to the Worker's query.

        Fail-safe: on LLM/parse failure, fall back to rendering the top screened
        candidates (capped). Content is strictly the stored lesson text.
        """
        from ouroboros.core.prompts import SEARCH_MEMORY_GATE_SYSTEM

        cand_lines = "\n".join(
            f"- {m.id} | {m.type.value} | {m.content}" for m in candidates
        )
        kw_str = ", ".join(keywords) if keywords else "(none)"
        user_prompt = (
            f"Agent's request: {query or '(none)'}\n"
            f"Keywords: {kw_str}\n\n"
            f"Candidate lessons (id | type | content):\n{cand_lines}"
        )

        def _render(mems: list):
            capped = mems[: self._max_inject_memory]
            result = "\n".join(f"- {m.content}" for m in capped)
            if not return_snapshot:
                return result
            snapshots = [{
                "ref": m.id, "id": m.id, "content": m.content,
                "type": m.type.value,
                "provenance": getattr(m.provenance, "value", m.provenance),
                "amend_count": int(m.amend_count or 0),
                "content_fingerprint": asset_content_fingerprint("memory", m),
            } for m in capped]
            return result, snapshots

        try:
            parsed = await self._llm.constrained_tool_call(
                messages=[
                    {"role": "system", "content": SEARCH_MEMORY_GATE_SYSTEM},
                    {"role": "user", "content": user_prompt},
                ],
                tool_schema=SEARCH_MEMORY_GATE_TOOL,
                temperature=self._aux_temperature,
                phase="manager.search_memory",
                **self._aux_kwargs(),
            )
        except Exception as e:  # noqa: BLE001
            logger.warning(f"search_memory gate LLM failed: {e}; returning screened set")
            return _render(candidates)
        if parsed is None:
            return _render(candidates)
        sel_ids = set(parsed.get("selected_memory_ids", []) or [])
        chosen = [m for m in candidates if m.id in sel_ids]
        if not chosen:
            return _render([])  # gate deliberately found nothing relevant
        return _render(chosen)

    # ------------------------------------------------------------------
    # WRITE SIDE — lock-free prepare + store-owned short apply locks.
    # ------------------------------------------------------------------
    async def commit(
        self,
        task: Task,
        experience: Experience,
        verdict,  # TaskVerdict (avoid import cycle)
        assets_in_play: Optional[dict] = None,
    ) -> Experience:
        """Task-level commit: memory distillation, then skill/tool creation.

        Skills and tools are created only here, from the whole trajectory of a
        task that passed (see ouroboros.runtime.task_assets).
        """
        if self._task_end_feedback():
            if not (experience.asset_review or {}).get("completed"):
                experience.asset_review = {"status": "no_task_review_context", "completed": False}
            return experience
        experience = await self._commit_memory(task, experience, verdict, assets_in_play)
        try:
            production = await self.create_task_assets(task, experience, verdict)
        except asyncio.CancelledError:
            raise
        except Exception as e:  # noqa: BLE001 - asset creation must not fail a task
            logger.warning(f"Manager.commit asset creation failed: {e}")
            production = {"error": str(e)[:200]}
        experience.asset_production = production
        return experience

    @staticmethod
    def task_keywords(experience: Experience) -> list[str]:
        """Planner keywords of the whole task: task level, then every subtask's."""
        out = list(getattr(experience, "keywords", None) or [])
        for record in getattr(experience, "subtask_records", None) or []:
            if isinstance(record, dict):
                out.extend(k for k in record.get("keywords") or [] if isinstance(k, str))
        return out

    async def _commit_memory(
        self,
        task: Task,
        experience: Experience,
        verdict,
        assets_in_play: Optional[dict] = None,
    ) -> Experience:
        """Task-level memory distillation + failure tip.

        The TaskVerdict carries no asset rulings.

        `assets_in_play` (memories/skills aggregated across this task's subtasks)
        is forwarded to the distiller so the task-level distill also looks at
        what already exists before writing.
        """
        principles: list[str] = []
        # Read-only (test) mode OR memory freeze: skip ALL task-level memory
        # writes (and the distill LLM call). Read-only is the stricter gate —
        # a test run must not write anything.
        if self._readonly or self._freeze.memory:
            experience.distilled_principles = principles
            return experience

        # CRITICAL FIX: Discard distilled memory from failed tasks with ground truth.
        # When a task has verifiable correctness (ground_truth is not None) and fails,
        # any lessons distilled from its trajectory are likely harmful—they encode
        # patterns that led to failure. Writing them would pollute the memory vault
        # and degrade performance on subsequent tasks. This safeguard prevents that
        # by short-circuiting the distill and write path for failed tasks.
        outcome = getattr(verdict, "outcome", None)
        if task.ground_truth is not None and outcome != TaskOutcome.SUCCESS:
            logger.info(
                f"Task {task.id} failed with ground truth (outcome={outcome}). "
                f"Discarding distilled memory to prevent harmful pattern injection."
            )
            experience.distilled_principles = []
            return experience

        if self._memory_vault is not None:
            # Distill reusable insights from the trajectory (success or fail).
            # Every outcome goes through the same distillation — including a
            # zero-action failure. Do not special-case any of them with a
            # hardcoded lesson string: a written-in constant is not a distilled
            # lesson and defeats the point of self-evolution.
            try:
                candidates = await self._memory_vault.distill_candidates(
                    experience, assets_in_play=assets_in_play
                )
                task_words = keyword_words(self.task_keywords(experience))
                for mem in candidates:
                    mem.keyword_pack = list(task_words)
                    try:
                        prepared = await self._memory_vault.prepare_store_deduped(mem)
                        result = await self._memory_vault.apply_prepared_write(prepared)
                        if result.value is not None:
                            principles.append(result.value.content)
                    except asyncio.CancelledError:
                        raise
                    except Exception as e:
                        logger.warning(f"Manager.commit candidate write failed: {e}")
            except Exception as e:
                logger.warning(f"Manager.commit distill failed: {e}")

        # Persist the Judge's task-level failure tip as a reusable memory
        # (deterministic; only produced when outcome != success).
        # NOTE: This path is now unreachable for failed tasks with ground truth,
        # because the safeguard above (line 1166) returns early. Failure tips are
        # only written for tasks without ground truth (e.g., open-ended exploration).
        tip = (getattr(verdict, "memory", "") or "").strip()
        if tip and self._memory_vault is not None:
            try:
                mem = Memory(
                    type=MemoryType.STRATEGIC,
                    content=tip,
                    source_task_id=task.id,
                    usage_mode=MemoryUsageMode.ON_DEMAND,
                    keyword_pack=keyword_words(self.task_keywords(experience)),
                )
                prepared = await self._memory_vault.prepare_store_deduped(mem)
                result = await self._memory_vault.apply_prepared_write(prepared)
                if result.value is not None and result.value.content not in principles:
                    principles.append(result.value.content)
            except asyncio.CancelledError:
                raise
            except Exception as e:
                logger.warning(f"Manager.commit failed to persist failure tip: {e}")

        experience.distilled_principles = principles
        return experience

    async def _execute_asset_verdicts(
        self, verdict, executed: Optional[list[dict[str, Any]]] = None,
        task: Optional[Task] = None,
    ) -> dict[str, int]:
        """Execute the Judge's per-subtask keep/amend rulings.

        Subtask-level RETIRE is intentionally NOT honored here: a single subtask
        is too narrow a view to delete a shared asset. Any stray retire ruling is
        downgraded to keep and traced (the harm signal still flows to governance
        via the per-memory contribution attribution). Asset REMOVAL happens only
        in periodic governance (govern_memory_assets), which weighs cross-task
        accumulated evidence and prefers scope-amend over retirement.

        Safety invariants (structural, not parameters):
        - builtin/user tools are NEVER deleted or code-mutated.
        - base (seed) assets are NEVER hard-deleted or mutated in place; an amend
          on a base asset FORKS a new evolved asset and leaves base intact.

        Appends a structured record of each executed action to `executed`.
        """
        if executed is None:
            executed = []
        report = {
            "memories_retired": 0, "skills_retired": 0, "tools_retired": 0,
            "memories_amended": 0, "skills_amended": 0, "tools_amended": 0,
        }
        verdicts = getattr(verdict, "asset_verdicts", None) or []

        for av in verdicts:
            if av.action == AssetAction.AMEND:
                await self._amend_asset(av, report, executed, task)
                continue
            if av.action != AssetAction.RETIRE:
                continue

            # SUBTASK-LEVEL RETIRE IS DISABLED BY DESIGN. A single subtask is too
            # narrow a view to delete a SHARED asset that may be load-bearing on
            # other cases. Removal is decided ONLY by periodic governance, which
            # weighs cross-task accumulated evidence (useful/harmful counts) and
            # prefers scope-amend over retirement. Any stray retire ruling is
            # DOWNGRADED to keep here, with a trace. The harm signal is not lost:
            # the Judge's per-memory `contribution` is recorded separately (see
            # record_memory_feedback) and is what feeds governance.
            kind = (
                "memory" if av.kind == AssetKind.MEMORY
                else "skill" if av.kind == AssetKind.SKILL
                else "tool"
            )
            executed.append({
                "kind": kind, "ref": av.ref,
                "action": "retire_downgraded_to_keep",
                "evidence": (getattr(av, "evidence", "") or "")[:200],
            })
            logger.info(
                f"Manager: Judge ruled retire on {kind} {str(av.ref)[:8]}...; "
                f"downgraded to keep (subtask-level retire disabled; governance "
                f"decides removal on cross-task evidence)"
            )

        return report

    # ------------------------------------------------------------------
    # AMEND execution (repair a valuable-but-flawed asset, base-safe)
    # ------------------------------------------------------------------

    @staticmethod
    def _matches_reviewed_asset(av, item) -> bool:
        expected = getattr(av, "expected_content_fingerprint", "")
        if not expected:
            return True
        try:
            return expected == asset_content_fingerprint(av.kind.value, item)
        except (OSError, ValueError, TypeError):
            return False

    @staticmethod
    def _applied_asset_content(kind, item, **fallback) -> dict:
        try:
            return asset_content_view(kind, item)
        except (OSError, ValueError, TypeError):
            return fallback

    async def _amend_asset(
        self, av, report: dict[str, int], executed: list[dict[str, Any]],
        task: Optional[Task] = None,
    ) -> None:
        """Apply the Judge's amend ruling via structured diff ops (amendments).

        Legacy fallback: if amendments is empty but av.amended_content is set,
        use it as a whole-text replacement. Each path is base-safe (base -> fork)
        and fail-safe (error -> keep).
        """
        amendments = getattr(av, "amendments", None) or []
        amended_content = (getattr(av, "amended_content", "") or "").strip()
        if not amendments and not amended_content:
            return  # parser already downgrades empty amends to keep
        try:
            if av.kind == AssetKind.MEMORY and self._memory_vault is not None:
                await self._amend_memory(av, amendments, amended_content, report, executed, task)
            elif av.kind == AssetKind.TOOL and self._tool_registry is not None:
                await self._amend_tool(av, amendments, amended_content, report, executed)
            elif av.kind == AssetKind.SKILL and self._skill_packer is not None:
                # The Judge sees a clipped body, so a whole-text replacement
                # from it would drop the unseen part. Only quoted edits apply.
                if amendments:
                    await self._amend_skill(av, amendments, "", report, executed)
        except asyncio.CancelledError:
            raise
        except Exception as e:  # noqa: BLE001 — amend must never break the run
            executed.append({"kind": av.kind.value, "ref": av.ref,
                             "action": "failed", "evidence": str(e)[:120]})
            logger.warning(f"Manager: amend on {av.kind.value} {av.ref} failed: {e}")

    @staticmethod
    def _memory_fork_carrier_id(base_id: str) -> str:
        """Deterministic id of the SINGLE evolved carrier forked from a base memory.

        Mirrors the skill side's ``{base}_amended`` single-carrier convention
        (see SkillPacker.amend). A skill has a human name to build the carrier
        name from; a memory only has a uuid, so we derive a STABLE uuid5 from the
        base id. Because it is deterministic, every amend of the same base maps
        to the SAME carrier id — so we can look it up and update it in place
        instead of breeding a fresh near-duplicate fork on each amend.
        """
        return str(uuid.uuid5(uuid.NAMESPACE_URL, f"ouroboros:memory:{base_id}:amended"))

    async def _amend_memory(
        self, av, amendments: list[dict], amended_content: str,
        report: dict[str, int],
        executed: list[dict[str, Any]], task: Optional[Task] = None,
    ) -> None:
        """Amend a memory via structured diff (or legacy full replacement).

        evolved -> apply diff IN PLACE (preserve id/score/access_count, recompute
            embedding, upsert). NO delete-and-recreate.
        base -> apply diff to a copy, store as a new evolved entry (base original
            untouched). Uses the same "single fork carrier" pattern as the skill
            side (SkillPacker.amend's ``{base}_amended``): a base yields at most
            ONE evolved carrier (deterministic uuid5 of the base id). If that
            carrier already exists from a prior amend, UPDATE it in place (bump
            amend_count) rather than breeding a fresh near-duplicate fork.
        """
        vault = self._memory_vault
        original = await vault.get(av.ref)
        if original is None:
            executed.append({"kind": "memory", "ref": av.ref,
                             "action": "not_found", "evidence": av.evidence})
            return
        if not self._matches_reviewed_asset(av, original):
            executed.append({"kind": "memory", "ref": av.ref,
                             "action": "stale_review", "evidence": "memory changed after review"})
            return
        prov = getattr(original, "provenance", None)
        is_base = getattr(prov, "value", prov) == "base"

        # Resolve new content: structured diff (preferred) or legacy fallback.
        if amendments:
            new_content, applied = text_patch.apply_op_diff(original.content, amendments)
            if applied == 0:
                # The Judge ruled AMEND but every diff op missed its target (the
                # text drifted from what the Judge saw, often after a prior
                # amend). Fail-safe keeps the original, but we record a DISTINCT
                # action — not plain "keep" — so this "failed surgery" is a
                # visible, countable signal instead of looking like a successful
                # no-op. Lets later governance see amend rulings that never landed.
                executed.append({"kind": "memory", "ref": av.ref,
                                 "action": "amend_target_miss",
                                 "evidence": "all amendment ops missed target; keeping original"})
                return
        else:
            new_content = amended_content  # legacy fallback (full replacement)
        if not new_content or not new_content.strip():
            executed.append({"kind": "memory", "ref": av.ref,
                             "action": "keep", "evidence": "amended content empty; keeping"})
            return

        if is_base:
            # Single fork carrier: a base memory yields at MOST one evolved fork
            # (deterministic uuid5 of the base id — the memory analogue of the
            # skill side's {base}_amended). Base original is never mutated.
            carrier_id = self._memory_fork_carrier_id(av.ref)
            existing_fork = await vault.get(carrier_id)
            if existing_fork is not None:
                # Second+ amend of this base: UPDATE the existing fork in place
                # (preserve its id/score/access_count and accumulated counts),
                # bumping amend_count — same discipline as the evolved branch —
                # instead of breeding another near-duplicate fork.
                existing_fork.amend_count = (
                    int(getattr(existing_fork, "amend_count", 0) or 0) + 1
                )
                if self._supports_store_seam(
                    vault, "prepare_update_in_place", "apply_prepared_update"
                ):
                    prepared = await vault.prepare_update_in_place(
                        existing_fork, new_content
                    )
                    result = await vault.apply_prepared_update(prepared)
                    if result.value is None:
                        return
                    applied_memory = result.value
                else:
                    await vault.update_in_place(existing_fork, new_content)
                    applied_memory = existing_fork.model_copy(update={"content": new_content})
                report["memories_amended"] += 1
                executed.append({"kind": "memory", "ref": av.ref,
                                 "action": "amended_fork_base_update",
                                 "new_ref": existing_fork.id,
                                 "evidence": av.evidence,
                                 **self._applied_asset_content("memory", applied_memory, content=new_content)})
                logger.info(
                    f"Manager: amended base memory {av.ref[:8]}... -> UPDATED "
                    f"existing evolved fork {existing_fork.id[:8]}... "
                    f"(amend_count={existing_fork.amend_count}; base preserved)"
                )
            else:
                # First amend of this base: fork the single carrier at the
                # deterministic id so subsequent amends resolve back to it.
                new_mem = Memory(
                    id=carrier_id,
                    type=original.type,
                    content=new_content,
                    provenance=Provenance.EVOLVED,
                    source_task_id=(task.id if task is not None
                                    else getattr(original, "source_task_id", None)),
                    usage_mode=MemoryUsageMode.ON_DEMAND,
                )
                if self._supports_store_seam(
                    vault, "prepare_store_deduped", "apply_prepared_write"
                ):
                    prepared = await vault.prepare_store_deduped(new_mem)
                    if getattr(av, "expected_content_fingerprint", "") and (
                        prepared.decision not in {"plain", "new", "fallback"}
                        or prepared.fresh.content != new_content
                    ):
                        executed.append({"kind": "memory", "ref": av.ref,
                                         "action": "unreviewed_merge_skipped",
                                         "evidence": "base fork dedup changed the reviewed amendment"})
                        return
                    result = await vault.apply_prepared_write(prepared)
                    if result.value is None:
                        return
                    new_mem = result.value
                else:
                    await vault.store(new_mem)
                report["memories_amended"] += 1
                executed.append({"kind": "memory", "ref": av.ref,
                                 "action": "amended_fork_base", "new_ref": new_mem.id,
                                 "evidence": av.evidence,
                                 **self._applied_asset_content("memory", new_mem, content=new_content)})
                logger.info(
                    f"Manager: amended base memory {av.ref[:8]}... -> forked evolved "
                    f"{new_mem.id[:8]}... (base preserved)"
                )
        else:
            # In-place update: preserve id, score, access_count. Bump amend_count
            # BEFORE update_in_place so the incremented tally rides the SAME
            # upsert as the new body (model_dump persists the whole memory) —
            # no extra write, no read-modify-write race. This is a pure signal
            # for the Judge's discipline hint; it never freezes the memory.
            original.amend_count = int(getattr(original, "amend_count", 0) or 0) + 1
            if self._supports_store_seam(
                vault, "prepare_update_in_place", "apply_prepared_update"
            ):
                prepared = await vault.prepare_update_in_place(original, new_content)
                result = await vault.apply_prepared_update(prepared)
                if result.value is None:
                    return
                original.content = result.value.content
                original.embedding = result.value.embedding
                applied_memory = result.value
            else:
                await vault.update_in_place(original, new_content)
                applied_memory = original.model_copy(update={"content": new_content})
            report["memories_amended"] += 1
            executed.append({"kind": "memory", "ref": av.ref,
                             "action": "amended", "new_ref": av.ref,
                             "evidence": av.evidence,
                             **self._applied_asset_content("memory", applied_memory, content=new_content)})
            logger.info(
                f"Manager: amended memory {av.ref[:8]}... in place "
                f"(amend_count={original.amend_count}; Judge: {av.evidence[:80]})"
            )

    @staticmethod
    def _read_tool_code(entry) -> str:
        """Current source text of a tool, or "" when it cannot be read.

        Returning "" makes the caller fall back to the legacy full-replacement
        path rather than refusing outright; the read failure is logged so a
        silently-skipped structured amend is traceable.
        """
        code_path = getattr(entry, "code_path", None)
        if not code_path:
            logger.warning(
                f"Manager: tool '{getattr(entry, 'name', '?')}' has no code_path; "
                f"cannot apply structured amendments"
            )
            return ""
        try:
            return Path(code_path).read_text(encoding="utf-8")
        except Exception as e:  # noqa: BLE001 - unreadable code must not kill commit
            logger.warning(
                f"Manager: failed to read tool code at {code_path}: {e}; "
                f"falling back to legacy full replacement"
            )
            return ""

    async def _amend_tool(
        self, av, amendments: list[dict], amended_content: str,
        report: dict[str, int],
        executed: list[dict[str, Any]],
    ) -> None:
        """Edit tool guidance separately from sandbox-validated Python code.

        Legacy prose ops edit the description; quoted source ops and legacy
        full-code replacements retain the code path. Seed tools stay protected.
        """
        entry = self._tool_registry.get(av.ref)
        if entry is None:
            executed.append({"kind": "tool", "ref": av.ref,
                             "action": "not_found", "evidence": av.evidence})
            return
        source_content = self._applied_asset_content("tool", entry)
        if not self._matches_reviewed_asset(av, source_content):
            executed.append({"kind": "tool", "ref": av.ref,
                             "action": "stale_review", "evidence": "tool changed after review"})
            return
        prov = getattr(entry, "provenance", "evolved")
        # Structural invariant, aligned with _retire_tool: builtin/user tools are
        # never code-mutated. A base-provenance SYNTHESIZED tool is still
        # forkable (base stays untouched), but a builtin seed is not: its code
        # is native engine dispatch, not a file we may rewrite.
        if entry.source.value != "synthesized":
            executed.append({"kind": "tool", "ref": av.ref,
                             "action": "refused_builtin",
                             "evidence": f"{entry.source.value} tool is protected"})
            logger.info(
                f"Manager: Judge ruled amend on non-synthesized tool "
                f"'{av.ref}' ({entry.source.value}); refusing (structural guard)"
            )
            return
        amendment_target = getattr(av, "amendment_target", None)
        existing_code = ""
        if amendment_target is None:
            if amended_content:
                amendment_target = "code"  # historical full-source replacement
            else:
                targets = [
                    op.get("target", "") for op in amendments
                    if op.get("op") in ("replace", "remove") and op.get("target")
                ]
                if targets:
                    existing_code = self._read_tool_code(entry)
                amendment_target = (
                    "code" if any(
                        target in existing_code and target not in entry.description
                        for target in targets
                    ) else "description"
                )
        if amendment_target == "description":
            if prov == "base":
                executed.append({"kind": "tool", "ref": av.ref,
                                 "action": "refused_base",
                                 "evidence": "base/seed tool description is protected"})
                return
            expected = getattr(av, "expected_content_fingerprint", "")
            if expected:
                if not self._supports_store_seam(self._tool_registry, "amend_description_async"):
                    executed.append({"kind": "tool", "ref": av.ref, "action": "keep",
                                     "evidence": "registry cannot apply a version-checked description amendment"})
                    return
                if amendments:
                    description, applied = text_patch.apply_op_diff(entry.description, amendments)
                else:
                    description, applied = amended_content, bool(amended_content)
                if not applied or not description.strip() or description == entry.description:
                    executed.append({"kind": "tool", "ref": av.ref, "action": "keep",
                                     "evidence": "description amendment made no usable change"})
                    return
                result = await self._tool_registry.amend_description_async(
                    av.ref, description.strip(), expected_fingerprint=expected,
                )
                if result.value is None:
                    executed.append({"kind": "tool", "ref": av.ref, "action": "stale_review",
                                     "evidence": "tool changed before description amendment"})
                    return
                report["tools_amended"] += 1
                executed.append({"kind": "tool", "ref": av.ref, "action": "amended",
                                 "amendment_target": "description", "new_ref": av.ref,
                                 "evidence": av.evidence,
                                 "validation": {"kind": "text_diff", "passed": True, "functional_execution": False},
                                 **{**source_content, "description": result.value.description}})
                return
            async with store_write_lock(self._tool_registry):
                current = self._tool_registry.get(av.ref)
                if (current is None or current.description != entry.description
                        or not self._matches_reviewed_asset(av, current)):
                    executed.append({"kind": "tool", "ref": av.ref, "action": "keep",
                                     "evidence": "tool description changed before amendment"})
                    return
                if amendments:
                    description, applied = text_patch.apply_op_diff(
                        current.description, amendments
                    )
                else:
                    description, applied = amended_content, bool(amended_content)
                if not applied or not description.strip() or description == current.description:
                    executed.append({"kind": "tool", "ref": av.ref, "action": "keep",
                                     "evidence": "description amendment made no usable change"})
                    return
                self._tool_registry.register(current.model_copy(update={
                    "description": description.strip(), "updated_at": now_iso(),
                }))
            report["tools_amended"] += 1
            executed.append({"kind": "tool", "ref": av.ref, "action": "amended",
                             "amendment_target": "description", "new_ref": av.ref,
                             "evidence": av.evidence,
                             "validation": {"kind": "text_diff", "passed": True, "functional_execution": False},
                             **{**source_content, "description": description.strip()}})
            return
        forge = self._tool_forge
        if forge is None or not hasattr(forge, "test_code"):
            executed.append({"kind": "tool", "ref": av.ref, "action": "failed",
                             "evidence": "no tool_forge to validate amended code"})
            return

        # Resolve new code: structured diff or legacy full replacement.
        # ToolEntry stores only a path (`code`, the text, lives on PreparedTool),
        # so the current source has to be read off disk before a diff can apply.
        existing_code = existing_code or self._read_tool_code(entry)
        if amendments and existing_code:
            new_code, applied = text_patch.apply_op_diff(existing_code, amendments)
            if applied == 0:
                executed.append({"kind": "tool", "ref": av.ref, "action": "keep",
                                 "evidence": "all amendment ops missed target; keeping"})
                return
        else:
            new_code = amended_content  # legacy fallback
        if not new_code or not new_code.strip():
            executed.append({"kind": "tool", "ref": av.ref, "action": "keep",
                             "evidence": "amended code empty; keeping"})
            return

        if self._supports_store_seam(forge, "check_code"):
            ok, err = forge.check_code(new_code, run_via=getattr(entry, "run_via", ""))
        else:
            ok, err = forge.test_code(new_code)
        if not ok:
            executed.append({"kind": "tool", "ref": av.ref, "action": "keep",
                             "evidence": f"amend rejected: code failed sandbox ({err[:80]})"})
            logger.info(f"Manager: amended tool '{av.ref}' code failed sandbox; keeping original")
            return
        if self._supports_store_seam(
            forge, "prepare_amended_code"
        ) and self._supports_store_seam(
            self._tool_registry, "apply_prepared_tool"
        ):
            prepared = forge.prepare_amended_code(
                new_code, source=entry, tags=["amended"]
            )
            if prepared is None:
                new_entry = None
            else:
                result = await self._tool_registry.apply_prepared_tool(prepared)
                new_entry = result.value
        else:
            new_entry = forge.register_from_code(
                new_code, fallback_description=entry.description, tags=["amended"]
            )
        if new_entry is None:
            executed.append({"kind": "tool", "ref": av.ref, "action": "keep",
                             "evidence": "amend rejected: meta extraction failed"})
            return
        report["tools_amended"] += 1
        applied_content = self._applied_asset_content("tool", {
            **(new_entry.model_dump(mode="json") if isinstance(new_entry, ToolEntry) else source_content),
            "code": new_code,
        })
        applied_content["validation"] = {
            "kind": "syntax_and_adapter" if getattr(entry, "run_via", "") else "isolated_import_and_metadata",
            "passed": True, "functional_execution": False,
        }
        if prov == "base":
            executed.append({"kind": "tool", "ref": av.ref,
                             "action": "amended_fork_base", "new_ref": new_entry.name,
                             "evidence": av.evidence, **applied_content})
            logger.info(f"Manager: amended base tool '{av.ref}' -> forked evolved '{new_entry.name}'")
        else:
            executed.append({"kind": "tool", "ref": av.ref,
                             "action": "amended", "new_ref": new_entry.name,
                             "evidence": av.evidence, **applied_content})
            logger.info(f"Manager: amended tool '{av.ref}' -> '{new_entry.name}'")

    async def _amend_skill(
        self, av, amendments: list[dict], amended_content: str,
        report: dict[str, int],
        executed: list[dict[str, Any]],
    ) -> None:
        """Amend a skill's instructions via structured diff (or legacy fallback).

        evolved -> apply diff to existing instructions, overwrite in place.
        base -> apply diff to base instructions, fork to single evolved carrier.
        """
        packer = self._skill_packer
        existing = packer.get_skill(av.ref)
        if existing is None:
            executed.append({"kind": "skill", "ref": av.ref,
                             "action": "not_found", "evidence": av.evidence})
            return
        if not self._matches_reviewed_asset(av, existing):
            executed.append({"kind": "skill", "ref": av.ref,
                             "action": "stale_review", "evidence": "skill changed after review"})
            return

        # Resolve new instructions: structured diff or legacy full replacement.
        existing_instructions = getattr(existing, "instructions", "") or ""
        if amendments and existing_instructions:
            new_instructions, applied = text_patch.apply_op_diff(
                existing_instructions, amendments
            )
            if applied == 0:
                executed.append({"kind": "skill", "ref": av.ref, "action": "keep",
                                 "evidence": "all amendment ops missed target; keeping"})
                return
        else:
            new_instructions = amended_content  # legacy fallback

        is_base = getattr(existing, "provenance", "evolved") == "base"
        if self._supports_store_seam(
            packer, "prepare_amend", "apply_prepared_amend"
        ):
            prepared = await packer.prepare_amend(av.ref, new_instructions)
            if prepared is None:
                new_entry = None
            else:
                result = await packer.apply_prepared_amend(prepared)
                new_entry = result.value
        else:
            new_entry = await packer.amend(av.ref, new_instructions)
        if new_entry is None:
            executed.append({"kind": "skill", "ref": av.ref, "action": "keep",
                             "evidence": "amend rejected: empty corrected instructions"})
            return
        report["skills_amended"] += 1
        if is_base:
            executed.append({"kind": "skill", "ref": av.ref,
                             "action": "amended_fork_base", "new_ref": new_entry.name,
                             "evidence": av.evidence,
                             "validation": {"kind": "text_diff_and_store_revision", "passed": True, "functional_execution": False},
                             **self._applied_asset_content("skill", new_entry, instructions=new_instructions)})
            logger.info(f"Manager: amended base skill '{av.ref}' -> forked evolved '{new_entry.name}'")
        else:
            executed.append({"kind": "skill", "ref": av.ref,
                             "action": "amended", "new_ref": new_entry.name,
                             "evidence": av.evidence,
                             "validation": {"kind": "text_diff_and_store_revision", "passed": True, "functional_execution": False},
                             **self._applied_asset_content("skill", new_entry, instructions=new_instructions)})
            logger.info(f"Manager: amended skill '{av.ref}' (overwritten)")

    async def _is_base_memory(self, memory_id: str) -> bool:
        """True if the memory is a base (seed) asset — protected from deletion.

        Consults the authoritative store (not the Judge's in-play snapshot) so a
        stale/forged provenance in the ruling cannot bypass the whitelist.
        Fail-safe: on any lookup error, assume base (prefer under-deletion).
        """
        if self._memory_vault is None:
            return False
        getter = getattr(self._memory_vault, "get", None)
        if getter is None:
            return False
        try:
            mem = await getter(memory_id)
        except Exception as e:  # noqa: BLE001
            logger.warning(f"Manager: base-memory check failed for {memory_id}: {e}; treating as base")
            return True
        if mem is None:
            return False
        prov = getattr(mem, "provenance", None)
        return getattr(prov, "value", prov) == "base"

    def _is_base_skill(self, skill_name: str) -> bool:
        """True if the skill is a base (seed) asset — protected from deletion."""
        if self._skill_packer is None:
            return False
        skill = self._skill_packer.get_skill(skill_name)
        if skill is None:
            return False
        return getattr(skill, "provenance", "evolved") == "base"

    async def _retire_tool(
        self, av, report: dict[str, int], executed: list[dict[str, Any]]
    ) -> None:
        """Retire an evolved tool with its skill cascade (asset_lifecycle)."""
        outcome = await asset_lifecycle.retire_tool(
            self._tool_registry, self._skill_packer, av.ref,
            reason=getattr(av, "evidence", "") or "governance",
            vault=self._memory_vault,
        )
        for item in outcome["cascade"]:
            if item["kind"] == "skill" and item["action"] == "retired":
                report["skills_retired"] = report.get("skills_retired", 0) + 1
                executed.append({"kind": "skill", "ref": item["name"],
                                 "action": "cascade_retired",
                                 "evidence": f"relied on retired tool '{av.ref}'"})
        status = outcome["status"]
        if status == "retired":
            report["tools_retired"] = report.get("tools_retired", 0) + 1
            executed.append({"kind": "tool", "ref": av.ref, "action": "retired",
                             "evidence": getattr(av, "evidence", "")})
        else:
            executed.append({"kind": "tool", "ref": av.ref, "action": status,
                             "evidence": getattr(av, "evidence", "")})

    async def commit_subtask(
        self,
        task: Task,
        subtask_desc: str,
        subtask_steps: list,
        subtask_answer: Optional[str],
        verdict=None,  # SubtaskVerdict (avoid import cycle)
        injected_memory_ids: Optional[list[str]] = None,
        distilled_lessons: Optional[list[dict]] = None,
        is_final_adjudication: bool = False,
        keywords: Optional[list[str]] = None,
    ) -> dict[str, Any]:
        """Per-subtask asset lifecycle (the ONLY place assets are cleaned).

        Driven by the Judge's SubtaskVerdict for THIS subtask. In one place:
        - score tools by this subtask's asset verdicts (ordering prior only),
        - execute the Judge's keep/retire rulings (hard delete, builtin-guarded,
          skill cascade),
        - write distilled lessons into memory (produced by Manager in parallel),
        - close the memory-feedback loop for injected memories.

        Skills and tools are NOT created here: a subtask's success is the
        Judge's view of one step. They come from the whole task in commit().

        ``is_final_adjudication`` marks the terminal synthesis subtask (the last
        layer's sink: it aggregates upstream conclusions and emits the final
        answer, and no other subtask depends on it). Its ``subtask_outcome`` is
        success-by-construction — it can almost always emit a well-formed answer
        regardless of whether the underlying reasoning was right — so that
        "success" must NOT be used as a downstream-feeding reward. For such a
        subtask we skip the outcome-driven steps: the memory-feedback outcome leg
        (step 4) and skill packing / tool forging (steps 5/6). Preserved: tool
        scoring (step 1), the Judge's keep/retire rulings (step 2, incl.
        executed_retirements), distilled lessons (step 3), and the Judge's
        GT-aware useful/harmful memory attribution (an independent supervision
        signal, still applied in step 4).

        Returns a report dict: {packed_skills, executed_retirements,
        distilled_lessons, retire_counts}.
        """
        report: dict[str, Any] = {
            "packed_skills": [],
            "executed_retirements": [],
            "distilled_lessons": [],
            "retire_counts": {"memories_retired": 0, "skills_retired": 0, "tools_retired": 0},
        }

        # Read-only (frozen) mode: the pool must not EVOLVE, but it still records
        # what the assets did. Only the Judge's contribution markers pass through
        # (tools, skills, memories), each mirrored into the frozen_* counters.
        # Usage scoring, retire/amend, lesson writes and packing stay blocked.
        if self._readonly:
            if verdict is not None:
                await self._record_tool_contributions_async(verdict)
                await self._record_skill_contributions_async(verdict)
                await self._record_frozen_memory_markers(
                    verdict, injected_memory_ids or [], subtask_answer, task,
                )
            return report

        if self._task_end_feedback():
            # Runtime observations remain factual; Judge opinions wait for the
            # completed episode's objective feedback.
            await self._score_tools_steps_async(subtask_steps, SimpleNamespace(asset_verdicts=[]))
            if injected_memory_ids:
                await self.record_memory_feedback(
                    injected_memory_ids, False, {}, record_outcome=False,
                )
            return report

        # 1. Tool scoring (ordering prior) under the registry's own short lock,
        # plus the Judge's usefulness attribution (useful/harmful) for governance.
        if verdict is not None:
            await self._score_tools_steps_async(subtask_steps, verdict)
            await self._record_tool_contributions_async(verdict)
            await self._record_skill_contributions_async(verdict)

        # 2. Execute keep/retire/amend. Slow amend prepare work happens outside
        # store locks; each apply method acquires only its owning store lock.
        if verdict is not None:
            executed: list[dict[str, Any]] = []
            counts = await self._execute_asset_verdicts(verdict, executed, task=task)
            report["executed_retirements"] = executed
            report["retire_counts"] = counts
            if any(counts.values()):
                logger.info(f"Manager.commit_subtask retirements: {counts}")

        # 3. Write distilled lessons (prepare outside, apply one-by-one).
        if distilled_lessons and not self._freeze.memory:
            report["distilled_lessons"] = await self._write_distilled_lessons(
                task, distilled_lessons, keywords=keywords
            )

        # 4. Memory feedback loop.
        if injected_memory_ids:
            await self.record_memory_feedback(
                injected_memory_ids,
                self._subtask_succeeded(verdict, subtask_answer),
                self._memory_contributions(verdict, task),
                record_outcome=not is_final_adjudication,
            )

        return report

    async def _record_frozen_memory_markers(
        self, verdict, injected_memory_ids: list[str],
        subtask_answer: Optional[str], task=None,
    ) -> None:
        """Frozen-mode leg: record only the markers, never the score movement.

        ``record_outcome=False`` keeps score/success/failure untouched; only the
        injection tally and the useful/harmful (+ frozen_*) counters move.
        """
        contributions = self._memory_contributions(verdict, task)
        marked = [mid for mid in injected_memory_ids if mid in contributions]
        if not marked:
            return
        await self.record_memory_feedback(
            marked,
            self._subtask_succeeded(verdict, subtask_answer),
            contributions,
            record_outcome=False,
            frozen=True,
        )

    @staticmethod
    def _subtask_succeeded(verdict, subtask_answer: Optional[str]) -> bool:
        """Whether this subtask chain counts as successful.

        Prefer the Judge's semantic subtask_outcome; fall back to the cheap
        heuristic (non-empty, not a pure error string) when no verdict.
        """
        if verdict is not None:
            return getattr(verdict, "subtask_outcome", None) == TaskOutcome.SUCCESS
        return bool(subtask_answer) and not subtask_answer.strip().lower().startswith("error")

    def _memory_contributions(self, verdict, task=None) -> dict[str, dict]:
        """memory id -> {label, note, severity} per non-neutral memory verdict."""
        out: dict[str, dict] = {}
        if verdict is None:
            return out
        for av in getattr(verdict, "asset_verdicts", []):
            if (getattr(av, "kind", None) == AssetKind.MEMORY
                    and getattr(av, "contribution", "neutral") != "neutral"):
                out[av.ref] = {
                    "label": av.contribution,
                    "note": getattr(av, "evidence", "") or "",
                    "severity": self._contribution_severity(av, task),
                    "expected_fingerprint": getattr(av, "expected_content_fingerprint", ""),
                }
        return out

    def _contribution_severity(self, asset_verdict, task=None) -> float:
        """How badly a HARMFUL asset misled this subtask. 1.0 = rate every harm
        the same, which is the core's position: weighing one wrong answer against
        another requires knowing the answer space, which only a domain knows.

        A domain subclass overrides this to pair the verdict's
        ``contribution_target`` with the case's correct answer.
        """
        return 1.0

    async def _tool_already_covered(self, new_description: str, exclude_name: str = "") -> bool:
        """True if an existing evolved tool already covers this capability.

        Compares the NEW tool's description against every existing evolved tool's
        description by embedding cosine similarity, falling back to token overlap
        when no embedding client is available. Conservative (returns True only on
        >= threshold overlap). Never raises.

        exclude_name: skip this tool name (the just-forged tool, already registered).
        """
        if self._tool_registry is None:
            return False
        try:
            threshold = get_settings().manager.evolution.tool_forge.dedup_overlap

            # Every registered tool, seeds included: a forged copy of a seed
            # capability is as redundant as a copy of an evolved one.
            evolved_tools = []
            for t in self._tool_registry.list_all():
                if exclude_name and getattr(t, "name", "") == exclude_name:
                    continue
                desc = (getattr(t, "description", "") or "").strip()
                if desc:
                    evolved_tools.append(desc)
            if not evolved_tools or not (new_description or "").strip():
                return False

            # Try embedding cosine similarity (preferred path).
            embedding_client = self._get_embedding_client()
            if embedding_client is not None:
                new_vec = await embedding_client.embed_single(new_description)
                existing_vecs = await embedding_client.embed(evolved_tools)
                for vec in existing_vecs:
                    cosine = cosine_similarity(new_vec, vec)
                    if cosine >= threshold:
                        return True
                return False

            # Fallback: token overlap (only when no embedding client).
            new_tokens = set(new_description.lower().split())
            for desc in evolved_tools:
                existing_tokens = set(desc.lower().split())
                if not existing_tokens:
                    continue
                denom = max(len(new_tokens), len(existing_tokens))
                overlap = len(new_tokens & existing_tokens) / denom
                if overlap >= threshold:
                    return True
            return False
        except Exception as e:
            logger.warning(f"Manager._tool_already_covered check failed: {e}")
            return False

    async def _score_tools_steps_async(self, subtask_steps: list, verdict) -> None:
        """Async scoring seam using the registry-owned short lock."""
        if self._tool_registry is None:
            return
        penalized_tools = {
            av.ref
            for av in getattr(verdict, "asset_verdicts", [])
            if (
                getattr(av, "kind", None)
                and av.kind.value == "tool"
                and av.action in (AssetAction.RETIRE, AssetAction.AMEND)
            )
        }
        use_async = self._supports_store_seam(
            self._tool_registry, "record_usage_async"
        )
        for step in subtask_steps:
            tool_name = getattr(step, "tool_name", None)
            if not tool_name:
                continue
            tr = getattr(step, "tool_result", None)
            success = (
                tool_name not in penalized_tools
                and bool(getattr(tr, "success", True))
                and not getattr(tr, "error", "")
            )
            try:
                if use_async:
                    await self._tool_registry.record_usage_async(
                        tool_name, success=success
                    )
                else:
                    self._tool_registry.record_usage(tool_name, success=success)
            except asyncio.CancelledError:
                raise
            except Exception as e:
                logger.warning(
                    f"Manager.commit_subtask tool scoring failed for "
                    f"{tool_name}: {e}"
                )

    async def _record_tool_contributions_async(self, verdict) -> None:
        """Accumulate the Judge's useful/harmful attribution onto the tools in play.

        The tool-side mirror of the memory contribution leg (step 4 /
        ``record_memory_feedback``). Without it a tool's usefulness was never
        recorded anywhere: ``_score_tools_steps_async`` only tracks whether the
        CALL raised, so a tool returning clean-but-irrelevant content accumulated
        a near-perfect success record and could never be governed out.

        Persistence rides the registry's batched usage-flush path (see
        ToolRegistry.record_contribution), so this adds no full registry write.
        Never raises.
        """
        if self._tool_registry is None:
            return
        if not self._supports_store_seam(self._tool_registry, "record_contribution"):
            return
        use_async = self._supports_store_seam(
            self._tool_registry, "record_contribution_async"
        )
        for av in getattr(verdict, "asset_verdicts", []) or []:
            if getattr(av, "kind", None) != AssetKind.TOOL:
                continue
            label = getattr(av, "contribution", "neutral") or "neutral"
            if label not in ("useful", "harmful"):
                continue
            try:
                if use_async:
                    await self._tool_registry.record_contribution_async(
                        av.ref, label, frozen=self._readonly,
                        **({"expected_fingerprint": av.expected_content_fingerprint}
                           if getattr(av, "expected_content_fingerprint", "") else {}),
                    )
                else:
                    self._tool_registry.record_contribution(
                        av.ref, label, frozen=self._readonly
                    )
            except asyncio.CancelledError:
                raise
            except Exception as e:  # noqa: BLE001 - feedback must never break a run
                logger.warning(
                    f"Manager.commit_subtask tool contribution failed for "
                    f"{av.ref}: {e}"
                )

    async def _record_skill_contributions_async(self, verdict) -> None:
        """Accumulate the Judge's useful/harmful attribution onto in-play skills.

        The skill-side mirror of the memory and tool contribution legs. Without
        it a skill's only cross-task number was ``usage_count``, which counts
        INJECTIONS — it rises identically whether the playbook carried the
        subtask or steered it wrong, so a misleading instruction could never
        accumulate evidence against itself. Never raises.
        """
        if self._skill_packer is None:
            return
        if not self._supports_store_seam(self._skill_packer, "record_contribution"):
            return
        use_async = self._supports_store_seam(
            self._skill_packer, "record_contribution_async"
        )
        for av in getattr(verdict, "asset_verdicts", []) or []:
            if getattr(av, "kind", None) != AssetKind.SKILL:
                continue
            label = getattr(av, "contribution", "neutral") or "neutral"
            if label not in ("useful", "harmful"):
                continue
            note = getattr(av, "evidence", "") or ""
            try:
                if use_async:
                    await self._skill_packer.record_contribution_async(
                        av.ref, label, note, frozen=self._readonly,
                        **({"expected_fingerprint": av.expected_content_fingerprint}
                           if getattr(av, "expected_content_fingerprint", "") else {}),
                    )
                else:
                    self._skill_packer.record_contribution(
                        av.ref, label, note, frozen=self._readonly
                    )
            except asyncio.CancelledError:
                raise
            except Exception as e:  # noqa: BLE001 - feedback must never break a run
                logger.warning(
                    f"Manager.commit_subtask skill contribution failed for "
                    f"{av.ref}: {e}"
                )

    async def distill_subtask_lessons(
        self,
        subtask_desc: str,
        subtask_steps: list,
        assets_in_play: Optional[dict] = None,
    ) -> list[dict]:
        """Distill reusable lessons from a subtask trajectory (LLM-driven).

        Runs IN PARALLEL with Judge.inspect_subtask(). Produces a list of
        DistilledLesson dicts (type + content) that commit_subtask
        will write into the MemoryVault.

        `assets_in_play` (the memories/skills delivered to this subtask) is shown
        to the distiller with a standing "do not duplicate" instruction, so it
        looks at what already exists BEFORE writing instead of writing-then-
        deduping.

        Returns:
            List of lesson dicts: [{"type": str, "content": str}]
        """
        if self._memory_vault is None or not subtask_steps:
            return []

        from ouroboros.core.prompts import (
            MANAGER_SUBTASK_DISTILL_SYSTEM,
            build_tagging_instructions,
            render_assets_in_play,
            MEMORY_DISTILL_NO_DUP_GUARD,
        )

        traj_text = self._format_trajectory_for_distill(subtask_steps)
        try:
            memory_tags = get_settings().memory_tags
        except Exception:
            memory_tags = None
        system_prompt = MANAGER_SUBTASK_DISTILL_SYSTEM + build_tagging_instructions(memory_tags)
        assets_block = render_assets_in_play(assets_in_play)
        if assets_block:
            system_prompt += MEMORY_DISTILL_NO_DUP_GUARD
        from ouroboros.core.clock import now as _clock_now
        _today = _clock_now().strftime("%Y-%m-%d")
        user_content = (
            f"Current date: {_today}. When distilling any lesson that turns on dates, "
            f"anchor it to THIS date (a date at or before it is past/present, not the "
            f"future) — do NOT distill a rule that treats recent real events as "
            f"fabricated merely for post-dating training knowledge.\n\n"
            f"Subtask: {subtask_desc}\n\nTrajectory:\n{traj_text}"
        )
        if assets_block:
            user_content += f"\n\n{assets_block}"
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ]

        try:
            response = await self._llm.chat(
                messages=messages,
                temperature=0.3,
                max_tokens=2048,
                phase="manager.distill_subtask",
                **self._aux_kwargs(),
            )
            return self._parse_distilled_lessons(response.content)
        except Exception as e:
            logger.warning(f"Manager.distill_subtask_lessons failed: {e}")
            return []

    def _format_trajectory_for_distill(self, steps: list) -> str:
        """Format subtask steps into a readable trajectory for distillation."""
        lines = []
        for i, step in enumerate(steps):
            if isinstance(step, dict):
                step_type = step.get("step_type", "unknown")
                content = step.get("content", "")
                tool_name = step.get("tool_name", "")
                tool_input = step.get("tool_input", "")
                error = ""
                if step.get("tool_result"):
                    tr = step["tool_result"]
                    if isinstance(tr, dict):
                        error = tr.get("error", "")
                    else:
                        error = getattr(tr, "error", "")
            else:
                step_type = getattr(step, "step_type", "unknown")
                if hasattr(step_type, "value"):
                    step_type = step_type.value
                content = getattr(step, "content", "")
                tool_name = getattr(step, "tool_name", "")
                tool_input = getattr(step, "tool_input", "")
                tr = getattr(step, "tool_result", None)
                error = getattr(tr, "error", "") if tr else ""

            if tool_name:
                # tool_input is typed Optional[dict[str, Any]] (AgentStep schema),
                # e.g. {"sql": "..."}. Slicing a dict ([:200]) raises
                # "unhashable type: 'slice'" — the exact error that made the
                # distill coro blow up inside the parallel gather. Stringify first
                # so the [:200] truncation applies to a str for ANY input shape
                # (dict / str / None).
                tool_input_str = str(tool_input) if tool_input else ""
                line = f"[Step {i}] {step_type}: {tool_name}({tool_input_str[:200]})"
                if error:
                    line += f"\n  ERROR: {error[:300]}"
            else:
                line = f"[Step {i}] {step_type}: {content[:200]}"
            lines.append(line)
        return "\n".join(lines)

    @staticmethod
    def _parse_distilled_lessons(raw_response: str) -> list[dict]:
        """Parse the LLM response into lesson dicts."""
        parsed = loads_json_object(raw_response)
        if not parsed:
            return []
        lessons = parsed.get("lessons", [])
        if not isinstance(lessons, list):
            return []
        valid = []
        valid_types = {"strategic", "procedural", "tool"}
        for lesson in lessons:
            if not isinstance(lesson, dict):
                continue
            ltype = lesson.get("type", "")
            lcontent = lesson.get("content", "")
            if ltype not in valid_types or not lcontent.strip():
                continue
            valid.append({
                "type": ltype,
                "content": lcontent.strip(),
                "tags": lesson.get("tags", {}) if isinstance(lesson.get("tags", {}), dict) else {},
            })
        return valid

    async def _write_distilled_lessons(
        self, task: Task, lessons: list[dict], keywords: Optional[list[str]] = None
    ) -> list[dict]:
        """Persist distilled lessons into the MemoryVault.

        Each lesson dict has {type, content}, mapped to MemoryType and
        stored via store_deduped. ``keywords`` (the planner keywords of the
        writing task) seed each lesson's keyword pack; the vault keeps only
        their rare words. Returns the list of {type, content} dicts
        actually written (for observability). Batch-embeds all contents upfront so
        store_deduped skips per-item embedding.
        """
        if self._memory_vault is None:
            return []
        written: list[dict] = []
        type_map = {
            "strategic": MemoryType.STRATEGIC,
            "procedural": MemoryType.PROCEDURAL,
            "tool": MemoryType.TOOL,
        }
        try:
            memory_tags = get_settings().memory_tags
        except Exception:
            memory_tags = None

        # Build Memory objects first.
        mems_to_write: list[Memory] = []
        max_chars = int(getattr(memory_tags, "max_lesson_chars", 0) or 0) if memory_tags is not None else 0
        for lesson in lessons:
            mtype = type_map.get(lesson.get("type", ""), None)
            content = lesson.get("content", "").strip()
            if not mtype or not content:
                continue
            # Soft length budget: warn but NEVER truncate/drop — a long-but-valuable
            # boundary clause must survive intact. Only the writer prompt nudges
            # toward brevity (lesson_format); this is pure observability.
            if max_chars and len(content) > max_chars:
                logger.warning(
                    f"Manager: distilled {mtype.value} lesson is {len(content)} chars "
                    f"(> soft budget {max_chars}); storing intact: {content[:80]}..."
                )
            # Sanitize tags against the controlled vocabulary; only types listed
            # in apply_to keep tags (a bad/irrelevant tag block degrades to {}).
            tags: dict[str, list[str]] = {}
            if memory_tags is not None and memory_tags.applies_to(mtype.value):
                tags = memory_tags.sanitize(lesson.get("tags", {}))
            mems_to_write.append(Memory(
                type=mtype,
                content=content,
                source_task_id=task.id,
                usage_mode=MemoryUsageMode.ON_DEMAND,
                tags=tags,
                keyword_pack=keyword_words(keywords),
            ))
        if not mems_to_write:
            return []

        # Batch-embed all lesson contents upfront (single model.encode call).
        # Embed the tagged_text (tag prefix + content) so same-cell lessons sit
        # closer in vector space — content itself stays untagged.
        from ouroboros.core.schemas import tagged_text
        embedding_client = self._get_embedding_client()
        if embedding_client is not None and len(mems_to_write) > 1:
            try:
                texts = [tagged_text(m) for m in mems_to_write]
                vectors = await embedding_client.embed(texts)
                for mem, vec in zip(mems_to_write, vectors):
                    mem.embedding = vec
            except Exception as e:
                logger.warning(f"Manager: batch embed for lessons failed: {e}; store_deduped will embed individually")

        # Finish every slow dedup/merge prepare before entering any apply phase.
        prepared_writes: list[tuple[Memory, Any]] = []
        for mem in mems_to_write:
            try:
                if self._supports_store_seam(
                    self._memory_vault,
                    "prepare_store_deduped",
                    "apply_prepared_write",
                ):
                    prepared = await self._memory_vault.prepare_store_deduped(mem)
                    prepared_writes.append((mem, prepared))
                else:
                    await self._memory_vault.store(mem)
                    written.append({"type": mem.type.value, "content": mem.content})
            except asyncio.CancelledError:
                raise
            except Exception as e:
                logger.warning(f"Manager: failed to prepare distilled lesson: {e}")

        # Apply each independently. A stale/failed candidate is not reported as
        # written and never falls back to overwriting newer state.
        for _mem, prepared in prepared_writes:
            try:
                result = await self._memory_vault.apply_prepared_write(prepared)
                if result.value is not None:
                    written.append({
                        "type": result.value.type.value,
                        "content": result.value.content,
                    })
            except asyncio.CancelledError:
                raise
            except Exception as e:
                logger.warning(f"Manager: failed to write distilled lesson: {e}")
        return written

    # ------------------------------------------------------------------
    # Post-hoc pairwise memory merge
    # ------------------------------------------------------------------
    async def merge_memory_pairs(
        self,
        scope_ids: Optional[set[str]] = None,
        scope_task_ids: Optional[set[str]] = None,
    ) -> dict[str, Any]:
        """Review high-similarity memory PAIRS and merge the truly-redundant ones.

        Periodically retrieves close memory pairs (cross-type, evolved only) and
        rules merge/keep PER PAIR, concurrently. A 'merge' writes one consolidated
        memory (type chosen by the LLM) and deletes the original pair; a 'keep'
        leaves both untouched.

        Args:
            scope_ids: limit to pairs with >=1 member id in this set.
            scope_task_ids: limit to pairs with >=1 member written by one of
                these tasks (Mode A). OR-combined with scope_ids; both None =>
                whole-library sweep (Mode B).

        Returns a small report: {pairs_reviewed, merged, kept}. Never raises.
        """
        if self._memory_vault is None:
            return {"pairs_reviewed": 0, "merged": 0, "kept": 0, "merged_events": []}
        if self._readonly:
            return {"pairs_reviewed": 0, "merged": 0, "kept": 0, "merged_events": []}
        try:
            pairs = await self._memory_vault.find_merge_pairs(
                scope_ids=scope_ids, scope_task_ids=scope_task_ids
            )
        except Exception as e:
            logger.warning(f"Manager.merge_memory_pairs: find_merge_pairs failed: {e}")
            return {"pairs_reviewed": 0, "merged": 0, "kept": 0, "merged_events": []}
        if not pairs:
            return {"pairs_reviewed": 0, "merged": 0, "kept": 0, "merged_events": []}

        # Rule and fully prepare each pair concurrently. LLM + embedding stay
        # outside the vault's short write lock.
        decisions = await asyncio.gather(
            *[self._rule_merge_pair(a, b) for a, b in pairs],
            return_exceptions=True,
        )
        prepared = await asyncio.gather(
            *[
                self._prepare_pair_merge(a, b, decision)
                if not isinstance(decision, BaseException)
                and decision
                and decision.get("decision") == "merge"
                else asyncio.sleep(0, result=None)
                for (a, b), decision in zip(pairs, decisions)
            ],
            return_exceptions=True,
        )

        merged = 0
        kept = 0
        merged_events: list[dict[str, Any]] = []
        for (a, b), decision, item in zip(pairs, decisions, prepared):
            if isinstance(decision, asyncio.CancelledError):
                raise decision
            if isinstance(item, asyncio.CancelledError):
                raise item
            if (
                isinstance(decision, BaseException)
                or not decision
                or decision.get("decision") != "merge"
                or isinstance(item, BaseException)
                or item is None
            ):
                kept += 1
                continue
            try:
                if self._supports_store_seam(
                    self._memory_vault, "apply_prepared_pair_merge"
                ):
                    result = await self._memory_vault.apply_prepared_pair_merge(item)
                else:
                    await self._memory_vault.store(item)
                    await self._memory_vault.delete(a.id)
                    await self._memory_vault.delete(b.id)
                    result = MutationResult.applied(item)
            except asyncio.CancelledError:
                raise
            except Exception as e:
                logger.warning(f"Manager._apply_pair_merge failed: {e}")
                kept += 1
                continue
            if result.status is MutationStatus.APPLIED:
                merged += 1
                merged_events.append({
                    "from": [
                        {"id": a.id, "type": a.type.value, "content": a.content},
                        {"id": b.id, "type": b.type.value, "content": b.content},
                    ],
                    "merged_type": str(decision.get("merged_type", "") or a.type.value),
                    "content": str(decision.get("content", "") or ""),
                })
            else:
                kept += 1
        logger.info(
            f"Manager.merge_memory_pairs: reviewed {len(pairs)} pair(s) -> "
            f"merged {merged}, kept {kept}"
        )
        return {"pairs_reviewed": len(pairs), "merged": merged, "kept": kept,
                "merged_events": merged_events}

    async def _rule_merge_pair(self, a, b) -> Optional[dict[str, Any]]:
        """One LLM pass deciding merge/keep for a memory pair. None on failure.

        Returns {decision, merged_type, content} or None (treated as keep).
        """
        from ouroboros.core.prompts import MEMORY_PAIRWISE_MERGE_SYSTEM
        user_prompt = (
            f"Lesson A (id={a.id}, type={a.type.value}):\n{a.content}\n\n"
            f"Lesson B (id={b.id}, type={b.type.value}):\n{b.content}"
        )
        try:
            response = await self._llm.generate(
                system_prompt=MEMORY_PAIRWISE_MERGE_SYSTEM,
                user_prompt=user_prompt,
                temperature=self._aux_temperature,
                phase="manager.merge_pair",
                **self._aux_kwargs(),
            )
        except Exception as e:
            logger.warning(f"Manager._rule_merge_pair LLM failed: {e}")
            return None
        return loads_json_object(response.content)

    async def _prepare_pair_merge(self, a, b, decision: dict[str, Any]):
        """Build and embed one merged memory without holding the vault lock.

        Apply later re-reads both sources and rejects missing, stale, or base
        members before the best-effort replacement.
        """
        content = str(decision.get("content", "") or "").strip()
        if not content:
            return None
        # Defensive: never touch base members.
        for m in (a, b):
            prov = getattr(m, "provenance", None)
            if getattr(prov, "value", prov) == "base":
                logger.info("Manager._prepare_pair_merge: base member in pair; skipping")
                return None

        # Resolve merged type (fall back to A's type on a bad/missing value).
        type_str = str(decision.get("merged_type", "") or "").lower()
        try:
            merged_type = MemoryType(type_str)
        except ValueError:
            merged_type = a.type

        # "Promoted into a skill" is a fact that must travel WITH the content, not
        # be lost when two memories collapse into one. If EITHER member already
        # lives in a skill (promoted_to_skill), the merged result inherits that
        # sealed state — so the consolidated lesson is never re-promoted, and we
        # never push already-in-skill content into the carrier a second time.
        # (Content can still be amended/retired later; only re-promotion is barred.)
        promoted = [m for m in (a, b) if getattr(m, "promoted_to_skill", False)]
        inherit_promoted = bool(promoted)
        # Keep the target too, so retiring that skill can unseal the merged memory.
        inherit_into = next(
            (getattr(m, "promoted_into", "") for m in promoted if getattr(m, "promoted_into", "")),
            "",
        )
        merged = Memory(
            type=merged_type,
            content=content,
            provenance=Provenance.EVOLVED,
            source_task_id=getattr(a, "source_task_id", None)
            or getattr(b, "source_task_id", None),
            usage_mode=MemoryUsageMode.ON_DEMAND,
            promoted_to_skill=inherit_promoted,
            promoted_into=inherit_into,
        )
        if self._supports_store_seam(self._memory_vault, "prepare_pair_merge"):
            return await self._memory_vault.prepare_pair_merge(a, b, merged)
        return merged

    # ------------------------------------------------------------------
    # govern_memory_assets: periodic cross-task accumulated-evidence governance
    # ------------------------------------------------------------------
    async def govern_tool_assets(self) -> dict[str, Any]:
        """Periodic tool/skill governance on accumulated USAGE evidence.

        Closes a real gap: subtask-level RETIRE was disabled by design (a single
        subtask's view is too narrow to delete a shared asset — see
        ``_execute_asset_verdicts``), and removal was handed to periodic
        governance, but only the MEMORY sweep was ever implemented. So a
        synthesized tool that keeps failing could never leave the pool: its
        ``failure_count`` grew, nothing read it (``success_rate`` only feeds the
        dashboard), and the only exit was a manual ``registry.unregister``.

        Mirrors ``govern_memory_assets`` deliberately, including its thresholds —
        no new config keys. The mapping is exact in meaning:

          maturity        access_count >= min_review_access -> usage_count >= same
          crash-dominant  (no memory analogue)              -> failure_count > success_count
          harm-dominant   harmful > useful and harmful > 1  -> same, on the tool's
                          own useful_count / harmful_count
          budget          max_actions_per_sweep             -> same

        The two retirement judgements are deliberately SEPARATE because a tool has
        two independent ways of being bad, and only one of them has a memory
        analogue:

          - crash-dominant: it raises more often than it works. Read off
            failure_count/success_count, which track whether the CALL succeeded.
          - harm-dominant: it works fine but its RETURNED CONTENT keeps steering
            subtasks wrong or is simply irrelevant to them. This is the exact
            analogue of the memory harm-dominant rule and reads the same counters
            (useful_count/harmful_count, fed by the Judge's `contribution`).

        Without the second judgement the sweep was blind to a whole class of bad
        tool: one that stably returns well-formed, task-IRRELEVANT output. Its
        failure_count stays ~0 forever, so crash-dominance never triggers, while
        it silently burns the context budget on every call.

        Retirement is PHYSICAL (``_retire_tool``), which also cascades to skills
        that reference the tool. That function already refuses base/seed and
        non-synthesized tools, and refuses to cascade into a base skill, so this
        sweep cannot touch human-provided assets. Never raises.
        """
        report: dict[str, Any] = {
            "reviewed": 0, "retired": 0, "skipped": 0, "events": [],
        }
        if self._tool_registry is None:
            return report
        if self._readonly:
            return report  # test/eval mode: no mutation of the pool
        cfg = get_settings().manager.evolution.memory_governance
        try:
            entries = self._tool_registry.list_all()
        except Exception as e:  # noqa: BLE001
            logger.warning(f"Manager.govern_tool_assets: listing failed: {e}")
            return report

        candidates = []
        for entry in entries:
            # Only synthesized, non-base assets are ever eligible; checked here to
            # keep the log honest about what was actually reviewed, and enforced
            # again inside _retire_tool.
            if getattr(entry, "provenance", "evolved") == "base":
                continue
            if getattr(entry.source, "value", entry.source) != "synthesized":
                continue
            usage = int(getattr(entry, "usage_count", 0) or 0)
            offered = int(getattr(entry, "injected_count", 0) or 0)
            d_min = int(getattr(cfg, "bucket_d_access_min", 10) or 10)
            if usage == 0 and offered >= max(d_min, cfg.min_review_access) * 3:
                # Offered many times, never called: dead weight in every prompt.
                report["reviewed"] += 1
                candidates.append((entry, usage, 0, 0, 0, 0, "never-called"))
                continue
            if usage < cfg.min_review_access:
                continue  # not enough evidence yet — say nothing about it
            success = int(getattr(entry, "success_count", 0) or 0)
            failure = int(getattr(entry, "failure_count", 0) or 0)
            useful = int(getattr(entry, "useful_count", 0) or 0)
            harm = int(getattr(entry, "harmful_count", 0) or 0)
            report["reviewed"] += 1
            if failure > success:
                # Crash-dominant: it raises more often than it returns.
                candidates.append((entry, usage, success, failure, useful, harm,
                                   "crash-dominant"))
            elif harm > useful and harm > 1:
                # Harm-dominant on the Judge's USEFULNESS attribution — the exact
                # analogue of the memory rule. Catches the tool that never
                # crashes but whose content keeps misleading (or is irrelevant
                # to) the subtask, which crash-dominance can never see.
                candidates.append((entry, usage, success, failure, useful, harm,
                                   "harm-dominant"))

        # Worst offenders first, so a capped sweep spends its budget where the
        # evidence is strongest. Both reasons rank by their own margin, so a
        # heavily-harmful tool outranks a marginally-crashy one.
        candidates.sort(
            key=lambda c: max(c[3] - c[2], c[5] - c[4], 0), reverse=True
        )
        budget = cfg.max_actions_per_sweep
        for entry, usage, success, failure, useful, harm, reason in candidates[:budget]:
            evidence = (
                f"usage={usage}, success={success}, failure={failure}, "
                f"useful={useful}, harmful={harm} ({reason} across tasks)"
            )
            verdict = SimpleNamespace(kind="tool", ref=entry.name, evidence=evidence)
            executed: list[dict[str, Any]] = []
            counts = {"tools_retired": 0, "skills_retired": 0}
            try:
                await self._retire_tool(verdict, counts, executed)
            except Exception as e:  # noqa: BLE001 - governance must never break a run
                logger.warning(
                    f"Manager.govern_tool_assets: retiring '{entry.name}' failed: {e}"
                )
                continue
            report["retired"] += counts.get("tools_retired", 0)
            report["events"].extend(executed)
            if not counts.get("tools_retired"):
                report["skipped"] += 1
        if len(candidates) > budget:
            report["skipped"] += len(candidates) - budget
        if report["retired"]:
            logger.info(
                f"Manager.govern_tool_assets: retired {report['retired']} "
                f"crash/harm-dominant tool(s) out of {report['reviewed']} reviewed"
            )
        return report

    async def govern_skill_assets(self) -> dict[str, Any]:
        """Periodic SKILL governance on accumulated CONTRIBUTION evidence.

        The third asset class. Memory and tool sweeps already read the Judge's
        useful/harmful attribution; a skill had no such counters at all, so its
        only cross-task number was ``usage_count`` — injections, which rise
        whether the playbook helped or hurt. A skill whose instructions actively
        mislead was therefore indistinguishable from one that is merely present.

        Same thresholds and harm-dominant rule as the memory/tool sweeps
        (harmful > useful and harmful > 1), reusing memory_governance rather than
        adding a third set of keys that could drift.

        RETIREMENT IS NOT THE FIRST LEVER. A skill is a large curated artifact
        and a whole playbook is rarely wrong end-to-end, so harm-dominance
        triggers a scope-amend of the specific clauses the Judge's harm notes
        point at. Only a skill with harm evidence and ZERO useful evidence is
        retired outright. base skills are never mutated or deleted: an amend
        forks the single ``{name}_amended`` carrier, and retirement refuses base.
        Never raises — returns a small report.
        """
        report: dict[str, Any] = {
            "reviewed": 0, "amended": 0, "amend_missed": 0, "retired": 0,
            "skipped": 0, "events": [],
        }
        if self._skill_packer is None or self._readonly:
            return report
        cfg = get_settings().manager.evolution.memory_governance
        try:
            skills = self._skill_packer.list_skills()
        except Exception as e:  # noqa: BLE001
            logger.warning(f"Manager.govern_skill_assets: listing failed: {e}")
            return report

        to_amend: list[Any] = []
        to_retire: list[Any] = []
        protect_n = int(getattr(cfg, "bucket_protect_recent", 0) or 0)
        evolved = sorted(
            (s for s in skills if getattr(s, "provenance", "evolved") != "base"),
            key=lambda s: str(getattr(s, "created_at", "")), reverse=True,
        )
        protected = {s.name for s in evolved[: max(0, min(protect_n, len(evolved) // 4))]}
        d_min = int(getattr(cfg, "bucket_d_access_min", 10) or 10)
        d_ratio = float(getattr(cfg, "bucket_d_inject_ratio_max", 0.05) or 0.05)
        to_dead: list[Any] = []
        for skill in skills:
            usage = int(getattr(skill, "usage_count", 0) or 0)
            retrieved = int(getattr(skill, "retrieved_count", 0) or 0)
            if (skill.name not in protected
                    and getattr(skill, "provenance", "evolved") != "base"
                    and retrieved >= d_min and usage <= d_ratio * retrieved
                    and not int(getattr(skill, "useful_count", 0) or 0)):
                # Recalled again and again, almost never picked: crowding only.
                to_dead.append(skill)
                continue
            if usage < cfg.min_review_access:
                continue  # not enough evidence yet — say nothing about it
            useful = int(getattr(skill, "useful_count", 0) or 0)
            harm = int(getattr(skill, "harmful_count", 0) or 0)
            if not (harm > useful and harm > 1):
                continue
            report["reviewed"] += 1
            # A playbook with SOME proven value gets its scope narrowed; one that
            # has only ever hurt has nothing to preserve.
            if useful > 0 or getattr(skill, "provenance", "evolved") == "base":
                to_amend.append(skill)
            else:
                to_retire.append(skill)

        to_amend.sort(key=lambda s: int(getattr(s, "harmful_count", 0) or 0), reverse=True)
        to_retire.sort(key=lambda s: int(getattr(s, "harmful_count", 0) or 0), reverse=True)

        # Independent per-category budgets, matching govern_memory_assets: a
        # shared budget spent amend-first can starve retirement to zero.
        cap = max(0, cfg.max_actions_per_sweep)
        amend_budget = cap
        retire_budget = cap
        for skill in to_amend:
            if amend_budget <= 0:
                break
            amended, detail = await self._scope_amend_skill(skill)
            if amended:
                report["amended"] += 1
                amend_budget -= 1
                # Consume the evidence this amend acted on. Selection here is by
                # harm DOMINANCE, so leaving the counters in place would re-pick
                # the same skill from the same notes on every later sweep and
                # re-derive an edit that adds nothing.
                self._consume_skill_harm_evidence(getattr(skill, "name", ""))
                report["events"].append({"action": "skill_scope_amend", **detail})
            else:
                # A scope-amend that never lands is indistinguishable from one
                # never attempted unless it says so. The skill is left intact.
                report["amend_missed"] += 1
                report["events"].append({"action": "skill_scope_amend_miss", **detail})
        retire_list = [(s, "harm-dominant") for s in to_retire] + [
            (s, "recalled but never selected") for s in to_dead
        ]
        for skill, why in retire_list:
            if retire_budget <= 0:
                break
            name = getattr(skill, "name", "")
            if getattr(skill, "provenance", "evolved") == "base":
                report["skipped"] += 1
                report["events"].append({
                    "action": "skill_retire_refused_base", "skill": name,
                })
                continue
            try:
                outcome = await asset_lifecycle.retire_skill(
                    self._skill_packer, self._memory_vault, name, reason=why,
                )
            except Exception as e:  # noqa: BLE001 — governance must never break a run
                logger.warning(
                    f"Manager.govern_skill_assets: retiring '{name}' failed: {e}"
                )
                report["skipped"] += 1
                continue
            if outcome["status"] != "retired":
                report["skipped"] += 1
                continue
            report["retired"] += 1
            retire_budget -= 1
            report["events"].append({
                "action": "skill_retire", "skill": name, "reason": why,
                "useful_count": int(getattr(skill, "useful_count", 0) or 0),
                "harmful_count": int(getattr(skill, "harmful_count", 0) or 0),
                "harm_notes": list(getattr(skill, "recent_harm_notes", []) or [])[:3],
            })
        if report["amended"] or report["retired"]:
            logger.info(
                f"Manager.govern_skill_assets: amended {report['amended']}, "
                f"retired {report['retired']} harm-dominant skill(s) out of "
                f"{report['reviewed']} reviewed"
            )
        return report

    async def govern_memory_assets(self) -> dict[str, Any]:
        """Periodic memory governance on accumulated CONTRIBUTION evidence.

        Pulls mature evolved memories (access_count >= min_review_access) and
        classifies each by its accumulated counts:

          PROMOTE  -> proven memory (useful_count >= promote_useful_min, harmful
                      <= promote_harmful_max, not yet promoted): fold it INTO the
                      best-matching base skill via a structured-diff append
                      (single carrier {base}_amended). Idempotent.
          AMEND    -> a memory with a good record (useful_count >= amend_useful_min)
                      that recently caused harm gets its scope narrowed.
          RETIRE   -> harm-dominant (harmful > useful and harmful > 1) or purely
                      useless (useful==0 & harm==0 & success==0, seen enough
                      times) memory: retired (base refused).

        Decisions are mutually exclusive (promote > amend > retire) and capped at
        max_actions_per_sweep. Never raises — returns a small report.
        """
        report = {"reviewed": 0, "promoted": 0, "promoted_duplicate": 0,
                  "amended": 0, "amend_missed": 0, "retired": 0, "skipped": 0,
                  "events": []}
        if self._memory_vault is None:
            return report
        if self._readonly:
            return report  # test mode: no promote/amend/retire on the pool
        cfg = get_settings().manager.evolution.memory_governance
        try:
            candidates = await self._memory_vault.list_governance_candidates(
                min_access=cfg.min_review_access
            )
        except Exception as e:  # noqa: BLE001
            logger.warning(f"Manager.govern_memory_assets: candidate listing failed: {e}")
            return report
        if not candidates:
            return report

        # Classify (mutually exclusive). Order by priority so the cap spends the
        # budget on the highest-value actions first.
        to_promote: list[Memory] = []
        to_amend: list[Memory] = []
        to_retire: list[Memory] = []
        for m in candidates:
            report["reviewed"] += 1
            useful = getattr(m, "useful_count", 0)
            harm = getattr(m, "harmful_count", 0)
            promoted = getattr(m, "promoted_to_skill", False)
            access = getattr(m, "access_count", 0)
            # Promotion eligibility (useful is high enough AND harm is acceptable).
            # Harm is acceptable under EITHER gate:
            #   (a) absolute floor  : harm <= promote_harmful_max, or
            #   (b) low harm RATE   : enough traffic (access >= rate_min_access)
            #                         AND harm/access <= promote_harmful_rate_max.
            # (b) stops an absolute-0 bar from permanently capping high-traffic
            # workhorses that accrue rare misfires just by being retrieved often.
            rate_max = getattr(cfg, "promote_harmful_rate_max", 0.0)
            rate_min_access = getattr(cfg, "promote_harmful_rate_min_access", 0)
            harm_ok = harm <= cfg.promote_harmful_max or (
                rate_max > 0
                and access >= rate_min_access
                and harm <= rate_max * access
            )
            promote_on = getattr(cfg, "promote_enabled", True)
            if promote_on and not promoted and useful >= cfg.promote_useful_min and harm_ok:
                to_promote.append(m)
            elif harm > useful and harm > 1:
                # Harm-DOMINANT: this memory has hurt more often than it has been
                # decisive, and more than once. Retire it (base refused later).
                # This precedes amend deliberately — a memory whose harm outweighs
                # its useful value is not a "give it a chance" case.
                to_retire.append(m)
            elif (harm > 0 and useful >= cfg.amend_useful_min):
                # Has merit (useful>=min) and harm does NOT dominate -> narrow scope,
                # don't delete ("give a proven-but-occasionally-harmful memory a chance").
                to_amend.append(m)
            elif self._memory_retire_due(m, cfg):
                # Pure dead weight (see _memory_retire_due).
                to_retire.append(m)
            else:
                report["skipped"] += 1

        # Rank within each bucket so the cap keeps the strongest signals.
        to_promote.sort(key=lambda x: getattr(x, "useful_count", 0), reverse=True)
        to_amend.sort(key=lambda x: getattr(x, "harmful_count", 0), reverse=True)
        to_retire.sort(key=lambda x: getattr(x, "harmful_count", 0), reverse=True)

        # INDEPENDENT per-category budgets, NOT one shared budget. A shared budget
        # is spent promote-first, and promotions alone can exhaust it every sweep,
        # starving scope-amend and retirement to zero. Each category gets its own
        # cap so all three actually fire.
        cap = max(0, cfg.max_actions_per_sweep)
        promote_budget = cap
        amend_budget = cap
        retire_budget = cap
        # Preserve category priority and independent budgets. Every helper does
        # slow preparation lock-free and takes only the relevant store lock(s)
        # for its revision-checked apply.
        for m in to_promote:
            if promote_budget <= 0:
                break
            status, detail = await self._promote_memory_to_skill(m, cfg)
            # Both a real promotion and an 'already covered' decline resolve
            # the memory and spend budget; a transient failure does not.
            if status == "applied":
                report["promoted"] += 1
                promote_budget -= 1
                report["events"].append({
                    "action": "promote", "memory_id": m.id,
                    "content": m.content,
                    "useful_count": getattr(m, "useful_count", 0),
                    "harmful_count": getattr(m, "harmful_count", 0),
                    **detail,
                })
            elif status == "duplicate":
                report["promoted_duplicate"] += 1
                promote_budget -= 1
                report["events"].append({
                    "action": "promote_duplicate", "memory_id": m.id,
                    "content": m.content,
                    "useful_count": getattr(m, "useful_count", 0),
                })
            elif status in ("skipped", "failed", "not_belong"):
                extra = {k: v for k, v in (detail or {}).items() if k != "reason"}
                why = (detail or {}).get("reason", "")
                self._emit("memory", m.id, "skip" if status != "failed" else "fail",
                           reason=f"promotion {status}{': ' + why if why else ''}", **extra)
            elif status == "partial":
                report["skipped"] += 1
                report["events"].append({
                    "action": "promote_partial", "memory_id": m.id,
                    "content": m.content,
                    "useful_count": getattr(m, "useful_count", 0),
                    "harmful_count": getattr(m, "harmful_count", 0),
                    **detail,
                })
        for m in to_amend:
            if amend_budget <= 0:
                break
            # One memory's failure (e.g. a concurrent Judge rewrote it between
            # listing and prepare) must stay that memory's miss. Letting it
            # propagate aborted the whole sweep before the retire loop ran, which
            # under sustained concurrency was most sweeps.
            try:
                amended, detail = await self._scope_amend_memory(m, cfg)
            except asyncio.CancelledError:
                raise
            except Exception as e:  # noqa: BLE001
                amended, detail = False, {"miss_reason": f"error:{e}"}
            if amended:
                report["amended"] += 1
                amend_budget -= 1
                report["events"].append({
                    "action": "scope_amend", "memory_id": m.id,
                    "content": m.content,
                    "useful_count": getattr(m, "useful_count", 0),
                    "harmful_count": getattr(m, "harmful_count", 0),
                    **detail,
                })
            else:
                # A scope-amend that never lands is indistinguishable from one
                # that was never attempted unless it says so. The memory is left
                # intact and no budget is spent, exactly as before.
                report["amend_missed"] += 1
                report["events"].append({
                    "action": "scope_amend_miss", "memory_id": m.id,
                    "useful_count": getattr(m, "useful_count", 0),
                    "harmful_count": getattr(m, "harmful_count", 0),
                    "harm_notes": len(getattr(m, "recent_harm_notes", []) or []),
                    **detail,
                })
        for m in to_retire:
            if retire_budget <= 0:
                break
            # The sweep's snapshot is minutes old by now (amend runs LLM calls).
            # Decide on the CURRENT counters: a memory whose evidence turned
            # around in the meantime is spared, and the retire itself is guarded
            # on content only, so traffic alone no longer blocks it.
            fresh = await self._memory_vault.get(m.id)
            if fresh is None or not self._memory_retire_due(fresh, cfg):
                continue
            m = fresh
            if await self._govern_retire_memory(m):
                report["retired"] += 1
                retire_budget -= 1
                report["events"].append({
                    "action": "retire", "memory_id": m.id,
                    "content": m.content,
                    "harmful_count": getattr(m, "harmful_count", 0),
                    "score": getattr(m, "score", 0.0),
                })
        logger.debug(f"Manager.govern_memory_assets: {report}")
        return report

    # ------------------------------------------------------------------
    # Skill compaction sweep (periodic, length-triggered)
    # ------------------------------------------------------------------

    async def compact_skills(self) -> dict[str, Any]:
        """Periodically rewrite OVER-LONG evolved skills to shed accreted bloat.

        Promotions/amends only ever APPEND, so {base}_amended carriers grow
        monotonically with near-duplicate and procedural-noise bullets. This
        sweep takes evolved skills whose instructions exceed
        skill_compaction.trigger_chars (longest first, capped at
        max_skills_per_sweep) and rewrites each via an agent-produced
        SEARCH/REPLACE diff (merge duplicates, drop noise) WITHOUT touching the
        decision skeleton. base skills never participate (immutable anchor).

        Safety floor: a rewrite shrinking a skill below min_shrink_ratio of its
        original length is rejected (suspected skeleton deletion) and the
        original kept. Never raises — returns a small report.
        """
        report: dict[str, Any] = {
            "reviewed": 0, "compacted": 0, "skipped": 0, "events": [],
        }
        if self._skill_packer is None or self._readonly:
            return report
        cfg = get_settings().manager.evolution.skill_compaction
        trigger = max(0, int(getattr(cfg, "trigger_chars", 0)))
        if trigger <= 0:
            return report
        try:
            candidates = [
                s for s in self._skill_packer.list_skills()
                if getattr(s, "provenance", "evolved") != "base"
                and len(getattr(s, "instructions", "") or "") > trigger
            ]
        except Exception as e:  # noqa: BLE001
            logger.warning(f"Manager.compact_skills: candidate listing failed: {e}")
            return report
        if not candidates:
            return report
        candidates.sort(key=lambda s: len(s.instructions or ""), reverse=True)
        candidates = candidates[: max(0, int(getattr(cfg, "max_skills_per_sweep", 0)))]

        # Prepare capped candidates concurrently; LLM, patching, safety checks,
        # and embedding all finish before each short skill-store apply.
        prepared = await asyncio.gather(
            *[self._prepare_skill_compaction(skill, cfg) for skill in candidates],
            return_exceptions=True,
        )
        for skill, item in zip(candidates, prepared):
            report["reviewed"] += 1
            if isinstance(item, asyncio.CancelledError):
                raise item
            if isinstance(item, BaseException):
                logger.warning(f"Manager.compact_skills: '{skill.name}' failed: {item}")
                report["skipped"] += 1
                continue
            if item is None:
                report["skipped"] += 1
                continue
            prepared_amend, detail = item
            if prepared_amend is None:
                report["skipped"] += 1
                report["events"].append({"action": "compact_rejected", **detail})
                continue
            try:
                if prepared_amend[0] == "prepared":
                    result = await self._skill_packer.apply_prepared_amend(
                        prepared_amend[1]
                    )
                else:
                    result = MutationResult.applied(
                        await self._skill_packer.amend(
                            skill.name, prepared_amend[1]
                        )
                    )
            except asyncio.CancelledError:
                raise
            except Exception as e:
                logger.warning(f"Manager.compact_skills: '{skill.name}' apply failed: {e}")
                report["skipped"] += 1
                continue
            if result.status is not MutationStatus.APPLIED:
                report["skipped"] += 1
                continue
            detail["new_ref"] = result.value.name
            report["compacted"] += 1
            report["events"].append({"action": "compact", **detail})
        logger.debug(f"Manager.compact_skills: {report}")
        return report

    async def _prepare_skill_compaction(self, skill, cfg):
        """Prepare one revision-guarded compaction without mutating the packer.

        Returns ``(PreparedSkillAmend | None, detail)``. Rejected safety ratios
        retain an audit detail; no-op/missed patches return None.
        """
        from ouroboros.core.prompts import SKILL_COMPACTION_SYSTEM
        original = skill.instructions or ""
        try:
            response = await self._llm.generate(
                system_prompt=SKILL_COMPACTION_SYSTEM,
                user_prompt=f"SKILL current instructions:\n{original}",
                temperature=self._aux_temperature,
                phase="manager.compact_skill",
                **self._aux_kwargs(),
            )
        except Exception as e:  # noqa: BLE001
            logger.warning(f"Manager._prepare_skill_compaction LLM failed for '{skill.name}': {e}")
            return None
        blocks = text_patch.parse_search_replace(response.content)
        if not blocks:
            return None  # agent judged the skill already tight
        new_instructions, applied = text_patch.apply_search_replace(original, blocks)
        if applied == 0:
            return None  # every block missed its anchor
        # Safety floor: reject a rewrite that shrank too aggressively (suspected
        # skeleton deletion) — keep the original rather than risk corrupting it.
        ratio = len(new_instructions) / max(1, len(original))
        min_ratio = float(getattr(cfg, "min_shrink_ratio", 0.4))
        max_ratio = float(getattr(cfg, "max_grow_ratio", 1.0))
        if ratio < min_ratio or ratio >= max_ratio:
            reason = "rejected_shrink" if ratio < min_ratio else "rejected_grow"
            logger.warning(
                f"Manager._prepare_skill_compaction: '{skill.name}' rewrite landed at "
                f"{ratio:.0%} of original (floor {min_ratio:.0%}, ceiling "
                f"{max_ratio:.0%}); keeping original [{reason}]"
            )
            return None, {
                "skill_name": skill.name, "action_detail": reason,
                "blocks_applied": applied, "blocks_total": len(blocks),
                "chars_before": len(original), "chars_after": len(new_instructions),
            }
        if self._supports_store_seam(
            self._skill_packer, "prepare_amend", "apply_prepared_amend"
        ):
            prepared = await self._skill_packer.prepare_amend(
                skill.name, new_instructions
            )
            if prepared is None:
                return None
            apply_item = ("prepared", prepared)
        else:
            apply_item = ("legacy", new_instructions)
        return apply_item, {
            "skill_name": skill.name,
            "blocks": self._truncate_blocks_for_event(blocks),
            "blocks_applied": applied,
            "blocks_total": len(blocks),
            "chars_before": len(original),
            "chars_after": len(new_instructions),
        }

    async def _promote_memory_to_skill(self, mem: Memory, cfg) -> tuple[str, dict]:
        """Fold a proven memory into the skill it belongs to, if any.

        Up to three nearest skills are tried in order. For each, the LLM either
        returns SEARCH/REPLACE blocks, says COVERED, or says NOT_BELONG. A
        memory that belongs nowhere stays a memory and is retried next sweep.

        Returns (status, detail): applied | duplicate | partial | failed |
        skipped | not_belong.
        """
        if self._skill_packer is None:
            return "skipped", {}
        if getattr(cfg, "promote_to_evolved_skills", False):
            targets = await self._promotion_candidates(mem, cfg.promote_skill_min_cosine)
        else:
            base = await self._best_base_skill_for(mem, cfg.promote_skill_min_cosine)
            targets = [base] if base is not None else []
        if not targets:
            return "skipped", {"reason": "no skill above the cosine floor"}
        last = ("not_belong", {})
        for selected_skill in targets:
            status, detail = await self._promote_into(mem, selected_skill)
            if status != "not_belong":
                return status, detail
            last = (status, detail)
        return last

    async def _promote_into(self, mem: Memory, selected_skill) -> tuple[str, dict]:
        target_name = (
            self._resolve_promotion_target(selected_skill.name)
            if getattr(selected_skill, "provenance", "evolved") == "base"
            else selected_skill.name
        )
        target_skill = self._skill_packer.get_skill(target_name)
        if target_skill is None:
            return "skipped", {"target_skill": target_name}
        instructions = target_skill.instructions or ""
        verdict, blocks = await self._synthesize_promotion_diff(mem, instructions)
        if verdict == "failed":
            return "failed", {"target_skill": target_name}
        if verdict == "not_belong":
            return "not_belong", {"target_skill": target_name}
        coordinated = (
            self._supports_store_seam(
                self._memory_vault,
                "prepare_mark_promoted",
                "_matches_prepared_promotion_unlocked",
                "_apply_prepared_promotion_unlocked",
            )
            and self._supports_store_seam(
                self._skill_packer,
                "prepare_amend",
                "_apply_prepared_amend_unlocked",
            )
        )
        if verdict == "covered":
            if coordinated:
                prepared_mark = await self._memory_vault.prepare_mark_promoted(
                    mem, into=target_name
                )
                if prepared_mark is None:
                    return "skipped", {}
                mark_result = await self._memory_vault.apply_prepared_promotion(
                    prepared_mark
                )
                if mark_result.status is not MutationStatus.APPLIED:
                    return "skipped", {}
                mem.promoted_to_skill = True
            else:
                await self._mark_memory_promoted(mem, into=target_name)
            logger.info(
                f"Manager: memory {mem.id[:8]}... already covered by skill "
                f"'{target_name}'; marking promoted (no edit)"
            )
            return "duplicate", {"target_skill": target_name}
        new_instructions, applied = text_patch.apply_search_replace(instructions, blocks)
        if applied == 0:
            return "failed", {"target_skill": target_name, "reason": "blocks missed"}
        if coordinated:
            prepared_skill = await self._skill_packer.prepare_amend(
                target_name, new_instructions
            )
            prepared_mark = await self._memory_vault.prepare_mark_promoted(
                mem, into=target_name
            )
            if prepared_skill is None or prepared_mark is None:
                return "skipped", {}
            async with asset_write_guard(
                memory=self._memory_vault, skill=self._skill_packer
            ):
                if not self._memory_vault._matches_prepared_promotion_unlocked(
                    prepared_mark
                ):
                    return "skipped", {}
                skill_result = self._skill_packer._apply_prepared_amend_unlocked(
                    prepared_skill, reason=f"promoted memory {mem.id}"
                )
                if skill_result.status is not MutationStatus.APPLIED:
                    return "skipped", {}
                marked = getattr(prepared_mark, "memory", None)
                if marked is not None and skill_result.value.name != target_name:
                    marked.promoted_into = skill_result.value.name
                mark_result = self._memory_vault._apply_prepared_promotion_unlocked(
                    prepared_mark
                )
            if mark_result.status is not MutationStatus.APPLIED:
                logger.warning(
                    f"Manager: promoted skill but failed to mark memory "
                    f"{mem.id[:8]}... promoted"
                )
                return "partial", {
                    "target_skill": target_name,
                    "new_ref": skill_result.value.name,
                    "reason": "skill_applied_memory_mark_failed",
                    "blocks": self._truncate_blocks_for_event(blocks),
                    "blocks_applied": applied,
                    "blocks_total": len(blocks),
                    "chars_before": len(instructions),
                    "chars_after": len(new_instructions),
                }
            mem.promoted_to_skill = True
            new_ref = skill_result.value.name
        else:
            av = AssetVerdict(
                kind=AssetKind.SKILL, ref=target_name, action=AssetAction.AMEND,
                evidence=f"promotion: memory useful_count={getattr(mem, 'useful_count', 0)}",
            )
            report: dict[str, int] = {
                "memories_retired": 0, "skills_retired": 0, "tools_retired": 0,
                "memories_amended": 0, "skills_amended": 0, "tools_amended": 0,
            }
            executed: list[dict[str, Any]] = []
            await self._amend_skill(av, [], new_instructions, report, executed)
            if report.get("skills_amended", 0) <= 0:
                return "failed", {}
            new_ref = executed[-1].get("new_ref", target_name) if executed else target_name
            await self._mark_memory_promoted(mem, into=new_ref)
        logger.info(
            f"Manager: promoted memory {mem.id[:8]}... into skill '{target_name}' "
            f"(useful_count={getattr(mem, 'useful_count', 0)})"
        )
        return "applied", {
            "target_skill": target_name,
            "new_ref": new_ref,
            "blocks": self._truncate_blocks_for_event(blocks),
            "blocks_applied": applied,
            "blocks_total": len(blocks),
            "chars_before": len(instructions),
            "chars_after": len(new_instructions),
        }

    async def _mark_memory_promoted(self, mem: Memory, into: str = "") -> None:
        """Set promoted_to_skill and persist it (best-effort, never raises).

        Used for BOTH a real promotion and an 'already covered' decline, so a
        resolved memory is never re-attempted on the next sweep. Delegates to
        the vault so the Manager never touches the vault's store/embedding seam.
        """
        if self._memory_vault is not None:
            try:
                await self._memory_vault.mark_promoted(mem, into=into)
            except TypeError:
                await self._memory_vault.mark_promoted(mem)

    async def _promotion_candidates(self, mem: Memory, min_cosine: float, k: int = 3):
        """Up to ``k`` skills above the cosine floor, nearest first."""
        if self._skill_packer is None or self._memory_vault is None:
            return []
        try:
            mem_vec = mem.embedding or await self._memory_vault.embed_text(mem.content)
            if not mem_vec:
                return []
            scored = []
            for skill in self._skill_packer.list_skills():
                if not self._skill_deliverable(skill):
                    continue
                vec = getattr(skill, "abstract_embedding", None)
                if not vec:
                    abstract = (getattr(skill, "abstract", "") or "").strip()
                    if not abstract:
                        continue
                    vec = await self._memory_vault.embed_text(abstract)
                if not vec:
                    continue
                score = cosine_similarity(mem_vec, vec)
                if score >= min_cosine:
                    scored.append((score, skill))
            scored.sort(key=lambda x: x[0], reverse=True)
            return [skill for _, skill in scored[:k]]
        except Exception as exc:
            logger.warning(f"Manager._promotion_candidates failed: {exc}")
            return []

    async def _best_skill_for_promotion(self, mem: Memory, min_cosine: float):
        found = await self._promotion_candidates(mem, min_cosine, k=1)
        return found[0] if found else None

    async def _best_base_skill_for(self, mem: Memory, min_cosine: float):
        """Pick the base skill whose abstract best matches the memory (or None).

        Restricted to base (seed) skills. Single base skill => returned directly;
        several => ranked by abstract cosine. Fail-safe: None on any error.
        """
        if self._skill_packer is None:
            return None
        try:
            base_skills = [
                s for s in self._skill_packer.list_skills()
                if getattr(s, "provenance", "evolved") == "base"
            ]
            if not base_skills or self._memory_vault is None:
                return None
            mem_vec = mem.embedding or await self._memory_vault.embed_text(mem.content)
            best = None
            best_score = min_cosine
            for s in base_skills:
                vec = getattr(s, "abstract_embedding", None)
                if not vec and (getattr(s, "abstract", "") or "").strip():
                    vec = await self._memory_vault.embed_text(s.abstract)
                if not vec:
                    continue
                sc = cosine_similarity(mem_vec, vec)
                if sc >= best_score:
                    best, best_score = s, sc
            return best
        except Exception as e:  # noqa: BLE001
            logger.warning(f"Manager._best_base_skill_for failed: {e}")
            return None

    def _resolve_promotion_target(self, base_skill_name: str) -> str:
        """Return the carrier that promotions accumulate on for a base skill.

        If a {base}_amended evolved carrier already exists, target IT (so a second
        promotion ADDS to the accumulated text); otherwise target the base skill
        (the first promotion forks the carrier). Exactly ONE carrier per base skill.
        """
        carrier = f"{base_skill_name}_amended"
        if self._skill_packer and self._skill_packer.get_skill(carrier) is not None:
            return carrier
        return base_skill_name

    async def _synthesize_promotion_diff(
        self, mem: Memory, skill_instructions: str
    ) -> tuple[str, list[dict]]:
        """One LLM pass deciding how a memory relates to one skill.

        Returns (verdict, blocks) with verdict one of: edit | covered |
        not_belong | failed. A reply that is none of these (no blocks, no
        keyword) is a failure, not "covered": a malformed reply must not mark
        the memory promoted forever.
        """
        from ouroboros.core.prompts import MEMORY_PROMOTE_TO_SKILL_SYSTEM
        user_prompt = (
            f"PROVEN MEMORY lesson (type={mem.type.value}, "
            f"useful_count={getattr(mem, 'useful_count', 0)}):\n{mem.content}\n\n"
            f"TARGET SKILL current instructions:\n{skill_instructions}"
        )
        try:
            response = await self._llm.generate(
                system_prompt=MEMORY_PROMOTE_TO_SKILL_SYSTEM,
                user_prompt=user_prompt,
                temperature=self._aux_temperature,
                phase="manager.promote_to_skill",
                **self._aux_kwargs(),
            )
        except Exception as e:  # noqa: BLE001
            logger.warning(f"Manager._synthesize_promotion_diff LLM failed: {e}")
            return "failed", []
        text = (response.content or "").strip()
        blocks = text_patch.parse_search_replace(text)
        if blocks:
            return "edit", blocks
        head = text.strip("` \n").upper()
        if head.startswith("NOT_BELONG"):
            return "not_belong", []
        if head.startswith("COVERED"):
            return "covered", []
        return "failed", []

    @staticmethod
    def _memory_retire_due(m: Memory, cfg) -> bool:
        """Whether a memory's counters call for retirement.

        Harm-dominant: harmed more often than it was decisive, and more than
        once. Pure dead weight (only when retire_useless_min_access > 0):
        accessed enough, never decisive, never harmful, never in play on a
        SUCCESS. A useful==0 memory WITH successes is stable background
        knowledge and is intentionally not caught.
        """
        useful = getattr(m, "useful_count", 0) or 0
        harm = getattr(m, "harmful_count", 0) or 0
        if harm > useful and harm > 1:
            return True
        min_access = getattr(cfg, "retire_useless_min_access", 0) or 0
        return (min_access > 0 and useful == 0 and harm == 0
                and (getattr(m, "success_count", 0) or 0) == 0
                and (getattr(m, "access_count", 0) or 0) >= min_access)

    async def _scope_amend_memory(self, mem: Memory, cfg) -> tuple[bool, dict]:
        """Narrow a good-but-recently-harmful memory's scope (don't retire it).

        Synthesizes a boundary clause from the memory's recent harm notes as a
        SEARCH/REPLACE diff, applies it locally to the memory content, and writes
        the new full text in place via the existing _amend_memory whole-text
        entry. Returns (amended, detail) where detail carries auditable diff
        evidence (blocks, content_before/after) on success; empty dict otherwise.
        """
        original = mem.content or ""
        blocks = await self._synthesize_scope_amend_diff(mem)
        if not blocks:
            return False, {"miss_reason": "no_blocks_synthesized"}
        new_content, applied = text_patch.apply_search_replace(original, blocks)
        if applied == 0:
            return False, {
                "miss_reason": "all_blocks_missed_target",
                "blocks": self._truncate_blocks_for_event(blocks),
                "blocks_total": len(blocks),
                "content_before": self._truncate_for_event(original),
            }
        if self._supports_store_seam(
            self._memory_vault,
            "prepare_update_in_place",
            "apply_prepared_update",
        ):
            prepared = await self._memory_vault.prepare_update_in_place(
                mem, new_content
            )
            result = await self._memory_vault.apply_prepared_update(prepared)
            if result.status is not MutationStatus.APPLIED:
                return False, {
                    "miss_reason": f"store_rejected:{result.status.value}",
                    "blocks_applied": applied,
                    "blocks_total": len(blocks),
                }
            mem.content = result.value.content
            mem.embedding = result.value.embedding
        else:
            av = AssetVerdict(
                kind=AssetKind.MEMORY, ref=mem.id, action=AssetAction.AMEND,
                evidence=(
                    "governance scope-amend: "
                    f"harmful_count={getattr(mem, 'harmful_count', 0)}"
                ),
            )
            report: dict[str, int] = {
                "memories_retired": 0, "skills_retired": 0, "tools_retired": 0,
                "memories_amended": 0, "skills_amended": 0, "tools_amended": 0,
            }
            executed: list[dict[str, Any]] = []
            await self._amend_memory(av, [], new_content, report, executed)
            if report.get("memories_amended", 0) <= 0:
                return False, {
                    "miss_reason": "amend_memory_did_not_apply",
                    "blocks_applied": applied,
                    "blocks_total": len(blocks),
                    "executed": executed,
                }
        detail = {
            "blocks": self._truncate_blocks_for_event(blocks),
            "blocks_applied": applied,
            "blocks_total": len(blocks),
            "content_before": self._truncate_for_event(original),
            "content_after": self._truncate_for_event(new_content),
        }
        return True, detail

    def _consume_skill_harm_evidence(self, name: str) -> None:
        """Clear the harm evidence a landed scope-amend just acted on.

        Best-effort: failing to clear only costs a redundant re-review next
        sweep, so it must never propagate out of governance.
        """
        packer = self._skill_packer
        if not name or packer is None:
            return
        if not self._supports_store_seam(packer, "reset_harm_evidence"):
            return
        try:
            packer.reset_harm_evidence(name)
        except Exception as e:  # noqa: BLE001
            logger.warning(f"Manager: harm-evidence reset for '{name}' failed: {e}")

    async def _scope_amend_skill(self, skill) -> tuple[bool, dict]:
        """Narrow a harm-dominant skill's misleading clauses (don't retire it).

        Synthesizes a boundary clause from the Judge's recent harm notes as a
        SEARCH/REPLACE diff and routes it through the existing ``_amend_skill``
        whole-text entry, so base-forking and revision guarding are unchanged.
        Returns (amended, detail); detail carries auditable diff evidence.
        """
        name = getattr(skill, "name", "")
        original = getattr(skill, "instructions", "") or ""
        base_detail = {
            "skill": name,
            "useful_count": int(getattr(skill, "useful_count", 0) or 0),
            "harmful_count": int(getattr(skill, "harmful_count", 0) or 0),
        }
        if not original:
            return False, {**base_detail, "miss_reason": "no_instructions"}
        blocks = await self._synthesize_skill_scope_amend_diff(skill)
        if not blocks:
            return False, {**base_detail, "miss_reason": "no_blocks_synthesized"}
        new_instructions, applied = text_patch.apply_search_replace(original, blocks)
        if applied == 0:
            return False, {
                **base_detail,
                "miss_reason": "all_blocks_missed_target",
                "blocks": self._truncate_blocks_for_event(blocks),
                "blocks_total": len(blocks),
            }
        av = AssetVerdict(
            kind=AssetKind.SKILL, ref=name, action=AssetAction.AMEND,
            evidence=(
                "governance scope-amend: harm-dominant "
                f"(harmful={base_detail['harmful_count']}, "
                f"useful={base_detail['useful_count']})"
            ),
        )
        report: dict[str, int] = {
            "memories_retired": 0, "skills_retired": 0, "tools_retired": 0,
            "memories_amended": 0, "skills_amended": 0, "tools_amended": 0,
        }
        executed: list[dict[str, Any]] = []
        await self._amend_skill(av, [], new_instructions, report, executed)
        if report.get("skills_amended", 0) <= 0:
            return False, {
                **base_detail,
                "miss_reason": "amend_skill_did_not_apply",
                "blocks_applied": applied,
                "blocks_total": len(blocks),
                "executed": executed,
            }
        return True, {
            **base_detail,
            "new_ref": executed[-1].get("new_ref", name) if executed else name,
            "blocks": self._truncate_blocks_for_event(blocks),
            "blocks_applied": applied,
            "blocks_total": len(blocks),
            "chars_before": len(original),
            "chars_after": len(new_instructions),
        }

    async def _synthesize_skill_scope_amend_diff(self, skill) -> list[dict]:
        """One LLM pass: a boundary clause narrowing a skill's harmful guidance.

        Shares MEMORY_SCOPE_AMEND_SYSTEM with the memory sweep: the discipline it
        encodes (smallest edit, derive the boundary from the harm cases, keep it
        general, output nothing when there is no coherent boundary) is about
        narrowing an over-broad instruction and is not specific to either asset.
        """
        notes = getattr(skill, "recent_harm_notes", []) or []
        if not notes:
            return []
        from ouroboros.core.prompts import MEMORY_SCOPE_AMEND_SYSTEM
        harm_summary = "\n".join(f"- {n}" for n in notes)
        user_prompt = (
            f"SKILL document (its instructions are the text to edit):\n"
            f"{getattr(skill, 'instructions', '')}\n\n"
            f"Recent cases where following it caused harm:\n{harm_summary}"
        )
        try:
            response = await self._llm.generate(
                system_prompt=MEMORY_SCOPE_AMEND_SYSTEM,
                user_prompt=user_prompt,
                temperature=self._aux_temperature,
                phase="manager.skill_scope_amend",
                **self._aux_kwargs(),
            )
        except Exception as e:  # noqa: BLE001
            logger.warning(
                f"Manager._synthesize_skill_scope_amend_diff LLM failed: {e}"
            )
            return []
        return text_patch.parse_search_replace(response.content)

    async def _synthesize_scope_amend_diff(self, mem: Memory) -> list[dict]:
        """One LLM pass: a boundary-clause SEARCH/REPLACE narrowing a memory's scope."""
        notes = getattr(mem, "recent_harm_notes", []) or []
        if not notes:
            return []
        from ouroboros.core.prompts import MEMORY_SCOPE_AMEND_SYSTEM
        harm_summary = "\n".join(f"- {n}" for n in notes)
        user_prompt = (
            f"MEMORY lesson:\n{mem.content}\n\n"
            f"Recent cases where it caused harm:\n{harm_summary}"
        )
        try:
            response = await self._llm.generate(
                system_prompt=MEMORY_SCOPE_AMEND_SYSTEM,
                user_prompt=user_prompt,
                temperature=self._aux_temperature,
                phase="manager.scope_amend",
                **self._aux_kwargs(),
            )
        except Exception as e:  # noqa: BLE001
            logger.warning(f"Manager._synthesize_scope_amend_diff LLM failed: {e}")
            return []
        return text_patch.parse_search_replace(response.content)

    @staticmethod
    def _truncate_for_event(text: str, limit: int = 0) -> str:
        """Cap a text field for a trajectory-log event (observability only).

        Bounds snapshot size; never a control knob, so the cap is a fixed
        constant (600 chars) rather than a tunable config field.
        """
        if limit <= 0:
            limit = 600
        s = text or ""
        if len(s) <= limit:
            return s
        return s[:limit] + "\n[...truncated]"

    @classmethod
    def _truncate_blocks_for_event(cls, blocks: list[dict]) -> list[dict]:
        """Truncate each SEARCH/REPLACE block's text for a trajectory-log event."""
        out: list[dict] = []
        for b in blocks or []:
            out.append({
                "search": cls._truncate_for_event(b.get("search", "")),
                "replace": cls._truncate_for_event(b.get("replace", "")),
            })
        return out

    async def sweep_asset_buckets(self) -> dict[str, Any]:
        """Bucket-based dead-weight retirement. Complements govern_memory_assets.

        Why this is a SEPARATE path and not a branch of the periodic governance:
        ``govern_memory_assets`` draws its candidates from
        ``list_governance_candidates(min_access=min_review_access)`` (default 10),
        which makes the largest class of dead weight **structurally unreachable** —
        a memory that was never retrieved has ``access_count == 0`` and can never
        become a candidate, however long the run goes.

        In practice this is the largest class of dead weight: most of what a manual
        cleanup removes has ``access_count == 0``, i.e. periodic governance could
        never have seen it.

        Buckets (see ouroboros.evolution.asset_buckets):
            BASE / A -> never touched (base anchors, or proven useful)
            B        -> core==0, harm>0        purely negative
            C        -> core==0, harm==0, access==0   zero-retrieval noise
            D        -> core==0, harm==0, access>=N   retrieved but never decisive
            G        -> core==0, harm==0, 0<access<N  grey, kept by default

        ⚠ This sweep MOVES Good-Turing readings. ``f1`` is the count of memories
        injected exactly once, and buckets C/G are where those live, so a sweep
        lowers ``M0 = f1/T`` by construction. The report carries ``f1_removed``
        so downstream analysis can correct for it — comparing the level of a
        swept pool against an unswept one is a confound, not a finding.

        Never raises — returns a report.
        """
        report: dict[str, Any] = {"enabled": False, "selected": 0, "retired": 0}
        if self._memory_vault is None or self._readonly:
            return report
        cfg = get_settings().manager.evolution.memory_governance
        buckets = tuple(getattr(cfg, "bucket_sweep_buckets", ()) or ())
        if not buckets:
            return report  # disabled by config (default)
        report["enabled"] = True

        try:
            from ouroboros.evolution.asset_buckets import (
                D_ACCESS_MIN, D_INJECT_RATIO_MAX, select_for_retirement,
            )
            mems = await self._memory_vault.list_all_evolved()
            picked, sel = select_for_retirement(
                mems,
                buckets=buckets,
                d_access_min=int(getattr(cfg, "bucket_d_access_min", D_ACCESS_MIN)),
                max_actions=int(getattr(cfg, "bucket_max_actions", 0)) or None,
                protect_recent_n=int(getattr(cfg, "bucket_protect_recent", 0)),
                d_inject_ratio_max=float(
                    getattr(cfg, "bucket_d_inject_ratio_max", D_INJECT_RATIO_MAX)
                ),
            )
        except AssertionError:
            # 安全断言失败意味着选集里混进了 base 或 core>0 —— 那是逻辑错误，
            # 不是运行时故障。宁可整个 sweep 不做，也不能删错。
            logger.exception("Manager.sweep_asset_buckets: safety assertion failed; "
                             "sweep ABORTED, nothing deleted")
            report["error"] = "safety_assertion_failed"
            return report
        except Exception as e:  # noqa: BLE001
            logger.warning(f"Manager.sweep_asset_buckets: selection failed: {e}")
            report["error"] = str(e)
            return report

        report.update(sel)
        for mem in picked:
            try:
                if await self._govern_retire_memory(mem):
                    report["retired"] += 1
            except asyncio.CancelledError:
                raise
            except Exception:  # noqa: BLE001
                continue
        if report["retired"]:
            gt = sel.get("gt_impact", {})
            logger.info(
                "Manager.sweep_asset_buckets: retired %d/%d memories from buckets %s "
                "(pool %d evolved, dist %s) | Good-Turing: f1_removed=%d, "
                "access0_removed=%d -- level readings are NOT comparable across "
                "swept/unswept pools",
                report["retired"], sel.get("selected", 0), list(buckets),
                sel.get("n_evolved", 0), sel.get("buckets", {}),
                gt.get("f1_removed", 0), gt.get("access_zero_removed", 0),
            )
        return report

    async def _govern_retire_memory(self, mem: Memory, reason: str = "governance") -> bool:
        """Retire a purely-harmful evolved memory (base is refused/whitelisted)."""
        if self._memory_vault is None:
            return False
        if self._supports_store_seam(
            self._memory_vault, "prepare_retire", "apply_prepared_retire"
        ):
            try:
                try:
                    prepared = await self._memory_vault.prepare_retire(mem, reason=reason)
                except TypeError:
                    prepared = await self._memory_vault.prepare_retire(mem)
                result = await self._memory_vault.apply_prepared_retire(prepared)
                return result.status is MutationStatus.APPLIED
            except asyncio.CancelledError:
                raise
            except Exception as e:
                logger.warning(f"Manager.govern: retire of {mem.id[:8]} failed: {e}")
                return False
        if await self._is_base_memory(mem.id):
            logger.info(f"Manager.govern: refusing to retire base memory {mem.id[:8]}...")
            return False
        try:
            if await self._memory_vault.delete(mem.id):
                logger.info(
                    f"Manager.govern: retired memory {mem.id[:8]}... "
                    f"(harmful={getattr(mem, 'harmful_count', 0)}, useful=0, "
                    f"score={getattr(mem, 'score', 0):.2f})"
                )
                return True
        except Exception as e:  # noqa: BLE001
            logger.warning(f"Manager.govern: retire of {mem.id[:8]} failed: {e}")
        return False
