"""MemoryVault - Layer 3: Stratified memory with Qdrant persistence.

Manages three memory tiers: Strategic, Procedural, Tool.
Supports store, retrieve, score update, stats, and experience distillation.
"""

from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import dataclass
from typing import Any, Optional

from ouroboros.core.clock import now
from ouroboros.core.config import get_settings
from ouroboros.core.embeddings import (
    KEYWORD_TEXT_FIELDS,
    EmbeddingClient,
    QdrantVectorStore,
)
from ouroboros.core.keyword_pack import (
    keyword_query,
    keyword_text,
    merge_pack,
)
from ouroboros.core.llm import LLMClient
from ouroboros.core.parsing import (
    extract_json_array,
    loads_json_object,
    strip_llm_wrapping,
)
from ouroboros.core.schemas import (
    Experience,
    Memory,
    MemoryType,
    MemoryUsageMode,
    contribution_drift,
    tagged_text,
)

logger = logging.getLogger(__name__)


def _copy_snapshot_rows(rows: list[dict]) -> list[dict]:
    """Copy exported snapshot rows so a caller cannot mutate the cached set.

    One level of dict copy plus a copy of the only nested container (``tags``)
    is enough here and stays ~1000x cheaper than the Qdrant scroll it replaces;
    a full deepcopy would reintroduce a measurable per-save cost.
    """
    out = []
    for row in rows:
        copied = dict(row)
        tags = copied.get("tags")
        if isinstance(tags, dict):
            copied["tags"] = {
                k: (list(v) if isinstance(v, list) else v) for k, v in tags.items()
            }
        out.append(copied)
    return out


@dataclass(frozen=True)
class PreparedMemoryWrite:
    """A fully-computed memory mutation ready for a short locked apply."""

    fresh: Memory
    result: Memory
    decision: str
    target_id: Optional[str] = None
    target_revision: Any = None
    generation: Optional[int] = None


@dataclass(frozen=True)
class PreparedMemoryUpdate:
    """An embedded in-place update guarded by the source memory revision."""

    memory: Memory
    source_revision: Any


@dataclass(frozen=True)
class PreparedMemoryFeedback:
    """A feedback update computed from one persisted memory revision."""

    memory: Memory
    vector: list[float]
    source_revision: Any


@dataclass(frozen=True)
class PreparedMemoryPairMerge:
    """An embedded replacement guarded by both source memory revisions."""

    first: Memory
    second: Memory
    merged: Memory
    first_revision: Any
    second_revision: Any


@dataclass(frozen=True)
class PreparedMemoryPromotion:
    """A promoted flag update guarded by the source memory revision."""

    memory: Memory
    source_revision: Any


@dataclass(frozen=True)
class PreparedMemoryRetire:
    """A delete intent guarded by the source memory revision."""

    memory_id: str
    source_revision: Any
    reason: str = ""


class MemoryVault:
    """Stratified memory management backed by Qdrant.

    Memory tiers:
    - Strategic: High-level dilemma -> strategy mappings
    - Procedural: Concrete SOPs and step-by-step procedures
    - Tool: Tool usage patterns and effectiveness records
    """

    # Bound on the concurrent-duplicate claim set (see _claim_content). Only has
    # to cover lessons in flight at once, so it is generous at any concurrency.
    _CONTENT_CLAIM_MAX = 2048

    def __init__(
        self,
        embedding_client: Optional[EmbeddingClient] = None,
        vector_store: Optional[QdrantVectorStore] = None,
        llm_client: Optional[LLMClient] = None,
        data_path: Optional[str] = None,
        collection_name: Optional[str] = None,
    ):
        """Initialize MemoryVault.

        Args:
            embedding_client: Custom embedding client (default: local sentence-transformers).
            vector_store: Custom vector store (default: Qdrant local).
            llm_client: LLM client for distillation.
            data_path: Override Qdrant data directory. Use this to isolate
                       experiment runs from each other.
            collection_name: Override the Qdrant collection name. Used to isolate
                       memories per dataset (e.g. ``sea_memories_lifelong``). When
                       None, falls back to the config's ``collection_memories``.
        """
        settings = get_settings()
        self._embedding = embedding_client or EmbeddingClient()
        self._store = vector_store or QdrantVectorStore(
            collection_name=collection_name or settings.vector_store.collection_memories,
            dimensions=settings.embedding.dimensions,
            path=data_path,
        )
        self._llm = llm_client or LLMClient()
        self._config = settings.manager.evolution.memory_vault
        # Score-weighted sampling config (retrieval.sampling): gently re-weights
        # screened candidates by score + a zombie penalty before they reach the
        # curation LLM. temperature <= 0 disables it (deterministic top-k).
        self._sampling = settings.manager.retrieval.sampling
        # Shared auxiliary-LLM temperature (distill + dedup merge) — one knob for
        # all near-deterministic asset-operation calls (see EvolutionConfig).
        self._aux_temperature = settings.manager.evolution.aux_temperature
        self._store.ensure_collection()
        # Serializes the read-modify-write critical section of store_deduped
        # (find near-duplicate -> LLM merge -> update existing in place). Without
        # it, two subtasks distilling/attributing in parallel could both miss the
        # same near-duplicate and double-write, or merge into a stale copy. The
        # lock is per-vault (the vault is shared across a task's subtasks).
        self._write_lock = asyncio.Lock()
        self._generation = 0

    def set_tool_names(self, provider) -> None:
        """``provider()`` returns the registry's tool names; used for tool_refs."""
        self.__dict__["_tool_names"] = provider

    def set_event_log(self, log) -> None:
        self.__dict__["_event_log"] = log

    def _emit(self, memory_id: str, action: str, reason: str = "", **extra) -> None:
        log = self.__dict__.get("_event_log")
        if log is not None:
            log.emit("memory", memory_id, action, reason=reason, **extra)

    def _tag_tool_refs(self, memory: Memory) -> None:
        provider = self.__dict__.get("_tool_names")
        if provider is None:
            return
        try:
            names = provider() or []
        except Exception:  # noqa: BLE001
            return
        import re as _re

        text = memory.content or ""
        memory.tool_refs = sorted(
            n for n in names
            if n and _re.search(rf"(?<![A-Za-z0-9_]){_re.escape(n)}(?![A-Za-z0-9_])", text)
        )

    @staticmethod
    def _payload(memory: Memory) -> dict:
        """Stored payload: the memory, plus ``keyword_text`` when it has a pack."""
        payload = memory.model_dump(mode="json")
        if memory.keyword_pack:
            payload["keyword_text"] = keyword_text(memory.content, memory.keyword_pack)
        return payload

    def _put(self, memory: Memory, action: str = "", reason: str = "", **extra) -> None:
        """The one content write: tag tool_refs, upsert, log ``action``."""
        self._tag_tool_refs(memory)
        self._store.upsert(
            id=memory.id, vector=memory.embedding,
            payload=self._payload(memory),
        )
        self._bump_generation()
        if action:
            self._emit(memory.id, action, reason=reason, type=memory.type.value, **extra)

    def _pack_enabled(self) -> bool:
        return bool(getattr(getattr(self, "_config", None), "keyword_pack", False))

    def _keyword_fields(self) -> tuple[str, ...]:
        return KEYWORD_TEXT_FIELDS if self._pack_enabled() else ("content",)

    def _rare_words(self, words: list[str], content: str = "") -> list[str]:
        """``words`` not in ``content`` whose keyword text matches at most
        ``keyword_pack_max_df`` memories; [] when packs are off or the store
        cannot be asked."""
        if not self._pack_enabled():
            return []
        words = merge_pack(words, content=content)
        if not words:
            return []
        max_df = int(getattr(self._config, "keyword_pack_max_df", 20) or 0)
        if max_df <= 0:
            return words
        try:
            hits = self._store.keyword_hits(
                words, limit=max_df + 1, fields=KEYWORD_TEXT_FIELDS,
            )
        except Exception as e:  # noqa: BLE001
            logger.warning(f"keyword pack rarity check failed: {e}")
            return []
        return [w for w, ids in zip(words, hits) if len(ids) <= max_df]

    def _joined_pack(
        self, content: str, packs: list[list[str]], fresh: list[str] = (),
    ) -> list[str]:
        """Pack of a memory whose text became ``content``: the ``packs`` it
        inherits plus the rare ``fresh`` words. Packs are not kept when they are off."""
        if not self._pack_enabled():
            return []
        max_words = int(getattr(self._config, "keyword_pack_max_words", 0) or 0)
        return merge_pack(
            *packs, self._rare_words(list(fresh), content),
            content=content, max_size=max_words,
        )

    def _set_pack(self, memory_id: Optional[str], memory: Memory) -> None:
        """Persist only ``memory``'s keyword pack (a discard leaves the text alone)."""
        if memory_id is None:
            return
        point = self._store.get(memory_id, with_vectors=False)
        payload = getattr(point, "payload", None) if point is not None else None
        if not isinstance(payload, dict) or payload.get("keyword_pack", []) == memory.keyword_pack:
            return
        self._store.set_payload_fields([memory_id], {
            "keyword_pack": list(memory.keyword_pack),
            "keyword_text": keyword_text(memory.content, memory.keyword_pack),
        })
        self._bump_generation()

    def _stored_revision(self, memory: Memory):
        """Revision of the stored payload when it still reads back as ``memory``.

        A payload written before a schema field existed lacks that key, so its
        raw form never equals ``memory.model_dump``; comparing parsed forms keeps
        the "unchanged since read" guard without rejecting such payloads.
        Otherwise the dump is captured, which the apply step will not match.
        """
        from ouroboros.runtime.asset_writes import PreparedRevision

        dump = memory.model_dump(mode="json")
        point = self._store.get(memory.id, with_vectors=False)
        payload = getattr(point, "payload", None) if point is not None else None
        if isinstance(payload, dict):
            try:
                if Memory(**payload).model_dump(mode="json") == dump:
                    return PreparedRevision.capture(payload)
            except Exception:  # noqa: BLE001
                pass
        return PreparedRevision.capture(dump)

    def _drop(self, ids: list[str], reason: str = "", **extra) -> None:
        self._store.delete(list(ids))
        self._bump_generation()
        for mid in ids:
            self._emit(mid, "retire", reason=reason, **extra)

    async def clear_promotions(self, skill_name: str) -> list[str]:
        """Make memories folded into ``skill_name`` promotable again."""
        cleared: list[str] = []
        async with self.write_lock:
            for hit in self._store.scroll_all(with_vectors=True):
                payload = hit.payload or {}
                if not payload.get("promoted_to_skill") or payload.get("promoted_into") != skill_name:
                    continue
                try:
                    mem = Memory(**payload)
                except Exception:  # noqa: BLE001
                    continue
                mem.embedding = getattr(hit, "vector", None) or mem.embedding
                if mem.embedding is None:
                    mem.embedding = await self._embedding.embed_single(tagged_text(mem))
                mem.promoted_to_skill = False
                mem.promoted_into = ""
                self._put(mem, "restore", reason=f"skill '{skill_name}' retired")
                cleared.append(mem.id)
        return cleared

    @property
    def embedding_client(self) -> EmbeddingClient:
        """The shared embedding client (public seam).

        Callers that need to reuse the same model instance (e.g. the Manager
        wiring one shared client across the vault / skill packer) read this
        instead of probing the private ``_embedding`` attribute.
        """
        return self._embedding

    @property
    def write_lock(self) -> asyncio.Lock:
        """Return this vault's unique, lazily-created shared write lock.

        The public seam lets coordinators share the same lock without owning it.
        Lazy creation keeps ``__new__``-constructed test instances working.
        """
        from ouroboros.runtime.asset_writes import store_write_lock

        return store_write_lock(self)

    @property
    def generation(self) -> int:
        """Monotonic vault-wide revision for dedup search decisions."""
        attributes = object.__getattribute__(self, "__dict__")
        value = attributes.get("_generation", 0)
        if not isinstance(value, int):
            value = 0
            attributes["_generation"] = value
        return value

    def _bump_generation(self) -> None:
        self._generation = self.generation + 1

    def _claim_content(self, memory: Memory) -> bool:
        """Reserve an exact lesson body for writing; False if already claimed.

        Replaces the vault-wide generation check as the double-write guard for
        NEW memories. That check rejected a prepared write whenever any other
        memory had been written during the prepare window, which under shared-
        vault concurrency meant almost always (measured 98.4% dropped at 64
        concurrent tasks). This one rejects only what it must: the same lesson
        text being written twice concurrently.

        Callers must hold ``write_lock``. Claims are keyed on normalized content
        and kept bounded, since a run distills continuously and an unbounded set
        would grow for the life of the process.
        """
        text = " ".join((memory.content or "").split()).lower()
        if not text:
            return True  # nothing to deduplicate on; let the write proceed
        claims: dict[str, None] = self.__dict__.setdefault("_content_claims", {})
        if text in claims:
            return False
        claims[text] = None
        if len(claims) > self._CONTENT_CLAIM_MAX:
            for stale_key in list(claims)[: len(claims) // 2]:
                claims.pop(stale_key, None)
        return True

    async def store(self, memory: Memory) -> str:
        """Store a memory entry with its embedding.

        Args:
            memory: The memory to store.

        Returns:
            The ID of the stored memory.
        """
        if memory.embedding is None:
            memory.embedding = await self._embedding.embed_single(tagged_text(memory))

        self._put(memory, "create")
        logger.debug(f"Stored memory {memory.id[:8]}... type={memory.type.value}")
        return memory.id

    async def _retrieve(
        self,
        query: str,
        memory_type: Optional[MemoryType] = None,
        top_k: int = 5,
        min_score: float = 0.3,
        provenance: Optional[str] = None,
    ) -> list[Memory]:
        """Retrieve relevant memories via semantic search.

        Internal recall leg. The sole public retrieval entry point is
        :meth:`retrieve_sampled`; this and :meth:`_retrieve_hybrid` are the
        private legs it composes.

        Args:
            query: The search query.
            memory_type: Filter by memory type (or None for all).
            top_k: Number of results to return.
            min_score: Minimum similarity score threshold (default 0.3 to filter irrelevant results).
            provenance: Filter by provenance ("base"/"evolved", or None for all).
                Combined with memory_type as an AND condition. Lets the Manager
                screen seed (base) and self-distilled (evolved) memories into
                separate candidate buckets so one cannot crowd out the other.

        Returns:
            List of relevant memories sorted by relevance.
        """
        query_vector = await self._embedding.embed_single(query)

        filter_conditions: dict[str, Any] = {}
        if memory_type is not None:
            filter_conditions["type"] = memory_type.value
        if provenance is not None:
            filter_conditions["provenance"] = provenance

        results = self._store.search(
            query_vector=query_vector,
            top_k=top_k,
            score_threshold=min_score if min_score > 0 else None,
            filter_conditions=filter_conditions or None,
        )

        memories = []
        for hit in results:
            try:
                mem = Memory(**hit.payload)
                memories.append(mem)
            except Exception as e:
                logger.warning(f"Failed to deserialize memory {hit.id}: {e}")

        return memories

    async def _retrieve_hybrid(
        self,
        query: str,
        keywords: Optional[list[str]] = None,
        memory_type: Optional[MemoryType] = None,
        top_k: int = 5,
        min_score: float = 0.3,
        provenance: Optional[str] = None,
    ) -> list[Memory]:
        """Retrieve memories by semantic similarity UNION keyword full-text hits.

        Two recall legs, merged and de-duplicated by id:
        - semantic: the cosine `_retrieve` leg (recalls by meaning);
        - keyword: full-text MatchText on `content` for each keyword (recalls a
          memory whose wording drifted from the query embedding but still names
          the concept the agent enumerated).

        Same filters (memory_type / provenance) apply to both legs. The semantic
        leg is returned first (it carries a relevance score), then keyword-only
        hits are appended. When `keywords` is empty this is exactly `_retrieve`
        (so callers can pass keywords unconditionally). Never raises — the
        keyword leg degrades to empty on any failure, leaving vector recall.
        """
        semantic = await self._retrieve(
            query, memory_type=memory_type, top_k=top_k,
            min_score=min_score, provenance=provenance,
        )
        kws = [k.strip() for k in (keywords or []) if k and k.strip()]
        if not kws:
            return semantic

        seen = {m.id for m in semantic}
        out = list(semantic)
        for mem in self._keyword_candidates(
            kws, top_k=top_k, memory_type=memory_type, provenance=provenance,
        ):
            if mem.id not in seen:
                out.append(mem)
                seen.add(mem.id)
        return out

    async def _retrieve_with_scores(
        self,
        query: str,
        memory_type: Optional[MemoryType] = None,
        top_k: int = 5,
        min_score: float = 0.3,
        provenance: Optional[str] = None,
    ) -> list[tuple["Memory", float]]:
        """Semantic recall returning (Memory, cosine) pairs (descending by cosine).

        Same as `retrieve` but keeps each hit's raw cosine similarity so the
        semantic sampling leg can drive a sigmoid over it. Never persists the
        cosine onto the Memory (it is a per-recall quantity, not a stored field).
        """
        query_vector = await self._embedding.embed_single(query)
        filter_conditions: dict[str, Any] = {}
        if memory_type is not None:
            filter_conditions["type"] = memory_type.value
        if provenance is not None:
            filter_conditions["provenance"] = provenance
        results = self._store.search(
            query_vector=query_vector,
            top_k=top_k,
            score_threshold=min_score if min_score > 0 else None,
            filter_conditions=filter_conditions or None,
        )
        out: list[tuple[Memory, float]] = []
        for hit in results:
            try:
                out.append((Memory(**hit.payload), float(hit.score)))
            except Exception as e:
                logger.warning(f"Failed to deserialize memory {hit.id}: {e}")
        return out

    async def retrieve_sampled(
        self,
        query: str,
        keywords: Optional[list[str]] = None,
        memory_type: Optional[MemoryType] = None,
        top_k: int = 5,
        min_score: float = 0.3,
        provenance: Optional[str] = None,
        boost_tags: Optional[dict] = None,
    ) -> list[Memory]:
        """Two-leg sampled recall (replaces hard top-k); see MemorySamplingConfig.

        SEMANTIC leg: recall a WIDER pool, then sample down with a DYNAMIC sigmoid
        over each candidate's cosine (steep in the middle, saturating at the top
        so the highest-similarity few don't devour the budget). KEYWORD leg:
        sampled INDEPENDENTLY on a pure quality (Beta-Bernoulli) signal with its
        own budget — no cosine, so it is never polluted by similarity. The two
        results are merged (semantic first, keyword-only appended), de-duped by id.

        temperature <= 0 disables semantic sampling (deterministic top-k by
        cosine), and the keyword leg degrades to recall-order — identical to the
        old retrieve_hybrid, preserving reproducibility. Never raises beyond what
        recall does; any sampling failure falls back to recall-order top_k.
        """
        if bool(getattr(self._sampling, "random_retrieval", False)):
            return self._random_candidates(
                top_k, memory_type=memory_type, provenance=provenance
            )
        use_semantic = bool(getattr(self._sampling, "use_semantic", True))
        use_keyword = bool(getattr(self._sampling, "use_keyword", True))
        if not use_keyword:
            keywords = None

        temperature = float(getattr(self._sampling, "temperature", 0.0) or 0.0)
        if temperature <= 0:
            # Sampling off: behave exactly like the deterministic hybrid recall.
            if not use_semantic:
                return self._keyword_candidates(
                    [k.strip() for k in (keywords or []) if k and k.strip()],
                    top_k=top_k, memory_type=memory_type, provenance=provenance,
                )
            return await self._retrieve_hybrid(
                query, keywords=keywords, memory_type=memory_type,
                top_k=top_k, min_score=min_score, provenance=provenance,
            )

        mult = float(getattr(self._sampling, "recall_pool_multiplier", 2.0) or 1.0)
        pool_k = max(top_k, int(round(top_k * mult)))
        # Both legs share the SAME budget (top_k); they are sampled independently
        # then UNION-merged and de-duped by id (semantic first, keyword-only
        # appended). No separate reserved budget — keyword and semantic recall
        # the same number of slots, exactly like the deterministic hybrid recall.
        sem_k = top_k

        # --- SEMANTIC leg: wider pool, dynamic-sigmoid Gumbel-top-k -----------
        try:
            sem_pool = (
                await self._retrieve_with_scores(
                    query, memory_type=memory_type, top_k=pool_k,
                    min_score=min_score, provenance=provenance,
                )
                if use_semantic
                else []
            )
        except Exception as e:  # noqa: BLE001 — fall back to plain hybrid recall
            logger.warning(f"retrieve_sampled semantic recall failed: {e}")
            return await self._retrieve_hybrid(
                query, keywords=keywords, memory_type=memory_type,
                top_k=top_k, min_score=min_score, provenance=provenance,
            )
        if len(sem_pool) <= sem_k:
            sem_selected = [m for m, _ in sem_pool]
        else:
            try:
                sem_selected = self._sigmoid_sample(
                    sem_pool, sem_k, temperature, boost_tags=boost_tags
                )
            except Exception as e:  # noqa: BLE001 — sampling is best-effort
                logger.warning(f"retrieve_sampled sigmoid failed: {e}; cosine top-k")
                sem_selected = [m for m, _ in sem_pool[:sem_k]]

        out = list(sem_selected)
        seen = {m.id for m in out}

        # --- KEYWORD leg: independent quality sampling (no cosine) ------------
        # Same top_k budget as the semantic leg; union-merged, de-duped by id.
        kws = [k.strip() for k in (keywords or []) if k and k.strip()]
        if kws:
            try:
                kw_cands = self._keyword_candidates(
                    kws, top_k=pool_k, memory_type=memory_type, provenance=provenance,
                )
                kw_cands = [m for m in kw_cands if m.id not in seen]
                if len(kw_cands) <= top_k:
                    kw_selected = kw_cands
                else:
                    kw_selected = self._quality_sample(
                        kw_cands, top_k, temperature, boost_tags=boost_tags
                    )
                for m in kw_selected:
                    if m.id not in seen:
                        out.append(m)
                        seen.add(m.id)
            except Exception as e:  # noqa: BLE001 — keyword leg is best-effort
                logger.warning(f"retrieve_sampled keyword leg failed: {e}")
        return out

    def _keyword_candidates(
        self,
        keywords: list[str],
        top_k: int,
        memory_type: Optional[MemoryType] = None,
        provenance: Optional[str] = None,
    ) -> list["Memory"]:
        """Full-text keyword recall returning Memory objects (no cosine notion).

        ``keyword_rank`` "store" keeps the store's first ``top_k`` matches.
        "rarity" scores each memory by the sum over keywords of 1 / (number of
        memories that keyword matches) and keeps the ``top_k`` highest, so a
        memory named by a rare keyword is not cut off by a common one. Never
        raises: [] on store failure.
        """
        if not keywords:
            return []
        filter_conditions: dict[str, Any] = {}
        if memory_type is not None:
            filter_conditions["type"] = memory_type.value
        if provenance is not None:
            filter_conditions["provenance"] = provenance
        fields = self._keyword_fields()
        try:
            if getattr(self._sampling, "keyword_rank", "store") == "rarity":
                hits = self._rarity_ranked_hits(
                    keywords, top_k, filter_conditions or None, fields,
                )
            else:
                hits = self._store.search_keyword(
                    keywords, top_k=top_k,
                    filter_conditions=filter_conditions or None, fields=fields,
                )
        except Exception as e:  # noqa: BLE001 — keyword leg is best-effort
            logger.warning(f"keyword recall failed: {e}")
            return []
        out: list[Memory] = []
        for hit in hits:
            try:
                out.append(Memory(**hit.payload))
            except Exception as e:
                logger.warning(f"Failed to deserialize keyword hit {hit.id}: {e}")
        return out

    def _rarity_ranked_hits(self, keywords, top_k, filter_conditions, fields):
        queries = list(dict.fromkeys(q for q in map(keyword_query, keywords) if q))
        if not queries:
            return []
        limit = int(getattr(self._sampling, "keyword_fetch_limit", 1000) or 1000)
        score: dict[str, float] = {}
        for ids in self._store.keyword_hits(
            queries, limit=limit, filter_conditions=filter_conditions, fields=fields,
        ):
            for i in ids:
                score[i] = score.get(i, 0.0) + 1.0 / len(ids)
        ranked = sorted(score, key=lambda i: (-score[i], i))[:top_k]
        found = {str(p.id): p for p in self._store.retrieve(ranked)}
        return [found[i] for i in ranked if i in found]

    def _random_candidates(
        self,
        top_k: int,
        memory_type: Optional[MemoryType] = None,
        provenance: Optional[str] = None,
    ) -> list["Memory"]:
        """Uniform sample over the whole type/provenance-filtered pool.

        The ablation floor: same bucket filters and same budget as a real recall,
        but the query is ignored entirely.

        The candidate ids are cached per (type, provenance) bucket and refreshed
        when the collection's count changes, so a sweep over many queries costs
        one scroll rather than one per bucket per query. Only the sampled ids are
        then fetched. Stays on the recall contract of never raising.
        """
        if top_k <= 0:
            return []
        import random

        want_type = memory_type.value if memory_type is not None else None
        key = (want_type, provenance)
        try:
            count = self._store.count()
        except Exception:  # noqa: BLE001 — treat an unknown count as a miss
            count = -1
        cache = getattr(self, "_random_id_cache", None)
        if cache is None or cache.get("count") != count:
            cache = {"count": count, "buckets": {}}
            self._random_id_cache = cache
        ids = cache["buckets"].get(key)
        if ids is None:
            ids = []
            try:
                for hit in self._store.scroll_all(with_vectors=False):
                    payload = hit.payload or {}
                    if want_type is not None and payload.get("type") != want_type:
                        continue
                    if provenance is not None and payload.get("provenance") != provenance:
                        continue
                    ids.append(hit.id)
            except Exception as e:  # noqa: BLE001 — recall never raises
                logger.warning(f"random_retrieval scroll failed: {e}")
                return []
            cache["buckets"][key] = ids
        if not ids:
            return []
        picked = ids if len(ids) <= top_k else random.sample(ids, top_k)
        out: list[Memory] = []
        try:
            for hit in self._store.retrieve(picked):
                try:
                    out.append(Memory(**(hit.payload or {})))
                except Exception:
                    continue
        except Exception as e:  # noqa: BLE001 — recall never raises
            logger.warning(f"random_retrieval fetch failed: {e}")
        return out

    @staticmethod
    def _tags_intersect(mem: "Memory", boost_tags: Optional[dict]) -> bool:
        """Whether a memory's stored tags share any (axis, value) with boost_tags."""
        if not boost_tags:
            return False
        mem_tags = getattr(mem, "tags", None) or {}
        if not mem_tags:
            return False
        for axis, want_vals in boost_tags.items():
            have = mem_tags.get(axis)
            if not have or not want_vals:
                continue
            if set(v for v in have if v) & set(v for v in want_vals if v):
                return True
        return False

    def _tag_bonus(self, mem: "Memory", boost_tags: Optional[dict]) -> float:
        """Additive log-score bonus for a same-tag candidate (0.0 when no match).

        Added to a leg's sampling key so same-tag lessons are preferred WITHIN
        the recalled pool. It only raises matched candidates; it never lowers or
        drops anyone, so recall coverage is unchanged (tags never gate recall).
        """
        boost = float(getattr(self._sampling, "tag_boost", 0.0) or 0.0)
        if boost <= 0.0:
            return 0.0
        return boost if self._tags_intersect(mem, boost_tags) else 0.0

    def _sigmoid_sample(
        self, pool: list[tuple["Memory", float]], k: int, temperature: float,
        boost_tags: Optional[dict] = None,
    ) -> list["Memory"]:
        """Gumbel-top-k over a DYNAMIC logistic sigmoid of each candidate's cosine.

        p(s) = 1 / (1 + exp(-(s - c) / b)), with c = the sigmoid_center_pct
        percentile of THIS recall's cosines and b = (p90 - p10)/sigmoid_alpha
        (floored). The curve is steepest in the middle and saturates at the top,
        so the highest-similarity few do not monopolize the budget while the
        mid-upper band (reachable long-tail) keeps a real chance. Sampling key:
        log(p)/temperature + Gumbel — lower temperature => sigmoid dominates.
        """
        import math
        import random

        sims = [s for _, s in pool]
        arr = sorted(sims)
        n = len(arr)

        def _pct(p: float) -> float:
            if n == 1:
                return arr[0]
            idx = p / 100.0 * (n - 1)
            lo = int(idx)
            hi = min(lo + 1, n - 1)
            frac = idx - lo
            return arr[lo] * (1 - frac) + arr[hi] * frac

        center_pct = float(getattr(self._sampling, "sigmoid_center_pct", 50.0) or 50.0)
        alpha = float(getattr(self._sampling, "sigmoid_alpha", 5.0) or 5.0)
        b_floor = float(getattr(self._sampling, "sigmoid_b_floor", 0.03) or 0.03)
        c = _pct(center_pct)
        spread = _pct(90.0) - _pct(10.0)
        b = max(spread / alpha, b_floor) if alpha > 0 else b_floor

        keys: list[tuple[float, int]] = []
        for rank, (_m, s) in enumerate(pool):
            p = 1.0 / (1.0 + math.exp(-(s - c) / b))
            p = max(p, 1e-12)
            g = -math.log(-math.log(random.random() + 1e-12) + 1e-12)
            key = math.log(p) / max(temperature, 1e-6) + g + self._tag_bonus(_m, boost_tags)
            keys.append((key, rank))
        keys.sort(key=lambda t: t[0], reverse=True)
        chosen = sorted(r for _, r in keys[:k])
        return [pool[r][0] for r in chosen]

    def _quality_sample(
        self, cands: list["Memory"], k: int, temperature: float,
        boost_tags: Optional[dict] = None,
    ) -> list["Memory"]:
        """Gumbel-top-k over a pure Beta-Bernoulli QUALITY posterior (no cosine).

        For each memory, theta ~ Beta(1 + pos, 1 + neg) where
          pos = useful_count + g*(success_count - useful_count)
          neg = harmful_count + g*((access - success) - harmful)
        i.e. the Judge's decisive-positive evidence dominates, with subtask
        outcomes folded in at weight g. A memory whose wording drifted from the
        query embedding but is genuinely high-value wins here on merit alone.
        Sampling key: log(theta_draw)/temperature + Gumbel.

        The Beta prior is a fixed symmetric Beta(1,1) — the standard uniform /
        Laplace-smoothing default (an unproven memory starts neutral at theta=0.5
        and needs real evidence to move). It is a modeling constant, NOT a tuning
        knob, so it is hard-coded here rather than exposed in config.
        `quality_outcome_weight`
        (the only meaningful lever) stays configurable.
        """
        import math
        import random

        a0 = b0 = 1.0  # fixed symmetric Beta(1,1) prior (uniform / Laplace smoothing)
        g = float(getattr(self._sampling, "quality_outcome_weight", 0.3) or 0.0)
        keys: list[tuple[float, int]] = []
        for rank, m in enumerate(cands):
            n = int(getattr(m, "access_count", 0) or 0)
            suc = int(getattr(m, "success_count", 0) or 0)
            use = int(getattr(m, "useful_count", 0) or 0)
            harm = int(getattr(m, "harmful_count", 0) or 0)
            pos = use + g * (suc - use)
            neg = harm + g * ((n - suc) - harm)
            a = a0 + max(pos, 0.0)
            b = b0 + max(neg, 0.0)
            theta = random.betavariate(a, b)
            theta = max(theta, 1e-12)
            gum = -math.log(-math.log(random.random() + 1e-12) + 1e-12)
            key = math.log(theta) / max(temperature, 1e-6) + gum + self._tag_bonus(m, boost_tags)
            keys.append((key, rank))
        keys.sort(key=lambda t: t[0], reverse=True)
        chosen = sorted(r for _, r in keys[:k])
        return [cands[r] for r in chosen]

    async def update_scores(
        self,
        memory_id: str,
        was_useful: bool,
        contribution: str = "",
        note: str = "",
        record_outcome: bool = True,
        frozen: bool = False,
        severity: float = 1.0,
        contribution_only: bool = False,
        expected_fingerprint: str = "",
    ) -> None:
        """Update a memory's dynamic score + accumulated counters after access.

        Single read-modify-write: bumps access/score + success/failure_count
        (record_access) AND the Judge's contribution attribution
        (record_contribution: useful/harmful + harm note), so periodic governance
        has both the outcome signal and the decisive-or-not signal.

        Args:
            memory_id: ID of the accessed memory.
            was_useful: Whether the in-play subtask succeeded.
            contribution: Judge's per-memory attribution ("useful"/"harmful"/
                "neutral"). "" means the caller has no attribution to offer,
                which is NOT the same as "neutral": neutral is a ruling that the
                memory decided nothing and so must not move the retrieval prior,
                while absent leaves the score on the outcome-only drift.
            note: short harm evidence retained when contribution == "harmful".
            record_outcome: When False, skip the outcome-based scoring
                (record_access: access_count/score/success/failure) and apply
                ONLY the Judge's contribution attribution. Used when the in-play
                subtask's outcome is not a trustworthy usefulness signal (e.g. a
                terminal synthesis step that is success-by-construction), so a
                meaningless "success" cannot reward recall. The GT-aware
                useful/harmful attribution is an independent supervision signal
                and is still applied.
            frozen: The caller is a frozen/read-only run. Mirrors the
                attribution into the frozen_* counters.
        """
        try:
            prepared = await self.prepare_score_update(
                memory_id,
                was_useful,
                contribution=contribution,
                note=note,
                record_outcome=record_outcome,
                frozen=frozen,
                severity=severity,
                contribution_only=contribution_only,
                expected_fingerprint=expected_fingerprint,
            )
            if prepared is None:
                logger.warning(f"Memory {memory_id} not found for score update")
                return
            await self.apply_prepared_feedback(prepared)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            logger.error(f"Failed to update score for {memory_id}: {e}")

    async def prepare_score_update(
        self,
        memory_id: str,
        was_useful: bool,
        contribution: str = "",
        note: str = "",
        record_outcome: bool = True,
        frozen: bool = False,
        severity: float = 1.0,
        contribution_only: bool = False,
        expected_fingerprint: str = "",
    ) -> Optional[PreparedMemoryFeedback]:
        """Prepare score/contribution feedback without holding the write lock.

        ``severity`` only sharpens a HARMFUL attribution's score penalty (see
        ``ouroboros.core.schemas.contribution_drift``); the default 1.0 is the
        plain per-event drift, which is what every dataset that supplies no
        weighting gets.
        """
        from ouroboros.runtime.asset_writes import PreparedRevision

        points = self._store.retrieve([memory_id], with_vectors=True)
        if not points:
            return None
        point = points[0]
        mem = Memory(**point.payload)
        if expected_fingerprint:
            from ouroboros.runtime.task_feedback import asset_content_fingerprint
            if asset_content_fingerprint("memory", mem) != expected_fingerprint:
                return None
        if contribution_only:
            # Injection was already counted during execution. Only an explicit
            # task-level attribution may change the prior here.
            if contribution in ("useful", "harmful", "neutral"):
                mem.score = max(0.0, min(1.0, mem.score + contribution_drift(
                    contribution, was_useful, severity,
                )))
        elif record_outcome:
            mem.record_access(was_useful, contribution, severity)
        else:
            # Getting here at all means the memory WAS injected, so the injection
            # tally must move even though the outcome-based scoring leg is off.
            # Leaving it still would produce useful_count>0 with access_count==0,
            # which the bucket sweep reads as zero-retrieval noise and deletes.
            #
            # Only the counter moves: score / success / failure stay untouched,
            # which is what record_outcome=False is actually there to suppress
            # (a terminal synthesis subtask succeeds by construction, so its
            # outcome is not evidence about the recalled memories' quality).
            mem.access_count += 1
            mem.last_accessed = now()
        mem.record_contribution(contribution, note, frozen=frozen)
        return PreparedMemoryFeedback(
            memory=mem,
            vector=list(point.vector),
            source_revision=PreparedRevision.capture(point.payload),
        )

    async def apply_prepared_feedback(self, prepared: PreparedMemoryFeedback):
        """Apply prepared feedback if no writer changed the memory meanwhile."""
        from ouroboros.runtime.asset_writes import MutationResult

        async with self.write_lock:
            try:
                point = self._store.get(prepared.memory.id, with_vectors=False)
                payload = getattr(point, "payload", None) if point is not None else None
                if payload is None or not isinstance(payload, dict):
                    return MutationResult.skipped()
                if not prepared.source_revision.matches(payload):
                    return MutationResult.skipped()
                self._store.upsert(
                    id=prepared.memory.id,
                    vector=prepared.vector,
                    payload=self._payload(prepared.memory),
                )
                self._bump_generation()
                return MutationResult.applied(prepared.memory)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning(f"MemoryVault prepared feedback failed: {exc}")
                return MutationResult.failed(exc)

    async def record_retrievals(self, memory_ids: list[str]) -> int:
        """Bump ``retrieved_count`` for memories that entered a candidate pool.

        Counted at the CANDIDATE boundary, not at injection: appearing as a
        candidate already costs a slot in the pool and a slot in the curator's
        prompt, whether or not curation picks it. ``access_count`` remains the
        injected-only tally, so the two together separate "was recalled" from
        "was actually used" — the distinction dead-weight judgement needs (a
        never-recalled entry is dormant; a much-recalled never-injected entry is
        active noise, and the two deserve opposite treatment).

        Counter-only write (no vector read, no full payload rewrite) and no write
        lock: this is not part of any correctness-gating state, so it must not
        serialize against the asset writers. Never raises.
        """
        ids = [str(m) for m in dict.fromkeys(memory_ids) if str(m)]
        if not ids:
            return 0
        try:
            if not hasattr(self._store, "add_payload_counter"):
                return 0
            return self._store.add_payload_counter(ids, "retrieved_count", 1)
        except asyncio.CancelledError:
            raise
        except Exception as e:  # noqa: BLE001 - bookkeeping must never break a run
            logger.warning(f"MemoryVault.record_retrievals failed: {e}")
            return 0

    async def list_governance_candidates(self, min_access: int = 0) -> list[Memory]:
        """Scroll all EVOLVED memories mature enough for periodic governance.

        Returns full Memory objects (with accumulated counts) where
        access_count >= min_access. Base/seed memories are excluded (they are
        immutable anchors — governance never retires/amends them in place).
        Cheap: scrolls payloads only (no vectors). Never raises — [] on failure.
        """
        try:
            self._store.ensure_collection()
            out: list[Memory] = []
            for point in self._store.scroll_all(with_vectors=False):
                payload = point.payload or {}
                if payload.get("provenance", "evolved") == "base":
                    continue
                if int(payload.get("access_count", 0) or 0) < min_access:
                    continue
                try:
                    out.append(Memory(**payload))
                except Exception:
                    continue
            return out
        except Exception as e:
            logger.warning(f"Failed to list governance candidates: {e}")
            return []

    async def list_all_evolved(self) -> list[Memory]:
        """Every EVOLVED memory, with NO maturity gate. Base excluded.

        Deliberately different from ``list_governance_candidates``, which gates on
        ``access_count >= min_review_access`` (default 10). That gate makes the
        largest class of dead weight **structurally unreachable**: a memory that
        was never retrieved has ``access_count == 0``, so it can never become a
        governance candidate, no matter how long the run goes.

        Most of what a manual cleanup removes falls in this class, so this method
        exists to let bucket-based retirement reach them.

        Cheap: payloads only, no vectors. Never raises — [] on failure.
        """
        try:
            self._store.ensure_collection()
            out: list[Memory] = []
            for point in self._store.scroll_all(with_vectors=False):
                payload = point.payload or {}
                if payload.get("provenance", "evolved") == "base":
                    continue
                try:
                    out.append(Memory(**payload))
                except Exception:
                    continue
            return out
        except Exception as e:
            logger.warning(f"Failed to list evolved memories: {e}")
            return []

    async def get(self, memory_id: str) -> Optional[Memory]:
        """Fetch a single memory by id (or None).

        Used by the Manager to check provenance before honoring a retire ruling:
        base/seed memories are whitelisted from deletion.
        """
        try:
            point = self._store.get(memory_id, with_vectors=False)
            if point is None:
                return None
            return Memory(**point.payload)
        except Exception as e:
            logger.warning(f"Failed to fetch memory {memory_id}: {e}")
            return None

    async def delete(self, memory_id: str) -> bool:
        """Hard-delete a memory by id (executed on a Judge retire ruling).

        Unlike the score-decay path, this physically removes the entry from
        Qdrant. The Manager calls this when the Judge rules a memory should be
        retired (e.g. it actively misled the agent this run). Returns True if a
        deletion was issued.
        """
        try:
            self._drop([memory_id], reason="delete")
            logger.info(f"Deleted memory {memory_id[:8]}... (Judge retire ruling)")
            return True
        except Exception as e:
            logger.warning(f"Failed to delete memory {memory_id}: {e}")
            return False

    async def embed_text(self, text: str) -> list[float]:
        """Embed a single text via the vault's embedding client.

        Lets callers (e.g. Manager governance) reuse the vault's embedding seam
        without reaching into the private ``_embedding`` attribute.
        """
        return await self._embedding.embed_single(text)

    async def prepare_update_in_place(
        self, mem: Memory, new_content: str
    ) -> PreparedMemoryUpdate:
        """Embed an in-place update without mutating the supplied memory."""
        from ouroboros.runtime.asset_writes import PreparedRevision
        from ouroboros.runtime.task_feedback import asset_content_fingerprint

        point = self._store.get(mem.id, with_vectors=False)
        source = point.payload if point is not None else mem.model_dump(mode="json")
        if asset_content_fingerprint("memory", source) != asset_content_fingerprint("memory", mem):
            raise ValueError("memory content changed before preparing amendment")
        revision = PreparedRevision.capture(source)
        updated = Memory(**source)
        updated.amend_count = max(updated.amend_count, mem.amend_count)
        updated.content = new_content
        updated.keyword_pack = merge_pack(updated.keyword_pack, content=new_content)
        updated.embedding = await self._embedding.embed_single(tagged_text(updated))
        return PreparedMemoryUpdate(
            memory=updated,
            source_revision=revision,
        )

    async def apply_prepared_update(self, prepared: PreparedMemoryUpdate):
        """Apply an embedded update if the persisted source is still unchanged."""
        async with self.write_lock:
            return self._apply_prepared_update_unlocked(prepared)

    def _apply_prepared_update_unlocked(self, prepared: PreparedMemoryUpdate):
        """Apply an update while the caller holds ``write_lock``."""
        from ouroboros.runtime.asset_writes import MutationResult

        try:
            point = self._store.get(prepared.memory.id, with_vectors=False)
            if point is None or not prepared.source_revision.matches(point.payload):
                return MutationResult.skipped()
            self._put(prepared.memory, "amend")
            return MutationResult.applied(prepared.memory)
        except Exception as exc:
            logger.warning(f"MemoryVault prepared update failed: {exc}")
            return MutationResult.failed(exc)

    async def update_in_place(self, mem: Memory, new_content: str) -> None:
        """Rewrite a memory's content in place, preserving id/score/access_count.

        Recomputes the embedding and upserts. Owns the embed + store seam so the
        Manager's amend path never touches ``_embedding`` / ``_store`` directly.
        """
        prepared = await self.prepare_update_in_place(mem, new_content)
        result = await self.apply_prepared_update(prepared)
        if result.value is not None:
            mem.content = result.value.content
            mem.embedding = result.value.embedding

    async def prepare_mark_promoted(
        self, mem: Memory, into: str = ""
    ) -> Optional[PreparedMemoryPromotion]:
        """Prepare a promoted flag update, including any needed embedding."""
        from ouroboros.runtime.asset_writes import PreparedRevision

        point = self._store.get(mem.id, with_vectors=False)
        if point is None:
            return None
        current = Memory(**point.payload)
        if current.promoted_to_skill:
            return None
        promoted = current.model_copy(deep=True)
        promoted.promoted_to_skill = True
        promoted.promoted_into = into
        if promoted.embedding is None:
            promoted.embedding = await self._embedding.embed_single(tagged_text(promoted))
        return PreparedMemoryPromotion(
            memory=promoted,
            source_revision=PreparedRevision.capture(point.payload),
        )

    async def apply_prepared_promotion(self, prepared: PreparedMemoryPromotion):
        """Apply a promoted flag update under the vault lock."""
        async with self.write_lock:
            return self._apply_prepared_promotion_unlocked(prepared)

    def _apply_prepared_promotion_unlocked(self, prepared: PreparedMemoryPromotion):
        """Apply promotion while a cross-store coordinator holds ``write_lock``."""
        from ouroboros.runtime.asset_writes import MutationResult

        try:
            if not self._matches_prepared_promotion_unlocked(prepared):
                return MutationResult.skipped()
            self._put(prepared.memory, "promote", into=prepared.memory.promoted_into)
            return MutationResult.applied(prepared.memory)
        except Exception as exc:
            logger.warning(f"MemoryVault prepared promotion failed: {exc}")
            return MutationResult.failed(exc)

    def _matches_prepared_promotion_unlocked(
        self, prepared: PreparedMemoryPromotion
    ) -> bool:
        """Check promotion source revision while ``write_lock`` is held."""
        point = self._store.get(prepared.memory.id, with_vectors=False)
        return bool(
            point is not None
            and prepared.source_revision.matches(point.payload)
            and point.payload.get("provenance", "evolved") != "base"
            and not point.payload.get("promoted_to_skill", False)
        )

    async def mark_promoted(self, mem: Memory, into: str = "") -> None:
        """Set promoted_to_skill on a memory and persist it (never raises).

        Used for BOTH a real promotion and an 'already covered' decline, so a
        resolved memory is never re-attempted on the next sweep. Owns the embed
        + upsert so the Manager never touches the vault's store/embedding.
        """
        try:
            prepared = await self.prepare_mark_promoted(mem, into=into)
            if prepared is not None:
                result = await self.apply_prepared_promotion(prepared)
                if result.value is not None:
                    mem.promoted_to_skill = True
                    mem.embedding = result.value.embedding
        except asyncio.CancelledError:
            raise
        except Exception as e:  # noqa: BLE001
            logger.warning(f"MemoryVault: failed to mark memory {mem.id[:8]} promoted: {e}")

    async def prepare_pair_merge(
        self, first: Memory, second: Memory, merged: Memory
    ) -> PreparedMemoryPairMerge:
        """Embed a pair replacement and capture both source revisions lock-free."""
        from ouroboros.runtime.asset_writes import PreparedRevision

        replacement = merged.model_copy(deep=True)
        replacement.keyword_pack = self._joined_pack(
            replacement.content,
            [first.keyword_pack, second.keyword_pack, replacement.keyword_pack],
        )
        if replacement.embedding is None:
            replacement.embedding = await self._embedding.embed_single(
                tagged_text(replacement)
            )
        return PreparedMemoryPairMerge(
            first=first.model_copy(deep=True),
            second=second.model_copy(deep=True),
            merged=replacement,
            first_revision=self._stored_revision(first),
            second_revision=self._stored_revision(second),
        )

    async def apply_prepared_pair_merge(self, prepared: PreparedMemoryPairMerge):
        """Best-effort write merged memory then delete unchanged source pair."""
        async with self.write_lock:
            return self._apply_prepared_pair_merge_unlocked(prepared)

    def _apply_prepared_pair_merge_unlocked(self, prepared: PreparedMemoryPairMerge):
        """Apply a pair merge while the caller holds ``write_lock``."""
        from ouroboros.runtime.asset_writes import MutationResult

        try:
            first = self._store.get(prepared.first.id, with_vectors=False)
            second = self._store.get(prepared.second.id, with_vectors=False)
            if first is None or second is None:
                return MutationResult.skipped()
            for point, revision in (
                (first, prepared.first_revision),
                (second, prepared.second_revision),
            ):
                payload = point.payload
                if not revision.matches(payload):
                    return MutationResult.skipped()
                provenance = payload.get("provenance", "evolved")
                if getattr(provenance, "value", provenance) == "base":
                    return MutationResult.skipped()
            self._put(
                prepared.merged, "merge",
                sources=[prepared.first.id, prepared.second.id],
            )
            self._drop(
                [i for i in (prepared.first.id, prepared.second.id) if i != prepared.merged.id],
                reason=f"merged into {prepared.merged.id}",
            )
            return MutationResult.applied(prepared.merged)
        except Exception as exc:
            logger.warning(f"MemoryVault prepared pair merge failed: {exc}")
            return MutationResult.failed(exc)

    async def prepare_retire(self, mem: Memory, reason: str = "") -> PreparedMemoryRetire:
        """Prepare a deletion intent guarded on the memory's CONTENT.

        Counters (access/retrieved/useful/harmful, last_accessed) are left out of
        the guard on purpose: a retire is decided minutes before it is applied,
        and any retrieval in between moved them, so a whole-payload guard
        silently skipped exactly the high-traffic memories that most needed
        retiring. Callers re-check the counters themselves; this guard only
        stops deleting a memory whose text was rewritten in the meantime.
        """
        from ouroboros.runtime.asset_writes import PreparedRevision
        from ouroboros.runtime.task_feedback import asset_content_view

        return PreparedMemoryRetire(
            memory_id=mem.id,
            source_revision=PreparedRevision.capture(asset_content_view("memory", mem)),
            reason=reason,
        )

    async def apply_prepared_retire(self, prepared: PreparedMemoryRetire):
        """Delete an unchanged evolved memory under the vault lock."""
        async with self.write_lock:
            return self._apply_prepared_retire_unlocked(prepared)

    def _apply_prepared_retire_unlocked(self, prepared: PreparedMemoryRetire):
        """Apply retirement while the caller holds ``write_lock``."""
        from ouroboros.runtime.asset_writes import MutationResult
        from ouroboros.runtime.task_feedback import asset_content_view

        try:
            point = self._store.get(prepared.memory_id, with_vectors=False)
            if point is None:
                return MutationResult.skipped()
            try:
                # Parse first so a legacy payload missing a defaulted field reads
                # the same as the Memory the intent was prepared from.
                current = Memory(**point.payload)
            except Exception:  # noqa: BLE001
                current = point.payload
            if not prepared.source_revision.matches(asset_content_view("memory", current)):
                return MutationResult.skipped()
            provenance = point.payload.get("provenance", "evolved")
            if getattr(provenance, "value", provenance) == "base":
                return MutationResult.skipped()
            self._drop([prepared.memory_id], reason=getattr(prepared, "reason", "") or "governance")
            return MutationResult.applied(prepared.memory_id)
        except Exception as exc:
            logger.warning(f"MemoryVault prepared retire failed: {exc}")
            return MutationResult.failed(exc)

    async def distill_candidates(
        self, experience: Experience, assets_in_play: Optional[dict] = None
    ) -> list[Memory]:
        """Distill an experience into memory candidates without storing them.

        Uses LLM to extract reusable principles from the trajectory.

        Args:
            experience: The raw experience to distill.
            assets_in_play: Optional {"memories": [...], "skills": [...]} that
                were available to the agent during this task. Shown to the
                distiller with a "do not duplicate" guard so it looks before
                writing (same discipline as the subtask-level distill).

        Returns:
            List of distilled memory candidates.
        """
        traj_summary = self._format_trajectory(experience)

        from ouroboros.core.prompts import (
            build_memory_distill_system,
            build_tagging_instructions,
            render_assets_in_play,
            MEMORY_DISTILL_NO_DUP_GUARD,
        )
        try:
            from ouroboros.core.config import get_settings as _gs
            memory_tags = _gs().memory_tags
        except Exception:
            memory_tags = None
        system_prompt = build_memory_distill_system() + build_tagging_instructions(memory_tags)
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
            f"Task outcome: {experience.outcome.value}\n\n"
            "The final task outcome and diagnosis below supersede any provisional "
            "conclusions in the trajectory. Interpret the final answer using that "
            "outcome and diagnosis; a failed answer is not a correct reference answer. "
            "Distill lessons consistent with the final grade.\n\n"
            f"Final answer actually graded:\n{experience.final_answer or '(not recorded)'}\n\n"
            f"Final diagnosis:\n{experience.diagnosis or '(not recorded)'}\n\n"
            f"Trajectory:\n{traj_summary}"
        )
        if assets_block:
            user_content += f"\n\n{assets_block}"
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ]

        response = await self._llm.chat(
            messages=messages,
            temperature=self._aux_temperature,
            max_tokens=self._config.distill_max_tokens,
            phase="memory.distill",
        )

        memories: list[Memory] = []
        try:
            # Extract the JSON-array payload from the (possibly <think>/fence-
            # wrapped) reply via the shared parsing seam.
            insights = extract_json_array(response.content)
            insights = json.loads(insights)
            if not isinstance(insights, list):
                insights = [insights]

            for insight in insights:
                mem_type_str = insight.get("type", "procedural")
                try:
                    mem_type = MemoryType(mem_type_str)
                except ValueError:
                    mem_type = MemoryType.PROCEDURAL

                tags: dict[str, list[str]] = {}
                if memory_tags is not None and memory_tags.applies_to(mem_type.value):
                    tags = memory_tags.sanitize(insight.get("tags", {}))

                content_val = insight.get("content", "")
                if isinstance(content_val, (dict, list)):
                    try:
                        content_val = json.dumps(content_val, ensure_ascii=False)
                    except (TypeError, ValueError):
                        content_val = str(content_val)
                elif not isinstance(content_val, str):
                    content_val = str(content_val)

                mem = Memory(
                    type=mem_type,
                    content=content_val,
                    source_task_id=experience.task_id,
                    usage_mode=MemoryUsageMode.ON_DEMAND,
                    tags=tags,
                )
                memories.append(mem)

        except (json.JSONDecodeError, KeyError, TypeError, ValueError) as e:
            logger.warning(f"Failed to parse distillation output: {e}")
            # Fallback: store raw content as a single procedural memory
            # But strip thinking / fence wrapping first (shared parsing seam).
            fallback_content = strip_llm_wrapping(response.content)[:500]
            if fallback_content:
                mem = Memory(
                    type=MemoryType.PROCEDURAL,
                    content=fallback_content,
                    source_task_id=experience.task_id,
                )
                memories.append(mem)

        logger.info(f"Distilled {len(memories)} memory candidates from experience {experience.id[:8]}...")
        return memories

    async def distill(
        self, experience: Experience, assets_in_play: Optional[dict] = None
    ) -> list[Memory]:
        """Backward-compatible distill-and-store wrapper."""
        candidates = await self.distill_candidates(experience, assets_in_play)
        stored: list[Memory] = []
        for candidate in candidates:
            stored.append(await self.store_deduped(candidate))
        return stored

    async def prepare_store_deduped(self, mem: Memory) -> PreparedMemoryWrite:
        """Perform embedding, duplicate search, and merge LLM work outside the lock."""
        from ouroboros.runtime.asset_writes import PreparedRevision

        fresh = mem.model_copy(deep=True)
        # An incoming pack holds the writing task's keyword words; only its rare
        # words are kept.
        task_words = list(fresh.keyword_pack)
        fresh.keyword_pack = self._joined_pack(fresh.content, [], task_words)
        if fresh.embedding is None:
            fresh.embedding = await self._embedding.embed_single(tagged_text(fresh))
        generation = self.generation
        threshold = getattr(self._config, "write_dedup_cosine", None)
        if not threshold or not (fresh.content or "").strip():
            return PreparedMemoryWrite(
                fresh=fresh, result=fresh, decision="plain",
                generation=generation,
            )
        duplicate = await self._find_duplicate(fresh, threshold)
        if duplicate is None:
            return PreparedMemoryWrite(
                fresh=fresh, result=fresh, decision="plain",
                generation=generation,
            )

        decision, merged_content = await self._decide_merge(duplicate, fresh)
        result = fresh
        if decision == "discard":
            result = duplicate.model_copy(deep=True)
            result.keyword_pack = self._joined_pack(
                result.content, [duplicate.keyword_pack], task_words,
            )
        elif decision == "merge" and merged_content:
            result = duplicate.model_copy(deep=True)
            result.content = merged_content
            result.keyword_pack = self._joined_pack(
                merged_content, [duplicate.keyword_pack], task_words,
            )
            result.embedding = await self._embedding.embed_single(tagged_text(result))
        elif decision != "new":
            decision = "fallback"
        return PreparedMemoryWrite(
            fresh=fresh,
            result=result,
            decision=decision,
            target_id=duplicate.id,
            target_revision=self._stored_revision(duplicate),
            generation=generation,
        )

    async def apply_prepared_write(self, prepared: PreparedMemoryWrite):
        """Apply a prepared memory mutation under the vault lock.

        Staleness is judged against the SPECIFIC memory this write targets
        (``target_revision``), not against a vault-wide counter.

        The counter was the wrong instrument, and it silently cost lessons. It
        is bumped by ANY write to ANY memory, while ``prepare`` spends tens of
        seconds outside the lock (embedding + duplicate search + a merge LLM
        call). With one MemoryVault shared by every concurrent task, the odds
        that some unrelated task writes during that window approach 1, so
        prepared writes were discarded en masse — measured drop rate 50% at 2
        concurrent tasks, 87.5% at 8, 98.4% at 64. Manager.commit does not
        re-prepare, so each discard is a distilled lesson permanently lost: the
        very thing self-evolution accumulates. Consistent with that, 23% of
        recent tasks recorded ZERO principles and the median was 1.

        A concurrent write to an UNRELATED memory cannot invalidate this one:
        a fresh memory carries a fresh id, so writing it is always safe. Two
        hazards are real, and each now has a guard that names it:

        * merging into a target that changed underneath us -> ``target_revision``
        * two tasks distilling the SAME lesson at once, which would double-write
          it -> ``_claim_content``, which admits the first and skips the rest

        The residual risk is a merely SIMILAR (not identical) lesson created
        during the window and therefore not merged. That is bounded, and the
        periodic pairwise merge sweep exists to consolidate duplicates after the
        fact. Keeping a duplicate a later sweep merges beats dropping a lesson
        nothing can recover.
        """
        from ouroboros.runtime.asset_writes import MutationResult

        async with self.write_lock:
            try:
                if prepared.target_id is None and not self._claim_content(
                    prepared.fresh if prepared.decision != "merge" else prepared.result
                ):
                    # An identical lesson landed while we were preparing.
                    return MutationResult.skipped()
                if prepared.target_id is not None:
                    point = self._store.get(prepared.target_id, with_vectors=False)
                    if (
                        point is None
                        or prepared.target_revision is None
                    ):
                        return MutationResult.skipped()
                    # Some legacy/test VectorStore doubles do not implement get()
                    # and return a synthetic mock payload. Real adapters return a
                    # dict; only that concrete state can establish staleness.
                    payload = getattr(point, "payload", None)
                    if isinstance(payload, dict) and not prepared.target_revision.matches(
                        payload
                    ):
                        return MutationResult.skipped()
                if prepared.decision == "discard":
                    self._set_pack(prepared.target_id, prepared.result)
                    return MutationResult.applied(prepared.result)
                result = prepared.result if prepared.decision == "merge" else prepared.fresh
                self._put(result, "merge" if prepared.decision == "merge" else "create")
                return MutationResult.applied(result)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning(f"MemoryVault prepared write failed: {exc}")
                return MutationResult.failed(exc)

    async def store_deduped(self, mem: Memory) -> Memory:
        """Store a memory, merging into a near-duplicate instead of accreting.

        Searches same-type memories for a near-duplicate (cosine >=
        write_dedup_cosine). On a hit: LLM-merge new+existing into one lesson and
        UPDATE the existing entry in place (keeps its id => access_count/score
        history preserved), returning the updated memory; the new entry is NOT
        written. On no hit / any failure: plain store (fail-safe — never drop a
        lesson). Base (seed) memories are not merge targets (their content is
        human-authored and must stay verbatim).
        """
        try:
            prepared = await self.prepare_store_deduped(mem)
            for attempt in range(2):
                if prepared.decision in {"plain", "fallback"}:
                    # A plain store writes a NEW id, so an unrelated concurrent
                    # write cannot make it unsafe. Only an IDENTICAL lesson
                    # racing us must be suppressed; gating on the vault-wide
                    # generation instead dropped lessons wholesale (see
                    # apply_prepared_write).
                    async with self.write_lock:
                        if self._claim_content(prepared.fresh):
                            mem.embedding = prepared.fresh.embedding
                            mem.keyword_pack = list(prepared.fresh.keyword_pack)
                            await self.store(mem)
                            return mem
                        break  # identical lesson already landed this window
                else:
                    result = await self.apply_prepared_write(prepared)
                    if result.value is not None:
                        mem.embedding = prepared.fresh.embedding
                        return result.value
                if attempt == 0:
                    # Compatibility wrapper gets one synchronous re-prepare
                    # after stale. Manager's split path intentionally does not.
                    prepared = await self.prepare_store_deduped(mem)
            # A second race is best-effort skip. If a duplicate target is still
            # present, return it rather than resurrecting the fresh duplicate.
            if prepared.target_id is not None:
                point = self._store.get(prepared.target_id, with_vectors=False)
                payload = getattr(point, "payload", None) if point is not None else None
                if isinstance(payload, dict):
                    return Memory(**payload)
            mem.embedding = prepared.fresh.embedding
            mem.keyword_pack = list(prepared.fresh.keyword_pack)
            return mem
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning(f"dedup prepare failed: {exc}; storing as new")
        # Ordinary prepare failures retain the legacy never-drop fallback.
        mem.keyword_pack = []
        if mem.embedding is None:
            mem.embedding = await self._embedding.embed_single(tagged_text(mem))
        async with self.write_lock:
            await self.store(mem)
        return mem

    async def _find_duplicate(self, mem: Memory, threshold: float) -> Optional[Memory]:
        """Return the best evolved same-type merge target above threshold, or None.

        Only evolved memories are merge targets — base/seed memories are
        human-authored priors and must not be rewritten by a merge.

        When multiple near-duplicates exist (saturated topic), prefer the one
        with the highest access_count — it's the most-retrieved variant and
        merging into it concentrates value where retrieval already points.
        """
        hits = await self._retrieve(
            tagged_text(mem), memory_type=mem.type, top_k=3,
            min_score=threshold, provenance="evolved",
        )
        candidates = [c for c in hits if c.id != mem.id]
        if not candidates:
            return None
        if len(candidates) == 1:
            return candidates[0]
        # Multiple near-duplicates: pick the most-accessed (retrieval hotspot)
        return max(candidates, key=lambda c: (c.access_count or 0, c.score or 0))

    async def _merge_into(self, existing: Memory, fresh: Memory) -> Optional[Memory]:
        """LLM decide merge/discard/new for `fresh` against `existing`. None on failure.

        - "merge": update existing's content + embedding in place (preserving its
          id / access_count / score), return the updated entry; fresh not written.
        - "discard": fresh is fully covered by existing — leave existing untouched
          and return it; fresh not written.
        - "new": fresh is a DISTINCT lesson despite surface similarity — store it
          as its own entry and return it (existing untouched). This is the escape
          hatch so a real new insight the similarity screen wrongly flagged is not
          forced into merge/discard; the prompt keeps it a sparing, non-default
          choice.
        Returns None ONLY on LLM/parse failure, so the caller falls back to a
        plain store (never silently dropping a genuinely new lesson).
        """
        decision, merged_content = await self._decide_merge(existing, fresh)
        if decision == "discard":
            logger.info(f"Discarded near-duplicate memory (covered by {existing.id[:8]}...)")
            return existing
        if decision == "new":
            try:
                await self.store(fresh)
                return fresh
            except Exception as e:
                logger.warning(f"dedup 'new' store failed: {e}")
                return None
        if decision != "merge" or not merged_content:
            return None
        try:
            existing.keyword_pack = self._joined_pack(
                merged_content, [existing.keyword_pack], fresh.keyword_pack,
            )
            existing.content = merged_content
            existing.embedding = await self._embedding.embed_single(tagged_text(existing))
            self._put(existing, "merge")
            return existing
        except Exception as e:
            logger.warning(f"dedup merge upsert failed: {e}")
            return None

    async def _decide_merge(
        self, existing: Memory, fresh: Memory
    ) -> tuple[str, str]:
        """Run only the merge decision LLM; never persist either memory."""
        from ouroboros.core.prompts import MEMORY_MERGE_SYSTEM
        user_prompt = (
            f"EXISTING lesson:\n{existing.content}\n\n"
            f"NEW lesson:\n{fresh.content}"
        )
        try:
            response = await self._llm.generate(
                system_prompt=MEMORY_MERGE_SYSTEM,
                user_prompt=user_prompt,
                temperature=self._aux_temperature,
                phase="memory.dedup_merge",
            )
        except Exception as e:
            logger.warning(f"dedup merge LLM failed: {e}")
            return "", ""
        decision, merged_content = self._parse_merge(response.content)
        return decision, merged_content

    @staticmethod
    def _parse_merge(raw: str) -> tuple[str, str]:
        """Parse the merge LLM's JSON into (decision, content).

        decision in {"merge", "discard", "new"} ("" on parse failure -> caller
        stores new). For backward compatibility, a response with only
        {content:...} and no decision is treated as "merge" when content is
        non-empty.
        """
        try:
            parsed = loads_json_object(raw)
            if parsed is None:
                return "", ""
            content = str(parsed.get("content", "") or "").strip()
            decision = str(parsed.get("decision", "") or "").strip().lower()
            if decision not in {"merge", "discard", "new"}:
                # Legacy shape ({content:...} only) => infer.
                decision = "merge" if content else ""
            return decision, content
        except Exception:
            return "", ""

    def _format_trajectory(self, experience: Experience) -> str:
        """Format trajectory for LLM consumption."""
        lines = []
        for i, step in enumerate(experience.trajectory[:20], 1):
            step_type = step.get("step_type", "unknown")
            content = step.get("content", "")[:200]
            lines.append(f"Step {i} [{step_type}]: {content}")
        return "\n".join(lines)

    def count(self) -> int:
        """Total memories in the pool, without reading any payload.

        The cheap counterpart to :meth:`export_snapshot`: Qdrant answers this
        from collection metadata (~8ms at 2k memories) whereas the export must
        scroll every payload (~6.6s at 2k). Callers that only need the pool SIZE
        (dashboard count cards, snapshot stats) must use this. Returns 0 rather
        than raising so an observability path never breaks a run.
        """
        try:
            return int(self._store.count() or 0)
        except Exception as e:  # noqa: BLE001 - observability must not be fatal
            logger.warning(f"Memory count failed: {e}")
            return 0

    def export_snapshot(self) -> list[dict]:
        """Export all memories for state snapshot (paginated, no cap).

        Scrolls the whole collection page-by-page so the dashboard sees every
        memory. The scroll is a full-collection read (~1.2s at 2k memories) and
        the dashboard calls this on EVERY snapshot save — dozens of times per
        task — so the result is cached against ``generation``, which only moves
        when the vault is actually written. Cache hits are free; the returned
        list is a copy so a caller cannot mutate the cached rows.
        """
        # Read via __dict__ so MagicMock-based test doubles (which synthesize any
        # attribute) miss the cache instead of unpacking a Mock, matching how
        # ``generation`` guards itself.
        cached = object.__getattribute__(self, "__dict__").get("_snapshot_cache")
        if isinstance(cached, tuple) and cached[0] == self.generation:
            return _copy_snapshot_rows(cached[1])
        try:
            self._store.ensure_collection()
            memories: list[dict] = []
            for point in self._store.scroll_all(with_vectors=False):
                payload = point.payload or {}
                memories.append({
                    "id": str(point.id),
                    "type": payload.get("type", "unknown"),
                    "content": str(payload.get("content", ""))[:300],
                    "provenance": payload.get("provenance", "evolved"),
                    "score": payload.get("score", 0.0),
                    "access_count": payload.get("access_count", 0),
                    # Cross-task accumulated attribution (drives §11.4 governance):
                    # useful/harmful = Judge contribution tallies; success/failure
                    # = in-play subtask outcomes; promoted = already folded into a skill.
                    # frozen_* is the subset earned under frozen/read-only runs.
                    "useful_count": payload.get("useful_count", 0),
                    "harmful_count": payload.get("harmful_count", 0),
                    "frozen_useful_count": payload.get("frozen_useful_count", 0),
                    "frozen_harmful_count": payload.get("frozen_harmful_count", 0),
                    "success_count": payload.get("success_count", 0),
                    "failure_count": payload.get("failure_count", 0),
                    # Times the body was amended in place (repeated-rewrite signal).
                    "amend_count": payload.get("amend_count", 0),
                    "promoted_to_skill": payload.get("promoted_to_skill", False),
                    "created_at": payload.get("created_at", ""),
                    # Write-time classification tags (see configs/memory_tags.json).
                    "tags": payload.get("tags", {}) or {},
                })
            self._snapshot_cache = (self.generation, memories)
            return _copy_snapshot_rows(memories)
        except Exception as e:
            logger.warning(f"Failed to export memory snapshot: {e}")
            return []

    async def list_by_source_task(self, task_id: str) -> list[Memory]:
        """EVOLVED memories written by one task (``source_task_id == task_id``).

        Used to revoke an episode's lessons once the episode is graded wrong.
        base entries are skipped: they are immutable anchors and never carry a
        source task anyway. Never raises — returns [] on any store error.
        """
        if not task_id:
            return []
        out: list[Memory] = []
        try:
            for point in self._store.scroll_all(with_vectors=False):
                payload = point.payload or {}
                if payload.get("provenance", "evolved") == "base":
                    continue
                if payload.get("source_task_id") != task_id:
                    continue
                try:
                    out.append(Memory(**payload))
                except Exception:
                    continue
        except Exception as e:  # noqa: BLE001
            logger.warning(f"list_by_source_task({task_id[:8]}) failed: {e}")
            return []
        return out

    async def find_merge_pairs(
        self,
        scope_ids: Optional[set[str]] = None,
        scope_task_ids: Optional[set[str]] = None,
        threshold: Optional[float] = None,
        max_pairs: Optional[int] = None,
    ) -> list[tuple[Memory, Memory]]:
        """Find high-similarity EVOLVED memory pairs for post-hoc merge review.

        Pulls pairs of memories whose embeddings are close (cosine >= threshold)
        for the Manager to rule merge/keep. Intentionally CROSS-TYPE (the pool is
        all evolved memories regardless of type).

        Args:
            scope_ids: a pair qualifies only if AT LEAST ONE member's id is here.
            scope_task_ids: a pair qualifies only if AT LEAST ONE member's
                source_task_id is here (Mode A). OR-combined with scope_ids; both
                None => whole-library sweep (Mode B).
            threshold: cosine bar (defaults to config merge_pair_cosine).
            max_pairs: hard cap on returned pairs (bounds the LLM fan-out).
                None => config merge_max_pairs. On a pool of real size this cap,
                not `threshold`, is what decides how much one sweep merges.

        Returns pairs sorted by similarity desc, each memory in AT MOST ONE pair
        (greedy). base/seed memories never appear. Never raises.
        """
        if threshold is None:
            threshold = getattr(self._config, "merge_pair_cosine", 0.7)
        if max_pairs is None:
            max_pairs = int(getattr(self._config, "merge_max_pairs", 50) or 50)
        try:
            import numpy as _np

            # Scroll ALL evolved memories with their vectors.
            mems: list[Memory] = []
            vecs: list[list[float]] = []
            for point in self._store.scroll_all(with_vectors=True):
                payload = point.payload or {}
                if payload.get("provenance", "evolved") == "base":
                    continue  # base is an immutable anchor — never a merge member
                vec = point.vector
                if not vec:
                    continue
                try:
                    mems.append(Memory(**payload))
                    vecs.append(vec)
                except Exception:
                    continue

            n = len(mems)
            if n < 2:
                return []

            # Normalized matrix => cosine = dot product. Pairwise upper triangle.
            mat = _np.array(vecs, dtype=_np.float32)
            norms = _np.linalg.norm(mat, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            mat = mat / norms
            sims = mat @ mat.T

            # Collect candidate (score, i, j) above threshold, i<j.
            iu, ju = _np.triu_indices(n, k=1)
            scores = sims[iu, ju]
            mask = scores >= threshold
            cand = sorted(
                zip(scores[mask].tolist(), iu[mask].tolist(), ju[mask].tolist()),
                key=lambda t: t[0], reverse=True,
            )

            # Greedy matching: each memory used in at most one pair. Apply scope
            # filter (at least one end in scope) when provided. scope_ids and
            # scope_task_ids are OR-combined; both None => no filter (Mode B).
            has_scope = scope_ids is not None or scope_task_ids is not None

            def _in_scope(m) -> bool:
                if scope_ids is not None and m.id in scope_ids:
                    return True
                if scope_task_ids is not None and (
                    getattr(m, "source_task_id", None) in scope_task_ids
                ):
                    return True
                return False

            used: set[int] = set()
            pairs: list[tuple[Memory, Memory]] = []
            for _score, i, j in cand:
                if i in used or j in used:
                    continue
                if has_scope and not (_in_scope(mems[i]) or _in_scope(mems[j])):
                    continue
                pairs.append((mems[i], mems[j]))
                used.add(i)
                used.add(j)
                if len(pairs) >= max_pairs:
                    break
            return pairs
        except Exception as e:
            logger.warning(f"find_merge_pairs failed: {e}")
            return []
