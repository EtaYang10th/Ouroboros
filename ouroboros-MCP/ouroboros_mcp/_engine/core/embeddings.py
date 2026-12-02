"""Embedding generation and vector store (Qdrant) integration.

Provides:
- EmbeddingClient: generates embeddings via LiteLLM (OpenAI-compatible API)
- QdrantVectorStore: CRUD operations on Qdrant collections
- SearchResult: typed search result container
"""

from __future__ import annotations

import asyncio
import logging
import os
import threading
from dataclasses import dataclass, field
from typing import Any, Optional, Protocol, Sequence, runtime_checkable

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchText,
    MatchValue,
    PointStruct,
    QueryRequest,
    TextIndexParams,
    TextIndexType,
    TokenizerType,
    VectorParams,
)

from ouroboros_mcp._engine.core.config import get_settings
from ouroboros_mcp._engine.core.keyword_pack import word_set

logger = logging.getLogger(__name__)

# Payload fields with a full-text index. ``keyword_text`` = content + keyword pack.
KEYWORD_TEXT_FIELDS = ("content", "keyword_text")

# MiniLM on a single short text is a sub-20ms op, but torch defaults its thread
# pool to the host core count (256 here) and then spends all of its time in
# thread contention: measured 2900ms/call at 128 threads vs 12ms at 1. Since
# encode() runs on the event loop's behalf while dozens of LLM streams need to
# be drained, that difference is the whole concurrency ceiling. Capped here,
# before the first torch import, because torch reads these at import time.
_EMBED_TORCH_THREADS = 1


def _cap_embedding_threads() -> None:
    """Pin torch/BLAS to a single thread for the embedding model."""
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(var, str(_EMBED_TORCH_THREADS))
    try:
        import torch

        torch.set_num_threads(_EMBED_TORCH_THREADS)
    except Exception as e:  # noqa: BLE001 - a missing/odd torch must not be fatal
        logger.warning(f"Could not cap torch threads for embeddings: {e}")


@dataclass
class SearchResult:
    """A single vector search result.

    ``vector`` is populated only when the caller requested vectors (e.g. via
    ``retrieve(..., with_vectors=True)`` or ``scroll_all(with_vectors=True)``);
    it is None for plain search/keyword hits.
    """

    id: str
    score: float
    payload: dict[str, Any] = field(default_factory=dict)
    vector: Optional[list[float]] = None


@runtime_checkable
class VectorStore(Protocol):
    """The seam every memory/skill store crosses to reach a vector backend.

    QdrantVectorStore is the production adapter; InMemoryVectorStore is the
    test adapter. Callers depend on this interface, never on a raw client, so
    all Qdrant pagination/payload knowledge stays inside the adapter.
    """

    def ensure_collection(self) -> None: ...
    def upsert(self, id: str, vector: list[float], payload: dict[str, Any]) -> None: ...
    def add_payload_counter(self, ids: list[str], field: str, amount: int = 1) -> int: ...
    def search(
        self,
        query_vector: list[float],
        top_k: int = 5,
        score_threshold: Optional[float] = None,
        filter_conditions: Optional[dict[str, Any]] = None,
    ) -> list[SearchResult]: ...
    def search_keyword(
        self,
        keywords: list[str],
        top_k: int = 10,
        filter_conditions: Optional[dict[str, Any]] = None,
        fields: Sequence[str] = ("content",),
    ) -> list[SearchResult]: ...
    def keyword_hits(
        self,
        keywords: list[str],
        limit: int,
        filter_conditions: Optional[dict[str, Any]] = None,
        fields: Sequence[str] = ("content",),
    ) -> list[list[str]]: ...
    def set_payload_fields(self, ids: list[str], values: dict[str, Any]) -> None: ...
    def delete(self, ids: list[str]) -> None: ...
    def count(self) -> int: ...
    def retrieve(self, ids: list[str], with_vectors: bool = False) -> list[SearchResult]: ...
    def get(self, id: str, with_vectors: bool = False) -> Optional[SearchResult]: ...
    def scroll_all(self, with_vectors: bool = False, page: int = 256): ...


class EmbeddingClient:
    """Generate embeddings using a local sentence-transformers model.

    Zero external API dependency. Downloads model on first use (~80MB).
    Default model: all-MiniLM-L6-v2 (384 dimensions, fast on CPU).

    Includes an LRU cache to avoid redundant encode calls for identical texts
    (e.g. tool descriptions re-embedded across subtasks, or store_deduped
    re-querying the same content). The cache is bounded to prevent memory bloat.

    Usage:
        client = EmbeddingClient()
        vectors = await client.embed(["hello world", "foo bar"])
    """

    _CACHE_MAX_SIZE = 512  # Max cached text→vector entries.

    def __init__(self, model_name: Optional[str] = None):
        settings = get_settings()
        self._model_name = model_name or settings.embedding.local_model
        self._model = None  # Lazy load
        self._dimensions: Optional[int] = None
        # LRU cache: text -> vector (list[float]). Bounded by _CACHE_MAX_SIZE.
        self._cache: dict[str, list[float]] = {}
        self._cache_order: list[str] = []  # access order (oldest first)
        # encode() runs in a worker thread, so two concurrent embeds can race on
        # the lazy load. A threading (not asyncio) lock is what applies there.
        self._model_lock = threading.Lock()

    def _ensure_model(self):
        """Lazy-load the sentence-transformers model."""
        if self._model is not None:
            return
        with self._model_lock:
            if self._model is not None:
                return
            _cap_embedding_threads()
            from sentence_transformers import SentenceTransformer

            model = SentenceTransformer(self._model_name)
            self._dimensions = model.get_embedding_dimension()
            self._model = model
            logger.info(
                f"Loaded local embedding model: {self._model_name} "
                f"(dims={self._dimensions})"
            )

    def _cache_get(self, text: str) -> Optional[list[float]]:
        """Retrieve from cache and promote to most-recent."""
        vec = self._cache.get(text)
        if vec is not None:
            # Promote to end (most-recently used).
            try:
                self._cache_order.remove(text)
            except ValueError:
                pass
            self._cache_order.append(text)
        return vec

    def _cache_put(self, text: str, vec: list[float]) -> None:
        """Insert into cache, evicting oldest if at capacity."""
        if text in self._cache:
            return  # already cached
        if len(self._cache) >= self._CACHE_MAX_SIZE:
            # Evict oldest entry.
            evict = self._cache_order.pop(0)
            self._cache.pop(evict, None)
        self._cache[text] = vec
        self._cache_order.append(text)

    async def embed(self, texts: list[str]) -> list[list[float]]:
        """Generate embeddings for a list of texts (cache-aware).

        Texts already in the cache are served without a model call. Only
        cache-misses are batched and sent to the model in one encode call.
        """
        if not texts:
            return []

        results: list[Optional[list[float]]] = [None] * len(texts)
        miss_indices: list[int] = []
        miss_texts: list[str] = []

        for i, text in enumerate(texts):
            cached = self._cache_get(text)
            if cached is not None:
                results[i] = cached
            else:
                miss_indices.append(i)
                miss_texts.append(text)

        if miss_texts:
            vectors = await asyncio.to_thread(self._encode_blocking, miss_texts)
            for idx, text, vec in zip(miss_indices, miss_texts, vectors):
                results[idx] = vec
                self._cache_put(text, vec)

        return results  # type: ignore[return-value]

    def _encode_blocking(self, texts: list[str]) -> list[list[float]]:
        """Run the model synchronously; called only inside a worker thread.

        Lazy model load happens here too, so the multi-second first-load never
        lands on the event loop either.
        """
        self._ensure_model()
        return self._model.encode(texts, normalize_embeddings=True).tolist()

    async def embed_single(self, text: str) -> list[float]:
        """Generate embedding for a single text (cache-aware)."""
        results = await self.embed([text])
        return results[0]

    async def health_check(self) -> None:
        """Eagerly load the model and embed a probe string at startup.

        Memory (and skill-cosine) retrieval is a CORE capability: if the
        embedding model can't load, the Manager's memory screen silently returns
        [] and the run degrades to 0% memory injection without error. Call this
        once before a run so such a failure is LOUD and FATAL at startup.

        Raises:
            RuntimeError: if the model fails to load or produce a vector.
        """
        try:
            vec = await self.embed_single("ouroboros embedding health check")
        except Exception as e:
            raise RuntimeError(
                f"EmbeddingClient health check FAILED for model "
                f"'{self._model_name}': {e!r}. Memory/skill retrieval depends on "
                f"this; refusing to start a run that would silently degrade to 0% "
                f"memory injection. Likely a transformers/sentence-transformers "
                f"version conflict (check `pip show transformers sentence-transformers`)."
            ) from e
        if not vec:
            raise RuntimeError(
                "EmbeddingClient health check produced an EMPTY vector. "
                "Refusing to start."
            )
        # `self._dimensions` is read FROM the model, so comparing the vector
        # against it can never fail — the useful comparison is against the
        # dimension declared in configs/models.yaml, which comes from a different
        # source entirely. Qdrant collections are created with the DECLARED size,
        # so a mismatch (e.g. swapping the model without editing the yaml) makes
        # every upsert fail at runtime instead of here.
        declared = getattr(get_settings().embedding, "dimensions", None)
        if declared and len(vec) != int(declared):
            raise RuntimeError(
                f"Embedding dimension MISMATCH: model '{self._model_name}' "
                f"produces {len(vec)}-dim vectors but configs/models.yaml declares "
                f"embedding.dimensions={declared}. Qdrant collections are created "
                f"with the declared size, so every upsert would fail. Fix the yaml "
                f"(or the model path) before running."
            )
        logger.info(
            f"EmbeddingClient health check OK ({self._model_name}, dims={len(vec)})"
        )

    @property
    def dimensions(self) -> int:
        """Return the embedding dimensions."""
        self._ensure_model()
        return self._dimensions


class QdrantVectorStore:
    """Vector store backed by Qdrant for semantic search.

    Manages collections for tools, memories, and experiences.
    Supports upsert, search with filters, and deletion.

    Usage:
        store = QdrantVectorStore(collection_name="sea_tools")
        await store.ensure_collection()
        await store.upsert("tool-1", vector, {"name": "calculator", "score": 0.8})
        results = await store.search(query_vector, top_k=5)
    """

    def __init__(
        self,
        collection_name: str,
        host: Optional[str] = None,
        port: Optional[int] = None,
        dimensions: Optional[int] = None,
        path: Optional[str] = None,
    ):
        settings = get_settings()
        self._collection_name = collection_name
        self._host = host or settings.vector_store.host
        self._port = port or settings.vector_store.port
        self._dimensions = dimensions or settings.embedding.dimensions

        # Support local file-based mode (no server needed)
        local_path = path or settings.vector_store.path
        self._local = bool(local_path)
        # Local mode only: point id -> (index words per text field, scalar
        # payload values for filters). See _local_word_index.
        self._word_index: Optional[dict[str, tuple[dict, dict]]] = None
        self._word_lock = threading.Lock()
        if local_path:
            self._client = QdrantClient(path=local_path)
        else:
            # qdrant-client defaults to a 5s timeout, which is a per-REQUEST
            # budget covering time spent queued in the client's own connection
            # pool -- not server work. Measured on this box: a search takes 6ms
            # against an idle server, yet a 16-process sharded run produced 207
            # timeouts, because many concurrent callers per process queue behind a
            # small pool. The server was at 2.6% CPU throughout, so the 5s was
            # never Qdrant being slow. A generous timeout costs nothing when the
            # server is healthy and removes a failure mode that scales with shard
            # count; genuine unavailability still surfaces, just later.
            self._client = QdrantClient(
                host=self._host, port=self._port,
                timeout=settings.vector_store.timeout_s,
            )
        self._collection_ready = False

    def ensure_collection(self) -> None:
        """Create the collection if it doesn't exist."""
        if self._collection_ready:
            return

        collections = self._client.get_collections().collections
        existing_names = [c.name for c in collections]

        if self._collection_name not in existing_names:
            try:
                self._client.create_collection(
                    collection_name=self._collection_name,
                    vectors_config=VectorParams(
                        size=self._dimensions,
                        distance=Distance.COSINE,
                    ),
                )
                logger.info(f"Created Qdrant collection: {self._collection_name}")
            except Exception as e:  # noqa: BLE001
                # TOCTOU: another process (e.g. a concurrent eval sharing this
                # server) may have created the collection between our
                # get_collections() check and this create. Qdrant returns 409
                # "already exists" in that case — treat it as success (idempotent)
                # rather than crashing. Any other error is re-raised.
                if "already exist" in str(e).lower() or "409" in str(e):
                    logger.info(
                        f"Qdrant collection '{self._collection_name}' was created "
                        f"concurrently by another process; continuing."
                    )
                else:
                    raise

        # Ensure a full-text payload index on `content` so keyword (MatchText)
        # search works alongside vector search. Idempotent: Qdrant no-ops if the
        # index already exists, and we swallow any error so an older collection
        # that predates this index (or a backend that lacks it) never breaks the
        # vector path. This is what powers MemoryVault.retrieve_hybrid's keyword
        # leg — purely additive to the existing cosine recall.
        self._ensure_content_text_index()

        self._collection_ready = True

    def _ensure_content_text_index(self) -> None:
        """Create the full-text payload indexes (idempotent, never raises).

        A text index lets MatchText do tokenized full-text matching. ``content``
        is the memory body; ``keyword_text`` is the body plus the memory's
        keyword pack (only present on memories that have one). We use a word
        tokenizer with lowercasing so keyword recall is case-insensitive and not
        whitespace-brittle. Safe to call on every ensure_collection — Qdrant
        treats re-creating an identical index as a no-op; any failure is logged
        and ignored (keyword recall simply stays unavailable, vector recall is
        unaffected).
        """
        for field_name in KEYWORD_TEXT_FIELDS:
            try:
                self._client.create_payload_index(
                    collection_name=self._collection_name,
                    field_name=field_name,
                    field_schema=TextIndexParams(
                        type=TextIndexType.TEXT,
                        tokenizer=TokenizerType.WORD,
                        min_token_len=2,
                        max_token_len=30,
                        lowercase=True,
                    ),
                )
            except Exception as e:  # noqa: BLE001 — index is best-effort
                # Was debug, i.e. invisible under the default INFO root level. If
                # this index is missing, MatchText matches nothing and hybrid
                # retrieval's KEYWORD leg returns [] forever — the vector leg keeps
                # working, so the degradation is otherwise completely silent.
                logger.warning(f"{field_name} text index ensure skipped/failed: {e}")

    def upsert(
        self,
        id: str,
        vector: list[float],
        payload: dict[str, Any],
    ) -> None:
        """Insert or update a vector with payload.

        Args:
            id: Unique identifier for the point.
            vector: Embedding vector.
            payload: Metadata to store alongside the vector.
        """
        self.ensure_collection()

        self._client.upsert(
            collection_name=self._collection_name,
            points=[
                PointStruct(
                    id=id,
                    vector=vector,
                    payload=payload,
                )
            ],
        )
        self._index_put(str(id), payload)

    # ---- local (file) mode keyword matching -------------------------------
    # Local Qdrant ignores payload indexes: its MatchText is a case-sensitive
    # substring test ("kyiv" misses "Kyiv", "yiv" hits it), not the word match
    # of a server text index. Local mode therefore matches keywords here, the
    # way the server's word tokenizer would (lowercase words of 2-30 chars, a
    # keyword matching when all its words occur), over a per-point word index.
    # A local store is held by one process, and every write in it goes through
    # this class, so each write below keeps the index current.

    @staticmethod
    def _index_entry(payload: dict) -> tuple[dict, dict]:
        payload = payload or {}
        words = {f: word_set(payload.get(f)) for f in KEYWORD_TEXT_FIELDS}
        values = {
            k: v for k, v in payload.items()
            if k not in KEYWORD_TEXT_FIELDS and isinstance(v, (str, int, float, bool))
        }
        return words, values

    def _local_word_index(self) -> list[tuple[str, tuple[dict, dict]]]:
        """Snapshot of the word index, built from the store on first use."""
        with self._word_lock:
            if self._word_index is None:
                self._word_index = {
                    hit.id: self._index_entry(hit.payload)
                    for hit in self.scroll_all(with_vectors=False)
                }
            return list(self._word_index.items())

    def _index_put(self, pid: str, payload: dict) -> None:
        if not self._local:
            return
        with self._word_lock:
            if self._word_index is not None:
                self._word_index[pid] = self._index_entry(payload)

    def _index_update(self, ids: list[str], values: dict[str, Any]) -> None:
        if not self._local:
            return
        with self._word_lock:
            if self._word_index is None:
                return
            for pid in map(str, ids):
                entry = self._word_index.get(pid)
                if entry is None:
                    continue
                words, scalars = dict(entry[0]), dict(entry[1])
                for k, v in values.items():
                    if k in KEYWORD_TEXT_FIELDS:
                        words[k] = word_set(v)
                    elif isinstance(v, (str, int, float, bool)):
                        scalars[k] = v
                    else:
                        scalars.pop(k, None)
                self._word_index[pid] = (words, scalars)

    def _index_drop(self, ids: list[str]) -> None:
        if not self._local:
            return
        with self._word_lock:
            if self._word_index is not None:
                for pid in map(str, ids):
                    self._word_index.pop(pid, None)

    def _local_keyword_ids(
        self,
        keywords: list[str],
        fields: Sequence[str],
        filter_conditions: Optional[dict[str, Any]],
    ) -> list[list[str]]:
        """Per keyword, the ids whose ``fields`` hold all its words, in id order."""
        index = self._local_word_index()
        if filter_conditions:
            index = [
                (pid, entry) for pid, entry in index
                if all(entry[1].get(k) == v for k, v in filter_conditions.items())
            ]
        out: list[list[str]] = []
        for kw in keywords:
            need = word_set(kw)
            ids = sorted(
                pid for pid, (words, _) in index
                if need and any(need <= words.get(f, frozenset()) for f in fields)
            ) if need else []
            out.append(ids)
        return out

    def search(
        self,
        query_vector: list[float],
        top_k: int = 5,
        score_threshold: Optional[float] = None,
        filter_conditions: Optional[dict[str, Any]] = None,
    ) -> list[SearchResult]:
        """Search for similar vectors.

        Args:
            query_vector: The query embedding.
            top_k: Number of results to return.
            score_threshold: Minimum similarity score.
            filter_conditions: Key-value pairs for payload filtering.

        Returns:
            List of SearchResult sorted by similarity (descending).
        """
        self.ensure_collection()

        # Build filter if conditions provided
        qdrant_filter = None
        if filter_conditions:
            must_conditions = [
                FieldCondition(key=k, match=MatchValue(value=v))
                for k, v in filter_conditions.items()
            ]
            qdrant_filter = Filter(must=must_conditions)

        results = self._client.query_points(
            collection_name=self._collection_name,
            query=query_vector,
            limit=top_k,
            score_threshold=score_threshold,
            query_filter=qdrant_filter,
        )

        return [
            SearchResult(
                id=str(hit.id),
                score=hit.score,
                payload=hit.payload or {},
            )
            for hit in results.points
        ]

    @staticmethod
    def _keyword_filter(
        keyword: str,
        fields: Sequence[str],
        filter_conditions: Optional[dict[str, Any]],
    ) -> Filter:
        should = [FieldCondition(key=f, match=MatchText(text=keyword)) for f in fields]
        must = None
        if filter_conditions:
            must = [
                FieldCondition(key=k, match=MatchValue(value=v))
                for k, v in filter_conditions.items()
            ]
        return Filter(should=should, must=must)

    def search_keyword(
        self,
        keywords: list[str],
        top_k: int = 10,
        filter_conditions: Optional[dict[str, Any]] = None,
        fields: Sequence[str] = ("content",),
    ) -> list[SearchResult]:
        """Full-text keyword search over text payload ``fields`` (no vector).

        Complements vector search: a memory whose wording drifted from the
        query embedding can still be recalled by an exact keyword hit. Each
        keyword becomes one MatchText condition per field, combined with OR
        (should), so a point matching ANY keyword in ANY field qualifies.
        Optional filter_conditions (e.g. provenance/type) are AND-ed in as must
        conditions.

        Returns SearchResult list (score is 0.0 — keyword hits are unranked by
        relevance here; the caller merges them with vector hits and the curation
        LLM does the precision work). Never raises — [] on any failure so the
        hybrid path degrades gracefully to vector-only.
        """
        kws = [k.strip() for k in (keywords or []) if k and k.strip()]
        if not kws:
            return []
        self.ensure_collection()
        if self._local:
            try:
                hits = self._local_keyword_ids(kws, fields, filter_conditions)
                ids = sorted({pid for ids in hits for pid in ids})[: max(0, int(top_k))]
                found = {p.id: p for p in self.retrieve(ids)}
                return [found[i] for i in ids if i in found]
            except Exception as e:  # noqa: BLE001 — keyword recall is best-effort
                logger.warning(f"search_keyword failed: {e}")
                return []
        try:
            should = [
                FieldCondition(key=f, match=MatchText(text=kw))
                for kw in kws for f in fields
            ]
            must = None
            if filter_conditions:
                must = [
                    FieldCondition(key=k, match=MatchValue(value=v))
                    for k, v in filter_conditions.items()
                ]
            qfilter = Filter(should=should, must=must)
            points, _ = self._client.scroll(
                collection_name=self._collection_name,
                scroll_filter=qfilter,
                limit=top_k,
                with_payload=True,
                with_vectors=False,
            )
            return [
                SearchResult(id=str(p.id), score=0.0, payload=p.payload or {})
                for p in points
            ]
        except Exception as e:  # noqa: BLE001 — keyword recall is best-effort
            logger.warning(f"search_keyword failed: {e}")
            return []

    def keyword_hits(
        self,
        keywords: list[str],
        limit: int,
        filter_conditions: Optional[dict[str, Any]] = None,
        fields: Sequence[str] = ("content",),
    ) -> list[list[str]]:
        """Ids matching each keyword (any of ``fields``), at most ``limit`` each.

        One list per keyword, in store (point id) order, ids only. A list of
        exactly ``limit`` ids may be truncated. Raises on store failure so a
        caller can tell "no match" from "could not ask".
        """
        if not keywords:
            return []
        self.ensure_collection()
        if self._local:
            cap = max(1, int(limit))
            return [ids[:cap] for ids in self._local_keyword_ids(keywords, fields, filter_conditions)]
        requests = [
            QueryRequest(
                filter=self._keyword_filter(kw, fields, filter_conditions),
                limit=max(1, int(limit)),
                with_payload=False,
                with_vector=False,
            )
            for kw in keywords
        ]
        out: list[list[str]] = []
        for start in range(0, len(requests), 64):
            responses = self._client.query_batch_points(
                collection_name=self._collection_name,
                requests=requests[start:start + 64],
            )
            out.extend([str(p.id) for p in r.points] for r in responses)
        return out

    def set_payload_fields(self, ids: list[str], values: dict[str, Any]) -> None:
        """Overwrite the given payload keys on ``ids``; other keys and the vector stay."""
        if not ids or not values:
            return
        self.ensure_collection()
        self._client.set_payload(
            collection_name=self._collection_name,
            payload=values,
            points=list(ids),
        )
        self._index_update(list(ids), values)

    def delete(self, ids: list[str]) -> None:
        """Delete points by their IDs.

        Args:
            ids: List of point IDs to delete.
        """
        self.ensure_collection()

        from qdrant_client.models import PointIdsList

        self._client.delete(
            collection_name=self._collection_name,
            points_selector=PointIdsList(points=ids),
        )
        self._index_drop(list(ids))

    def count(self) -> int:
        """Get the number of points in the collection."""
        self.ensure_collection()
        info = self._client.get_collection(self._collection_name)
        return info.points_count or 0

    def add_payload_counter(
        self, ids: list[str], field: str, amount: int = 1
    ) -> int:
        """Increment ONE integer payload field on many points. -> n updated.

        A counter-only path, deliberately not expressed as read-modify-upsert:
        this fires for every candidate of every subtask (tens per subtask), so
        reading each point back with its vector and rewriting the whole payload
        would cost far more than the signal is worth. ``set_payload`` touches the
        named key only and leaves the vector untouched.

        Not atomic server-side (Qdrant has no increment op), so a concurrent
        writer can cost an increment. Acceptable BY DESIGN for this field: it is
        a cost/traffic tally used for dead-weight judgement, where being off by a
        few is immaterial. Never use this for anything that gates correctness.
        """
        if not ids:
            return 0
        self.ensure_collection()
        try:
            points = self._client.retrieve(
                collection_name=self._collection_name,
                ids=ids, with_payload=[field], with_vectors=False,
            )
            by_value: dict[int, list[str]] = {}
            for p in points:
                current = int((p.payload or {}).get(field, 0) or 0)
                by_value.setdefault(current + amount, []).append(str(p.id))
            # One call per distinct resulting value rather than per point: the
            # candidates overwhelmingly share a handful of counts, so this is a
            # couple of round-trips instead of tens.
            for new_value, group in by_value.items():
                self._client.set_payload(
                    collection_name=self._collection_name,
                    payload={field: new_value},
                    points=group,
                )
                self._index_update(group, {field: new_value})
            return len(points)
        except Exception as e:  # noqa: BLE001 - bookkeeping must never break a run
            logger.warning(f"add_payload_counter({field}) failed: {e}")
            return 0

    def retrieve(
        self, ids: list[str], with_vectors: bool = False
    ) -> list[SearchResult]:
        """Fetch points by id. Returns SearchResult (score 0.0) per found point.

        Encapsulates the raw Qdrant ``retrieve`` so callers never touch the
        underlying client. ``vector`` is populated when with_vectors is True.
        """
        self.ensure_collection()
        points = self._client.retrieve(
            collection_name=self._collection_name,
            ids=ids,
            with_payload=True,
            with_vectors=with_vectors,
        )
        return [
            SearchResult(
                id=str(p.id),
                score=0.0,
                payload=p.payload or {},
                vector=(p.vector if with_vectors else None),
            )
            for p in points
        ]

    def get(self, id: str, with_vectors: bool = False) -> Optional[SearchResult]:
        """Fetch a single point by id, or None if absent."""
        found = self.retrieve([id], with_vectors=with_vectors)
        return found[0] if found else None

    def scroll_all(self, with_vectors: bool = False, page: int = 256):
        """Yield every point in the collection, page-by-page.

        Encapsulates Qdrant's offset-based pagination protocol so callers (the
        memory governance / snapshot / merge sweeps) never reimplement the
        scroll loop or touch the raw client. Yields SearchResult objects.
        """
        self.ensure_collection()
        offset = None
        while True:
            points, offset = self._client.scroll(
                collection_name=self._collection_name,
                limit=page,
                offset=offset,
                with_payload=True,
                with_vectors=with_vectors,
            )
            for p in points:
                yield SearchResult(
                    id=str(p.id),
                    score=0.0,
                    payload=p.payload or {},
                    vector=(p.vector if with_vectors else None),
                )
            if offset is None or not points:
                break


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """Compute cosine similarity between two vectors (utility function)."""
    a_arr = np.array(a)
    b_arr = np.array(b)
    dot = np.dot(a_arr, b_arr)
    norm_a = np.linalg.norm(a_arr)
    norm_b = np.linalg.norm(b_arr)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(dot / (norm_a * norm_b))


class InMemoryVectorStore:
    """A dependency-free VectorStore for tests.

    Satisfies the :class:`VectorStore` interface without Qdrant: vectors and
    payloads live in a dict, search is cosine over the stored vectors, keyword
    search is a substring scan over ``content``. Lets tests inject a real
    implementation of the seam instead of mocking a raw client's private calls.
    """

    def __init__(self, collection_name: str = "memory", **_ignored):
        self._collection_name = collection_name
        self._points: dict[str, dict[str, Any]] = {}  # id -> {"vector", "payload"}

    def ensure_collection(self) -> None:
        return None

    def upsert(self, id: str, vector: list[float], payload: dict[str, Any]) -> None:
        self._points[str(id)] = {"vector": list(vector or []), "payload": dict(payload or {})}

    def add_payload_counter(
        self, ids: list[str], field: str, amount: int = 1
    ) -> int:
        n = 0
        for i in ids:
            rec = self._points.get(str(i))
            if rec is None:
                continue
            rec["payload"][field] = int(rec["payload"].get(field, 0) or 0) + amount
            n += 1
        return n

    def _hits(self, with_vectors: bool):
        for pid, rec in self._points.items():
            yield SearchResult(
                id=pid,
                score=0.0,
                payload=dict(rec["payload"]),
                vector=(list(rec["vector"]) if with_vectors else None),
            )

    def search(
        self,
        query_vector: list[float],
        top_k: int = 5,
        score_threshold: Optional[float] = None,
        filter_conditions: Optional[dict[str, Any]] = None,
    ) -> list[SearchResult]:
        scored: list[SearchResult] = []
        for pid, rec in self._points.items():
            payload = rec["payload"]
            if filter_conditions and any(
                payload.get(k) != v for k, v in filter_conditions.items()
            ):
                continue
            sim = cosine_similarity(query_vector, rec["vector"]) if rec["vector"] else 0.0
            if score_threshold is not None and sim < score_threshold:
                continue
            scored.append(SearchResult(id=pid, score=sim, payload=dict(payload)))
        scored.sort(key=lambda r: r.score, reverse=True)
        return scored[:top_k]

    def search_keyword(
        self,
        keywords: list[str],
        top_k: int = 10,
        filter_conditions: Optional[dict[str, Any]] = None,
        fields: Sequence[str] = ("content",),
    ) -> list[SearchResult]:
        kws = [k.strip().lower() for k in (keywords or []) if k and k.strip()]
        if not kws:
            return []
        out: list[SearchResult] = []
        for pid, rec in self._points.items():
            payload = rec["payload"]
            if filter_conditions and any(
                payload.get(k) != v for k, v in filter_conditions.items()
            ):
                continue
            texts = [str(payload.get(f, "") or "").lower() for f in fields]
            if any(kw in text for kw in kws for text in texts):
                out.append(SearchResult(id=pid, score=0.0, payload=dict(payload)))
        return out[:top_k]

    def keyword_hits(
        self,
        keywords: list[str],
        limit: int,
        filter_conditions: Optional[dict[str, Any]] = None,
        fields: Sequence[str] = ("content",),
    ) -> list[list[str]]:
        """Same matching as a Qdrant word text index: every keyword word present."""
        from ouroboros_mcp._engine.core.keyword_pack import word_set

        docs = []
        for pid, rec in self._points.items():
            payload = rec["payload"]
            if filter_conditions and any(
                payload.get(k) != v for k, v in filter_conditions.items()
            ):
                continue
            docs.append((pid, [word_set(str(payload.get(f, "") or "")) for f in fields]))
        out: list[list[str]] = []
        for kw in keywords or []:
            need = word_set(kw)
            ids = [pid for pid, texts in docs if need and any(need <= t for t in texts)]
            out.append(ids[: max(1, int(limit))])
        return out

    def set_payload_fields(self, ids: list[str], values: dict[str, Any]) -> None:
        for i in ids or []:
            rec = self._points.get(str(i))
            if rec is not None:
                rec["payload"].update(values or {})

    def delete(self, ids: list[str]) -> None:
        for i in ids:
            self._points.pop(str(i), None)

    def count(self) -> int:
        return len(self._points)

    def retrieve(self, ids: list[str], with_vectors: bool = False) -> list[SearchResult]:
        out: list[SearchResult] = []
        for i in ids:
            rec = self._points.get(str(i))
            if rec is None:
                continue
            out.append(SearchResult(
                id=str(i),
                score=0.0,
                payload=dict(rec["payload"]),
                vector=(list(rec["vector"]) if with_vectors else None),
            ))
        return out

    def get(self, id: str, with_vectors: bool = False) -> Optional[SearchResult]:
        found = self.retrieve([id], with_vectors=with_vectors)
        return found[0] if found else None

    def scroll_all(self, with_vectors: bool = False, page: int = 256):
        yield from self._hits(with_vectors)
