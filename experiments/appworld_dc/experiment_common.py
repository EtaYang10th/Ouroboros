"""Isolated memory storage for frozen AppWorld evaluation."""

from __future__ import annotations

import hashlib
import json
import math
import random
import threading
from pathlib import Path
from typing import Any

from ouroboros.core.config import get_settings
from ouroboros.core.embeddings import QdrantVectorStore
from ouroboros.core.schemas import Memory
from ouroboros.evolution.memory_vault import MemoryVault


_RANDOM_LOCK = threading.RLock()


def load_pool(path: str | Path | None) -> list[dict[str, Any]]:
    """Validate the agreed memory/vector pool format without changing provenance."""
    if path is None:
        return []
    rows = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(rows, list):
        raise ValueError("A pool must be a JSON list of memory/vector objects")
    out = []
    seen = set()
    dimensions = get_settings().embedding.dimensions
    for index, row in enumerate(rows):
        if not isinstance(row, dict) or not isinstance(row.get("memory"), dict):
            raise ValueError(f"Pool row {index} has no memory object")
        memory = Memory.model_validate(row["memory"])
        vector = row.get("vector") or memory.embedding
        if not isinstance(vector, list) or len(vector) != dimensions:
            raise ValueError(f"Pool row {index} requires a {dimensions}-dimensional vector")
        if memory.id in seen:
            raise ValueError(f"Duplicate memory id in pool: {memory.id}")
        seen.add(memory.id)
        vector = [float(value) for value in vector]
        if any(not math.isfinite(value) for value in vector):
            raise ValueError(f"Non-finite vector in pool row {index}")
        memory.embedding = vector
        out.append({**row, "memory": memory.model_dump(mode="json"), "vector": vector})
    return out


def configure_retrieval(settings, arm: str) -> None:
    """Change only the framework's existing channel-ablation switches."""
    if arm not in {"full", "hybrid", "keyword", "random", "none"}:
        raise ValueError(f"Unknown retrieval arm: {arm}")
    sampling = settings.manager.retrieval.sampling
    sampling.use_semantic = arm in {"full", "hybrid", "none"}
    sampling.use_keyword = arm != "random"
    sampling.random_retrieval = arm == "random"


class SeededMemoryVault(MemoryVault):
    """Use framework sampling unchanged with a private random stream per task."""

    def __init__(self, *args, sampling_seed: int = 0, **kwargs):
        super().__init__(*args, **kwargs)
        self._experiment_random = random.Random(sampling_seed)

    def _with_random(self, method, *args, **kwargs):
        # Framework samplers are synchronous, so swapping states cannot span awaits.
        with _RANDOM_LOCK:
            previous = random.getstate()
            random.setstate(self._experiment_random.getstate())
            try:
                return method(*args, **kwargs)
            finally:
                self._experiment_random.setstate(random.getstate())
                random.setstate(previous)

    def _sigmoid_sample(self, *args, **kwargs):
        return self._with_random(super()._sigmoid_sample, *args, **kwargs)

    def _quality_sample(self, *args, **kwargs):
        return self._with_random(super()._quality_sample, *args, **kwargs)

    def _random_candidates(self, *args, **kwargs):
        return self._with_random(super()._random_candidates, *args, **kwargs)


def task_seed(seed: int, item_id: str) -> int:
    digest = hashlib.sha256(f"{seed}:{item_id}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


def create_memory_vault(
    entries: list[dict[str, Any]],
    *,
    llm,
    embedding,
    collection_name: str,
    qdrant_host: str = "127.0.0.1",
    qdrant_port: int = 16333,
    sampling_seed: int = 0,
) -> SeededMemoryVault:
    """Create a task-owned collection on the dedicated experiment Qdrant server."""
    if not collection_name.startswith("compression_public_"):
        raise ValueError("Experiment collections must start with compression_public_")
    if qdrant_host not in {"127.0.0.1", "localhost"} or qdrant_port == 6333:
        raise ValueError("Use a private loopback Qdrant port, not production port 6333")
    if get_settings().vector_store.path:
        raise ValueError("Clear vector_store.path before constructing an isolated server store")
    store = QdrantVectorStore(
        collection_name=collection_name,
        host=qdrant_host,
        port=qdrant_port,
        dimensions=get_settings().embedding.dimensions,
    )
    if store._client.collection_exists(collection_name):
        raise ValueError(f"Task collection already exists: {collection_name}")
    vault = SeededMemoryVault(
        llm_client=llm,
        embedding_client=embedding,
        vector_store=store,
        sampling_seed=sampling_seed,
    )
    for row in entries:
        store.upsert(row["memory"]["id"], row["vector"], row["memory"])
    return vault


def export_memory_vault(vault: MemoryVault) -> list[dict[str, Any]]:
    return [
        {"memory": hit.payload, "vector": hit.vector}
        for hit in vault._store.scroll_all(with_vectors=True)
    ]


def drop_memory_vault(vault: MemoryVault) -> None:
    """Drop only the collection owned by this task, then close its HTTP client."""
    store = vault._store
    if not store._collection_name.startswith("compression_public_"):
        raise ValueError("Refusing to drop a collection outside this experiment")
    try:
        store._client.delete_collection(store._collection_name)
    finally:
        store._client.close()


def file_sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path: str | Path, data: Any) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    temporary.replace(destination)
