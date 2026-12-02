"""Contract tests for the shared evolving-asset write primitives."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from ouroboros.core.schemas import Memory, MemoryType
from ouroboros.evolution.memory_vault import MemoryVault
from ouroboros.evolution.skill_packer import SkillEntry, SkillPacker
from ouroboros.evolution.tool_registry import ToolRegistry
from ouroboros.runtime.manager import Manager
from ouroboros.runtime.asset_writes import (
    MutationStatus,
    PreparedRevision,
    asset_write_guard,
    normalize_mutation,
)


class RecordingLock:
    def __init__(self, name: str, events: list[str]):
        self.name = name
        self.events = events

    async def __aenter__(self):
        self.events.append(f"enter:{self.name}")
        return self

    async def __aexit__(self, exc_type, exc, traceback):
        self.events.append(f"exit:{self.name}")


class Store:
    def __init__(self, lock):
        self.write_lock = lock


async def test_asset_write_guard_uses_fixed_order_and_reverse_release():
    events: list[str] = []
    memory = Store(RecordingLock("memory", events))
    skill = Store(RecordingLock("skill", events))
    tool = Store(RecordingLock("tool", events))

    async with asset_write_guard(memory=memory, skill=skill, tool=tool):
        events.append("body")

    assert events == [
        "enter:memory",
        "enter:skill",
        "enter:tool",
        "body",
        "exit:tool",
        "exit:skill",
        "exit:memory",
    ]


async def test_normalize_mutation_converts_ordinary_error_to_failed():
    error = ValueError("bad mutation")

    async def fail():
        raise error

    result = await normalize_mutation(fail)

    assert result.status is MutationStatus.FAILED
    assert result.error is error


async def test_normalize_mutation_propagates_cancelled_error():
    async def cancel():
        raise asyncio.CancelledError

    with pytest.raises(asyncio.CancelledError):
        await normalize_mutation(cancel)


@pytest.mark.parametrize("store_type", [MemoryVault, SkillPacker, ToolRegistry])
def test_store_returns_same_lazy_lock(store_type):
    store = store_type.__new__(store_type)

    first = store.write_lock
    second = store.write_lock

    assert isinstance(first, asyncio.Lock)
    assert second is first


def test_prepared_revision_is_stable_and_detects_changes():
    revision = PreparedRevision.capture({"items": [1, 2], "name": "asset"})

    assert revision.matches({"name": "asset", "items": [1, 2]})
    assert not revision.matches({"name": "asset", "items": [1, 3]})


class MemoryStore:
    def __init__(self, memories: list[Memory]):
        self.points = {
            memory.id: SimpleNamespace(
                payload=memory.model_dump(mode="json"),
                vector=memory.embedding or [1.0],
            )
            for memory in memories
        }

    def get(self, memory_id, with_vectors=False):
        return self.points.get(memory_id)

    def retrieve(self, memory_ids, with_vectors=False):
        return [self.points[mid] for mid in memory_ids if mid in self.points]

    def upsert(self, id, vector, payload):
        self.points[id] = SimpleNamespace(payload=payload, vector=vector)

    def delete(self, memory_ids):
        for memory_id in memory_ids:
            self.points.pop(memory_id, None)


class Embedding:
    async def embed_single(self, text):
        return [1.0]


def make_vault(memories: list[Memory]) -> MemoryVault:
    vault = MemoryVault.__new__(MemoryVault)
    vault._store = MemoryStore(memories)
    vault._embedding = Embedding()
    vault._write_lock = asyncio.Lock()
    return vault


async def test_stale_pair_merge_does_not_overwrite_newer_memory():
    first = Memory(id="a", type=MemoryType.STRATEGIC, content="old a")
    second = Memory(id="b", type=MemoryType.PROCEDURAL, content="old b")
    vault = make_vault([first, second])
    merged = Memory(type=MemoryType.STRATEGIC, content="merged")
    prepared = await vault.prepare_pair_merge(first, second, merged)

    newer = first.model_copy(deep=True)
    newer.content = "newer feedback"
    vault._store.points[first.id].payload = newer.model_dump(mode="json")
    result = await vault.apply_prepared_pair_merge(prepared)

    assert result.status is MutationStatus.SKIPPED
    assert vault._store.points[first.id].payload["content"] == "newer feedback"
    assert second.id in vault._store.points
    assert merged.id not in vault._store.points


async def test_stale_promotion_does_not_mark_memory():
    memory = Memory(id="m", type=MemoryType.STRATEGIC, content="lesson")
    vault = make_vault([memory])
    prepared = await vault.prepare_mark_promoted(memory)
    assert prepared is not None

    newer = memory.model_copy(deep=True)
    newer.access_count += 1
    vault._store.points[memory.id].payload = newer.model_dump(mode="json")
    result = await vault.apply_prepared_promotion(prepared)

    assert result.status is MutationStatus.SKIPPED
    assert vault._store.points[memory.id].payload["promoted_to_skill"] is False


async def test_stale_skill_amend_does_not_overwrite_compaction(tmp_path):
    packer = SkillPacker(
        data_dir=str(tmp_path), llm_client=object(), embedding_client=Embedding()
    )
    original = SkillEntry(
        id="s", name="skill", description="", tools=[],
        instructions="original", provenance="evolved",
    )
    packer._skills[original.name] = original
    prepared = await packer.prepare_amend(original.name, "prepared rewrite")

    packer._skills[original.name].instructions = "newer compaction"
    result = await packer.apply_prepared_amend(prepared)

    assert result.status is MutationStatus.SKIPPED
    assert packer.get_skill(original.name).instructions == "newer compaction"


def test_manager_has_no_global_asset_lock():
    manager = Manager(llm_client=AsyncMock())
    assert "_asset_lock" not in manager.__dict__


async def test_merge_llm_does_not_block_memory_writer():
    first = Memory(id="a", type=MemoryType.STRATEGIC, content="a")
    second = Memory(id="b", type=MemoryType.PROCEDURAL, content="b")
    vault = MagicMock()
    vault._write_lock = asyncio.Lock()
    vault.write_lock = vault._write_lock
    vault.find_merge_pairs = AsyncMock(return_value=[(first, second)])
    vault.prepare_pair_merge = AsyncMock(return_value=object())
    vault.apply_prepared_pair_merge = AsyncMock(
        return_value=SimpleNamespace(status=MutationStatus.SKIPPED)
    )
    entered = asyncio.Event()
    release = asyncio.Event()

    async def blocked_llm(**kwargs):
        assert not vault.write_lock.locked()
        entered.set()
        await release.wait()
        return SimpleNamespace(
            content='{"decision":"merge","merged_type":"strategic","content":"ab"}'
        )

    llm = AsyncMock()
    llm.generate = AsyncMock(side_effect=blocked_llm)
    manager = Manager(llm_client=llm, memory_vault=vault)
    merge_task = asyncio.create_task(manager.merge_memory_pairs())
    await entered.wait()
    async with vault.write_lock:
        writer_completed = True
    release.set()
    await merge_task
    assert writer_completed


async def test_compaction_llm_does_not_block_skill_writer(monkeypatch):
    from ouroboros.core.config import get_settings

    cfg = get_settings().manager.evolution.skill_compaction
    monkeypatch.setattr(cfg, "trigger_chars", 1)
    monkeypatch.setattr(cfg, "max_skills_per_sweep", 1)
    skill = SkillEntry(
        id="s", name="skill", description="", tools=[],
        instructions="DUP\nDUP", provenance="evolved",
    )
    packer = MagicMock()
    packer._write_lock = asyncio.Lock()
    packer.write_lock = packer._write_lock
    packer.list_skills.return_value = [skill]
    packer.prepare_amend = AsyncMock(return_value=object())
    packer.apply_prepared_amend = AsyncMock(
        return_value=SimpleNamespace(
            status=MutationStatus.SKIPPED, value=None
        )
    )
    entered = asyncio.Event()
    release = asyncio.Event()

    async def blocked_llm(**kwargs):
        assert not packer.write_lock.locked()
        entered.set()
        await release.wait()
        return SimpleNamespace(
            content="<<<<<<< SEARCH\nDUP\nDUP\n=======\nDUP\n>>>>>>> REPLACE"
        )

    llm = AsyncMock()
    llm.generate = AsyncMock(side_effect=blocked_llm)
    manager = Manager(llm_client=llm, skill_packer=packer)
    compact_task = asyncio.create_task(manager.compact_skills())
    await entered.wait()
    async with packer.write_lock:
        writer_completed = True
    release.set()
    await compact_task
    assert writer_completed
