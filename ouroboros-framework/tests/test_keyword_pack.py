"""Keyword pack: word rules, store matching, rarity ranking, and pack upkeep."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

from ouroboros.core.embeddings import InMemoryVectorStore
from ouroboros.core.keyword_pack import (
    keyword_query,
    keyword_text,
    keyword_words,
    matches,
    merge_pack,
)
from ouroboros.core.schemas import Memory, MemoryType
from ouroboros.evolution.memory_vault import MemoryVault


def test_words_follow_the_index_tokenizer():
    assert keyword_query("São Paulo, x_y!") == "são paulo"
    assert keyword_words(["Kyiv mayor", "kyiv", 3]) == ["kyiv", "mayor"]
    assert matches("Paulo São", "in são paulo today")
    assert not matches("são paulo", "paulo only")


def test_merge_pack_moves_repeats_to_the_end_and_trims_the_oldest():
    assert merge_pack(["a1", "b2", "c3"], ["a1"], content="") == ["b2", "c3", "a1"]
    assert merge_pack(["a1", "b2", "c3"], content="b2 here") == ["a1", "c3"]
    assert merge_pack(["a1", "b2", "c3", "d4"], max_size=2) == ["c3", "d4"]
    assert merge_pack(["x", "ok", "bad word"]) == ["ok"]
    assert keyword_text("body", []) == "body"
    assert keyword_text("body", ["kyiv"]) == "body\nkyiv"


def test_in_memory_keyword_hits_match_every_word_in_any_field():
    store = InMemoryVectorStore()
    store.upsert("a", [1.0], {"content": "check the source", "type": "strategic"})
    store.upsert("b", [1.0], {"content": "check", "keyword_text": "check\nsão paulo",
                              "type": "strategic"})
    store.upsert("c", [1.0], {"content": "são paulo", "type": "tool"})
    fields = ("content", "keyword_text")
    assert store.keyword_hits(["são paulo"], 10, fields=fields) == [["b", "c"]]
    assert store.keyword_hits(["são paulo"], 10, {"type": "strategic"}, fields) == [["b"]]
    assert store.keyword_hits(["são paulo"], 10) == [["c"]]
    assert store.keyword_hits(["check", "paulo"], 1, fields=fields) == [["a"], ["b"]]
    store.set_payload_fields(["a"], {"keyword_pack": ["kyiv"]})
    assert store.get("a").payload["keyword_pack"] == ["kyiv"]


def _vault(memories, *, pack=True, rank="rarity", max_df=20, max_words=80):
    vault = MemoryVault.__new__(MemoryVault)
    vault._store = InMemoryVectorStore()
    emb = AsyncMock()
    emb.embed_single = AsyncMock(return_value=[1.0, 0.0])
    vault._embedding = emb
    vault._write_lock = asyncio.Lock()
    vault._generation = 0
    vault._config = SimpleNamespace(
        keyword_pack=pack, keyword_pack_max_df=max_df,
        keyword_pack_max_words=max_words, write_dedup_cosine=0.75,
    )
    vault._sampling = SimpleNamespace(keyword_rank=rank, keyword_fetch_limit=1000)
    vault._aux_temperature = 0.0
    for m in memories:
        m.embedding = m.embedding or [1.0, 0.0]
        vault._put(m)
    return vault


def test_rarity_rank_keeps_the_memory_named_by_a_rare_keyword():
    common = [Memory(id=f"c{i}", type=MemoryType.STRATEGIC, content="verify the claim")
              for i in range(5)]
    rare = Memory(id="z9", type=MemoryType.STRATEGIC, content="verify",
                  keyword_pack=["zelensky"])
    vault = _vault(common + [rare])
    got = vault._keyword_candidates(["verify", "Zelensky"], top_k=2)
    assert got[0].id == "z9"

    by_store = _vault(common + [rare], rank="store")
    assert "z9" not in [m.id for m in by_store._keyword_candidates(
        ["verify", "Zelensky"], top_k=2)]


def test_pack_is_ignored_by_keyword_recall_when_off():
    mem = Memory(id="m1", type=MemoryType.STRATEGIC, content="verify",
                 keyword_pack=["zelensky"])
    vault = _vault([mem], pack=False)
    assert vault._keyword_candidates(["zelensky"], top_k=3) == []


async def test_fresh_pack_keeps_only_rare_words_absent_from_content():
    crowd = [Memory(type=MemoryType.STRATEGIC, content="election fraud claim")
             for _ in range(3)]
    vault = _vault(crowd, max_df=2)
    vault._config.write_dedup_cosine = 0
    fresh = Memory(type=MemoryType.STRATEGIC, content="check the claim",
                   keyword_pack=["election", "check", "kyiv"])
    prepared = await vault.prepare_store_deduped(fresh)
    assert prepared.fresh.keyword_pack == ["kyiv"]
    await vault.apply_prepared_write(prepared)
    payload = vault._store.get(fresh.id).payload
    assert payload["keyword_pack"] == ["kyiv"]
    assert payload["keyword_text"] == "check the claim\nkyiv"


async def test_write_merge_keeps_inherited_and_task_words():
    old = Memory(id="old", type=MemoryType.STRATEGIC,
                 content="Cross-check Kyiv casualty figures", keyword_pack=["bucha"])
    vault = _vault([old])
    vault._find_duplicate = AsyncMock(return_value=Memory(**vault._store.get("old").payload))
    vault._decide_merge = AsyncMock(return_value=("merge", "Cross-check casualty figures"))
    fresh = Memory(type=MemoryType.STRATEGIC, content="Cross-check Mariupol casualty figures",
                   keyword_pack=["azovstal"])
    prepared = await vault.prepare_store_deduped(fresh)
    assert prepared.result.keyword_pack == ["bucha", "azovstal"]
    result = await vault.apply_prepared_write(prepared)
    assert result.value is not None
    assert vault._store.get("old").payload["keyword_pack"] == ["bucha", "azovstal"]


async def test_discard_persists_the_new_task_words_on_the_kept_memory():
    old = Memory(id="old", type=MemoryType.STRATEGIC, content="Cross-check casualty figures")
    vault = _vault([old])
    vault._find_duplicate = AsyncMock(return_value=Memory(**vault._store.get("old").payload))
    vault._decide_merge = AsyncMock(return_value=("discard", ""))
    fresh = Memory(type=MemoryType.STRATEGIC, content="Cross-check Mariupol casualty figures",
                   keyword_pack=["azovstal"])
    prepared = await vault.prepare_store_deduped(fresh)
    await vault.apply_prepared_write(prepared)
    payload = vault._store.get("old").payload
    assert payload["keyword_pack"] == ["azovstal"]
    assert payload["content"] == "Cross-check casualty figures"
    assert fresh.id not in {p.id for p in vault._store.scroll_all()}


async def test_pair_merge_unions_both_packs():
    a = Memory(id="a", type=MemoryType.STRATEGIC, content="Kyiv footage reuse",
               keyword_pack=["bucha"])
    b = Memory(id="b", type=MemoryType.PROCEDURAL, content="Old footage reuse Gaza",
               keyword_pack=["rafah"])
    vault = _vault([a, b])
    merged = Memory(type=MemoryType.STRATEGIC, content="Old footage reuse")
    prepared = await vault.prepare_pair_merge(a, b, merged)
    assert prepared.merged.keyword_pack == ["bucha", "rafah"]
    result = await vault.apply_prepared_pair_merge(prepared)
    assert result.value is not None
    assert vault._store.get(merged.id).payload["keyword_pack"] == prepared.merged.keyword_pack


async def test_legacy_payload_without_new_keys_can_still_be_merged_and_retired():
    a = Memory(id="a", type=MemoryType.STRATEGIC, content="alpha one")
    b = Memory(id="b", type=MemoryType.STRATEGIC, content="beta two")
    vault = _vault([a, b])
    for i in ("a", "b"):
        legacy = dict(vault._store.get(i).payload)
        legacy.pop("keyword_pack"); legacy.pop("tool_refs")
        vault._store.upsert(i, [1.0, 0.0], legacy)
    merged = Memory(type=MemoryType.STRATEGIC, content="alpha one beta two")
    prepared = await vault.prepare_pair_merge(a, b, merged)
    assert (await vault.apply_prepared_pair_merge(prepared)).value is not None

    c = Memory(id="c", type=MemoryType.STRATEGIC, content="gamma")
    vault._put(c)
    legacy = dict(vault._store.get("c").payload); legacy.pop("keyword_pack")
    vault._store.upsert("c", [1.0, 0.0], legacy)
    retire = await vault.prepare_retire(c)
    assert (await vault.apply_prepared_retire(retire)).value == "c"


async def test_stale_source_still_blocks_a_pair_merge():
    a = Memory(id="a", type=MemoryType.STRATEGIC, content="alpha one")
    b = Memory(id="b", type=MemoryType.STRATEGIC, content="beta two")
    vault = _vault([a, b])
    stale = Memory(**vault._store.get("a").payload)
    stale.content = "alpha changed"
    vault._store.upsert("a", [1.0, 0.0], vault._payload(stale))
    prepared = await vault.prepare_pair_merge(a, b, Memory(type=MemoryType.STRATEGIC,
                                                           content="merged"))
    assert (await vault.apply_prepared_pair_merge(prepared)).value is None


async def test_amend_drops_pack_words_the_new_text_now_contains():
    mem = Memory(id="m", type=MemoryType.STRATEGIC, content="check claims",
                 keyword_pack=["kyiv", "bucha"])
    vault = _vault([mem])
    prepared = await vault.prepare_update_in_place(mem, "check Kyiv claims")
    assert prepared.memory.keyword_pack == ["bucha"]


def test_local_qdrant_matches_words_like_the_server_index(tmp_path, monkeypatch):
    """Local Qdrant's own MatchText is a case-sensitive substring test; the store
    matches words itself there, the way a server word index does."""
    from ouroboros.core.config import reset_settings
    from ouroboros.core.embeddings import QdrantVectorStore

    settings = reset_settings()
    settings.embedding.dimensions = 2
    store = QdrantVectorStore("kw_local", path=str(tmp_path / "q"))
    store.upsert("00000000-0000-0000-0000-000000000001", [1.0, 0.0],
                 {"content": "Check Kyiv mayor claims", "type": "strategic"})
    store.upsert("00000000-0000-0000-0000-000000000002", [1.0, 0.0],
                 {"content": "check", "keyword_text": "check\nsão paulo", "type": "tool"})
    a, b = "00000000-0000-0000-0000-000000000001", "00000000-0000-0000-0000-000000000002"
    fields = ("content", "keyword_text")
    assert store.keyword_hits(["kyiv", "yiv", "mayor kyiv"], 10, fields=fields) == [[a], [], [a]]
    assert store.keyword_hits(["São Paulo"], 10, fields=fields) == [[b]]
    assert store.keyword_hits(["são paulo"], 10) == [[]]
    assert store.keyword_hits(["check"], 10, {"type": "tool"}, fields) == [[b]]
    assert [h.id for h in store.search_keyword(["KYIV"], top_k=5)] == [a]
    store.set_payload_fields([a], {"keyword_text": "Check Kyiv mayor claims\nbucha"})
    assert store.keyword_hits(["bucha"], 10, fields=fields) == [[a]]
    store.delete([a])
    assert store.keyword_hits(["kyiv"], 10, fields=fields) == [[]]
    store._client.close()
    reset_settings()


async def test_retire_survives_counter_traffic_but_not_a_content_rewrite():
    """Retire is decided minutes before it applies; retrievals in between move
    the counters. Only a content rewrite may block it."""
    m = Memory(id="r", type=MemoryType.STRATEGIC, content="over-broad rule",
               useful_count=1, harmful_count=5, access_count=40)
    vault = _vault([m])
    prepared = await vault.prepare_retire(m)
    busy = dict(vault._store.get("r").payload)
    busy.update(access_count=41, retrieved_count=99, harmful_count=6,
                last_accessed="2026-11-29T00:00:00")
    vault._store.upsert("r", [1.0, 0.0], busy)
    assert (await vault.apply_prepared_retire(prepared)).value == "r"

    n = Memory(id="n", type=MemoryType.STRATEGIC, content="old text", harmful_count=5)
    vault._put(n)
    prepared = await vault.prepare_retire(n)
    rewritten = dict(vault._store.get("n").payload); rewritten["content"] = "new text"
    vault._store.upsert("n", [1.0, 0.0], rewritten)
    assert (await vault.apply_prepared_retire(prepared)).value is None
