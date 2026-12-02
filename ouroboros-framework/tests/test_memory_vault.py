"""Tests for MemoryVault.

Tests that require a running Qdrant instance are marked with @pytest.mark.qdrant.
"""

import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest

from ouroboros.core.schemas import Experience, Memory, MemoryType, TaskOutcome


# --- Unit tests (no external deps) ---


class TestMemoryVaultUnit:
    """Unit tests using mocked dependencies."""

    @pytest.fixture
    def mock_embedding(self):
        client = AsyncMock()
        client.embed_single = AsyncMock(return_value=[0.1] * 1536)
        client.embed = AsyncMock(return_value=[[0.1] * 1536])
        return client

    @pytest.fixture
    def mock_store(self):
        store = MagicMock()
        store.ensure_collection = MagicMock()
        store.upsert = MagicMock()
        store.search = MagicMock(return_value=[])
        store.count = MagicMock(return_value=0)
        store.retrieve = MagicMock(return_value=[])
        store.get = MagicMock(return_value=None)
        store.scroll_all = MagicMock(return_value=iter([]))
        store._collection_name = "sea_memories"
        return store

    @pytest.fixture
    def mock_llm(self):
        llm = AsyncMock()
        return llm

    @pytest.fixture
    def vault(self, mock_embedding, mock_store, mock_llm):
        from ouroboros.evolution.memory_vault import MemoryVault

        return MemoryVault(
            embedding_client=mock_embedding,
            vector_store=mock_store,
            llm_client=mock_llm,
        )

    async def test_store_generates_embedding(self, vault, mock_embedding, mock_store):
        """Store generates embedding and upserts to Qdrant."""
        mem = Memory(type=MemoryType.PROCEDURAL, content="Always validate input")

        result_id = await vault.store(mem)

        assert result_id == mem.id
        mock_embedding.embed_single.assert_called_once_with("Always validate input")
        mock_store.upsert.assert_called_once()
        call_args = mock_store.upsert.call_args
        assert call_args.kwargs["id"] == mem.id
        assert call_args.kwargs["vector"] == [0.1] * 1536

    async def test_store_skips_embedding_if_present(self, vault, mock_embedding, mock_store):
        """Store skips embedding generation if already present."""
        mem = Memory(
            type=MemoryType.TOOL,
            content="Use requests.get",
            embedding=[0.5] * 1536,
        )

        await vault.store(mem)

        mock_embedding.embed_single.assert_not_called()
        mock_store.upsert.assert_called_once()

    async def test_retrieve_embeds_query(self, vault, mock_embedding, mock_store):
        """Retrieve embeds the query and searches Qdrant."""
        mock_store.search.return_value = []

        results = await vault._retrieve("how to parse HTML")

        mock_embedding.embed_single.assert_called_once_with("how to parse HTML")
        mock_store.search.assert_called_once()
        assert results == []

    async def test_retrieve_with_type_filter(self, vault, mock_embedding, mock_store):
        """Retrieve passes type filter to Qdrant search."""
        mock_store.search.return_value = []

        await vault._retrieve("test", memory_type=MemoryType.STRATEGIC)

        call_args = mock_store.search.call_args
        assert call_args.kwargs["filter_conditions"] == {"type": "strategic"}

    async def test_retrieve_deserializes_results(self, vault, mock_embedding, mock_store):
        """Retrieve deserializes Qdrant results into Memory objects."""
        from ouroboros.core.embeddings import SearchResult

        mock_store.search.return_value = [
            SearchResult(
                id="mem-1",
                score=0.9,
                payload={
                    "id": "mem-1",
                    "type": "procedural",
                    "content": "Always check encoding",
                    "usage_mode": "on_demand",
                    "score": 0.7,
                    "access_count": 3,
                    "created_at": "2026-01-01T00:00:00",
                    "last_accessed": "2026-01-01T00:00:00",
                },
            )
        ]

        results = await vault._retrieve("encoding issues")

        assert len(results) == 1
        assert results[0].content == "Always check encoding"
        assert results[0].type == MemoryType.PROCEDURAL

    async def test_update_scores_record_outcome_flag(self, vault, mock_store):
        """record_outcome=False suppresses the SCORING leg, not the access tally.

        The flag exists because some in-play subtasks (a terminal synthesis step
        that succeeds by construction) carry no trustworthy usefulness signal, so
        their outcome must not reward the recalled memories. That argument covers
        score/success/failure only — the memory WAS injected, so access_count has
        to move regardless.

        Suppressing it too left 344 memories in one pool with
        useful_count>0 and access_count==0 ("judged decisive but never
        accessed"), and the bucket sweep then deleted those proven assets as
        zero-retrieval noise.
        """
        mem = Memory(type=MemoryType.STRATEGIC, content="a lesson")
        point = MagicMock(id=mem.id, vector=[0.1] * 8,
                          payload=mem.model_dump(mode="json"))
        mock_store.retrieve = MagicMock(return_value=[point])
        mock_store.get.return_value = MagicMock(payload=point.payload)

        await vault.update_scores(mem.id, was_useful=True,
                                  contribution="useful", record_outcome=False)
        saved = Memory(**mock_store.upsert.call_args.kwargs["payload"])
        assert saved.access_count == 1   # injected => counted
        assert saved.success_count == 0  # outcome leg still suppressed
        assert saved.score == 0.5        # retrieval prior unchanged
        assert saved.useful_count == 1   # contribution still applied

    async def test_update_scores_default_records_outcome(self, vault, mock_store):
        """Default (record_outcome=True) bumps the outcome leg."""
        mem = Memory(type=MemoryType.STRATEGIC, content="a lesson")
        point = MagicMock(id=mem.id, vector=[0.1] * 8,
                          payload=mem.model_dump(mode="json"))
        mock_store.retrieve = MagicMock(return_value=[point])
        mock_store.get.return_value = MagicMock(payload=point.payload)

        await vault.update_scores(mem.id, was_useful=True)
        saved = Memory(**mock_store.upsert.call_args.kwargs["payload"])
        assert saved.access_count == 1
        assert saved.success_count == 1
        assert saved.score > 0.5

    @pytest.mark.parametrize("contribution,expected_score", [
        ("useful", 0.55), ("harmful", 0.35), ("neutral", 0.5), ("", 0.5),
    ])
    async def test_task_contribution_does_not_recount_injection(
        self, vault, mock_store, contribution, expected_score,
    ):
        mem = Memory(type=MemoryType.STRATEGIC, content="lesson", access_count=2)
        point = MagicMock(vector=[0.1], payload=mem.model_dump(mode="json"))
        mock_store.retrieve.return_value = [point]
        mock_store.get.return_value = MagicMock(payload=point.payload)
        await vault.update_scores(
            mem.id, False, contribution=contribution, note="observed failure",
            record_outcome=False, contribution_only=True,
        )
        saved = Memory(**mock_store.upsert.call_args.kwargs["payload"])
        assert saved.access_count == 2
        assert saved.success_count == saved.failure_count == 0
        assert saved.score == pytest.approx(expected_score)
        assert saved.useful_count == int(contribution == "useful")
        assert saved.harmful_count == int(contribution == "harmful")

    async def test_prepared_feedback_has_no_embedding_and_skips_stale(
        self, vault, mock_embedding, mock_store
    ):
        from ouroboros.runtime.asset_writes import MutationStatus

        mem = Memory(type=MemoryType.STRATEGIC, content="lesson")
        point = MagicMock(
            id=mem.id,
            vector=[0.2, 0.3],
            payload=mem.model_dump(mode="json"),
        )
        mock_store.retrieve.return_value = [point]
        prepared = await vault.prepare_score_update(mem.id, was_useful=True)
        mock_embedding.embed_single.assert_not_called()
        mock_store.upsert.assert_not_called()

        mock_store.get.return_value = MagicMock(payload={
            **point.payload, "content": "changed",
        })
        result = await vault.apply_prepared_feedback(prepared)
        assert result.status is MutationStatus.SKIPPED
        mock_store.upsert.assert_not_called()

    async def test_task_contribution_rejects_changed_body_before_prepare(self, vault, mock_store):
        from ouroboros.runtime.task_feedback import asset_content_fingerprint
        original = Memory(type=MemoryType.STRATEGIC, content="old body")
        changed = original.model_copy(update={"content": "new body"})
        mock_store.retrieve.return_value = [MagicMock(
            vector=[0.1], payload=changed.model_dump(mode="json"),
        )]
        prepared = await vault.prepare_score_update(
            original.id, False, contribution="harmful", contribution_only=True,
            expected_fingerprint=asset_content_fingerprint("memory", original),
        )
        assert prepared is None
        mock_store.upsert.assert_not_called()

    async def test_memory_amendment_does_not_bind_new_revision_after_embedding(
        self, vault, mock_store, mock_embedding,
    ):
        from ouroboros.runtime.asset_writes import MutationStatus
        original = Memory(type=MemoryType.STRATEGIC, content="old body")
        persisted = {"payload": original.model_dump(mode="json")}
        mock_store.get.side_effect = lambda *a, **kw: MagicMock(payload=persisted["payload"])

        async def concurrent_update(text):
            persisted["payload"] = original.model_copy(update={"content": "newer body"}).model_dump(mode="json")
            return [0.2]

        mock_embedding.embed_single.side_effect = concurrent_update
        prepared = await vault.prepare_update_in_place(original, "reviewed correction")
        result = await vault.apply_prepared_update(prepared)
        assert result.status is MutationStatus.SKIPPED
        mock_store.upsert.assert_not_called()

    async def test_prepared_feedback_deleted_or_unverifiable_skips(
        self, vault, mock_store
    ):
        from ouroboros.runtime.asset_writes import MutationStatus

        mem = Memory(type=MemoryType.STRATEGIC, content="lesson")
        point = MagicMock(
            id=mem.id, vector=[0.2], payload=mem.model_dump(mode="json")
        )
        mock_store.retrieve.return_value = [point]
        prepared = await vault.prepare_score_update(mem.id, was_useful=True)

        mock_store.get.return_value = None
        deleted = await vault.apply_prepared_feedback(prepared)
        assert deleted.status is MutationStatus.SKIPPED

        mock_store.get.return_value = MagicMock(payload=MagicMock())
        unverifiable = await vault.apply_prepared_feedback(prepared)
        assert unverifiable.status is MutationStatus.SKIPPED
        mock_store.upsert.assert_not_called()

    async def test_distill_calls_llm(self, vault, mock_llm, mock_embedding, mock_store):
        """Distill calls LLM and stores resulting memories."""
        from ouroboros.core.schemas import LLMResponse

        mock_llm.chat = AsyncMock(return_value=LLMResponse(
            content='[{"type": "procedural", "content": "Always validate input before processing"}]',
            model="mock",
        ))

        exp = Experience(
            task_id="task-1",
            trajectory=[{"step_type": "thought", "content": "thinking..."}],
            outcome=TaskOutcome.SUCCESS,
        )

        memories = await vault.distill(exp)

        assert len(memories) == 1
        assert memories[0].type == MemoryType.PROCEDURAL
        assert "validate input" in memories[0].content
        mock_llm.chat.assert_called_once()
        # Should have stored the memory
        assert mock_store.upsert.call_count == 1

    async def test_distill_handles_malformed_output(self, vault, mock_llm, mock_embedding, mock_store):
        """Distill handles malformed LLM output gracefully."""
        from ouroboros.core.schemas import LLMResponse

        mock_llm.chat = AsyncMock(return_value=LLMResponse(
            content="This is not valid JSON but contains useful info",
            model="mock",
        ))

        exp = Experience(
            task_id="task-1",
            trajectory=[],
            outcome=TaskOutcome.FAILURE,
        )

        memories = await vault.distill(exp)

        # Should fallback to storing raw content
        assert len(memories) == 1
        assert memories[0].type == MemoryType.PROCEDURAL

    async def test_distill_candidates_has_no_write_side_effect(
        self, vault, mock_llm, mock_store
    ):
        from ouroboros.core.schemas import LLMResponse

        mock_llm.chat = AsyncMock(return_value=LLMResponse(
            content='[{"type":"procedural","content":"candidate only"}]',
            model="mock",
        ))
        exp = Experience(task_id="t", trajectory=[], outcome=TaskOutcome.SUCCESS)
        candidates = await vault.distill_candidates(exp)

        assert [m.content for m in candidates] == ["candidate only"]
        mock_store.upsert.assert_not_called()

    @pytest.mark.parametrize("outcome, diagnosis", [
        (TaskOutcome.SUCCESS, "The final measurement corrects the provisional estimate."),
        (TaskOutcome.FAILURE, "The final measurement still fails the task's tolerance."),
    ])
    async def test_distill_candidates_receives_final_grade_beyond_trace_summary(
        self, vault, mock_llm, mock_store, outcome, diagnosis,
    ):
        from ouroboros.core.schemas import LLMResponse

        final_answer = "Final measured value: 42"
        exp = Experience(
            task_id="synthetic-grade",
            trajectory=[
                {"step_type": "thought", "content": "Provisional estimate: 7"},
                *[{"step_type": "observation", "content": f"intermediate check {i}"}
                  for i in range(20)],
                {"step_type": "observation", "content": "late measurement trace marker"},
            ],
            outcome=outcome,
            final_answer=final_answer,
            diagnosis=diagnosis,
        )

        async def distill_response(**kwargs):
            prompt = kwargs["messages"][1]["content"]
            assert f"Task outcome: {outcome.value}" in prompt
            assert f"Final answer actually graded:\n{final_answer}" in prompt
            assert f"Final diagnosis:\n{diagnosis}" in prompt
            assert "supersede any provisional conclusions in the trajectory" in prompt
            assert "a failed answer is not a correct reference answer" in prompt
            assert "Provisional estimate: 7" in prompt
            assert "late measurement trace marker" not in prompt
            return LLMResponse(content='[{"type":"procedural","content":"Use the final measurement."}]')

        mock_llm.chat = AsyncMock(side_effect=distill_response)
        candidates = await vault.distill_candidates(exp)

        assert [candidate.content for candidate in candidates] == ["Use the final measurement."]
        mock_llm.chat.assert_awaited_once()
        mock_store.upsert.assert_not_called()

    async def test_distill_candidates_marks_unrecorded_final_grade(
        self, vault, mock_llm,
    ):
        from ouroboros.core.schemas import LLMResponse

        mock_llm.chat = AsyncMock(return_value=LLMResponse(content="[]"))
        exp = Experience(task_id="legacy", trajectory=[], outcome=TaskOutcome.SUCCESS)

        assert await vault.distill_candidates(exp) == []

        prompt = mock_llm.chat.call_args.kwargs["messages"][1]["content"]
        assert "Final answer actually graded:\n(not recorded)" in prompt
        assert "Final diagnosis:\n(not recorded)" in prompt

    async def test_prepared_memory_apply_and_stale_skip(
        self, vault, mock_store
    ):
        from ouroboros.runtime.asset_writes import MutationStatus

        mem = Memory(type=MemoryType.PROCEDURAL, content="fresh")
        prepared = await vault.prepare_store_deduped(mem)
        assert mock_store.upsert.call_count == 0
        applied = await vault.apply_prepared_write(prepared)
        assert applied.status is MutationStatus.APPLIED
        assert mock_store.upsert.call_count == 1

        existing = Memory(id="dup", type=MemoryType.PROCEDURAL, content="old")
        vault._find_duplicate = AsyncMock(return_value=existing)
        vault._decide_merge = AsyncMock(return_value=("discard", ""))
        prepared = await vault.prepare_store_deduped(mem)
        mock_store.get.return_value = MagicMock(payload={
            **existing.model_dump(mode="json"), "content": "changed",
        })
        stale = await vault.apply_prepared_write(prepared)
        assert stale.status is MutationStatus.SKIPPED
        assert mock_store.upsert.call_count == 1

    async def test_plain_prepare_identical_lesson_race_writes_once(
        self, vault, mock_store
    ):
        """Two tasks distilling the SAME lesson concurrently must write it once.

        Previously enforced by comparing a vault-wide generation counter, which
        also rejected writes racing an UNRELATED memory — dropping 98.4% of
        lessons at 64 concurrent tasks. The guard is now keyed on the lesson
        body, so this double-write is still suppressed while unrelated
        concurrent writes (asserted in the test below) all survive.
        """
        from ouroboros.runtime.asset_writes import MutationStatus

        first = Memory(type=MemoryType.PROCEDURAL, content="same lesson")
        second = Memory(type=MemoryType.PROCEDURAL, content="same lesson")
        both_prepared = asyncio.Event()
        release = asyncio.Event()
        prepared_count = 0

        async def no_duplicate(_mem, _threshold):
            nonlocal prepared_count
            prepared_count += 1
            if prepared_count == 2:
                both_prepared.set()
            await release.wait()
            return None

        vault._find_duplicate = no_duplicate
        task1 = asyncio.create_task(vault.prepare_store_deduped(first))
        task2 = asyncio.create_task(vault.prepare_store_deduped(second))
        await both_prepared.wait()
        release.set()
        p1, p2 = await asyncio.gather(task1, task2)

        r1 = await vault.apply_prepared_write(p1)
        r2 = await vault.apply_prepared_write(p2)

        assert r1.status is MutationStatus.APPLIED
        assert r2.status is MutationStatus.SKIPPED
        assert mock_store.upsert.call_count == 1

    async def test_concurrent_distinct_lessons_are_all_written(
        self, vault, mock_store
    ):
        """DIFFERENT lessons prepared concurrently must ALL reach the pool.

        The regression this pins is the one that made higher task concurrency
        actively harmful to evolution. MemoryVault is a single shared instance
        across every concurrent task, and prepare() spends tens of seconds
        outside the lock, so the vault-wide generation counter had almost always
        moved by apply() time. Manager.commit does not re-prepare, so each such
        write was a distilled lesson lost for good: measured 87.5% dropped at 8
        concurrent tasks and 98.4% at 64, consistent with 23% of recent
        tasks recording ZERO principles.
        """
        from ouroboros.runtime.asset_writes import MutationStatus

        n = 16
        mems = [
            Memory(type=MemoryType.PROCEDURAL, content=f"distinct lesson {i}")
            for i in range(n)
        ]
        released = asyncio.Event()

        async def no_duplicate(_mem, _threshold):
            await released.wait()
            return None

        vault._find_duplicate = no_duplicate
        tasks = [asyncio.create_task(vault.prepare_store_deduped(m)) for m in mems]
        await asyncio.sleep(0)
        released.set()
        prepared = await asyncio.gather(*tasks)

        results = [await vault.apply_prepared_write(p) for p in prepared]

        applied = [r for r in results if r.status is MutationStatus.APPLIED]
        assert len(applied) == n, (
            f"only {len(applied)}/{n} distinct lessons survived; the rest were "
            f"silently dropped, which is evolution quietly degrading under load"
        )
        assert mock_store.upsert.call_count == n

    async def test_store_deduped_stale_reprepares_once_without_plain_fallback(
        self, vault, mock_store
    ):
        from ouroboros.evolution.memory_vault import PreparedMemoryWrite

        fresh = Memory(type=MemoryType.PROCEDURAL, content="same")
        duplicate = Memory(id="dup", type=MemoryType.PROCEDURAL, content="same")
        mock_store.get.return_value = MagicMock(
            payload=duplicate.model_dump(mode="json")
        )
        stale = PreparedMemoryWrite(
            fresh=fresh, result=duplicate, decision="discard",
            target_id=duplicate.id, target_revision=object(), generation=0,
        )
        vault.prepare_store_deduped = AsyncMock(side_effect=[stale, stale])
        vault._generation = 1

        result = await vault.store_deduped(fresh)

        assert result.id == duplicate.id
        assert vault.prepare_store_deduped.await_count == 2
        mock_store.upsert.assert_not_called()

    async def test_slow_memory_prepare_does_not_hold_write_lock(self, vault):
        started = asyncio.Event()
        release = asyncio.Event()

        async def slow_embed(_text):
            started.set()
            await release.wait()
            return [0.1]

        vault._embedding.embed_single = slow_embed
        task = asyncio.create_task(vault.prepare_store_deduped(
            Memory(type=MemoryType.PROCEDURAL, content="slow")
        ))
        await started.wait()
        await asyncio.wait_for(vault.write_lock.acquire(), timeout=0.1)
        vault.write_lock.release()
        release.set()
        await task

    async def test_export_snapshot_reuses_scroll_until_a_write_lands(
        self, vault, mock_store
    ):
        """The dashboard saves a snapshot dozens of times per task, and each
        export was a full-collection scroll (~1.2s at 2k memories) that stalled
        the event loop for every concurrent task. Repeats must be served from the
        generation-keyed cache, and a write must invalidate it."""
        def _point(pid):
            p = MagicMock()
            p.id = pid
            p.payload = {"id": pid, "type": "strategic", "content": f"lesson {pid}"}
            return p

        mock_store.scroll_all = MagicMock(side_effect=lambda **_: iter([_point("m1")]))

        first = vault.export_snapshot()
        second = vault.export_snapshot()
        assert [r["id"] for r in first] == ["m1"]
        assert second == first
        assert mock_store.scroll_all.call_count == 1

        # A mutated row must not leak back into the next reader.
        second[0]["content"] = "tampered"
        assert vault.export_snapshot()[0]["content"] == "lesson m1"

        vault._bump_generation()
        vault.export_snapshot()
        assert mock_store.scroll_all.call_count == 2

    async def test_find_merge_pairs_excludes_base_and_respects_scope(self, vault, mock_store):
        """find_merge_pairs pairs near-identical EVOLVED memories, drops base,
        and honors scope_task_ids (>=1 member written this run)."""
        # Three points: two near-identical evolved (e1,e2), one base (b1) close
        # to them. Vectors chosen so e1~e2 and e1~b1 are both above threshold.
        def _pt(pid, vec, prov, tid):
            p = MagicMock()
            p.id = pid
            p.vector = vec
            p.payload = {
                "id": pid, "type": "strategic", "content": f"lesson {pid}",
                "provenance": prov, "usage_mode": "on_demand",
                "source_task_id": tid,
            }
            return p

        points = [
            _pt("e1", [1.0, 0.0, 0.0], "evolved", "tA"),
            _pt("e2", [0.99, 0.01, 0.0], "evolved", "tA"),
            _pt("b1", [0.98, 0.02, 0.0], "base", None),
        ]
        # scroll_all yields one SearchResult-like point per memory; the test
        # calls find_merge_pairs three times, so return a fresh iterator each call.
        mock_store.scroll_all = MagicMock(side_effect=lambda **kw: iter(points))

        pairs = await vault.find_merge_pairs(threshold=0.9)
        # base must never appear; only the evolved-evolved pair survives.
        flat_ids = {m.id for pair in pairs for m in pair}
        assert "b1" not in flat_ids
        assert len(pairs) == 1
        assert {pairs[0][0].id, pairs[0][1].id} == {"e1", "e2"}

        # Scope to a task that wrote neither => no pairs.
        none_scope = await vault.find_merge_pairs(threshold=0.9, scope_task_ids={"tZ"})
        assert none_scope == []

        # Scope to tA (wrote e1/e2) => pair returned.
        in_scope = await vault.find_merge_pairs(threshold=0.9, scope_task_ids={"tA"})
        assert len(in_scope) == 1


class TestMemoryHybridAndSampling:
    """Hybrid (semantic UNION keyword) recall + score-weighted sampling."""

    def _make_vault(self, sampling_overrides=None):
        """Build a vault via __new__ (bypass __init__) with a stub store + sampling cfg."""
        from types import SimpleNamespace
        from ouroboros.evolution.memory_vault import MemoryVault

        vault = MemoryVault.__new__(MemoryVault)
        sampling = SimpleNamespace(
            temperature=0.0, recall_pool_multiplier=2.0,
            # Two-leg sigmoid/quality sampling fields:
            sigmoid_center_pct=50.0, sigmoid_alpha=5.0, sigmoid_b_floor=0.03,
            quality_outcome_weight=0.3,
        )
        if sampling_overrides:
            for k, v in sampling_overrides.items():
                setattr(sampling, k, v)
        vault._sampling = sampling
        return vault

    async def test_retrieve_hybrid_unions_and_dedupes(self):
        """Hybrid recall merges semantic + keyword hits, de-duped by id."""
        vault = self._make_vault()
        sem = Memory(id="s1", type=MemoryType.TOOL, content="semantic hit")
        kw_only = Memory(id="k1", type=MemoryType.TOOL, content="keyword hit")
        dup = Memory(id="s1", type=MemoryType.TOOL, content="semantic hit")

        async def fake_retrieve(*a, **k):
            return [sem]
        vault._retrieve = fake_retrieve  # type: ignore
        store = MagicMock()
        store.search_keyword = MagicMock(return_value=[
            MagicMock(id="k1", payload=kw_only.model_dump(mode="json")),
            MagicMock(id="s1", payload=dup.model_dump(mode="json")),  # duplicate of semantic
        ])
        vault._store = store

        out = await vault._retrieve_hybrid("q", keywords=["foo"], memory_type=MemoryType.TOOL)
        ids = [m.id for m in out]
        assert ids == ["s1", "k1"]  # semantic first, keyword-only appended, dup dropped

    async def test_retrieve_hybrid_no_keywords_is_semantic_only(self):
        """Empty keywords => exactly the semantic retrieve (keyword leg skipped)."""
        vault = self._make_vault()
        sem = Memory(id="s1", type=MemoryType.TOOL, content="semantic hit")

        async def fake_retrieve(*a, **k):
            return [sem]
        vault._retrieve = fake_retrieve  # type: ignore
        store = MagicMock()
        store.search_keyword = MagicMock(side_effect=AssertionError("should not be called"))
        vault._store = store

        out = await vault._retrieve_hybrid("q", keywords=[])
        assert [m.id for m in out] == ["s1"]

    async def test_sampling_disabled_is_deterministic_topk(self):
        """temperature <= 0 => retrieve_sampled delegates to hybrid (no reorder)."""
        vault = self._make_vault({"temperature": 0.0})
        pool = [Memory(id=f"m{i}", type=MemoryType.TOOL, content=f"c{i}") for i in range(5)]

        async def fake_hybrid(*a, **k):
            return pool[: k.get("top_k", 5)]
        vault._retrieve_hybrid = fake_hybrid  # type: ignore

        out = await vault.retrieve_sampled("q", top_k=3)
        assert [m.id for m in out] == ["m0", "m1", "m2"]  # recall order preserved

    def test_sigmoid_sample_keeps_high_similarity_at_low_temp(self):
        """At low temperature the sigmoid leg reliably keeps the strongest-cosine
        items (no longer drowned by Gumbel noise)."""
        import random
        random.seed(0)
        vault = self._make_vault({"temperature": 0.2})
        # cosines spread across a band; top items clearly strongest.
        pool = [(Memory(id=f"m{i}", type=MemoryType.STRATEGIC, content=f"c{i}"),
                 0.75 - 0.03 * i) for i in range(12)]
        keep_top2 = 0
        for _ in range(200):
            sel = vault._sigmoid_sample(pool, k=6, temperature=0.2)
            ids = {m.id for m in sel}
            if "m0" in ids and "m1" in ids:
                keep_top2 += 1
        # The two highest-cosine items survive the vast majority of the time.
        assert keep_top2 > 180

    def test_sigmoid_sample_gives_midband_a_chance(self):
        """The sigmoid leg surfaces mid-band items some of the time (not a pure
        deterministic top-k), so reachable long-tail isn't permanently starved."""
        import random
        random.seed(1)
        vault = self._make_vault({"temperature": 0.4})
        pool = [(Memory(id=f"m{i}", type=MemoryType.STRATEGIC, content=f"c{i}"),
                 0.70 - 0.02 * i) for i in range(20)]
        # Items beyond a hard top-6 that still get selected at least once.
        surfaced_beyond_6 = set()
        for _ in range(300):
            sel = vault._sigmoid_sample(pool, k=6, temperature=0.4)
            for m in sel:
                if int(m.id[1:]) >= 6:
                    surfaced_beyond_6.add(m.id)
        assert len(surfaced_beyond_6) >= 1

    def test_quality_sample_prefers_high_core_ignoring_order(self):
        """The keyword-quality leg picks by core/harmful posterior, NOT recall
        order — a high-core item late in the list still wins."""
        import random
        random.seed(0)
        vault = self._make_vault({"temperature": 0.3})
        # A proven high-core memory placed LAST; the rest are unproven.
        cands = [Memory(id=f"u{i}", type=MemoryType.STRATEGIC, content=f"u{i}",
                        access_count=10, success_count=2, useful_count=0, harmful_count=0)
                 for i in range(5)]
        proven = Memory(id="proven", type=MemoryType.STRATEGIC, content="proven",
                        access_count=10, success_count=9, useful_count=8, harmful_count=0)
        cands.append(proven)
        wins = 0
        for _ in range(200):
            sel = vault._quality_sample(cands, k=2, temperature=0.3)
            if any(m.id == "proven" for m in sel):
                wins += 1
        assert wins > 170  # quality dominates regardless of its position

    async def test_retrieve_sampled_keyword_leg_is_independent(self):
        """The keyword leg adds quality-picked hits NOT present in the semantic
        leg (it uses the same top_k budget, union-merged) — and the semantic leg
        uses cosine, not quality."""
        import random
        random.seed(0)
        vault = self._make_vault({"temperature": 0.3,
                                  "recall_pool_multiplier": 4.0})

        sem_mems = [Memory(id=f"s{i}", type=MemoryType.STRATEGIC, content=f"s{i}")
                    for i in range(8)]

        async def fake_scores(*a, **k):
            return [(m, 0.6 - 0.02 * i) for i, m in enumerate(sem_mems)]
        vault._retrieve_with_scores = fake_scores  # type: ignore

        kw_mem = Memory(id="kw1", type=MemoryType.STRATEGIC, content="kw drift",
                        access_count=10, success_count=9, useful_count=7)
        store = MagicMock()
        store.search_keyword = MagicMock(return_value=[
            MagicMock(id="kw1", payload=kw_mem.model_dump(mode="json")),
        ])
        vault._store = store

        out = await vault.retrieve_sampled("q", keywords=["drift"],
                                           memory_type=MemoryType.STRATEGIC, top_k=6)
        ids = {m.id for m in out}
        assert "kw1" in ids  # keyword-quality leg surfaced a cosine-absent lesson


# --- Integration tests (require Qdrant) ---


@pytest.mark.qdrant
class TestMemoryVaultIntegration:
    """Integration tests requiring a running Qdrant instance."""

    async def test_store_and_retrieve_roundtrip(self):
        """Full roundtrip: store a memory and retrieve it."""
        from ouroboros.evolution.memory_vault import MemoryVault

        vault = MemoryVault()
        mem = Memory(
            type=MemoryType.PROCEDURAL,
            content="When dealing with timeouts, implement exponential backoff",
        )

        await vault.store(mem)
        results = await vault._retrieve("how to handle timeout errors", top_k=1)

        assert len(results) >= 1
        # The stored memory should be among results
        found = any("backoff" in r.content for r in results)
        assert found


class TestMemoryTagsAndDiscard:
    """Tag taxonomy (tagged_text, sanitize, config degrade) + dedup discard outlet."""

    def _make_vault(self):
        from types import SimpleNamespace
        from ouroboros.evolution.memory_vault import MemoryVault

        vault = MemoryVault.__new__(MemoryVault)
        vault._config = SimpleNamespace(write_dedup_cosine=0.7)
        vault._aux_temperature = 0.2
        return vault

    def test_tagged_text_prefixes_only_when_tagged(self):
        from ouroboros.core.schemas import tagged_text

        m = Memory(type=MemoryType.STRATEGIC, content="lesson body",
                   tags={"category": ["Medical"], "layer": ["L3-Severity"]})
        out = tagged_text(m)
        assert out.startswith("[category: Medical | layer: L3-Severity]\n")
        assert out.endswith("lesson body")
        # content itself is never mutated
        assert m.content == "lesson body"

    def test_tagged_text_untagged_is_content(self):
        from ouroboros.core.schemas import tagged_text

        m = Memory(type=MemoryType.STRATEGIC, content="plain")
        assert tagged_text(m) == "plain"
        # empty-list tags also degrade to plain content
        m2 = Memory(type=MemoryType.STRATEGIC, content="plain2", tags={"category": []})
        assert tagged_text(m2) == "plain2"

    def test_config_sanitize_drops_unknown_and_enforces_multi(self):
        from ouroboros.core.config import MemoryTagsConfig

        cfg = MemoryTagsConfig(
            axes={
                "category": {"values": {"Medical": "d", "general": "d"}},
                "layer": {"values": {"L3-Severity": "d"}},
            },
            apply_to=["strategic"],
            multi_value=False,
        )
        assert cfg.enabled
        assert cfg.applies_to("strategic") and not cfg.applies_to("tool")
        # scalar coerced to list; unknown value + unknown axis dropped; single-valued
        out = cfg.sanitize({"category": ["Medical", "BOGUS"], "layer": "L3-Severity", "junk": ["x"]})
        assert out == {"category": ["Medical"], "layer": ["L3-Severity"]}

    def test_config_disabled_degrades(self):
        from ouroboros.core.config import MemoryTagsConfig

        empty = MemoryTagsConfig()
        assert not empty.enabled
        assert empty.sanitize({"category": ["Medical"]}) == {}
        assert empty.render_axes_for_prompt() == ""
        from ouroboros.core.prompts import build_tagging_instructions
        assert build_tagging_instructions(empty) == ""
        assert build_tagging_instructions(None) == ""

    def test_max_lesson_chars_field(self):
        """max_lesson_chars is an optional soft budget (0 = disabled by default)."""
        from ouroboros.core.config import MemoryTagsConfig

        assert MemoryTagsConfig().max_lesson_chars == 0
        cfg = MemoryTagsConfig(
            axes={"category": {"values": {"general": "d"}}},
            apply_to=["strategic"],
            max_lesson_chars=280,
        )
        assert cfg.max_lesson_chars == 280

    def test_parse_merge_decisions(self):
        from ouroboros.evolution.memory_vault import MemoryVault

        # explicit discard
        assert MemoryVault._parse_merge('{"decision": "discard", "content": ""}') == ("discard", "")
        # explicit merge
        d, c = MemoryVault._parse_merge('{"decision": "merge", "content": "merged"}')
        assert d == "merge" and c == "merged"
        # legacy shape (content only) => inferred merge
        assert MemoryVault._parse_merge('{"content": "x"}') == ("merge", "x")
        # explicit new (distinct insight, no merged content)
        assert MemoryVault._parse_merge('{"decision": "new", "content": ""}') == ("new", "")
        # garbage => no decision (caller stores new)
        assert MemoryVault._parse_merge("not json") == ("", "")

    async def test_merge_into_discard_keeps_existing_no_upsert(self):
        """decision=discard => existing returned untouched, no upsert, new not written."""
        vault = self._make_vault()
        existing = Memory(id="e1", type=MemoryType.STRATEGIC, content="old")
        fresh = Memory(type=MemoryType.STRATEGIC, content="covered")
        vault._llm = MagicMock()
        vault._llm.generate = AsyncMock(return_value=MagicMock(
            content='{"decision": "discard", "content": ""}'))
        vault._store = MagicMock()
        vault._embedding = MagicMock()
        vault._embedding.embed_single = AsyncMock(return_value=[0.1])

        out = await vault._merge_into(existing, fresh)
        assert out is existing
        assert out.content == "old"  # untouched
        vault._store.upsert.assert_not_called()

    async def test_merge_into_new_stores_fresh_keeps_existing(self):
        """decision=new => fresh stored as its own entry, existing untouched."""
        vault = self._make_vault()
        existing = Memory(id="e1", type=MemoryType.STRATEGIC, content="old")
        fresh = Memory(type=MemoryType.STRATEGIC, content="distinct insight",
                       embedding=[0.1])
        vault._llm = MagicMock()
        vault._llm.generate = AsyncMock(return_value=MagicMock(
            content='{"decision": "new", "content": ""}'))
        vault._store = MagicMock()
        vault._embedding = MagicMock()
        vault._embedding.embed_single = AsyncMock(return_value=[0.1])

        out = await vault._merge_into(existing, fresh)
        assert out is fresh                       # the NEW entry is returned
        assert existing.content == "old"          # existing untouched
        vault._store.upsert.assert_called_once()  # fresh was written
        assert vault._store.upsert.call_args.kwargs.get("id") == fresh.id


class TestInMemoryVectorStoreAdapter:
    """The test adapter satisfies the VectorStore seam end-to-end."""

    def test_upsert_get_scroll_delete_roundtrip(self):
        from ouroboros.core.embeddings import InMemoryVectorStore, VectorStore

        store = InMemoryVectorStore(collection_name="mem")
        assert isinstance(store, VectorStore)  # runtime Protocol check

        store.upsert("a", [1.0, 0.0], {"content": "alpha", "provenance": "evolved"})
        store.upsert("b", [0.0, 1.0], {"content": "beta", "provenance": "base"})
        assert store.count() == 2

        got = store.get("a", with_vectors=True)
        assert got is not None and got.payload["content"] == "alpha"
        assert got.vector == [1.0, 0.0]

        ids = {p.id for p in store.scroll_all()}
        assert ids == {"a", "b"}

        hits = store.search([1.0, 0.0], top_k=1)
        assert hits and hits[0].id == "a"

        kw = store.search_keyword(["beta"])
        assert [h.id for h in kw] == ["b"]

        store.delete(["a"])
        assert store.get("a") is None and store.count() == 1

    async def test_vault_runs_on_in_memory_store(self):
        """MemoryVault drives a real VectorStore implementation (no client mock)."""
        from ouroboros.core.embeddings import InMemoryVectorStore
        from ouroboros.evolution.memory_vault import MemoryVault

        emb = AsyncMock()
        emb.embed_single = AsyncMock(return_value=[1.0, 0.0])
        emb.embed = AsyncMock(return_value=[[1.0, 0.0]])
        store = InMemoryVectorStore(collection_name="mem")
        vault = MemoryVault(embedding_client=emb, vector_store=store, llm_client=AsyncMock())

        mem = Memory(type=MemoryType.PROCEDURAL, content="lesson", provenance="evolved")
        await vault.store(mem)
        fetched = await vault.get(mem.id)
        assert fetched is not None and fetched.content == "lesson"

        # mark_promoted persists through the adapter (replaces the old penetration).
        await vault.mark_promoted(fetched)
        again = await vault.get(mem.id)
        assert again is not None and again.promoted_to_skill is True

        cands = await vault.list_governance_candidates(min_access=0)
        assert any(c.id == mem.id for c in cands)
