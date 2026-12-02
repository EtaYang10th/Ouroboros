"""Hermetic tests for SkillPacker: abstract parsing, semantic search, seed abstract.

All tests use a fake embedding client (deterministic, dependency-free) and a
mock LLM — no network, no model download, no Qdrant.
"""

from __future__ import annotations

import json
import asyncio

import pytest
from unittest.mock import AsyncMock, MagicMock

from ouroboros.evolution.skill_packer import SkillEntry, SkillPacker


class FakeEmbedding:
    """Deterministic 3-d embedding keyed on simple keyword presence.

    Lets cosine similarity be predictable in tests without a real model.
    """

    def __init__(self):
        self.calls = 0

    async def embed_single(self, text: str) -> list[float]:
        self.calls += 1
        t = (text or "").lower()
        return [
            1.0 if "audio" in t or "transcribe" in t else 0.0,
            1.0 if "image" in t or "frame" in t else 0.0,
            1.0 if "policy" in t or "search" in t else 0.0,
        ]


def _packer(tmp_path, embedding=None, llm=None) -> SkillPacker:
    return SkillPacker(
        data_dir=str(tmp_path / "skills"),
        llm_client=llm or AsyncMock(),
        embedding_client=embedding,
    )


def _entry(name, tools=("t",), abstract="transcribe audio", vec=(1.0, 0.0, 0.0), **kw):
    return SkillEntry(id=name, name=name, description="", tools=list(tools),
                      instructions="## Steps\n1. do it", abstract=abstract,
                      abstract_embedding=list(vec), **kw)


async def _create(packer, entry):
    prepared = await packer.prepare_create(entry)
    return await packer.apply_prepared_create(prepared, reason="test")


# ---------------------------------------------------------------------------
# create / retire / cross-process consistency
# ---------------------------------------------------------------------------
async def test_create_persists_and_logs(tmp_path):
    packer = _packer(tmp_path)
    result = await _create(packer, _entry("audio"))
    assert result.value is not None
    assert (tmp_path / "skills" / "audio" / "meta.json").exists()
    events = packer.events.read()
    assert [(e["kind"], e["name"], e["action"]) for e in events] == [("skill", "audio", "create")]


async def test_create_skips_when_name_was_claimed_meanwhile(tmp_path):
    a, b = _packer(tmp_path), _packer(tmp_path)
    prepared = await a.prepare_create(_entry("audio"))
    assert (await _create(b, _entry("audio", abstract="other"))).value is not None
    assert (await a.apply_prepared_create(prepared)).value is None


async def test_counter_write_from_stale_process_cannot_resurrect(tmp_path):
    a = _packer(tmp_path)
    await _create(a, _entry("audio"))
    b = _packer(tmp_path)
    assert a.unregister("audio", reason="harmful")
    b.record_skill_usage(["audio"])
    b.record_contribution("audio", "useful")
    assert not (tmp_path / "skills" / "audio").exists()
    assert b.get_skill("audio") is None
    assert a.is_tombstoned("audio")


async def test_counter_write_keeps_other_process_amend(tmp_path):
    a = _packer(tmp_path, embedding=FakeEmbedding())
    await _create(a, _entry("audio"))
    b = _packer(tmp_path)
    await a.amend("audio", "## Steps\n1. amended")
    b.record_skill_usage(["audio"])
    meta = json.loads((tmp_path / "skills" / "audio" / "meta.json").read_text())
    assert "amended" in meta["instructions"]
    assert meta["usage_count"] == 1


async def test_amend_keeps_counters_recorded_by_others_after_prepare(tmp_path):
    a = _packer(tmp_path, embedding=FakeEmbedding())
    await _create(a, _entry("audio"))
    prepared = await a.prepare_amend("audio", "## Steps\n1. new")
    other = _packer(tmp_path)
    other.record_contribution("audio", "useful")
    result = await a.apply_prepared_amend(prepared)
    assert result.value.useful_count == 1


async def test_refresh_adopts_creates_and_removals(tmp_path):
    a, b = _packer(tmp_path), _packer(tmp_path)
    await _create(a, _entry("audio"))
    assert b.get_skill("audio") is None
    b.refresh_from_disk()
    assert b.get_skill("audio") is not None
    a.unregister("audio")
    b.refresh_from_disk()
    assert b.get_skill("audio") is None


async def test_readonly_store_writes_nothing(tmp_path):
    a = _packer(tmp_path)
    await _create(a, _entry("audio"))
    ro = _packer(tmp_path)
    ro.set_readonly(True)
    ro.record_skill_usage(["audio"])
    assert not ro.unregister("audio")
    meta = json.loads((tmp_path / "skills" / "audio" / "meta.json").read_text())
    assert meta["usage_count"] == 0


async def test_search_counts_retrievals_and_honours_keep(tmp_path):
    emb = FakeEmbedding()
    packer = _packer(tmp_path, embedding=emb)
    await _create(packer, _entry("audio", tools=["live"]))
    await _create(packer, _entry("audio_dead", tools=["gone"]))
    out = await packer.search_semantic(
        "transcribe audio", top_k=5, keep=lambda s: "gone" not in s.tools
    )
    assert [s.name for s in out] == ["audio"]
    assert packer.get_skill("audio").retrieved_count == 1


def test_quality_rank_prefers_proven_and_sinks_harmful():
    import random

    random.seed(7)
    good = _entry("good", useful_count=30)
    bad = _entry("bad", harmful_count=30)
    wins = 0
    for _ in range(200):
        picked = SkillPacker._quality_rank([(0.50, bad), (0.49, good)], 1, temperature=0.3)
        wins += picked[0].name == "good"
    assert wins > 130


# ---------------------------------------------------------------------------
# search_semantic: ranking, threshold, lazy backfill, fallback
# ---------------------------------------------------------------------------
async def test_search_semantic_ranks_and_thresholds(tmp_path):
    emb = FakeEmbedding()
    packer = _packer(tmp_path, embedding=emb)
    # Two skills with distinct abstract embeddings.
    audio = SkillEntry(id="1", name="audio_skill", description="", tools=["x"],
                       abstract="transcribe audio", abstract_embedding=[1.0, 0.0, 0.0])
    image = SkillEntry(id="2", name="image_skill", description="", tools=["y"],
                       abstract="read image frame", abstract_embedding=[0.0, 1.0, 0.0])
    packer._skills = {"audio_skill": audio, "image_skill": image}

    # Query mentions audio -> FakeEmbedding -> [1,0,0] -> audio ranks first.
    out = await packer.search_semantic("transcribe the audio", top_k=5, min_score=0.5)
    assert [s.name for s in out] == ["audio_skill"]


async def test_search_semantic_lazy_backfills_embedding(tmp_path):
    emb = FakeEmbedding()
    packer = _packer(tmp_path, embedding=emb)
    # Skill packed before the upgrade: abstract present, no embedding.
    s = SkillEntry(id="1", name="audio_skill", description="", tools=["x"],
                   abstract="transcribe audio", abstract_embedding=None)
    # Persist a meta.json so backfill can rewrite it.
    (tmp_path / "skills" / "audio_skill").mkdir(parents=True)
    (tmp_path / "skills" / "audio_skill" / "meta.json").write_text(
        json.dumps(s.to_dict())
    )
    packer._skills = {"audio_skill": s}

    out = await packer.search_semantic("audio transcription", top_k=5, min_score=0.1)
    assert out and out[0].name == "audio_skill"
    # embedding was computed and backfilled in memory + to disk.
    assert s.abstract_embedding is not None
    meta = json.loads((tmp_path / "skills" / "audio_skill" / "meta.json").read_text())
    assert meta["abstract_embedding"] is not None


async def test_search_semantic_falls_back_to_token_overlap(tmp_path):
    # No embedding client -> _embed_text returns None only if EmbeddingClient
    # cannot be built. Simulate failure by injecting a client that raises.
    bad = MagicMock()
    bad.embed_single = AsyncMock(side_effect=RuntimeError("no model"))
    packer = _packer(tmp_path, embedding=bad)
    s = SkillEntry(id="1", name="audio_transcribe", description="", tools=["whisper"],
                   abstract="transcribe audio", abstract_embedding=None)
    packer._skills = {"audio_transcribe": s}

    out = await packer.search_semantic("audio transcribe please", top_k=5, min_score=0.5)
    # Token overlap on name/abstract still finds it despite embedding failure.
    assert out and out[0].name == "audio_transcribe"


async def test_search_semantic_empty_query_or_no_skills(tmp_path):
    packer = _packer(tmp_path, embedding=FakeEmbedding())
    assert await packer.search_semantic("", top_k=5) == []
    assert await packer.search_semantic("anything", top_k=5) == []


# ---------------------------------------------------------------------------
# register_seed: abstract param + fallback to first instructions line
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "abstract_arg,expected",
    [
        ("Explicit summary.", "Explicit summary."),
        (None, "First line."),  # falls back to the first instructions line
    ],
)
def test_register_seed_abstract(tmp_path, abstract_arg, expected):
    packer = _packer(tmp_path, embedding=FakeEmbedding())
    kwargs = {"abstract": abstract_arg} if abstract_arg else {}
    entry = packer.register_seed(
        name="seed_a", tools=["t1"], instructions="  First line.\nSecond line.",
        **kwargs,
    )
    assert entry.abstract == expected
    assert entry.provenance == "base"


def test_skillentry_roundtrip_backward_compatible():
    """Old meta.json (no abstract fields) deserializes via SkillEntry(**meta)."""
    old_meta = {
        "id": "x", "name": "old", "description": "d", "tools": ["a"],
        "instructions": "i", "created_at": "t", "usage_count": 0,
        "provenance": "evolved",
    }
    entry = SkillEntry(**old_meta)
    assert entry.abstract == ""
    assert entry.abstract_embedding is None


# ---------------------------------------------------------------------------
# amend: base fork must converge on ONE carrier, not breed _amended2.._amendedN
# ---------------------------------------------------------------------------
async def test_amend_base_converges_on_single_carrier(tmp_path):
    """Repeatedly amending the SAME base skill must overwrite one evolved fork
    ('{base}_amended'), preserving its id — never breed _amended2, _amended3...
    (the bug that produced 20 near-identical copies). Base stays untouched."""
    packer = _packer(tmp_path, embedding=FakeEmbedding())
    packer.register_seed(name="inv", tools=["t1", "t2"], instructions="seed body",
                         abstract="investigate stuff")

    e1 = await packer.amend("inv", "corrected body v1")
    assert e1 is not None and e1.name == "inv_amended"
    assert e1.provenance == "evolved"
    first_id = e1.id

    e2 = await packer.amend("inv", "corrected body v2")
    e3 = await packer.amend("inv", "corrected body v3")
    # Same carrier overwritten each time (id preserved), no numbered breeding.
    assert e2.name == "inv_amended" and e3.name == "inv_amended"
    assert e3.id == first_id
    assert e3.instructions == "corrected body v3"

    names = {s.name for s in packer.list_skills()}
    assert "inv" in names                       # base preserved, untouched
    assert "inv_amended" in names               # single evolved carrier
    assert not any(n.startswith("inv_amended") and n != "inv_amended"
                   for n in names)              # no _amended2.._amendedN
    assert packer.get_skill("inv").provenance == "base"


async def test_amend_base_refork_after_carrier_retired(tmp_path):
    """If the evolved carrier was retired (amend made it worse), a later amend
    re-forks cleanly from the still-clean base, getting a fresh id."""
    packer = _packer(tmp_path, embedding=FakeEmbedding())
    packer.register_seed(name="inv", tools=["t1", "t2"], instructions="seed body",
                         abstract="investigate stuff")
    e1 = await packer.amend("inv", "v1")
    assert e1.name == "inv_amended"
    packer.unregister("inv_amended")            # carrier retired
    e2 = await packer.amend("inv", "v2")
    assert e2.name == "inv_amended"
    assert e2.id != e1.id                        # fresh fork from clean base


# ---------------------------------------------------------------------------
# CONTRIBUTION attribution (useful / harmful / neutral)
# ---------------------------------------------------------------------------


def test_entry_record_contribution_is_ternary():
    """Only useful/harmful move a counter; neutral and unknown are no-ops."""
    e = SkillEntry(id="a", name="s", description="d", tools=["t"])
    assert (e.useful_count, e.harmful_count) == (0, 0)

    e.record_contribution("useful")
    e.record_contribution("harmful", note="misfired on an opinion clip")
    assert (e.useful_count, e.harmful_count) == (1, 1)
    assert e.recent_harm_notes == ["misfired on an opinion clip"]

    e.record_contribution("neutral")
    e.record_contribution("bogus")
    assert (e.useful_count, e.harmful_count) == (1, 1)

    e.record_contribution("harmful", note="x", frozen=True)
    assert (e.harmful_count, e.frozen_harmful_count) == (2, 1)


def test_entry_harm_notes_are_capped():
    e = SkillEntry(id="a", name="s", description="d", tools=["t"])
    for i in range(6):
        e.record_contribution("harmful", note=f"note{i}")
    assert e.harmful_count == 6
    assert e.recent_harm_notes == ["note3", "note4", "note5"]


def test_packer_record_contribution_persists(tmp_path):
    """A marker reaches meta.json, so the count survives a restart."""
    packer = _packer(tmp_path, embedding=FakeEmbedding())
    packer.register_seed(name="pol", tools=["t1"], instructions="body",
                         abstract="a policy")
    packer.record_contribution("pol", "harmful", "chose the milder label")
    packer.record_contribution("pol", "useful")

    meta = json.loads((tmp_path / "skills" / "pol" / "meta.json").read_text())
    assert meta["harmful_count"] == 1
    assert meta["useful_count"] == 1
    assert meta["recent_harm_notes"] == ["chose the milder label"]

    reloaded = _packer(tmp_path, embedding=FakeEmbedding())
    entry = reloaded.get_skill("pol")
    assert (entry.useful_count, entry.harmful_count) == (1, 1)


def test_packer_record_contribution_unknown_skill_is_noop(tmp_path):
    packer = _packer(tmp_path, embedding=FakeEmbedding())
    packer.record_contribution("missing", "harmful", "note")  # must not raise
    assert packer.reset_harm_evidence("missing") is False


def test_reset_harm_evidence_keeps_earned_merit(tmp_path):
    """Clearing acted-on harm evidence must not erase useful_count."""
    packer = _packer(tmp_path, embedding=FakeEmbedding())
    packer.register_seed(name="pol", tools=["t1"], instructions="body",
                         abstract="a policy")
    for _ in range(4):
        packer.record_contribution("pol", "harmful", "misfired")
    packer.record_contribution("pol", "useful")

    assert packer.reset_harm_evidence("pol") is True
    entry = packer.get_skill("pol")
    assert (entry.harmful_count, entry.recent_harm_notes) == (0, [])
    assert entry.useful_count == 1

    meta = json.loads((tmp_path / "skills" / "pol" / "meta.json").read_text())
    assert meta["harmful_count"] == 0 and meta["useful_count"] == 1


async def test_amend_preserves_contribution_counters(tmp_path):
    """An amend edits the text; it must not launder the track record."""
    packer = _packer(tmp_path, embedding=FakeEmbedding())
    packer.register_seed(name="inv", tools=["t1"], instructions="seed body",
                         abstract="investigate")
    carrier = await packer.amend("inv", "v1")
    packer.record_contribution(carrier.name, "harmful", "misfired here")
    packer.record_contribution(carrier.name, "useful")

    again = await packer.amend("inv", "v2")
    assert again.name == carrier.name
    assert (again.harmful_count, again.useful_count) == (1, 1)
    assert again.recent_harm_notes == ["misfired here"]

