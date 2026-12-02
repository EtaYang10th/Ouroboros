"""Offline checks: payload conversion, delivery log, config mapping, labeling apply path.

The labeling test runs the real stores (local Qdrant, local embedder) with a stub Judge,
so no LLM is called.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from ouroboros_mcp._engine.core.schemas import AssetAction, AssetKind, AssetVerdict, Memory, MemoryType, TaskOutcome

from ouroboros_mcp import adapters
from ouroboros_mcp.deliveries import DeliveryLog, memory_snapshot
from ouroboros_mcp.runtime import Runtime, load_config, settings_overrides


def test_to_steps_accepts_string_dict_list():
    assert adapters.to_steps("") == []
    one = adapters.to_steps("I searched and found X.")
    assert len(one) == 1 and one[0].content == "I searched and found X."
    steps = adapters.to_steps([
        "plain note",
        {"type": "action", "tool_name": "search", "tool_input": "q", "tool_output": "hits", "success": True},
        {"tool_name": "bash", "error": "exit 1"},
    ])
    assert [s.step_type.value for s in steps] == ["observation", "action", "action"]
    assert steps[1].tool_input == {"input": "q"} and steps[1].tool_result.output == "hits"
    assert steps[2].tool_result.success is False and steps[2].content.startswith("bash(")
    assert adapters.tool_names_in(steps) == ["search", "bash"]


def test_outcome_and_score():
    assert adapters.parse_outcome(None) is None
    assert adapters.parse_outcome("Success") == TaskOutcome.SUCCESS
    with pytest.raises(ValueError):
        adapters.parse_outcome("great")
    assert adapters.score_record({"score": 3, "max_score": 4})["normalized"] == 0.75
    for invalid in (
        {"score": 1, "max_score": 0},
        {"score": float("nan"), "max_score": 1},
        {"score": 2, "max_score": 1},
        {"score": -1, "max_score": 1},
    ):
        with pytest.raises(ValueError):
            adapters.score_record(invalid)
    with pytest.raises(ValueError):
        adapters.score_record({"max_score": 1})


def test_experience_is_one_subtask():
    task = adapters.make_task("do x", ground_truth="  ")
    assert task.ground_truth is None
    steps = adapters.to_steps(["a", "b"])
    exp = adapters.make_experience(task, steps, TaskOutcome.SUCCESS, final_answer="y")
    assert exp.subtask_records[0]["index"] == 1 and exp.subtask_steps[1] == steps


def test_delivery_log_roundtrip(tmp_path):
    log = DeliveryLog(tmp_path / "d.jsonl")
    mem = memory_snapshot({"id": "m1", "content": "c", "type": "procedural", "provenance": "evolved"})
    a = log.record(kind="retrieve", query="q", memories=[mem], skills=[])
    b = log.record(kind="retrieve", query="q2", memories=[mem], skills=[])
    again = DeliveryLog(tmp_path / "d.jsonl")
    assets, unknown = again.assets_in_play([a, b, "nope"])
    assert [m["ref"] for m in assets["memories"]] == ["m1"] and unknown == ["nope"]


def test_settings_overrides_mapping(tmp_path):
    cfg = load_config(pool_name="t", pool_dir=str(tmp_path))
    cfg.raw["evolve"] = {"memory": True, "skills": False}
    cfg.raw["retrieval"] = {"memory_tool": 0, "temperature": 0.0}
    out = settings_overrides(cfg, tmp_path)
    evo, ret = out["manager"]["evolution"], out["manager"]["retrieval"]
    assert evo["asset_feedback_mode"] == "subtask"
    assert evo["freeze_assets"] == {"memory": False, "skills": True, "tools": True}
    assert ret["candidate_budget_tool"] == 0 and ret["candidate_budget_base"] == 6
    assert ret["sampling"] == {"temperature": 0.0, "keyword_rank": "rarity"}
    assert evo["memory_vault"]["keyword_pack"] is True
    assert out["vector_store"]["path"] == str(tmp_path / "qdrant")

    cfg.raw["retrieval"] = {"keyword_pack": False}
    off = settings_overrides(cfg, tmp_path)["manager"]
    assert off["retrieval"]["sampling"] == {"keyword_rank": "store"}
    assert off["evolution"]["memory_vault"]["keyword_pack"] is False


def test_delivery_keywords_union(tmp_path):
    log = DeliveryLog(tmp_path / "d.jsonl")
    a = log.record(kind="retrieve", query="q", memories=[], skills=[], keywords=["Kyiv mayor", "bucha"])
    b = log.record(kind="retrieve", query="q", memories=[], skills=[], keywords=["bucha", "", "rafah"])
    assert DeliveryLog(tmp_path / "d.jsonl").keywords([a, b, "nope"]) == ["Kyiv mayor", "bucha", "rafah"]


def test_pool_dir_fallback_uses_single_sea_root(tmp_path):
    p = tmp_path / "minimal.yaml"
    p.write_text("pool: {name: example}\n")
    cfg = load_config(str(p))
    assert cfg.pool_dir == tmp_path


def test_tools_evolution_rejected(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("evolve: {tools: true}\n")
    with pytest.raises(ValueError):
        load_config(str(p))


async def test_concurrent_feedback_counts_a_task_once(tmp_path, monkeypatch):
    from ouroboros_mcp._engine.core import sharding

    rt = Runtime(load_config(pool_name="unit", pool_dir=str(tmp_path)))
    rt.sea_dir = tmp_path
    rt._intervals = lambda: {}
    calls = []

    def bump(path, intervals):
        calls.append(path)
        return SimpleNamespace(count=len(calls), any=False)

    monkeypatch.setattr(sharding, "bump_completed", bump)
    await rt._sweep_lock.acquire()
    try:
        first = asyncio.create_task(rt._after_episode("same-task"))
        second = asyncio.create_task(rt._after_episode("same-task"))
        await asyncio.sleep(0)
    finally:
        rt._sweep_lock.release()

    results = await asyncio.gather(first, second)
    assert calls == [tmp_path / "sweep_state.json"]
    assert [result["counted"] for result in results] == [True, False]


class _StubJudge:
    def __init__(self, labels):
        self.labels = labels

    async def grade_task(self, task, steps, final_answer=None, **_):
        return adapters.make_verdict(TaskOutcome.SUCCESS, "ok")

    async def inspect_task_assets(self, task, experience, verdict, *, assets_in_play, candidates, **_):
        assert candidates == []
        return {"status": "reviewed", "approved_candidate_ids": [], "candidate_reviews": [],
                "asset_verdicts": [AssetVerdict(kind=AssetKind.MEMORY, ref=ref, action=AssetAction.KEEP,
                                                contribution=label, evidence="e")
                                   for ref, label in self.labels.items()]}


async def test_label_updates_counters_and_skips_stale(tmp_path, monkeypatch, local_embedding_model):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    cfg = load_config(pool_name="unit", pool_dir=str(tmp_path))
    cfg.raw["embedding"] = {"local_model": local_embedding_model}
    rt = await Runtime(cfg).start()
    good = Memory(type=MemoryType.PROCEDURAL, content="Strip $ and commas before float().")
    bad = Memory(type=MemoryType.STRATEGIC, content="Always trust the first search hit.")
    for m in (good, bad):
        await rt.vault.store(m)
    snaps = [memory_snapshot({"id": m.id, "content": m.content, "type": m.type.value, "provenance": "evolved"})
             for m in (good, bad)]
    did = rt.deliveries.record(kind="retrieve", query="q", memories=snaps, skills=[])

    edited = await rt.vault.get(bad.id)
    edited.content = "Changed after delivery."
    await rt.vault.store(edited)

    rt.judge = _StubJudge({good.id: "useful", bad.id: "harmful"})
    with pytest.raises(ValueError):
        await rt.label("t", "traj", " ", [did])
    out = await rt.label("t", "traj", "gt", [did], task_id="x1")
    assert out["status"] == "reviewed"
    assert [l["ref"] for l in out["labels"]] == [good.id]
    assert out["stale_assets"] == [{"kind": "memory", "ref": bad.id}]
    after = await rt.vault.get(good.id)
    assert after.useful_count == 1 and after.harmful_count == 0
    again = await rt.label("t", "traj", "gt", [did], task_id="x1")
    assert again["governance"] == {"counted": False}
