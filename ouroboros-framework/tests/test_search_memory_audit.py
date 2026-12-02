"""On-demand memory exposure is attributable without mixing concurrent subtasks."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from ouroboros.core.config import get_settings
from ouroboros.core.schemas import AgentStep, Memory, MemoryType, StepType, SubtaskVerdict, Task
from ouroboros.evolution.memory_vault import MemoryVault
from ouroboros.runtime.manager import InjectedContext, Manager
from ouroboros.runtime.task_feedback import asset_content_fingerprint
from ouroboros.runtime.worker import SubTask, Worker


def _memory(ref, content=None):
    return Memory(id=ref, type=MemoryType.STRATEGIC, content=content or f"lesson {ref}")


@pytest.fixture
def task_end(monkeypatch):
    monkeypatch.setattr(get_settings().manager.evolution, "asset_feedback_mode", "task_end")


def _manager(memories, *, readonly=False):
    vault = MagicMock()
    vault.update_scores = AsyncMock()
    llm = AsyncMock()
    llm.constrained_tool_call.return_value = {"selected_memory_ids": [m.id for m in memories]}
    manager = Manager(llm_client=llm, memory_vault=vault, readonly=readonly)
    manager._screen_memory_candidates = AsyncMock(return_value=memories)
    return manager, vault, llm


async def test_default_search_api_stays_text_and_counts_each_exposure_only(task_end):
    memory = _memory("seen")
    # Exercise the real vault feedback preparation/apply path over an in-memory
    # store, so a search cannot silently earn success or contribution credit.
    payloads = {memory.id: memory.model_dump(mode="json")}
    store = MagicMock()
    store.retrieve.side_effect = lambda ids, **kwargs: [
        SimpleNamespace(payload=dict(payloads[mid]), vector=[0.0]) for mid in ids
    ]
    store.get.side_effect = lambda mid, **kwargs: SimpleNamespace(payload=dict(payloads[mid]))
    store.upsert.side_effect = lambda id, vector, payload: payloads.__setitem__(id, payload)
    vault = MemoryVault(embedding_client=MagicMock(), vector_store=store, llm_client=AsyncMock())
    manager, _, _ = _manager([memory])
    manager._memory_vault = vault

    for _ in range(2):
        assert await manager.search_memory_for_worker("request") == "- lesson seen"

    updated = Memory(**payloads[memory.id])
    assert updated.access_count == 2
    assert updated.score == memory.score
    assert updated.success_count == updated.failure_count == 0
    assert updated.useful_count == updated.harmful_count == 0


async def test_snapshot_tracks_gate_and_cap_without_crediting_candidates(task_end):
    ignored, shown, capped = [_memory(ref) for ref in ("ignored", "shown", "capped")]
    manager, vault, llm = _manager([ignored, shown, capped])
    manager._max_inject_memory = 1
    llm.constrained_tool_call.return_value = {"selected_memory_ids": ["shown", "capped"]}

    text, snapshots = await manager.search_memory_for_worker("request", return_snapshot=True)

    assert text == "- lesson shown"
    assert len(snapshots) == 1
    assert snapshots[0] == {
        "ref": shown.id, "id": shown.id, "content": shown.content,
        "type": shown.type.value, "provenance": shown.provenance.value,
        "amend_count": 0, "content_fingerprint": asset_content_fingerprint("memory", shown),
    }
    shown.content = "later revision"
    assert snapshots[0]["content"] == "lesson shown"
    vault.update_scores.assert_awaited_once_with(
        "shown", False, "", "", record_outcome=False, frozen=False, severity=1.0,
    )


@pytest.mark.parametrize("failure", [None, RuntimeError("gate unavailable")])
async def test_gate_fallback_snapshots_exactly_the_rendered_subset(failure, task_end):
    memories = [_memory("a"), _memory("b")]
    manager, vault, llm = _manager(memories)
    manager._max_inject_memory = 1
    if failure is None:
        llm.constrained_tool_call.return_value = None
    else:
        llm.constrained_tool_call.side_effect = failure
    text, snapshots = await manager.search_memory_for_worker("request", return_snapshot=True)
    assert text == "- lesson a"
    assert [item["ref"] for item in snapshots] == ["a"]
    assert vault.update_scores.await_args.args[0] == "a"


@pytest.mark.parametrize("case", ["empty-query", "no-candidate", "gate-reject"])
async def test_empty_search_never_records_exposure(case):
    manager, vault, llm = _manager([_memory("candidate")])
    query = "" if case == "empty-query" else "request"
    if case == "no-candidate":
        manager._screen_memory_candidates.return_value = []
    if case == "gate-reject":
        llm.constrained_tool_call.return_value = {"selected_memory_ids": []}
    assert await manager.search_memory_for_worker(query, return_snapshot=True) == ("", [])
    vault.update_scores.assert_not_awaited()


async def test_readonly_search_keeps_observations_without_updating_pool(task_end):
    manager, vault, _ = _manager([_memory("seen")], readonly=True)
    text, snapshots = await manager.search_memory_for_worker("request", return_snapshot=True)
    assert text == "- lesson seen" and snapshots[0]["ref"] == "seen"
    vault.update_scores.assert_not_awaited()


@pytest.mark.parametrize("return_snapshot", [False, True])
async def test_legacy_search_keeps_counter_behavior(monkeypatch, return_snapshot):
    monkeypatch.setattr(get_settings().manager.evolution, "asset_feedback_mode", "subtask")
    manager, vault, _ = _manager([_memory("seen")])
    response = await manager.search_memory_for_worker("request", return_snapshot=return_snapshot)
    text = response[0] if return_snapshot else response
    assert text == "- lesson seen"
    vault.update_scores.assert_not_awaited()


def _worker(manager, searches, *, delivered=None):
    manager.deliver = AsyncMock(return_value=delivered or InjectedContext())
    manager.commit_subtask = AsyncMock(return_value={})
    results = {}

    async def execute(query, search_memory, **kwargs):
        results[query] = [await search_memory(term, []) for term in searches[query]]
        return [AgentStep(step_type=StepType.OBSERVATION, content="done")], {}

    executor = SimpleNamespace(tool_registry=None, get_tool_info=lambda name: None,
                               execute=AsyncMock(side_effect=execute))
    worker = Worker(llm_client=AsyncMock(), manager=manager, planner=MagicMock(),
                    executor=executor, snapshot=MagicMock(), max_task_replans=0,
                    judge=SimpleNamespace(inspect_subtask=AsyncMock(return_value=SubtaskVerdict())))
    return worker, results


async def test_parallel_subtasks_keep_search_snapshots_in_their_own_audit(monkeypatch):
    monkeypatch.setattr(get_settings().manager.evolution, "asset_feedback_mode", "task_end")
    first, second = _memory("first"), _memory("second")
    manager, vault, _ = _manager([first, second])
    both_searching = asyncio.Event()
    waiting = 0

    async def screen(query, **kwargs):
        nonlocal waiting
        waiting += 1
        if waiting == 2:
            both_searching.set()
        await asyncio.wait_for(both_searching.wait(), timeout=2)
        return [first if query == "first" else second]

    manager._screen_memory_candidates.side_effect = screen
    worker, results = _worker(manager, {"subtask one": ["first"], "subtask two": ["second"]})
    task = Task(query="request")
    records = await asyncio.gather(*[
        worker._run_one_subtask(task, idx, SubTask(description=description), {}, "", 1)
        for idx, description in enumerate(("subtask one", "subtask two"))
    ])

    assert results == {"subtask one": ["- lesson first"], "subtask two": ["- lesson second"]}
    for result, memory in zip(records, (first, second)):
        record = result["record"]
        assert [item["ref"] for item in record["assets_in_play"]["memories"]] == [memory.id]
        assert record["search_memory_events"][0]["memories"][0]["content"] == memory.content
    audit = worker._aggregate_task_asset_audit([r["record"] for r in records])
    assert {item["ref"] for item in audit["memories"]} == {"first", "second"}
    assert vault.update_scores.await_count == 2


@pytest.mark.parametrize("initial_delivery", [False, True])
async def test_different_versions_of_same_memory_are_ineligible_for_final_edit(monkeypatch, initial_delivery):
    monkeypatch.setattr(get_settings().manager.evolution, "asset_feedback_mode", "task_end")
    before, after = _memory("same", "before"), _memory("same", "after")
    manager, _, _ = _manager([before])
    shown_before = {"id": before.id, "content": before.content, "type": before.type.value,
                    "provenance": before.provenance.value,
                    "content_fingerprint": asset_content_fingerprint("memory", before)}
    delivered = (InjectedContext(memory_ids=[before.id], memory_items=[shown_before])
                 if initial_delivery else None)
    manager._screen_memory_candidates.side_effect = [[after]] if initial_delivery else [[before], [after]]
    searches = ["after"] if initial_delivery else ["before", "after"]
    worker, results = _worker(manager, {"subtask": searches}, delivered=delivered)

    result = await worker._run_one_subtask(Task(query="request"), 0, SubTask(description="subtask"), {}, "", 1)

    observed = result["record"]["assets_in_play"]["memories"]
    assert len(observed) == 1 and observed[0]["content_fingerprint"] == "multiple-observed-versions"
    manager._memory_vault.get = AsyncMock(return_value=after)
    assert not await manager._asset_unchanged("memory", observed[0])
    assert results["subtask"][-1] == "- after"
