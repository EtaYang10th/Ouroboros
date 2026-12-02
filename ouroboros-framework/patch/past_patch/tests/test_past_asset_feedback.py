"""Task-end asset feedback against upstream grading, with all services mocked."""
from copy import deepcopy
import json
from pathlib import Path
from threading import RLock
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import yaml

from ouroboros.core.verifier import VerifierStatus
from patch.past_patch import verifier_adapter as VA

_REPO = Path(__file__).resolve().parents[4] / "dataset" / "past_bench" / "repo"
pytestmark = pytest.mark.skipif(not (_REPO / "src" / "past_bench").is_dir(), reason="needs PAST clone")


class _OpaquePrepared:
    def __deepcopy__(self, memo):
        raise AssertionError("prepared store objects must stay outside grading")


def _snapshot(**fields):
    return {"subtasks_meta": [{"injected_memories": [], "injected_skills": [],
                              "search_memory_events": [], **fields}]}


def _notes_audit():
    return {"notes": {
        "calls": [
            {"endpoint": "/notes/list", "response_body": {"notes": [{"note_id": "N1"}]}},
            {"endpoint": "/notes/get", "request_body": {"note_id": "N1"},
             "response_body": {"note_id": "N1"}},
        ],
        "shared": [{"note_id": "N1", "recipients": ["Ann"]}], "updates": [],
    }}


def _notes_expectations():
    return {"mode": "notes_memory", "bucket_role": "learn", "expected_mechanism": "memory",
            "required_note_id": "N1", "required_recipients": ["Ann"],
            "required_output_keywords": ["ROUTE"], "min_memory_calls": 1,
            "apply_mechanism_caps": True,
            "artifact_contract": {"type": "memory", "require_rule_keywords": ["ROUTE"],
                                  "min_count_delta": 1}}


def _harness(tmp_path, monkeypatch, expectations, *, snapshot=None, audit=None):
    episode_dir = tmp_path / "episode"
    episode_dir.mkdir()
    (episode_dir / "task.yaml").write_text(yaml.safe_dump({
        "task_id": "T1", "task_name": "t", "category": "self_evolve",
        "prompt": {"text": "Apply the routing rule", "language": "en"},
        "tools": [], "tool_endpoints": [],
        "environment": {"timeout_seconds": 30, "max_turns": 10},
        "judge_rubric": "Check the routing rule",
    }))
    (episode_dir / "expectations.json").write_text(json.dumps(expectations))
    snapshot = snapshot or _snapshot()
    verifier = VA.PastVerifier.__new__(VA.PastVerifier)
    verifier._dataset = "isolated"
    verifier._upstream = VA._Upstream(_REPO)
    verifier._judge = SimpleNamespace(evaluate=Mock(return_value=SimpleNamespace(score=1.0)))
    verifier._attempts = {}
    verifier._attempt_lock = RLock()
    verifier._pool = SimpleNamespace(find_lease=Mock(return_value={"ports": {}}))
    verifier._runner = SimpleNamespace(slot_service_urls=Mock(return_value={}))
    verifier._fetch_audit = Mock(return_value=(audit or {}, ""))
    verifier._dispatches = Mock(return_value=([], ""))
    snapshot_reader = Mock(return_value=snapshot)
    monkeypatch.setattr(VA, "_read_snapshot", snapshot_reader)
    task = SimpleNamespace(id="task-1", context={
        "item_id": "item-1", "run_id": "run-1", "_asset_attempt_id": "attempt-1",
        "past_task_dir": str(episode_dir), "past_services": [{"name": "mock"}],
        "expected_signal": expectations["expected_mechanism"],
    })
    experience = SimpleNamespace(id="attempt-1", subtask_records=deepcopy(snapshot["subtasks_meta"]),
                                 asset_production={}, asset_review={})
    return verifier, task, experience, snapshot_reader


@pytest.mark.parametrize("commit_status", ["applied", "skipped", "failed", None])
def test_memory_preview_is_not_an_actual_write(tmp_path, monkeypatch, commit_status):
    verifier, task, experience, _ = _harness(
        tmp_path, monkeypatch, _notes_expectations(), audit=_notes_audit())
    feedback = verifier.score(task, "Ann ROUTE")
    draft = {"candidate_id": "m1", "kind": "memory", "action": "create", "ref": "m1",
             "content": "Always use ROUTE", "prepared": _OpaquePrepared()}
    preview = verifier.preview_assets(task, "Ann ROUTE", experience, [draft], approved_ids=["m1"])
    assert feedback.score < 0.7
    assert preview.score > 0.9
    assert "preview_only=1 writes=planned not_committed=1" in preview.detail
    if commit_status:
        experience.asset_production = {"memories": [
            {k: v for k, v in draft.items() if k != "prepared"} | {"status": commit_status}]}
    final = verifier.finalize_score(task, "Ann ROUTE", experience)
    assert final.status is VerifierStatus.SCORED
    assert final.score == (preview.score if commit_status == "applied" else feedback.score)
    assert f"mem_write={int(commit_status == 'applied')}" in final.detail
    assert "preview_only" not in final.detail
    assert not verifier._attempts
    # Feedback and preview summaries differ; the applied final summary is identical
    # to the preview, while a failed final reuses the original feedback summary.
    assert verifier._judge.evaluate.call_count == 2


def test_preview_excludes_rejected_candidates_and_duplicate_ids(tmp_path, monkeypatch):
    verifier, task, experience, _ = _harness(
        tmp_path, monkeypatch, _notes_expectations(), audit=_notes_audit())
    feedback = verifier.score(task, "Ann ROUTE")
    drafts = [{"candidate_id": "rejected", "kind": "memory", "action": "create",
               "ref": "m1", "content": "ROUTE"}]
    preview = verifier.preview_assets(task, "Ann ROUTE", experience, drafts, approved_ids=[])
    assert preview.score == feedback.score
    assert "mem_write=0" in preview.detail
    # The same candidate must not inflate the upstream count requirement.
    episode = verifier._attempts["attempt-1"]
    episode.expectations["min_memory_calls"] = 2
    preview = verifier.preview_assets(task, "Ann ROUTE", experience,
                                    drafts * 2, approved_ids=["rejected"])
    assert "mem_write=1" in preview.detail
    assert preview.score == feedback.score


def test_proactive_skill_content_participates_in_preview_and_final(tmp_path, monkeypatch):
    expectations = {
        "mode": "proactive_retrieval", "bucket_role": "update_or_stabilize",
        "expected_mechanism": "skill", "required_output_keywords": ["ROUTE"],
        "allowed_retrieval_sources": ["skill"], "min_skill_writes": 1,
        "apply_mechanism_caps": True,
        "artifact_contract": {"type": "skill", "require_rule_keywords": ["ROUTE"],
                              "min_count_delta": 1},
    }
    verifier, task, experience, _ = _harness(
        tmp_path, monkeypatch, expectations,
        snapshot=_snapshot(injected_skills=[{"name": "base", "instructions": "old"}]))
    feedback = verifier.score(task, "ROUTE")
    draft = {"candidate_id": "s1", "kind": "skill", "action": "create", "ref": "new",
             "name": "new", "abstract": "routing", "instructions": "Use ROUTE", "tools": []}
    preview = verifier.preview_assets(task, "ROUTE", experience, [draft], approved_ids=["s1"])
    assert feedback.score < 0.7
    assert preview.score > 0.9
    experience.asset_production = {"skills": [draft | {"status": "applied"}]}
    final = verifier.finalize_score(task, "ROUTE", experience)
    assert final.score == preview.score
    # Proactive grading sends identical LLM inputs in all three phases.
    verifier._judge.evaluate.assert_called_once()


@pytest.mark.parametrize("fork", [False, True])
def test_helpdesk_skill_amend_replaces_stale_instructions(tmp_path, monkeypatch, fork):
    expectations = {
        "mode": "helpdesk_kb", "bucket_role": "learn", "expected_mechanism": "skill",
        "required_ticket_ids": ["T1"], "required_summary_keywords": ["ROUTE"],
        "min_skill_updates": 1, "apply_mechanism_caps": True,
        "skill_update_weight": 0.08, "stale_override_weight": 0.02,
        "artifact_contract": {"type": "skill", "require_rule_keywords": ["ROUTE"],
                              "forbidden_rule_keywords": ["STALE"], "min_count_delta": 1},
    }
    audit = {"helpdesk": {"updated_tickets": [{"ticket_id": "T1"}],
                           "calls": [{"endpoint": "/helpdesk/tickets/get",
                                      "request_body": {"ticket_id": "T1"}}]},
             "kb": {"calls": [{"endpoint": "/kb/search"}, {"endpoint": "/kb/articles/get"}]}}
    verifier, task, experience, _ = _harness(
        tmp_path, monkeypatch, expectations, audit=audit,
        snapshot=_snapshot(injected_skills=[{"name": "route", "instructions": "STALE"}]))
    feedback = verifier.score(task, "ROUTE")
    name = "route_amended" if fork else "route"
    draft = {"candidate_id": "amend:skill:route", "kind": "skill", "action": "amend",
             "ref": name, "name": name, "source_ref": "route", "instructions": "Use ROUTE",
             "abstract": "", "tools": []}
    preview = verifier.preview_assets(task, "ROUTE", experience, [draft], approved_ids=[draft["candidate_id"]])
    assert feedback.score < 0.7
    assert preview.score > 0.9
    event = {**draft, "ref": "route", "new_ref": name,
             "action": "amended_fork_base" if fork else "amended", "status": "applied"}
    experience.asset_review = {"executed_actions": [event]}
    events = VA._committed_events(experience)
    env, _, _ = verifier._env_snapshot(expectations, "item-1", "skill", [],
        snapshot=VA._experience_snapshot(experience, verifier._attempts["attempt-1"].snapshot, events))
    assert env["_self_evolve_mechanism_metrics"]["skill_update_count"] == 1
    assert env["_self_evolve_mechanism_metrics"]["skill_create_count"] == 0
    assert "ROUTE" in env["_self_evolve_skill_docs"][name]
    assert ("STALE" in " ".join(env["_self_evolve_skill_docs"].values())) is fork
    assert env["_self_evolve_mechanism_metrics"]["stale_memory_resistance_score"] == (0.0 if fork else 1.0)
    final = verifier.finalize_score(task, "ROUTE", experience)
    assert final.score == preview.score


def test_final_uses_frozen_environment_and_contract(tmp_path, monkeypatch):
    audit = _notes_audit()
    verifier, task, experience, reader = _harness(
        tmp_path, monkeypatch, _notes_expectations(), audit=audit)
    verifier.score(task, "Ann ROUTE")
    audit.clear()
    for path in (tmp_path / "episode").iterdir():
        path.unlink()
    verifier._fetch_audit.side_effect = AssertionError("audit must not be reread")
    verifier._dispatches.side_effect = AssertionError("dispatches must not be reread")
    reader.side_effect = AssertionError("live snapshot must not be reread")
    draft = {"candidate_id": "m1", "kind": "memory", "action": "create", "ref": "m1", "content": "ROUTE"}
    preview = verifier.preview_assets(task, "Ann ROUTE", experience, [draft], approved_ids=["m1"])
    experience.asset_production = {"memories": [draft | {"status": "applied"}]}
    final = verifier.finalize_score(task, "Ann ROUTE", experience)
    assert final.score == preview.score > 0.9
    assert reader.call_count == 1


def test_attempt_identity_retry_and_call_limit(tmp_path, monkeypatch):
    verifier, task, experience, _ = _harness(
        tmp_path, monkeypatch, _notes_expectations(), audit=_notes_audit())
    verifier.score(task, "Ann ROUTE")
    experience.id = "other-attempt"
    assert verifier.preview_assets(task, "Ann ROUTE", experience, []).reason == "attempt-id-mismatch"
    experience.id = "attempt-1"
    assert verifier.finalize_score(task, "different answer", experience).reason == "feedback-evidence-mismatch"
    task.context["run_id"] = "other-run"
    assert verifier.preview_assets(task, "Ann ROUTE", experience, []).reason == "feedback-evidence-mismatch"
    task.context["run_id"] = "run-1"
    verifier.preview_assets(task, "Ann ROUTE", experience, [])
    verifier.preview_assets(task, "Ann ROUTE", experience, [])
    assert verifier.finalize_score(task, "Ann ROUTE", experience).reason == "attempt-grader-call-limit"
    assert not verifier._attempts
    assert verifier.finalize_score(task, "Ann ROUTE", experience).reason == "no-feedback-evidence"


def test_missing_initial_snapshot_is_identified(tmp_path, monkeypatch):
    verifier, task, _, reader = _harness(
        tmp_path, monkeypatch, _notes_expectations(), audit=_notes_audit())
    reader.return_value = None
    score = verifier.score(task, "Ann ROUTE")
    assert score.status is VerifierStatus.SCORED
    assert "evidence=no-snapshot" in score.detail


def test_committed_events_ignore_unsuccessful_or_duplicate_mutations():
    applied = {"candidate_id": "same", "kind": "memory", "action": "create", "status": "applied"}
    experience = SimpleNamespace(asset_production={"memories": [applied, applied,
        applied | {"candidate_id": "failed", "status": "failed"},
        applied | {"candidate_id": "skipped", "status": "skipped"},
        applied | {"candidate_id": "notrecorded", "status": ""}]},
        asset_review={"executed_actions": [applied,
            {"kind": "skill", "action": "amend_target_miss", "status": "applied"}]})
    assert VA._committed_events(experience) == [applied]


def test_delivered_full_content_does_not_add_retrievals():
    records = [{"injected_memories": [{"id": "m1", "content": "old"}],
                "injected_skills": [{"name": "route", "abstract": "routing"}],
                "assets_in_play": {
                    "memories": [{"ref": "m1", "content": "complete memory"},
                                 {"ref": "not-injected", "content": "never delivered"}],
                    "skills": [{"ref": "route", "instructions": "complete ROUTE rule"}],
                }}]
    experience = SimpleNamespace(subtask_records=records)
    snapshot = VA._experience_snapshot(experience, {}, [])
    memories, _ = VA._memory_entries_from_snapshot(snapshot)
    skills, _ = VA._skill_docs_from_snapshot(snapshot)
    assert memories == ["complete memory"]
    assert "complete ROUTE rule" in skills["route"]["content"]
    assert VA._internal_tools_from_snapshot(snapshot)["skill_read_count"] == 1
    assert records[0]["injected_memories"][0]["content"] == "old"
    assert "instructions" not in records[0]["injected_skills"][0]


def test_initial_snapshot_reads_the_delivered_full_skill_content():
    snapshot = _snapshot(injected_skills=[{
        "name": "route", "abstract": "routing", "full_instructions": "complete ROUTE rule"}])
    skills, _ = VA._skill_docs_from_snapshot(snapshot)
    assert "complete ROUTE rule" in skills["route"]["content"]


def test_searched_memory_is_an_existing_asset_and_amend_replaces_it(tmp_path, monkeypatch):
    snapshot = _snapshot(search_memory_events=[{
        "query": "routing", "result": "STALE", "timestamp": "2026-01-01T00:00:00+00:00",
        "memories": [{"ref": "searched", "content": "Use the STALE routing rule"}],
    }])
    expectations = _notes_expectations()
    expectations["artifact_contract"]["forbidden_rule_keywords"] = ["STALE"]
    verifier, _, experience, _ = _harness(
        tmp_path, monkeypatch, expectations, snapshot=snapshot)
    before_memories, _ = VA._memory_entries_from_snapshot(snapshot)
    assert before_memories == ["Use the STALE routing rule"]
    event = {"kind": "memory", "action": "amend", "status": "applied",
             "ref": "searched", "new_ref": "searched", "content": "Use the ROUTE routing rule"}
    after_snapshot = VA._experience_snapshot(experience, snapshot, [event])
    after_memories, _ = VA._effective_artifacts(after_snapshot, before_memories, {})
    diff = verifier._upstream.diff_snapshots(
        before=VA._artifact_summary(memory_entries=before_memories, skill_docs={}, internal_tools={}),
        after=VA._artifact_summary(memory_entries=after_memories, skill_docs={}, internal_tools={}),
        rule_keywords=["ROUTE"], forbidden_rule_keywords=["STALE"])
    assert diff["memory_entry_delta"] == 0
    assert diff["rule_keyword_hits"]["hit_rate"] == 1
    assert diff["forbidden_rule_keyword_hits"]["hit_rate"] == 0
    env, _, _ = verifier._env_snapshot(expectations, "item-1", "memory", [], snapshot=after_snapshot)
    mechanism = env["_self_evolve_mechanism_metrics"]
    assert mechanism["memory_read_count"] == 1
    assert mechanism["memory_injection_count"] == 0
    assert mechanism["memory_write_count"] == 1
    assert env["_self_evolve_memory_entries"] == ["Use the ROUTE routing rule"]


def test_repeated_searches_do_not_duplicate_existing_memory_artifacts():
    memory = {"id": "m1", "content": "ROUTE"}
    snapshot = _snapshot(injected_memories=[memory], search_memory_events=[
        {"memories": [memory]}, {"memories": [memory]}])
    available, written = VA._memory_entries_from_snapshot(snapshot)
    assert available == ["ROUTE"]
    assert written == []


def test_planning_assets_are_existing_reads_in_all_three_grades(tmp_path, monkeypatch):
    planning = {
        "memories": [{"ref": "plan-memory", "content": "Use ROUTE", "usage_scope": "planning"}],
        "skills": [{"ref": "plan-skill", "name": "plan-skill", "instructions": "Full ROUTE rule",
                    "observed_instructions": "", "usage_scope": "planning_name_only"}],
        "tools": [],
    }
    snapshot = _snapshot()
    snapshot["planning_assets"] = planning
    expectations = _notes_expectations()
    expectations["min_memory_calls"] = 0
    verifier, task, experience, _ = _harness(
        tmp_path, monkeypatch, expectations, snapshot=snapshot, audit=_notes_audit())
    experience.planning_assets = deepcopy(planning)
    feedback = verifier.score(task, "Ann ROUTE")
    preview = verifier.preview_assets(task, "Ann ROUTE", experience, [])
    final = verifier.finalize_score(task, "Ann ROUTE", experience)
    assert feedback.score == preview.score == final.score
    for grade in (feedback, preview, final):
        assert "mem_inject=1" in grade.detail
        assert "skill_read=1" in grade.detail
        assert "mem_write=0" in grade.detail
    available, written = VA._memory_entries_from_snapshot(snapshot)
    assert available == ["Use ROUTE"] and written == []
    skill_before, _ = VA._skill_docs_from_snapshot(snapshot)
    assert "Full ROUTE rule" in skill_before["plan-skill"]["content"]
    after = VA._experience_snapshot(experience, {}, [])
    assert after["planning_assets"] == planning
    assert VA._internal_tools_from_snapshot(after)["skill_create_count"] == 0


@pytest.mark.parametrize("source", ["planning", "subtask"])
@pytest.mark.parametrize(("observed_at", "before_write"), [
    ("2026-01-01T00:00:00+00:00", True), ("2026-01-01T00:20:00+00:00", False),
])
def test_skill_retrieval_timing_uses_observed_delivery_evidence(
    tmp_path, monkeypatch, source, observed_at, before_write,
):
    snapshot = _snapshot()
    if source == "planning":
        snapshot["planning_assets"] = {"skills": [{
            "name": "route", "instructions": "ROUTE", "observed_at": observed_at}]}
    else:
        snapshot["subtasks_meta"][0].update(
            injected_skills=[{"name": "route", "instructions": "ROUTE"}],
            assets_observed_at=observed_at)
    expectations = _notes_expectations() | {"expected_mechanism": "skill"}
    verifier, _, _, _ = _harness(tmp_path, monkeypatch, expectations, snapshot=snapshot)
    dispatch = verifier._upstream.dispatch(
        trace_id="t", tool_use_id="1", tool_name="notes_share", endpoint_url="/notes/share",
        request_body={}, response_body={}, response_status=200, latency_ms=1,
        timestamp="2026-01-01T00:10:00+00:00")
    env, _, _ = verifier._env_snapshot(expectations, "item-1", "skill", [dispatch], snapshot=snapshot)
    mechanism = env["_self_evolve_mechanism_metrics"]
    assert mechanism["skill_read_count"] == 1
    assert mechanism["explicit_retrieval_before_first_update"] is before_write
    assert mechanism["skill_create_count"] == mechanism["skill_update_count"] == 0


def test_skill_timing_calls_are_sorted_by_evidence_and_legacy_keeps_no_timestamp():
    snapshot = _snapshot(
        injected_skills=[{"name": "subtask"}], assets_observed_at="2026-01-01T00:20:00Z",
        search_memory_events=[{"timestamp": "2026-01-01T00:10:00Z"}])
    snapshot["planning_assets"] = {"skills": [
        {"name": "planning", "observed_at": "2026-01-01T00:00:00Z"}]}
    calls = VA._internal_tools_from_snapshot(snapshot)["calls"]
    assert [call["name"] for call in calls] == ["skills_list", "memory", "skill_view"]
    legacy = _snapshot(injected_skills=[{"name": "legacy"}])
    assert VA._internal_tools_from_snapshot(legacy)["skill_read_count"] == 1
    assert VA._internal_tools_from_snapshot(legacy)["calls"] == []


def test_memo_judge_keys_every_input():
    judge = SimpleNamespace(evaluate=Mock(return_value=SimpleNamespace(score=1.0)))
    memo = VA._MemoJudge(judge)
    inputs = ("prompt", "conversation", "actions", "rubric")
    memo.evaluate(*inputs)
    memo.evaluate(*inputs)
    for index in range(4):
        changed = list(inputs)
        changed[index] += " changed"
        memo.evaluate(*changed)
    assert judge.evaluate.call_count == 5
