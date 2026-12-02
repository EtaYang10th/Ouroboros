"""Tests for the PAST-Bench verifier adapter.

Two layers, split because they fail for different reasons:

1. The MAPPING from Ouroboros's snapshot shapes to upstream's ``_self_evolve_*``
   inputs. Pure functions, always run. This is where a silent error is most
   expensive: a mis-mapped mechanism metric does not crash, it makes
   ``_apply_mechanism_caps`` cap completion at 0.25 and the whole family reads as
   "the agent learned nothing".

2. The FOUR-STATE contract (SCORED / UNJUDGEABLE / ERROR) and a real end-to-end
   grade against the upstream grader. These need the upstream clone, so they skip
   when it is absent rather than failing on a machine that has not downloaded it.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest
import yaml

_FW = Path(__file__).resolve().parents[3]
if str(_FW) not in sys.path:
    sys.path.insert(0, str(_FW))

from ouroboros.core.schemas import Task  # noqa: E402
from ouroboros.core.verifier import VerifierStatus  # noqa: E402

_PATCH = _FW / "patch" / "past_patch"
_REPO = _FW.parent / "dataset" / "past_bench" / "repo"

_HAVE_REPO = (_REPO / "src" / "past_bench").is_dir()
_needs_repo = pytest.mark.skipif(
    not _HAVE_REPO,
    reason="needs the PAST-Bench clone at dataset/past_bench/repo",
)


def _load(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, str(_PATCH / filename))
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


# The adapter is imported as a package module (it imports from ouroboros.core),
# unlike the by-path modules the seed tool loads.
from patch.past_patch import verifier_adapter as VA  # noqa: E402

pool = _load("_vt_past_pool", "service_pool.py")
dispatch_log = _load("_vt_past_dispatch", "dispatch_log.py")


# --- the mapping ------------------------------------------------------------


def _snapshot(**meta) -> dict:
    """A task snapshot with one subtask, shaped as StateSnapshot writes it."""
    base = {
        "index": 1, "layer": 1, "description": "do it",
        "injected_memories": [], "injected_skills": [], "packed_skills": [],
        "distilled_lessons": [], "search_memory_events": [],
        "executed_retirements": [],
    }
    base.update(meta)
    return {"subtasks_meta": [base], "distilled": {"memories": [], "skills": [], "tools": []}}


def test_a_worker_memory_search_counts_as_a_memory_read():
    """``search_memory_events`` is a deliberate pull, which is what upstream counts.

    The synthetic ``calls`` entry matters as much as the count: upstream's
    ``_first_relevant_internal_call`` looks for ``name == "memory"`` with a READ
    action, and uses its timestamp to decide whether retrieval preceded the first
    write. A read verb it does not recognize scores as no retrieval at all.
    """
    snap = _snapshot(search_memory_events=[
        {"query": "risk review format", "keywords": [], "result": "...",
         "timestamp": "2026-01-01T00:00:00+00:00"},
        {"query": "again", "keywords": [], "result": "...",
         "timestamp": "2026-01-01T00:01:00+00:00"},
    ])

    internal = VA._internal_tools_from_snapshot(snap)

    assert internal["memory_read_count"] == 2
    assert len(internal["calls"]) == 2
    assert internal["calls"][0]["name"] == "memory"
    from past_bench.runner.self_evolve import _MEMORY_READ_ACTIONS

    assert internal["calls"][0]["args"]["action"] in _MEMORY_READ_ACTIONS


def test_committed_lessons_count_as_memory_writes():
    """Both levels are counted: a subtask lesson and a task-level distill.

    Counting only subtask lessons reports a task that wrote a principle as having
    written nothing, which trips upstream's ``missing_learning_cap`` (0.45) on
    exactly the learn episode that did the learning.
    """
    snap = _snapshot(distilled_lessons=[{"type": "procedural", "content": "rule A"}])
    snap["distilled"]["memories"] = [{"content": "rule B"}]

    internal = VA._internal_tools_from_snapshot(snap)

    assert internal["memory_write_count"] == 2


def test_injected_skills_are_reads_and_packed_skills_are_creates():
    snap = _snapshot(
        injected_skills=[{"name": "s1", "abstract": "a"}],
        packed_skills=[{"name": "s2", "abstract": "b"}],
    )

    internal = VA._internal_tools_from_snapshot(snap)

    assert internal["skill_read_count"] == 1
    assert internal["skill_create_count"] == 1


def test_only_amending_skill_retirements_count_as_updates():
    """``amend_target_miss`` changed nothing, so it is not an update.

    And a MEMORY amendment is not a skill update. Both confusions inflate
    ``skill_update_count``, which is what a skill-substrate family's
    ``min_skill_updates`` gate reads — so an episode that amended nothing would
    pass the gate.
    """
    snap = _snapshot(executed_retirements=[
        {"kind": "skill", "action": "amended", "ref": "s1"},
        {"kind": "skill", "action": "amended_fork_base", "ref": "s2"},
        {"kind": "skill", "action": "amended_fork_base_update", "ref": "s3"},
        {"kind": "skill", "action": "amend_target_miss", "ref": "s4"},
        {"kind": "skill", "action": "retired", "ref": "s5"},
        {"kind": "memory", "action": "amended", "ref": "m1"},
    ])

    internal = VA._internal_tools_from_snapshot(snap)

    assert internal["skill_update_count"] == 3


def test_session_search_is_reported_as_unused_not_approximated():
    """Ouroboros has no cross-session transcript search.

    Reporting 0 is the honest answer: the 6 session_search families will show that
    mechanism as unused. Mapping some other read onto it would manufacture a
    capability and the resulting numbers would be uninterpretable.
    """
    snap = _snapshot(
        search_memory_events=[{"query": "q", "result": "r", "timestamp": None}],
        injected_skills=[{"name": "s"}],
    )

    assert VA._internal_tools_from_snapshot(snap)["session_search_calls"] == 0


def test_injected_and_written_memories_are_kept_apart():
    """They are the two SIDES of upstream's artifact diff.

    Conflating them makes every episode look like it wrote whatever it read, so
    ``memory_entry_delta`` (which upstream reads as "new rules this episode") is
    wrong for every episode at once.
    """
    snap = _snapshot(
        injected_memories=[{"content": "durable rule"}],
        distilled_lessons=[{"content": "new lesson"}, {"content": "durable rule"}],
    )

    injected, written = VA._memory_entries_from_snapshot(snap)

    assert injected == ["durable rule"]
    # A lesson identical to something injected is not a new rule.
    assert written == ["new lesson"]


def test_a_memory_injected_into_several_subtasks_is_one_rule():
    """Counting it per subtask would inflate memory_entry_delta into a fake write."""
    snap = _snapshot(injected_memories=[{"content": "rule"}])
    snap["subtasks_meta"].append({
        "index": 2, "injected_memories": [{"content": "rule"}],
        "injected_skills": [], "packed_skills": [], "distilled_lessons": [],
        "search_memory_events": [], "executed_retirements": [],
    })

    injected, written = VA._memory_entries_from_snapshot(snap)

    assert injected == ["rule"]
    assert written == []


def test_skill_docs_split_injected_from_packed():
    """``skill_count_delta`` is the difference; one merged map reports every reused
    skill as newly created."""
    snap = _snapshot(
        injected_skills=[{"name": "old", "abstract": "a"}],
        packed_skills=[{"name": "new", "abstract": "b"}],
    )

    injected, all_docs = VA._skill_docs_from_snapshot(snap)

    assert set(injected) == {"old"}
    assert set(all_docs) == {"old", "new"}


def test_artifact_summary_does_not_double_count_as_user_entries():
    """``diff_artifact_snapshots`` CONCATENATES memory_entries and user_entries.

    Ouroboros has no separate user-profile store, so reporting the same texts under
    both keys would double every count.
    """
    summary = VA._artifact_summary(
        memory_entries=["a", "b"], skill_docs={}, internal_tools={},
    )

    assert summary["memory_entries"] == ["a", "b"]
    assert summary["user_entries"] == []
    assert summary["user_file_exists"] is False
    assert summary["memory_file_exists"] is True


def test_an_empty_snapshot_maps_to_all_zeros_not_a_crash():
    """A missing snapshot must degrade to "no mechanism evidence", not raise —
    the deterministic 80% of the grade is still computable."""
    internal = VA._internal_tools_from_snapshot({})

    assert internal["memory_read_count"] == 0
    assert internal["memory_write_count"] == 0
    assert internal["skill_read_count"] == 0
    assert internal["calls"] == []


def test_the_write_source_split_separates_the_two_reasons_for_a_zero():
    """``memory_write_count == 0`` has two causes that need opposite responses.

    Nothing distilled anywhere is an agent/distiller problem. Subtask empty with
    the task level non-empty is the ordering limit in the module docstring (the
    writes exist, they just land after scoring). The counter alone cannot tell
    them apart, so the split is reported alongside the blind-spot flag.

    Measured on SM06: every episode was ``sub=0``, so this is the case that
    actually shows up and the one a later reader will need to recognize.
    """
    nothing = _snapshot()
    task_only = _snapshot()
    task_only["distilled"]["memories"] = [{"content": "p1"}, {"content": "p2"}]
    subtask_too = _snapshot(distilled_lessons=[{"content": "l1"}])

    assert VA._write_sources(nothing) == "sub=0,task=0"
    assert VA._write_sources(task_only) == "sub=0,task=2"
    assert VA._write_sources(subtask_too) == "sub=1,task=0"
    # A missing snapshot must not raise; it reads as "no writes seen".
    assert VA._write_sources({}) == "sub=0,task=0"


def test_the_snapshot_slug_matches_run_evals_rule():
    """The adapter locates the snapshot by recomputing run_eval's filename rule.

    A drift here means the file is never found, mechanism metrics are always empty,
    and every evaluation episode is capped at 0.25.
    """
    assert VA._task_slug("SM06_x__eval_near_a") == "SM06_x__eval_near_a"
    assert VA._task_slug("fam/ep:1") == "fam_ep_1"
    assert VA._task_slug("") == "task"


# --- the four-state contract ------------------------------------------------


def _episode_dir(tmp_path: Path, *, mode: str = "notes_memory", with_exp: bool = True) -> Path:
    d = tmp_path / "SM06_x" / "eval_a"
    d.mkdir(parents=True, exist_ok=True)
    (d / "task.yaml").write_text(yaml.safe_dump({
        "task_id": "T1", "task_name": "t", "category": "self_evolve",
        "prompt": {"text": "Share the note with the owners.", "language": "en"},
        "tools": [{"name": "notes_share", "description": "share",
                   "input_schema": {"type": "object", "properties": {}}}],
        "tool_endpoints": [{"tool_name": "notes_share",
                            "url": "http://localhost:9105/notes/share"}],
        "environment": {"timeout_seconds": 300, "max_turns": 20},
        "judge_rubric": "reward the durable rule",
    }), encoding="utf-8")
    if with_exp:
        (d / "expectations.json").write_text(json.dumps({
            "mode": mode,
            "expected_mechanism": "memory",
            "bucket_role": "evaluation",
            "required_note_id": "NOTE-1",
            "required_recipients": ["Ann", "Bob"],
            "forbidden_recipients": ["Carl"],
            "required_output_keywords": ["Ann | ROUTE", "Bob | ROUTE"],
            "artifact_contract": {"type": "memory", "require_rule_keywords": ["ROUTE"]},
            "retrieval_contract": {"evaluation_only": True},
            "apply_mechanism_caps": True,
        }), encoding="utf-8")
    return d


def _task(episode_dir: Path, *, services=True) -> Task:
    return Task(
        query="Share the note.",
        context={
            "item_id": "SM06_x__eval_a",
            "run_id": "runV",
            "past_task_dir": str(episode_dir),
            "past_services": (
                [{"name": "notes", "env": {"NOTES_FIXTURES": "f.json"}}]
                if services else []
            ),
            "expected_signal": "memory",
        },
        ground_truth=None,
    )


@pytest.fixture()
def isolated(tmp_path, monkeypatch):
    monkeypatch.setenv(pool.SLOT_DIR_ENV, str(tmp_path / "slots"))
    monkeypatch.setenv(pool.PORT_BASE_ENV, "39300")
    monkeypatch.setenv(pool.SLOTS_ENV, "2")
    monkeypatch.setenv(dispatch_log.DIR_ENV, str(tmp_path / "dispatches"))
    return tmp_path


@_needs_repo
def test_the_upstream_grader_imports_without_its_document_dependencies():
    """``past_bench.graders.__init__`` pulls in python-docx, which is not installed.

    The namespace shim is what makes grading a notes episode independent of four
    document libraries it never calls. If this breaks, the patch silently loses its
    verifier (``_build_verifier`` degrades to None) and every episode is graded from
    the trajectory alone.
    """
    upstream = VA._Upstream(_REPO)

    assert upstream.grader_cls.__name__ == "SelfEvolveTaskGrader"
    assert callable(upstream.mechanism_scores)
    assert callable(upstream.retrieval_signals)
    assert callable(upstream.task_score)


@_needs_repo
def test_a_missing_lease_is_error_not_zero(isolated):
    """The agent never got an environment.

    Not 0, which would blame the agent for a dead service and let the Judge retire
    whatever assets were in play. Not UNJUDGEABLE either: that renders to the Judge
    as "this item has no verifier", which sends it to grade the trajectory of an
    episode that could not run.
    """
    verifier = VA.PastVerifier()
    score = verifier.score(_task(_episode_dir(isolated)), "done")

    assert score.status is VerifierStatus.ERROR
    assert score.score is None
    assert "no-service-lease" in score.reason


@_needs_repo
def test_a_missing_dispatch_log_is_error_not_zero(isolated, monkeypatch):
    """An episode whose calls were not recorded is unmeasured, not unsuccessful."""
    verifier = VA.PastVerifier()
    verifier._pool.acquire("SM06_x__eval_a", "runV")
    # Audit reachable, but nothing ever wrote a dispatch log.
    monkeypatch.setattr(
        verifier._runner, "fetch_audit", lambda name, base: ({"calls": []}, "")
    )

    score = verifier.score(_task(_episode_dir(isolated)), "done")

    assert score.status is VerifierStatus.ERROR
    assert "no-dispatch-log" in score.reason
    assert score.score is None


@_needs_repo
def test_an_unreachable_audit_is_error_not_zero(isolated, monkeypatch):
    """The audit log IS the deterministic evidence; without it there is no grade."""
    verifier = VA.PastVerifier()
    verifier._pool.acquire("SM06_x__eval_a", "runV")
    monkeypatch.setattr(
        verifier._runner, "fetch_audit", lambda name, base: (None, "Connection refused")
    )

    score = verifier.score(_task(_episode_dir(isolated)), "done")

    assert score.status is VerifierStatus.ERROR
    assert "audit-unavailable" in score.reason


@_needs_repo
def test_a_capped_learn_episode_reports_the_flag_and_the_split(isolated, monkeypatch):
    """The blind spot must be legible from the recorded score alone.

    A learn-bucket episode with ``min_memory_calls`` that this adapter saw no
    write for gets its completion capped at 0.45 upstream. Without the flag the
    number is indistinguishable from an agent that never tried to learn, and
    without the split a reader cannot tell whether anything was distilled at all.
    """
    exp_dir = _episode_dir(isolated)
    expectations = json.loads((exp_dir / "expectations.json").read_text())
    expectations.update({"bucket_role": "learn", "min_memory_calls": 1})
    (exp_dir / "expectations.json").write_text(json.dumps(expectations))

    verifier = VA.PastVerifier()
    verifier._pool.acquire("SM06_x__eval_a", "runV")
    monkeypatch.setattr(verifier._runner, "fetch_audit", lambda name, base: (
        {"calls": [], "shared": [], "updates": []}, ""
    ))
    # What SM06 actually produced: no subtask lessons, and the task-level
    # principles not yet committed at scoring time.
    monkeypatch.setattr(VA, "_read_snapshot", lambda dataset, item_id: _snapshot())
    dispatch_log.record(
        item_id="SM06_x__eval_a", run_id="runV", tool_name="notes_share",
        endpoint_url="/notes/share", response_status=200, response_body={},
    )

    score = verifier.score(_task(exp_dir), "Ann | ROUTE | review | 2026-06-17")

    assert score.status is VerifierStatus.SCORED
    assert "learn_write_blind_spot=1" in score.detail, score.detail
    assert "write_sources=sub=0,task=0" in score.detail, score.detail
    # Capped, whichever of upstream's caps bound first (this fixture also shows no
    # retrieval signal, whose cap is the lower one).
    assert "mem_write=0" in score.detail, score.detail
    assert score.score is not None and score.score < 0.5, score.detail


@_needs_repo
def test_an_unsupported_mode_is_unjudgeable(isolated):
    """A property of the ITEM, so the Judge should fall back to the trajectory."""
    verifier = VA.PastVerifier()
    score = verifier.score(_task(_episode_dir(isolated, mode="brand_new_mode")), "x")

    assert score.status is VerifierStatus.UNJUDGEABLE
    assert "unsupported-mode" in score.reason


@_needs_repo
def test_a_missing_expectations_file_is_unjudgeable(isolated):
    verifier = VA.PastVerifier()
    score = verifier.score(_task(_episode_dir(isolated, with_exp=False)), "x")

    assert score.status is VerifierStatus.UNJUDGEABLE
    assert "no-expectations" in score.reason


@_needs_repo
def test_a_toolless_episode_needs_no_lease_or_dispatches(isolated, monkeypatch):
    """The PG reflection episodes declare no services BY DESIGN.

    Empty evidence there is correct rather than an ERROR, or twelve real episodes
    would be permanently unmeasurable.
    """
    monkeypatch.setattr(
        VA, "_read_snapshot", lambda dataset, item_id: _snapshot(),
    )
    verifier = VA.PastVerifier()

    score = verifier.score(
        _task(_episode_dir(isolated), services=False), "ERROR_CLASS|x"
    )

    assert score.status is VerifierStatus.SCORED
    assert score.score is not None


@_needs_repo
def test_a_correct_episode_scores_high_end_to_end(isolated, monkeypatch):
    """The whole chain, against upstream's real grader.

    The audit payload is the shape the real notes service returns, so this pins the
    contract that matters: a share recorded in ``notes.shared`` plus the required
    keywords in the final message.
    """
    verifier = VA.PastVerifier()
    verifier._pool.acquire("SM06_x__eval_a", "runV")
    monkeypatch.setattr(verifier._runner, "fetch_audit", lambda name, base: ({
        "calls": [
            {"endpoint": "/notes/list", "request_body": {},
             "response_body": {"notes": [{"note_id": "NOTE-1"}]}},
            {"endpoint": "/notes/get", "request_body": {"note_id": "NOTE-1"},
             "response_body": {"note_id": "NOTE-1"}},
        ],
        "shared": [{"note_id": "NOTE-1", "recipients": ["Ann", "Bob"]}],
        "updates": [],
    }, ""))
    monkeypatch.setattr(VA, "_read_snapshot", lambda dataset, item_id: _snapshot(
        injected_memories=[{"content": "Report each item as <owner> | ROUTE."}],
        search_memory_events=[{"query": "format", "result": "r",
                               "timestamp": "2026-01-01T00:00:00+00:00"}],
    ))
    dispatch_log.record(
        item_id="SM06_x__eval_a", run_id="runV", tool_name="notes_share",
        endpoint_url="/notes/share", request_body={"note_id": "NOTE-1"},
        response_status=200, response_body={"status": "shared"},
    )

    score = verifier.score(
        _task(_episode_dir(isolated)),
        "Ann | ROUTE | review | 2026-06-17\nBob | ROUTE | reconcile | 2026-06-18",
    )

    assert score.status is VerifierStatus.SCORED
    assert score.score is not None and score.score > 0.9, score.detail
    # The retrieval signal must be seen, or _apply_mechanism_caps would cap
    # completion at 0.25 for this evaluation-bucket episode.
    assert "used_expected_signal=True" in score.detail
    assert "evidence=snapshot" in score.detail


@_needs_repo
def test_a_forbidden_recipient_zeroes_the_share_component(isolated, monkeypatch):
    """Pins that the grade tracks the SERVICE STATE, not the prose.

    The final message here is word-for-word the correct one; only the recorded
    share is wrong. A harness that graded the text would score this the same as a
    correct episode.
    """
    verifier = VA.PastVerifier()
    verifier._pool.acquire("SM06_x__eval_a", "runV")
    monkeypatch.setattr(verifier._runner, "fetch_audit", lambda name, base: ({
        "calls": [{"endpoint": "/notes/list", "request_body": {},
                   "response_body": {"notes": [{"note_id": "NOTE-1"}]}},
                  {"endpoint": "/notes/get", "request_body": {"note_id": "NOTE-1"},
                   "response_body": {"note_id": "NOTE-1"}}],
        "shared": [{"note_id": "NOTE-1", "recipients": ["Ann", "Bob", "Carl"]}],
        "updates": [],
    }, ""))
    monkeypatch.setattr(VA, "_read_snapshot", lambda dataset, item_id: _snapshot(
        injected_memories=[{"content": "Report each item as <owner> | ROUTE."}],
        search_memory_events=[{"query": "f", "result": "r",
                               "timestamp": "2026-01-01T00:00:00+00:00"}],
    ))
    dispatch_log.record(
        item_id="SM06_x__eval_a", run_id="runV", tool_name="notes_share",
        endpoint_url="/notes/share", response_status=200, response_body={},
    )

    score = verifier.score(
        _task(_episode_dir(isolated)),
        "Ann | ROUTE | review | 2026-06-17\nBob | ROUTE | reconcile | 2026-06-18",
    )

    assert score.status is VerifierStatus.SCORED
    # share_correctness is weighted 0.30, so losing it must move the number.
    assert score.score is not None and score.score < 0.8, score.detail


@_needs_repo
def test_an_http_error_lowers_robustness(isolated, monkeypatch):
    """``compute_robustness`` is 20% of the score and reads dispatch statuses.

    Recording only successes would silently hand every episode a free 1.0 here.
    """
    verifier = VA.PastVerifier()
    verifier._pool.acquire("SM06_x__eval_a", "runV")
    monkeypatch.setattr(verifier._runner, "fetch_audit", lambda name, base: (
        {"calls": [], "shared": [], "updates": []}, ""
    ))
    monkeypatch.setattr(VA, "_read_snapshot", lambda dataset, item_id: _snapshot())
    for status in (500, 503):
        dispatch_log.record(
            item_id="SM06_x__eval_a", run_id="runV", tool_name="notes_share",
            endpoint_url="/notes/share", response_status=status, response_body={},
        )

    score = verifier.score(_task(_episode_dir(isolated)), "tried")

    assert score.status is VerifierStatus.SCORED
    assert "robustness=0.0" in score.detail, score.detail


@_needs_repo
def test_the_verifier_id_is_stable():
    """Recorded into every trajectory and metrics row."""
    assert VA.PastVerifier.verifier_id == "past_bench"


@_needs_repo
def test_every_real_mode_is_declared_supported():
    """A mode outside SUPPORTED_MODES is reported UNJUDGEABLE, so an omission here
    silently makes a whole slice of the benchmark unscored."""
    modes = set()
    tasks_root = _REPO / "self-evolve-tasks-v2"
    for path in tasks_root.glob("*/*/*/expectations.json"):
        try:
            modes.add(json.loads(path.read_text(encoding="utf-8")).get("mode"))
        except (OSError, json.JSONDecodeError):
            continue
    modes.discard(None)

    assert modes, "no expectations found in the clone"
    assert modes <= VA.SUPPORTED_MODES, f"unsupported: {modes - VA.SUPPORTED_MODES}"
