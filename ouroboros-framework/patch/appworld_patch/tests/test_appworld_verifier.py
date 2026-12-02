"""Tests for the AppWorld objective verifier.

Two things are pinned here, and they fail in opposite directions:

1. MISSING IS NOT ZERO. Every non-scored outcome must be UNJUDGEABLE or ERROR.
   A 0 would teach the evolution loop that a server outage is the agent's failure,
   and asset curation would retire whatever tools happened to be in play.

2. THE ANSWER KEY DOES NOT CROSS. ``/evaluate`` returns each test's
   ``requirement`` (a sentence describing the required end state) and ``trace``
   (the failing assertion). Verified against a live server. Together they are a
   walkthrough of the solution, so they must not reach the Judge.

Also pinned: the verifier does NOT close the world or drop the lease. A replan
retry is a NEW Worker over the SAME task, so it must reach the same environment —
tearing it down here would destroy the retry's progress between its attempts. The
lease is given back later, at the task boundary (the seed tool's
``cleanup_workspace``).
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_FW = Path(__file__).resolve().parents[3]
if str(_FW) not in sys.path:
    sys.path.insert(0, str(_FW))

from ouroboros.core.schemas import Task  # noqa: E402
from ouroboros.core.verifier import VerifierStatus, score_task  # noqa: E402

_PATCH_DIR = _FW / "patch" / "appworld_patch"

#: A realistic /evaluate reply, shaped exactly as the live server returns it.
_EVAL_REPLY = {
    "success": False,
    "difficulty": 2,
    "num_tests": 5,
    "passes": [
        {"requirement": "SECRET: the playlist must contain exactly 3 songs",
         "trace": "", "label": "test_song_count"},
    ],
    "failures": [
        {"requirement": "SECRET: the venmo friend list must equal the phone list",
         "trace": "assert set(a) == set(b)  # SECRET-TRACE",
         "label": "test_friends_match"},
        {"requirement": "SECRET: no other friendships were changed",
         "trace": "assert unchanged  # SECRET-TRACE-2",
         "label": "test_no_collateral"},
    ],
}


class _FakeReply:
    def __init__(self, ok=True, output=None, error=""):
        self.ok = ok
        self.output = output
        self.error = error


def _task(item_id="aaa111_1", run_id="r1") -> Task:
    return Task(query="do it", context={"item_id": item_id, "run_id": run_id})


@pytest.fixture()
def verifier(tmp_path, monkeypatch):
    """A verifier whose pool and HTTP client are both under test control."""
    monkeypatch.setenv("OURO_APPWORLD_SLOT_DIR", str(tmp_path / "slots"))
    monkeypatch.setenv("OURO_APPWORLD_PORTS", "19201 19202")
    from patch.appworld_patch.verifier_adapter import AppWorldVerifier

    return AppWorldVerifier()


def _stub(verifier, *, save_ok=True, eval_ok=True, output=None, calls=None):
    """Replace the verifier's client, recording the call order."""
    recorded = calls if calls is not None else []

    class _Client:
        summarize_evaluation = staticmethod(
            verifier._client.summarize_evaluation
        )

        @staticmethod
        def save(url, task_id):
            recorded.append(("save", task_id))
            return _FakeReply(ok=save_ok, error="" if save_ok else "disk full")

        @staticmethod
        def evaluate(url, task_id, run_id, from_disk=True, timeout=None):
            recorded.append(("evaluate", task_id, from_disk))
            return _FakeReply(
                ok=eval_ok,
                output=_EVAL_REPLY if output is None else output,
                error="" if eval_ok else "connection refused",
            )

        @staticmethod
        def close(url, task_id):
            recorded.append(("close", task_id))
            return _FakeReply(ok=True)

    verifier._client = _Client()
    return recorded


def _lease(verifier, item_id="aaa111_1", run_id="r1"):
    return verifier._pool.acquire(item_id, run_id)


# --------------------------------------------------------------------------
# Scoring
# --------------------------------------------------------------------------
def test_the_score_is_all_or_nothing_like_tgc(verifier):
    """TGC is per-task pass/fail, so partial credit here would match no number.

    3 of 5 tests passing is still a 0 upstream. Reporting 0.6 would produce a
    figure that cannot be compared to the leaderboard and would teach the Judge
    that a half-done task is a partial success.
    """
    _lease(verifier)
    _stub(verifier)

    score = verifier.score(_task(), "irrelevant prose")

    assert score.status is VerifierStatus.SCORED
    assert score.score == 0.0
    assert score.max_score == 1.0
    assert score.checks_passed == 1
    assert score.checks_total == 5


def test_a_fully_passing_task_scores_one(verifier):
    _lease(verifier)
    _stub(verifier, output={
        "success": True, "difficulty": 1, "num_tests": 2,
        "passes": [
            {"requirement": "r1", "trace": "", "label": "t1"},
            {"requirement": "r2", "trace": "", "label": "t2"},
        ],
        "failures": [],
    })

    score = verifier.score(_task(), None)

    assert score.status is VerifierStatus.SCORED
    assert score.score == 1.0
    assert score.checks_passed == 2 and score.checks_total == 2
    assert score.failed_checks == ()


def test_the_saved_state_is_persisted_before_grading(verifier):
    """close() does not save (read off upstream), and grading reads saved state.

    Skipping the save grades an empty diff, i.e. reports a solved task as a zero —
    the single most damaging failure mode this adapter can have.
    """
    _lease(verifier)
    calls = _stub(verifier)

    verifier.score(_task(), None)

    assert calls[0][0] == "save"
    assert calls[1][0] == "evaluate"


def test_live_evaluation_is_tried_first(verifier):
    """The open world's databases are in memory and cannot be stale.

    Both paths agree when both work (measured), so this is about robustness: the
    saved-state path depends on the save having landed and on nothing having
    disturbed the recorded state since.
    """
    _lease(verifier)
    calls = _stub(verifier)

    verifier.score(_task(), None)

    evaluates = [c for c in calls if c[0] == "evaluate"]
    assert len(evaluates) == 1
    assert evaluates[0][2] is False, "live evaluation should be attempted first"


def test_a_failed_live_evaluation_falls_back_to_the_saved_state(verifier):
    """Covers a server that was restarted mid-run: the state is still on disk."""
    _lease(verifier)
    attempts: list[tuple] = []

    class _Client:
        summarize_evaluation = staticmethod(verifier._client.summarize_evaluation)

        @staticmethod
        def save(url, task_id):
            return _FakeReply(ok=True)

        @staticmethod
        def evaluate(url, task_id, run_id, from_disk=True, timeout=None):
            attempts.append(from_disk)
            if not from_disk:
                return _FakeReply(ok=False, error="world not held")
            return _FakeReply(ok=True, output=_EVAL_REPLY)

    verifier._client = _Client()

    score = verifier.score(_task(), None)

    assert attempts == [False, True]
    assert score.status is VerifierStatus.SCORED


# --------------------------------------------------------------------------
# The answer key must not cross
# --------------------------------------------------------------------------
def test_requirements_and_traces_never_reach_the_judge(verifier):
    """THE leakage test. requirement + trace together describe the solution.

    Asserted on the whole rendered record, not on individual fields, so a future
    change that stuffs them into `detail` or `reason` still fails here.
    """
    _lease(verifier)
    _stub(verifier)

    score = verifier.score(_task(), None)
    blob = repr(score.as_record())

    for secret in ("SECRET:", "SECRET-TRACE", "SECRET-TRACE-2",
                   "requirement", "trace"):
        assert secret not in blob, f"answer key leaked via the score: {secret}"


def test_failed_check_names_are_stripped_by_the_core(verifier):
    """Labels are collected but withheld unless the dataset opts in.

    A name like ``test_no_collateral`` narrows the answer space by itself, and this
    patch leaves ``expose_failed_check_names`` off. The stripping is the CORE's
    job, so a future adapter cannot leak them by forgetting a flag — that is what
    this asserts.
    """
    import asyncio

    _lease(verifier)
    _stub(verifier)

    raw = verifier.score(_task(), None)
    assert raw.failed_checks == ("test_friends_match", "test_no_collateral")

    through_core = asyncio.run(
        score_task(verifier, _task(), None, expose_failed_check_names=False)
    )
    assert through_core.failed_checks == ()
    assert through_core.status is VerifierStatus.SCORED


# --------------------------------------------------------------------------
# Missing is not zero
# --------------------------------------------------------------------------
def test_a_task_that_never_got_an_environment_is_an_error(verifier):
    """No lease means no world was ever built, so there is nothing to grade.

    Scoring it 0 would blame the agent for an outage and retire the assets that
    happened to be in play when the pool went down. ERROR rather than UNJUDGEABLE
    because UNJUDGEABLE renders to the Judge as "this item has no verifier", which
    is false here and hands it a trajectory from a task that never ran as the sole
    evidence to bank assets on.
    """
    _stub(verifier)  # no lease acquired

    score = verifier.score(_task(), None)

    assert score.status is VerifierStatus.ERROR
    assert score.score is None
    assert score.reason == "no-environment-lease"


def test_a_task_with_no_item_id_is_unjudgeable(verifier):
    _stub(verifier)

    score = verifier.score(Task(query="x", context={}), None)

    assert score.status is VerifierStatus.UNJUDGEABLE
    assert score.score is None


def test_a_failed_save_is_an_error_not_a_zero(verifier):
    """Without the save the evaluator reads an empty diff, which LOOKS like a 0.

    Refusing to report a number is the only honest option: a 0 here is
    indistinguishable from a genuinely unsolved task.
    """
    _lease(verifier)
    _stub(verifier, save_ok=False)

    score = verifier.score(_task(), None)

    assert score.status is VerifierStatus.ERROR
    assert score.score is None
    assert "save-failed" in score.reason


def test_an_unreachable_server_is_an_error_not_a_zero(verifier):
    _lease(verifier)
    _stub(verifier, eval_ok=False)

    score = verifier.score(_task(), None)

    assert score.status is VerifierStatus.ERROR
    assert score.score is None
    assert "evaluate-failed" in score.reason


def test_an_unparseable_reply_is_an_error(verifier):
    _lease(verifier)
    _stub(verifier, output="not a dict")

    score = verifier.score(_task(), None)

    assert score.status is VerifierStatus.ERROR
    assert score.score is None


def test_an_item_with_no_tests_is_unjudgeable(verifier):
    """A data problem, not an agent one. Upstream ships tests for every task."""
    _lease(verifier)
    _stub(verifier, output={
        "success": False, "difficulty": 1, "num_tests": 0,
        "passes": [], "failures": [],
    })

    score = verifier.score(_task(), None)

    assert score.status is VerifierStatus.UNJUDGEABLE
    assert score.reason == "no-tests-for-item"


def test_a_raising_scorer_becomes_an_error_not_a_crash(verifier):
    """The grader itself breaking is a harness fault the core must absorb.

    Upstream's evaluation.py can raise IndexError when the supervisor task table
    reads empty (an `if not active_tasks:` branch that does not return). It is not
    reachable from a normal episode, but if it ever is, it must arrive as ERROR.
    """
    import asyncio

    _lease(verifier)

    class _Boom:
        summarize_evaluation = staticmethod(verifier._client.summarize_evaluation)

        @staticmethod
        def save(url, task_id):
            return _FakeReply(ok=True)

        @staticmethod
        def evaluate(*_a, **_k):
            raise IndexError("list index out of range")

    verifier._client = _Boom()

    score = asyncio.run(score_task(verifier, _task(), None))

    assert score.status is VerifierStatus.ERROR
    assert score.score is None
    assert "IndexError" in score.reason


# --------------------------------------------------------------------------
# The replan contract
# --------------------------------------------------------------------------
def test_scoring_leaves_the_world_and_the_lease_alone(verifier):
    """A replan is a NEW Worker over the SAME task, so it needs the SAME world.

    Scoring runs once per attempt, before the Judge. Closing the world or dropping
    the lease here would destroy the retry's environment between its attempts —
    and the retry would look like an agent that suddenly stopped making progress.
    """
    _lease(verifier)
    calls = _stub(verifier)

    verifier.score(_task(), None)

    assert not any(c[0] == "close" for c in calls), "the world must survive scoring"
    assert verifier._pool.find_lease("aaa111_1", "r1") is not None


def test_the_same_task_can_be_scored_twice(verifier):
    """Which is exactly what a replan chain does. Verified against a live server."""
    _lease(verifier)
    _stub(verifier)

    first = verifier.score(_task(), None)
    second = verifier.score(_task(), None)

    assert first.status is VerifierStatus.SCORED
    assert second.status is VerifierStatus.SCORED
    assert first.score == second.score


def test_the_verifier_id_is_stable():
    """Recorded in every trajectory, so a rename would orphan past artifacts."""
    from patch.appworld_patch.verifier_adapter import AppWorldVerifier

    assert AppWorldVerifier.verifier_id == "appworld"
