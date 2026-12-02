"""The objective verifier signal: frozen gating, missing-vs-zero, the ablation.

Every test here defends a decision that a plausible "simplification" would undo,
so each states the consequence it prevents:

- FROZEN GATING. SkillsBench's grader is held out (no task Dockerfile copies
  ``verifier/``; 30 of 87 verifiers hardcode expected values), so putting its score
  in the loop on a frozen run is optimizing against the answer key while the Judge
  is already denied ground_truth. The gate lives in the core so a patch cannot
  bypass it.
- MISSING IS NOT ZERO. "No verifier / scorer crashed / container absent" must be a
  distinct state from "scored 0". Coercing them would train the asset loop to
  punish the ~33% of episodes that failed for infrastructure reasons.
- THE ABLATION. One switch restores a trajectory-only Judge, so a baseline arm can
  be given the identical signal by configuration alone.
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ouroboros.core.config import VerifierConfig, get_settings  # noqa: E402
from ouroboros.core.verifier import (  # noqa: E402
    VerifierPolicy,
    VerifierScore,
    VerifierStatus,
    render_for_judge,
    score_task,
)


class _StubVerifier:
    """A scorer whose behavior each test dictates."""

    verifier_id = "stub"

    def __init__(self, result=None, raises=None, sleep=0.0):
        self._result = result
        self._raises = raises
        self._sleep = sleep
        self.calls = 0

    def score(self, task, final_answer):
        self.calls += 1
        if self._sleep:
            import time

            time.sleep(self._sleep)
        if self._raises is not None:
            raise self._raises
        return self._result


def _policy(**kw):
    defaults = dict(enabled=True, frozen=False, verifier_available=True)
    defaults.update(kw)
    return VerifierPolicy(**defaults)


# ── Frozen gating ────────────────────────────────────────────────────────────
def test_an_evolving_run_puts_the_reward_in_the_loop():
    assert _policy().in_loop


def test_frozen_run_never_receives_the_reward():
    """The score is answer-key-derived; a frozen run is the measurement condition.

    frozen_mode already WITHHOLDS ground_truth from the Judge, so handing it a
    score derived from the grader on the same run would contradict it.
    """
    p = _policy(frozen=True)
    assert not p.in_loop
    assert p.blocked_reason == "frozen-run-excluded"


def test_frozen_gate_can_only_be_lifted_deliberately():
    """The only way to score a frozen run is the explicit opt-in."""
    assert not _policy(frozen=True, allow_on_frozen=False).in_loop
    assert _policy(frozen=True, allow_on_frozen=True).in_loop


def test_shipped_default_config_is_off_and_off_frozen():
    """The defaults must be safe without anyone reading this file."""
    cfg = VerifierConfig()
    assert cfg.enabled is False, "the reward must be opt-in"
    assert cfg.allow_on_frozen is False, "must not score on a frozen run"


def test_live_default_yaml_keeps_the_reward_off_and_off_frozen():
    cfg = get_settings().verifier
    assert cfg.enabled is False
    assert cfg.allow_on_frozen is False


# ── The ablation switch ──────────────────────────────────────────────────────
def test_disabling_is_one_switch():
    p = _policy(enabled=False)
    assert not p.in_loop
    assert p.blocked_reason == "disabled-by-config"


def test_no_registered_verifier_reports_itself_rather_than_scoring_zero():
    """A dataset with no scorer leaves the Judge trajectory-only, not punished."""
    p = _policy(verifier_available=False)
    assert not p.in_loop
    assert p.blocked_reason == "no-verifier-registered"


def test_blocked_policy_short_circuits_before_the_scorer_runs():
    """Cost matters: a blocked run must not pay for a container clone."""
    stub = _StubVerifier(result=VerifierScore(status=VerifierStatus.SCORED, score=1.0))
    out = asyncio.run(score_task(stub, object(), None, policy=_policy(frozen=True)))
    assert stub.calls == 0
    assert out.status is VerifierStatus.DISABLED


def test_disabled_score_renders_nothing_for_the_judge():
    """The ablation prompt must be byte-identical to the pre-change one."""
    assert render_for_judge(VerifierScore.disabled("disabled-by-config")) == ""
    assert render_for_judge(None) == ""


# ── Missing is not zero ──────────────────────────────────────────────────────
def test_unjudgeable_carries_no_score():
    s = VerifierScore.unjudgeable("no-verifier-dir")
    assert s.score is None and not s.has_score
    assert s.normalized is None


def test_scorer_exception_becomes_error_not_zero():
    stub = _StubVerifier(raises=RuntimeError("boom"))
    out = asyncio.run(score_task(stub, object(), None, policy=_policy()))
    assert out.status is VerifierStatus.ERROR
    assert out.score is None, "a crashed scorer must NEVER read as 0"
    assert "RuntimeError" in out.reason


def test_scorer_timeout_becomes_error_not_zero():
    stub = _StubVerifier(result=None, sleep=0.5)
    out = asyncio.run(
        score_task(stub, object(), None, policy=_policy(), timeout_sec=0.05)
    )
    assert out.status is VerifierStatus.ERROR
    assert out.score is None


def test_bad_return_type_becomes_error_not_zero():
    stub = _StubVerifier(result="1.0")  # a string, not a VerifierScore
    out = asyncio.run(score_task(stub, object(), None, policy=_policy()))
    assert out.status is VerifierStatus.ERROR
    assert out.score is None


def test_a_real_zero_is_preserved_as_a_real_zero():
    """The counterpart: an actual 0 must not be softened into "missing"."""
    stub = _StubVerifier(
        result=VerifierScore(status=VerifierStatus.SCORED, score=0.0)
    )
    out = asyncio.run(score_task(stub, object(), None, policy=_policy()))
    assert out.status is VerifierStatus.SCORED
    assert out.score == 0.0 and out.has_score
    assert out.normalized == 0.0


def test_unscored_statuses_tell_the_judge_not_to_read_absence_as_a_low_score():
    for score in (
        VerifierScore.unjudgeable("no-verifier-dir"),
        VerifierScore.errored("timeout>5s"),
    ):
        text = render_for_judge(score)
        assert "NO SCORE AVAILABLE" in text
        assert "do NOT" in text or "not treat" in text.lower()


def test_error_rendering_absolves_the_assets():
    """A harness fault must not become evidence against a memory or tool."""
    text = render_for_judge(VerifierScore.errored("timeout>900s"))
    assert "harness" in text.lower()
    assert "assets in play" in text or "do NOT penalize" in text


def test_unjudgeable_rendering_blames_the_item_not_the_agent():
    text = render_for_judge(VerifierScore.unjudgeable("no-verifier-dir"))
    assert "property of the ITEM" in text


# ── Score rendering / authority ──────────────────────────────────────────────
def test_scored_rendering_states_the_score_outranks_the_transcript():
    s = VerifierScore(status=VerifierStatus.SCORED, score=0.0, max_score=1.0,
                      checks_passed=2, checks_total=9)
    text = render_for_judge(s)
    assert "AUTHORITATIVE" in text
    assert "2/9" in text
    assert "0" in text


def test_failed_check_names_are_stripped_unless_opted_in():
    """A name like `test_default_font_size` narrows the answer space by itself."""
    stub = _StubVerifier(result=VerifierScore(
        status=VerifierStatus.SCORED, score=0.0,
        failed_checks=("test_expected_total_is_42",),
    ))
    off = asyncio.run(score_task(stub, object(), None, policy=_policy()))
    assert off.failed_checks == ()
    assert "test_expected_total_is_42" not in render_for_judge(off)

    on = asyncio.run(score_task(
        stub, object(), None, policy=_policy(), expose_failed_check_names=True
    ))
    assert on.failed_checks == ("test_expected_total_is_42",)


def test_normalized_is_clamped():
    assert VerifierScore(status=VerifierStatus.SCORED, score=7.0,
                         max_score=1.0).normalized == 1.0
    assert VerifierScore(status=VerifierStatus.SCORED, score=-3.0,
                         max_score=1.0).normalized == 0.0


# ── Provenance ───────────────────────────────────────────────────────────────
def test_provenance_answers_the_required_question():
    """"Was the reward in the loop for this item?" """
    prov = _policy().as_provenance()
    assert prov["verifier_reward_in_loop"] is True
    assert prov["verifier_reward_blocked_reason"] == ""


def test_provenance_records_why_a_blocked_run_was_blocked():
    prov = _policy(frozen=True).as_provenance()
    assert prov["verifier_reward_in_loop"] is False
    assert prov["verifier_reward_blocked_reason"] == "frozen-run-excluded"
    assert prov["verifier_on_frozen_allowed"] is False


def test_score_record_keeps_status_next_to_the_number():
    """A bare number on disk cannot distinguish 0 from "unscored"."""
    rec = VerifierScore.errored("timeout>900s", verifier_id="skillsbench").as_record()
    assert rec["status"] == "error"
    assert rec["score"] is None
    rec2 = VerifierScore(status=VerifierStatus.SCORED, score=0.0).as_record()
    assert rec2["status"] == "scored" and rec2["score"] == 0.0


def test_policy_resolve_reads_config_and_run_state():
    cfg = VerifierConfig(enabled=True, allow_on_frozen=False)
    stub = _StubVerifier()
    p = VerifierPolicy.resolve(cfg, frozen=False, verifier=stub)
    assert p.in_loop and p.verifier_id == "stub"
    blocked = VerifierPolicy.resolve(cfg, frozen=True, verifier=stub)
    assert not blocked.in_loop


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
