"""Objective task score as an input to the Judge — the loop's external anchor.

WHY THIS EXISTS
---------------
The Judge's asset rulings (amend / contribution / retire, and the task grade that
drives the memory distill) were computed from ONE source: the agent's own
trajectory. Self-evolution graded by self-report has no external anchor, so an
error confirms itself — a wrong lesson gets written, recalled, and then cited as
evidence that it was right. This module supplies the anchor: the benchmark's own
deterministic scorer is run on the episode and the resulting SCALAR is handed to
the Judge.

WHAT IS AND IS NOT PASSED
-------------------------
Only the score (plus non-revealing metadata: how many checks passed, how long it
took, which scorer ran). The expected OUTPUT is never read, never rendered, and
never reaches the agent or the Judge. `failed_checks` carries check NAMES only,
and even that is opt-in per dataset (`expose_failed_check_names`) because a name
like ``test_default_font_size`` narrows the answer space on its own.

MISSING IS NOT ZERO
-------------------
:class:`VerifierStatus` distinguishes four outcomes, and only ``SCORED`` carries a
number:

- ``SCORED``        a real score was produced.
- ``UNJUDGEABLE``   this item HAS no verifier (see the paper's "unjudgeable
                    items"): there is nothing to score, which is a property of
                    the item, not a failure of the agent.
- ``ERROR``         the scorer ran and broke (crash / timeout / no reward file).
                    Harness fault.
- ``DISABLED``      the reward is not in the loop for this run, by policy
                    (ablation, or a split the policy excludes).

Coercing any of the last three to 0.0 would teach the loop that a harness
failure is the agent's failure, and asset curation would then retire whatever
happened to be in play. `score` is therefore ``None`` unless the status is
``SCORED``, and every consumer must branch on the status.

NEVER ON A FROZEN RUN
---------------------
For SkillsBench the grader is HELD OUT by explicit upstream design: 0 of 87
``environment/Dockerfile`` files copy ``verifier/`` or ``oracle/`` into the build
context, ``CONTRIBUTING.md`` calls ``oracle/solve.sh`` the "held-out reference
solution", and 30 of the 87 verifiers hardcode their expected values. The verifier
directory is therefore effectively the answer key, and the scalar it produces is
derived from it.

That makes the evolving/frozen line a correctness boundary, not a bookkeeping
preference:

- On an EVOLVING run, running the grader and feeding back the scalar is ordinary
  learning.
- On a FROZEN run (``--frozen``, the read-only measurement condition) it would be
  optimizing against the answer key. Not a variant to be reported alongside the
  main number — indefensible.

So ``allow_on_frozen`` defaults to False. This lines up with what ``frozen_mode``
already does in ``scripts/run_eval.py``: it WITHHOLDS ground_truth from the Judge,
so handing the Judge a score derived from the answer key on the same run would
contradict the mechanism sitting next to it.

:class:`VerifierPolicy` resolves the decision once and
:meth:`VerifierPolicy.as_provenance` renders it into the ``run_meta`` dict already
stamped on every trajectory and metrics row, so a reader of the artifacts can
always answer "was the reward in the loop for this item".

BASELINE PARITY
---------------
Nothing here knows which agent configuration it is serving. The scorer is
supplied by the active dataset patch and gated purely by config, so a baseline or
ablation arm receives exactly the same signal by flipping the same switches.
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass
from enum import Enum
from typing import Any, Optional, Protocol, runtime_checkable

logger = logging.getLogger(__name__)


class VerifierStatus(str, Enum):
    """Why a score is or is not present. See the module docstring."""

    SCORED = "scored"
    UNJUDGEABLE = "unjudgeable"
    ERROR = "error"
    DISABLED = "disabled"


@dataclass(frozen=True)
class VerifierScore:
    """One episode's objective score, or an explicit reason there is none.

    ``score`` is populated ONLY when ``status is SCORED``. Every other status
    leaves it None on purpose — see the module docstring on missing-vs-zero.

    ``max_score`` is the scale the score is expressed on (1.0 for the usual
    pass/fail-or-fraction verifier), so a consumer can normalize without knowing
    the dataset.
    """

    status: VerifierStatus
    score: Optional[float] = None
    max_score: float = 1.0
    #: Which scorer produced this, for the artifact record (e.g. "skillsbench").
    verifier_id: str = ""
    #: Short machine-readable reason, meaningful for UNJUDGEABLE / ERROR / DISABLED.
    reason: str = ""
    #: Non-revealing diagnostic from the scorer (exit codes, pass counts, flags).
    #: Must never contain an expected value.
    detail: str = ""
    #: (passed, total) check counts when the scorer reports them; None otherwise.
    checks_passed: Optional[int] = None
    checks_total: Optional[int] = None
    #: Names ONLY of checks that failed, as shown to the AGENT/Judge. Empty
    #: unless the dataset opted in (``expose_failed_check_names``).
    failed_checks: tuple[str, ...] = ()
    #: The same names, kept for the RECORD regardless of that flag.
    #:
    #: Split from ``failed_checks`` because the flag answers "may the agent see
    #: this?", not "may we write it down?". Conflating them meant a 0 with
    #: "checks passed: 14/15" named no cause anywhere, so every offline diagnosis
    #: of a near-miss was a guess ("likely a float-formatting issue") and
    #: identifying one real assertion cost a manual re-grade of the item.
    #:
    #: Never rendered by :func:`render_for_judge` and never returned to a tool, so
    #: it cannot reach the loop; it exists so a trajectory can be read afterwards.
    recorded_failed_checks: tuple[str, ...] = ()
    elapsed_s: float = 0.0

    @property
    def has_score(self) -> bool:
        return self.status is VerifierStatus.SCORED and self.score is not None

    @property
    def normalized(self) -> Optional[float]:
        """``score / max_score`` clamped to [0, 1], or None when unscored."""
        if not self.has_score or self.max_score <= 0:
            return None
        return max(0.0, min(1.0, float(self.score) / float(self.max_score)))

    @classmethod
    def disabled(cls, reason: str) -> "VerifierScore":
        return cls(status=VerifierStatus.DISABLED, reason=reason)

    @classmethod
    def unjudgeable(cls, reason: str, verifier_id: str = "") -> "VerifierScore":
        return cls(
            status=VerifierStatus.UNJUDGEABLE, reason=reason, verifier_id=verifier_id
        )

    @classmethod
    def errored(
        cls, reason: str, verifier_id: str = "", elapsed_s: float = 0.0
    ) -> "VerifierScore":
        return cls(
            status=VerifierStatus.ERROR, reason=reason,
            verifier_id=verifier_id, elapsed_s=elapsed_s,
        )

    def as_record(self) -> dict[str, Any]:
        """Flat dict for the trajectory / metrics row. JSON-safe."""
        return {
            "status": self.status.value,
            "score": self.score,
            "max_score": self.max_score,
            "normalized": self.normalized,
            "verifier_id": self.verifier_id,
            "reason": self.reason,
            "detail": self.detail,
            "checks_passed": self.checks_passed,
            "checks_total": self.checks_total,
            "failed_checks": list(self.failed_checks),
            # Always recorded; see `recorded_failed_checks`. Falls back to the
            # exposed tuple so a scorer that only sets the latter still lands in
            # the artifact.
            "recorded_failed_checks": list(
                self.recorded_failed_checks or self.failed_checks
            ),
            "elapsed_s": round(self.elapsed_s, 3),
        }


@runtime_checkable
class TaskVerifier(Protocol):
    """What a dataset patch must supply to put a real score in the loop.

    One method, given the finished task. It runs the DATASET'S OWN scorer — not a
    reimplementation — and returns a :class:`VerifierScore`. It may block (the
    caller runs it off the event loop under a timeout), and it must not raise:
    :func:`score_task` converts an escape into ``ERROR`` rather than letting a
    scorer fault kill the task, but a scorer that classifies its own failures
    reports far better reasons than the generic wrapper can.
    """

    #: Stable identifier recorded in the artifacts.
    verifier_id: str

    def score(self, task: Any, final_answer: Optional[str]) -> VerifierScore:
        ...


@dataclass(frozen=True)
class VerifierPolicy:
    """The resolved answer to "is the reward in the loop for THIS run?".

    Built once per run from config + the run's frozen state, then carried into
    every trajectory and metrics row. Keeping the decision in one immutable
    object is what makes the artifacts answerable after the fact: there is no
    second place where a run could quietly behave differently from what it
    recorded.
    """

    #: Master switch (``verifier.enabled``). False => the ablation.
    enabled: bool
    #: Whether this run is FROZEN/READ-ONLY (measurement conditions).
    frozen: bool
    #: Whether a frozen run may still receive the reward. False by design: the
    #: score is derived from a HELD-OUT grader (see the module docstring), so on a
    #: frozen/test run it would be optimizing against held-out labels. Turning
    #: this on does not produce a reportable variant — it produces a number that
    #: cannot be compared to a leaderboard row.
    allow_on_frozen: bool = False
    #: True when a scorer is actually registered by the active dataset.
    verifier_available: bool = False
    verifier_id: str = ""

    @property
    def in_loop(self) -> bool:
        """Whether a score will be computed and shown to the Judge this run."""
        return not self.blocked_reason

    @property
    def blocked_reason(self) -> str:
        """Why the reward is NOT in the loop; "" when it is."""
        if not self.enabled:
            return "disabled-by-config"
        if not self.verifier_available:
            return "no-verifier-registered"
        if self.frozen and not self.allow_on_frozen:
            return "frozen-run-excluded"
        return ""

    def as_provenance(self) -> dict[str, Any]:
        """The provenance leaves to merge into ``run_meta``.

        Deliberately verbose. "Was verifier reward in the loop for this item"
        must be answerable from the artifact alone, without re-deriving it from a
        config file that has since changed.
        """
        return {
            "verifier_reward_in_loop": self.in_loop,
            "verifier_reward_enabled": self.enabled,
            "verifier_reward_blocked_reason": self.blocked_reason,
            "verifier_on_frozen_allowed": self.allow_on_frozen,
            "verifier_id": self.verifier_id,
        }

    @classmethod
    def resolve(
        cls,
        cfg,
        *,
        frozen: bool,
        verifier: Optional[Any] = None,
    ) -> "VerifierPolicy":
        """Build the policy from a ``VerifierConfig`` and the run's state."""
        return cls(
            enabled=bool(getattr(cfg, "enabled", False)),
            frozen=bool(frozen),
            allow_on_frozen=bool(getattr(cfg, "allow_on_frozen", False)),
            verifier_available=verifier is not None,
            verifier_id=str(getattr(verifier, "verifier_id", "") or ""),
        )


async def score_task(
    verifier: Optional[Any],
    task: Any,
    final_answer: Optional[str],
    *,
    policy: Optional[VerifierPolicy] = None,
    timeout_sec: Optional[float] = None,
    expose_failed_check_names: bool = False,
) -> VerifierScore:
    """Run the dataset's scorer for ONE task. Never raises.

    Blocking work goes to a thread (the scorers are subprocess-driven), bounded
    by ``timeout_sec``. Every failure mode lands as an explicit status, so no
    caller has to guess whether a 0 meant "wrong" or "the box fell over":

    - policy says no                -> ``DISABLED`` (with the reason)
    - the item has no verifier       -> ``UNJUDGEABLE``
    - the scorer crashed/timed out   -> ``ERROR``

    ``expose_failed_check_names`` is honored HERE rather than trusted to each
    scorer: stripping the names centrally means a new dataset adapter cannot leak
    them by forgetting the flag.
    """
    if policy is not None and not policy.in_loop:
        return VerifierScore.disabled(policy.blocked_reason)
    if verifier is None:
        return VerifierScore.disabled("no-verifier-registered")

    verifier_id = str(getattr(verifier, "verifier_id", "") or "")
    started = time.monotonic()
    try:
        result = await asyncio.wait_for(
            asyncio.to_thread(verifier.score, task, final_answer),
            timeout=timeout_sec if timeout_sec and timeout_sec > 0 else None,
        )
    except asyncio.CancelledError:
        raise
    except asyncio.TimeoutError:
        elapsed = time.monotonic() - started
        logger.warning(
            f"Verifier '{verifier_id}' timed out after {elapsed:.0f}s "
            f"(limit {timeout_sec}s). Reporting ERROR, NOT a zero score."
        )
        return VerifierScore.errored(
            f"timeout>{timeout_sec}s", verifier_id=verifier_id, elapsed_s=elapsed
        )
    except Exception as e:  # noqa: BLE001 - a scorer fault must not fail the task
        elapsed = time.monotonic() - started
        logger.warning(
            f"Verifier '{verifier_id}' raised {type(e).__name__}: {e}. "
            f"Reporting ERROR, NOT a zero score."
        )
        return VerifierScore.errored(
            f"{type(e).__name__}:{e}", verifier_id=verifier_id, elapsed_s=elapsed
        )

    elapsed = time.monotonic() - started
    if not isinstance(result, VerifierScore):
        logger.warning(
            f"Verifier '{verifier_id}' returned {type(result).__name__}, "
            f"expected VerifierScore. Reporting ERROR."
        )
        return VerifierScore.errored(
            f"bad-return-type:{type(result).__name__}",
            verifier_id=verifier_id, elapsed_s=elapsed,
        )

    # Stamp identity/timing centrally so an adapter cannot forget them, and drop
    # check names unless this dataset explicitly opted in.
    return VerifierScore(
        status=result.status,
        score=result.score if result.status is VerifierStatus.SCORED else None,
        max_score=result.max_score,
        verifier_id=result.verifier_id or verifier_id,
        reason=result.reason,
        detail=result.detail,
        checks_passed=result.checks_passed,
        checks_total=result.checks_total,
        failed_checks=tuple(result.failed_checks) if expose_failed_check_names else (),
        # The flag gates EXPOSURE, not bookkeeping: the names are preserved here
        # whatever it says, so a trajectory always states which assertion failed
        # even on a dataset that (rightly) withholds it from the agent.
        recorded_failed_checks=tuple(
            result.recorded_failed_checks or result.failed_checks
        ),
        elapsed_s=result.elapsed_s or elapsed,
    )


async def preview_task_assets(
    verifier: Optional[Any],
    task: Any,
    final_answer: Optional[str],
    experience: Any,
    candidates: list[dict[str, Any]],
    *,
    approved_ids: Optional[list[str]] = None,
    policy: Optional[VerifierPolicy] = None,
    timeout_sec: Optional[float] = None,
    expose_failed_check_names: bool = False,
) -> Optional[VerifierScore]:
    """Optionally validate proposed assets without reporting them as committed.

    A dataset whose grade depends on learning artifacts can evaluate a proposed
    after-state before publication. This is a preview, never the episode's
    official score. Ordinary verifiers need not implement this capability.
    """
    method = getattr(verifier, "preview_assets", None)
    if not callable(method):
        return None
    return await _score_optional_method(
        verifier, lambda: method(
            task, final_answer, experience, candidates, approved_ids=approved_ids
        ), task, final_answer, policy=policy, timeout_sec=timeout_sec,
        expose_failed_check_names=expose_failed_check_names,
    )


async def finalize_task_score(
    verifier: Optional[Any],
    task: Any,
    final_answer: Optional[str],
    experience: Any,
    *,
    feedback_score: Optional[VerifierScore] = None,
    policy: Optional[VerifierPolicy] = None,
    timeout_sec: Optional[float] = None,
    expose_failed_check_names: bool = False,
) -> Optional[VerifierScore]:
    """Settle an artifact-dependent grade from actual committed asset changes.

    Verifiers without a finalization method reuse the already computed feedback
    score, so an ordinary benchmark is not executed twice.
    """
    method = getattr(verifier, "finalize_score", None)
    if not callable(method):
        return feedback_score
    return await _score_optional_method(
        verifier, lambda: method(task, final_answer, experience), task, final_answer,
        policy=policy, timeout_sec=timeout_sec,
        expose_failed_check_names=expose_failed_check_names,
    )


async def _score_optional_method(
    verifier: Any, call: Any, task: Any, final_answer: Optional[str], **kwargs: Any
) -> VerifierScore:
    """Apply the ordinary timeout, policy, error and disclosure rules to a hook."""
    class BoundVerifier:
        verifier_id = str(getattr(verifier, "verifier_id", "") or "")

        def score(self, _task: Any, _answer: Optional[str]) -> VerifierScore:
            return call()

    return await score_task(BoundVerifier(), task, final_answer, **kwargs)


def render_for_judge(score: Optional[VerifierScore]) -> str:
    """The evidence block the Judge is shown. "" when there is nothing to say.

    Written as an authority statement, not a hint: the whole point is that this
    number outranks the trajectory's own account of itself. The unscored statuses
    render an explicit "no score" so the Judge cannot read silence as a zero
    either — the same failure mode the data model guards against.
    """
    if score is None:
        return ""
    if score.status is VerifierStatus.DISABLED:
        return ""

    lines = ["Objective verifier result (deterministic, computed OUTSIDE the agent):"]
    if score.status is VerifierStatus.SCORED:
        norm = score.normalized
        lines.append(
            f"  - SCORE: {score.score} out of {score.max_score}"
            + (f" (= {norm:.0%})" if norm is not None else "")
        )
        if score.checks_total:
            lines.append(
                f"  - checks passed: {score.checks_passed}/{score.checks_total}"
            )
        if score.failed_checks:
            lines.append(
                "  - failed check names (names only, no expected values): "
                + ", ".join(score.failed_checks)
            )
        lines.append(
            "  This score is AUTHORITATIVE. It was produced by the task's own "
            "scorer against the real graded environment, so it outranks the "
            "trajectory's account of itself: a confident narrative, a tool that "
            "returned success, or a plausible-looking final answer do NOT "
            "override it. A score at the maximum means the task was solved; a "
            "score of 0 means it was not, no matter how sound the reasoning "
            "reads."
        )
    elif score.status is VerifierStatus.UNJUDGEABLE:
        lines.append(
            f"  - NO SCORE AVAILABLE: this item has no verifier ({score.reason}). "
            "This is a property of the ITEM, not a failure of the agent. Judge "
            "from the trajectory as you would with no verifier at all, and do "
            "NOT treat the absence of a score as a low score."
        )
    elif score.status is VerifierStatus.ERROR:
        lines.append(
            f"  - NO SCORE AVAILABLE: the scorer itself failed ({score.reason}). "
            "This is a harness fault and says nothing about the agent's work. "
            "Judge from the trajectory, and do NOT penalize the agent or the "
            "assets in play for it."
        )
    if score.detail:
        lines.append(f"  - scorer diagnostics: {score.detail}")
    return "\n".join(lines)
