"""AppWorld's own database-state unit tests, adapted to the core's TaskVerifier.

WHAT THE SCORE IS
-----------------
AppWorld grades by comparing the app databases before and after the episode
against per-task assertions (avg 8, max 22 per task upstream), checking both that
the requested change happened AND that nothing else did. Task Goal Completion —
the benchmark's headline metric — is all-or-nothing per task, so this adapter
reports 1.0 only when every test passes. The passed/total counts ride along as
diagnostics, but they are NOT the score: a partial credit number here would not
correspond to any published figure.

save() BEFORE evaluate(), ALWAYS
--------------------------------
Read off the upstream source and confirmed against a live server: ``close()``
does not persist anything, and the offline evaluation path reads the SAVED
databases under ``experiments/outputs/<experiment>/tasks/<id>/dbs``. Skipping the
save grades an empty diff, i.e. reports a perfect episode as a zero. So the save
is part of scoring, not a courtesy — and it runs before either evaluation path,
because the fallback needs it.

LIVE EVALUATION FIRST, SAVED STATE AS FALLBACK
----------------------------------------------
Both paths were measured on this box against the same episode and agreed (0/5
either way), so the ordering is about robustness, not about the number:

- LIVE (no ``experiment_name``) grades the server's open world, whose databases
  are already in memory. Nothing on disk can be stale, and it cannot be confused
  by a world that was reset between the save and the score.
- SAVED (with ``experiment_name``) rebuilds from disk, which is what survives a
  server restart — but it depends on the save having landed, and on the recorded
  state not having been disturbed since.

One upstream detail worth recording, found the hard way: a task's
``ground_truth/evaluation.py`` reads ``active_tasks[0]`` after an
``if not active_tasks:`` branch that does not return, so a state where the
supervisor task table reads empty raises ``IndexError`` instead of scoring zero.
Reached it by probing a world that had been ``close``d and then written to again,
which is not a sequence the run performs. A normal episode — including one that
never calls ``complete_task`` — scores 0/N cleanly (verified). Should it ever
surface, it arrives here as an ERROR (no score), never as a 0, which is the
correct classification for "the grader itself broke".

WHY NOTHING IS CLOSED OR RELEASED HERE
--------------------------------------
This is the subtle one, and it was measured rather than assumed.

A non-success task is retried: ``Worker.run`` builds a NEW Worker for the replan
and hands it the same task, so ``item_id`` and ``run_id`` are unchanged and the
retry must reach the SAME world — the environment is where all its progress
lives. This runs once per ATTEMPT, before the Judge, so a verifier that closed the
world or dropped the lease would destroy the retry's environment between its two
attempts. Verified against a live server that a second ``save`` + ``evaluate`` on
an already-scored world works, which is exactly the replan case.

The lease is instead given back at the TASK boundary, by the seed tool's
``cleanup_workspace`` hook (``Executor.aclose``). That is strictly later than
every attempt's scoring, so a replan still reaches its world, and it is the only
place that runs exactly once per task. Skipping it is not survivable: the pool
holds one slot per live task and its only other reclaim path is "stale for an hour
AND the holder is dead", so a run wider than the pool deadlocks with every server
idle.

THE ANSWER KEY NEVER CROSSES
----------------------------
``/evaluate`` returns each test's ``requirement`` (a natural-language statement of
what the end state had to be) and ``trace`` (the failing assertion). Together
those describe the solution. ``_appworld_env.summarize_evaluation`` drops both and
keeps four scalars plus the failed tests' short LABELS; the core then strips even
the labels unless ``verifier.expose_failed_check_names`` is on, which this patch
leaves off.
"""

from __future__ import annotations

import importlib.util
import logging
import sys
from pathlib import Path
from typing import Any, Optional

from ouroboros.core.verifier import VerifierScore, VerifierStatus

logger = logging.getLogger(__name__)

_HERE = Path(__file__).resolve().parent
_TOOLS_DIR = _HERE / "base_SOP" / "tools"


def _load(path: Path, name: str):
    """Load a patch-local module by path (shared with the by-path seed tool)."""
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault(name, module)
    spec.loader.exec_module(module)
    return module


class AppWorldVerifier:
    """Score ONE AppWorld task with the benchmark's own evaluator.

    Runs against the environment server that holds the task's world, rather than
    re-implementing the grading in-process. That is not merely convenient: the
    evaluator needs the task's ground-truth evaluation module and a freezegun
    clock pinned to the task's datetime, both of which the server already has set
    up. A second setup here would be a second thing to keep in sync.
    """

    verifier_id = "appworld"

    def __init__(self) -> None:
        self._pool = _load(_HERE / "env_pool.py", "_ouro_appworld_pool_v")
        self._client = _load(_TOOLS_DIR / "_appworld_env.py", "_ouro_appworld_client_v")

    def score(self, task: Any, final_answer: Optional[str]) -> VerifierScore:
        """Persist this task's world, then grade it.

        ``final_answer`` is deliberately unused. An AppWorld submission is the
        state the agent left the app databases in, plus the answer it passed to
        ``complete_task`` from INSIDE the environment — both live in the world.
        Grading the prose would measure something the benchmark never reads.
        """
        context = getattr(task, "context", None) or {}
        item_id = str(context.get("item_id") or "").strip()
        if not item_id:
            return VerifierScore.unjudgeable(
                "no-item-id", verifier_id=self.verifier_id
            )
        run_id = str(context.get("run_id") or "")

        lease = self._pool.find_lease(item_id, run_id)
        if lease is None:
            # No world was ever built for this task, so there is nothing to
            # grade — and no world is a HARNESS fault, which is what ERROR means
            # here. Not 0: the agent never got an environment. Not UNJUDGEABLE
            # either, because that renders to the Judge as "this item has no
            # verifier", which sends it to score the trajectory of a task that
            # could not run and to bank assets on the result.
            return VerifierScore.errored(
                "no-environment-lease", verifier_id=self.verifier_id
            )
        url = str(lease.get("url") or "")
        if not url:
            return VerifierScore.errored(
                "lease-without-url", verifier_id=self.verifier_id
            )

        saved = self._client.save(url, item_id)
        if not saved.ok:
            # Without a save the evaluator reads a stale/empty state, which would
            # look like a legitimate zero. Refusing to report a number is the only
            # honest option.
            return VerifierScore.errored(
                f"save-failed:{saved.error}", verifier_id=self.verifier_id
            )

        # LIVE first: the server's own world is open and its databases are already
        # in memory, so this is both the fastest path and the one that cannot be
        # confused by a stale on-disk state. Falling back to the saved state
        # covers a world whose server was restarted mid-run.
        reply = self._client.evaluate(url, item_id, run_id, from_disk=False)
        if not reply.ok:
            logger.info(
                f"appworld verifier: live evaluate failed for {item_id} "
                f"({reply.error}); re-grading from the saved state."
            )
            reply = self._client.evaluate(url, item_id, run_id, from_disk=True)
        if not reply.ok:
            return VerifierScore.errored(
                f"evaluate-failed:{reply.error}", verifier_id=self.verifier_id
            )

        summary = self._client.summarize_evaluation(reply.output)
        if summary is None:
            return VerifierScore.errored(
                "unparseable-evaluation", verifier_id=self.verifier_id
            )
        if not summary["num_tests"]:
            # A task with no assertions cannot be graded. Upstream ships tests for
            # every task, so this is a data problem rather than an agent one.
            return VerifierScore.unjudgeable(
                "no-tests-for-item", verifier_id=self.verifier_id
            )

        # TGC is all-or-nothing, so the score mirrors it exactly. Counts are
        # diagnostics only — see the module docstring on why partial credit here
        # would not match any published number.
        passed = summary["num_passed"]
        detail = f"tests={passed}/{summary['num_tests']}"
        difficulty = summary.get("difficulty")
        if difficulty is not None:
            detail = f"{detail} difficulty={difficulty}"

        return VerifierScore(
            status=VerifierStatus.SCORED,
            score=1.0 if summary["success"] else 0.0,
            max_score=1.0,
            verifier_id=self.verifier_id,
            detail=detail,
            checks_passed=passed,
            checks_total=summary["num_tests"],
            failed_checks=summary["failed_labels"],
        )
