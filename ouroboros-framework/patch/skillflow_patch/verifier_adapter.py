"""SkillFlow objective scorer, adapted to the core's TaskVerifier seam.

Wraps ``verify_skillflow.py`` (this patch's offline grader) so one item can be
scored programmatically mid-run and the SCALAR handed to the Judge. It lives in the
patch, not the core, because only the dataset knows how to invoke its own grader.

NOT ON A FROZEN RUN
-------------------
SkillFlow's grader is effectively an answer key: ``tests/`` ships the ORACLE
OUTPUT FILE for each task (``orders_oracle.xlsx`` and its siblings) and the suite
compares the agent's deliverable against it cell by cell, while ``solution/`` is a
complete reference solution. None of that is in any task's build context, so it is
held out from the agent by construction.

On an EVOLVING run, feeding the reward back is ordinary learning. On a FROZEN run
(``--frozen``, the read-only measurement condition) it would be optimizing against
the answer key while the Judge is simultaneously denied ground_truth — so the
reward is withheld there. The gate is enforced in the CORE
(``ouroboros.core.verifier.VerifierPolicy``) rather than here, so a patch cannot
bypass it, and the decision is recorded in every trajectory's ``run_meta``.

WHAT CROSSES THE BOUNDARY
-------------------------
The reward number and the passed/total counters. Never an expected value, never
oracle content, never a diff — which matters more here than usual: this suite's
pytest failure message is a dump of the mismatching spreadsheet cells, i.e. large
parts of the answer. Check NAMES are collected but the core strips them unless
``verifier.expose_failed_check_names`` is on, and this dataset ships it off.

COST, AND THE ONE THING DONE ABOUT IT
------------------------------------
Scoring clones the task rootfs and runs ``test.sh`` inside it. Measured on the
16-task probe: build 12-32s, the suite itself under a second (it is one pytest
case that opens two spreadsheets), and the clone is the dominant term at
0.5-2GB per rootfs.

So the ONE optimization is a memo keyed on a FINGERPRINT of the agent's rootfs
(:meth:`SkillFlowVerifier._fingerprint`): a second scoring request for a workspace
that has not changed since the last one returns the previous scalar instead of
cloning and re-running. The fingerprint is a stat-only walk — 0.08-0.14s over
14k-25k files on this box.

Not speculative: replans re-score the SAME item, and this patch allows one whole-
task replan. An attempt that changed nothing on disk (the agent ran out of steps,
or worked only in the host scratch path) is exactly what the memo collapses.

Correctness first: the key includes file count, total bytes and the newest mtime
under the rootfs, so ANY write the agent made invalidates it. A stale hit would be
far worse than a slow re-run, which is why the memo is keyed on observed bytes
rather than on "did a replan happen".
"""

from __future__ import annotations

import importlib.util
import logging
import threading
from pathlib import Path
from typing import Any, Optional

from ouroboros.core.verifier import VerifierScore, VerifierStatus

logger = logging.getLogger(__name__)

_HERE = Path(__file__).resolve().parent
_VERIFY_SCRIPT = _HERE / "verify_skillflow.py"
_TOOLS_DIR = _HERE / "base_SOP" / "tools"


def _load(path: Path, name: str):
    """Load a patch-local module by path (these are standalone CLIs)."""
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class SkillFlowVerifier:
    """Score ONE SkillFlow item by running its own pytest suite.

    Reuses ``verify_skillflow.verify_task`` verbatim rather than reimplementing the
    grading contract. That matters: the cwd the suite runs from, the workspace the
    run_id selects, the ENV replayed from the build, and the reward.txt-only
    channel are all decisions already made in that script, and a second
    implementation here would drift from the offline number this is meant to
    predict.
    """

    verifier_id = "skillflow"

    def __init__(self, tasks_root: Optional[Path] = None):
        # Same derivation verify_skillflow uses, so both agree without a second
        # source of truth for where the dataset lives.
        self._tasks_root = Path(tasks_root) if tasks_root is not None else (
            _HERE.parent.parent.parent / "dataset" / "skillflow" / "_hf" / "test_tasks"
        )
        # (item_id, run_id) -> (fingerprint, VerifierScore). Bounded by the item
        # count, and each entry is a scalar plus a short tuple.
        self._memo: dict[tuple[str, str], tuple[tuple, VerifierScore]] = {}
        self._lock = threading.Lock()

    @staticmethod
    def _fingerprint(rootfs: Path) -> Optional[tuple]:
        """Cheap identity of a rootfs's CONTENT: (files, bytes, newest mtime).

        Stat-only, no reads, no hashing. Any write the agent made moves at least
        one of the three components, so a hit means "nothing changed on disk since
        the last scoring", which is the only condition under which reusing a score
        is honest.

        Returns None if the walk fails, which makes the caller re-score rather
        than trust an incomplete key.
        """
        files = 0
        total = 0
        newest = 0.0
        try:
            for path in Path(rootfs).rglob("*"):
                try:
                    st = path.lstat()
                except OSError:
                    # A file that vanished mid-walk still counts as churn; the
                    # count will differ from a quiet run's.
                    continue
                files += 1
                total += st.st_size
                if st.st_mtime > newest:
                    newest = st.st_mtime
        except OSError:
            return None
        return (files, total, round(newest, 3))

    def _source_dir(self, context: dict, item_id: str) -> Optional[Path]:
        """This item's upstream package.

        Prefers the loader's own ``source_dir`` (which is what the run actually
        read, including a --tasks-root the loader was pointed at) and falls back to
        deriving it from the item_id, so a trajectory written without the key is
        still gradable.
        """
        explicit = str(context.get("source_dir") or "").strip()
        if explicit:
            return Path(explicit)
        from patch.skillflow_patch import taskpkg

        family, name = taskpkg.split_item_id(item_id)
        if not family:
            return None
        return taskpkg.source_dir(self._tasks_root, family, name)

    def score(self, task: Any, final_answer: Optional[str]) -> VerifierScore:
        """Run this item's verifier and return its scalar.

        ``final_answer`` is deliberately unused: a SkillFlow submission is the
        deliverable file left in the container, not written text. Scoring the prose
        would measure something the benchmark never grades.
        """
        context = getattr(task, "context", None) or {}
        item_id = str(context.get("item_id") or "").strip()
        if not item_id:
            return VerifierScore.unjudgeable(
                "no-item-id", verifier_id=self.verifier_id
            )

        source = self._source_dir(context, item_id)
        if source is None or not source.is_dir():
            return VerifierScore.unjudgeable(
                f"task-dir-missing:{item_id}", verifier_id=self.verifier_id
            )
        # An item with no tests/ directory genuinely CANNOT be scored. This is the
        # "unjudgeable" case: a property of the item, and it must never be
        # reported as a 0.
        from patch.skillflow_patch import taskpkg

        if not taskpkg.verifier_dir(source).is_dir():
            return VerifierScore.unjudgeable(
                f"no-verifier-dir:{item_id}", verifier_id=self.verifier_id
            )

        verify = _load(_VERIFY_SCRIPT, "_ouro_skillflow_verify")
        taskenv = _load(_TOOLS_DIR / "_taskenv.py", "_ouro_skillflow_taskenv_v")
        tool = _load(_TOOLS_DIR / "run_task_bash.py", "_ouro_skillflow_tool_v")

        if not taskenv.load_sandbox().sandbox_available():
            # No sandbox => the grader cannot run at all. A harness fault, so
            # ERROR (not UNJUDGEABLE: the item is fine, our host is not).
            return VerifierScore.errored(
                "sandbox-unavailable", verifier_id=self.verifier_id
            )

        run_id = str(context.get("run_id") or "")

        # MEMO on the workspace's content. A replan re-scores the same item, and
        # an attempt that wrote nothing to the rootfs cannot have changed its
        # score, so re-running would buy an identical number for the price of a
        # multi-GB clone. Resolving the rootfs here is the same lookup verify_task
        # does.
        rootfs = verify.agent_rootfs(taskenv, tool, item_id, run_id)
        key = (item_id, run_id)
        stamp = self._fingerprint(rootfs) if rootfs is not None else None
        if stamp is not None:
            with self._lock:
                cached = self._memo.get(key)
            if cached is not None and cached[0] == stamp:
                logger.info(
                    f"skillflow verifier: reusing the score for {item_id} — its "
                    f"workspace is byte-for-byte what was already graded "
                    f"({stamp[0]} files, {stamp[1]} bytes). Skipped test.sh."
                )
                return cached[1]

        result = verify.verify_task(
            taskenv, tool, source, item_id, False, run_id
        )
        score = self._to_score(result, item_id)
        # Only a REAL score is worth remembering. Caching an ERROR would turn one
        # timeout into a permanent verdict for the item, and an UNJUDGEABLE
        # (missing workspace) is about a state a later attempt may fix.
        if stamp is not None and score.status is VerifierStatus.SCORED:
            with self._lock:
                self._memo[key] = (stamp, score)
        return score

    def _to_score(self, result: dict, item_id: str) -> VerifierScore:
        """Translate verify_task's dict into the core's four-state score.

        The mapping is where missing-vs-zero is decided, so each branch is
        explicit:

        - ``skip`` set        -> the workspace is absent, the package could not be
                                 prepared, or the base was unsupported. NOT the
                                 agent's failure and NOT a 0: UNJUDGEABLE (the
                                 item could not be graded here) or ERROR (grading
                                 itself blew up).
        - ``reward is None``  -> test.sh ran but wrote no reward file, i.e. the
                                 grader failed. ERROR.
        - a number            -> SCORED, verbatim. reward.txt is the suite's only
                                 scoring channel, so no derivation from ctrf.
        """
        note = str(result.get("note") or "")
        checks = self._parse_checks(note)

        skip = result.get("skip")
        if skip:
            reason = str(skip)
            # "error:..." is our grading machinery breaking; everything else
            # (no-workspace, unsupported base, missing package) means the item
            # could not be graded in this environment.
            if reason.startswith("error:"):
                return VerifierScore.errored(reason, verifier_id=self.verifier_id)
            return VerifierScore.unjudgeable(reason, verifier_id=self.verifier_id)

        reward = result.get("reward")
        if reward is None:
            return VerifierScore.errored(
                f"no-reward-file ({note or 'verifier produced no score'})",
                verifier_id=self.verifier_id,
            )

        try:
            value = float(reward)
        except (TypeError, ValueError):
            return VerifierScore.errored(
                f"unparseable-reward:{reward!r}", verifier_id=self.verifier_id
            )

        # Names of the assertions that did not pass. Populated unconditionally;
        # whether they reach the AGENT is the core's call
        # (`verifier.expose_failed_check_names`, off for this dataset, enforced in
        # score_task so a patch cannot leak them by forgetting the flag). With the
        # flag off they are stripped before the Judge sees them but still land in
        # the trajectory, which is what a case study needs.
        failed = tuple(
            str(x) for x in (result.get("failed_checks") or []) if str(x).strip()
        )
        return VerifierScore(
            status=VerifierStatus.SCORED,
            score=value,
            max_score=1.0,
            verifier_id=self.verifier_id,
            detail=note,
            checks_passed=checks[0] if checks else None,
            checks_total=checks[1] if checks else None,
            failed_checks=failed,
            recorded_failed_checks=failed,
        )

    @staticmethod
    def _parse_checks(note: str) -> Optional[tuple[int, int]]:
        """(passed, total) out of verify_skillflow's ``tests=P/T`` diagnostic."""
        marker = "tests="
        if marker not in note:
            return None
        try:
            fragment = note.split(marker, 1)[1].split()[0]
            passed, total = fragment.split("/", 1)
            return int(passed), int(total)
        except (ValueError, IndexError):
            return None
