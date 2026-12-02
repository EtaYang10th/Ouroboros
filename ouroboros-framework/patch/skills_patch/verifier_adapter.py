"""SkillsBench objective scorer, adapted to the core's TaskVerifier seam.

Wraps ``verify_skills.py`` (this patch's offline grader) so one item can be scored
programmatically mid-run and the SCALAR handed to the Judge. It lives in the patch,
not the core, because only the dataset knows how to invoke its own grader.

NOT ON A FROZEN RUN — AND WHY THAT IS NOT NEGOTIABLE
----------------------------------------------------
SkillsBench's grader is HELD OUT by upstream design:

- 0 of 87 ``environment/Dockerfile`` files copy ``verifier/`` or ``oracle/`` into
  the build context. ``base_SOP/tools/_taskenv.py`` states the intent: "30 of the
  87 verifiers hardcode their expected values, so this boundary is what keeps the
  score meaningful."
- ``dataset/skillsbench/CONTRIBUTING.md`` calls ``oracle/solve.sh`` the "held-out
  reference solution".

So the verifier directory is effectively the answer key and this score is derived
from it. On an EVOLVING run, feeding it back is ordinary learning. On a FROZEN
run (``--frozen``, the read-only measurement condition) it would be optimizing
against the answer key while the Judge is simultaneously denied ground_truth —
so the reward is withheld there. The gate is enforced in the CORE
(``ouroboros.core.verifier.VerifierPolicy``) rather than here, so a patch cannot
bypass it, and the decision is recorded in every trajectory's ``run_meta``.

WHAT CROSSES THE BOUNDARY
-------------------------
The reward number, and counts of passed/total checks. Never an expected value,
never oracle content, never a diff against a reference. Check NAMES are collected
but the core strips them unless ``verifier.expose_failed_check_names`` is on —
several of this suite's names (``test_default_font_size``) would narrow the answer
space by themselves, so the shipped default leaves them off.

COST, AND THE ONE THING DONE ABOUT IT
------------------------------------
Scoring clones the task rootfs and runs ``verifier/test.sh`` inside it, which
installs pytest and executes the real checks. Measured on this box (ext4, no
reflink, so the clone is a full copytree):

    item                          size     clone    test.sh
    civ6-adjacency-optimizer      0.24GB    1.2s      2.3s
    hvac-control                  1.07GB    3.2s      3.0s
    3d-scan-calc                  0.86GB    2.6s      2.9s
    adaptive-cruise-control       1.10GB    4.1s      8.2s
    citation-check                0.82GB    2.6s     34.3s
    energy-ac-optimal-power-flow  1.41GB    5.4s    127.3s
    bike-rebalance                0.36GB    1.5s    159.8s

So ``test.sh`` dominates, and the clone is the smaller half. That shape decides
the ONE optimization here: a memo keyed on a FINGERPRINT of the agent's rootfs
(:meth:`SkillsBenchVerifier._fingerprint`), so a second scoring request for a
workspace that has not changed since the last one returns the previous scalar
instead of re-running the checks. The fingerprint is a stat-only walk — measured
0.08-0.14s over 14k-25k files, i.e. 1-2% of a cheap ``test.sh`` and well under
0.1% of an expensive one.

This is not a speculative saving. Replans re-score the SAME item, and with the
retry Worker now carrying the policy (it previously did not, so attempt 2+ was
never scored at all) a task can ask for up to three scorings. In
``trajectories_clean1``, 43 of 83 items produced attempt files. An attempt that
changed nothing on disk — the agent ran out of steps, or worked only in the host
scratch path — is exactly the case the memo collapses, and it is common.

Correctness comes first: the key includes file count, total bytes, and the newest
mtime under the rootfs, so ANY write the agent made invalidates it. A stale hit
would be far worse than a slow re-run, which is why the memo is keyed on observed
bytes rather than on "did a replan happen".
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
_VERIFY_SCRIPT = _HERE / "verify_skills.py"
_TOOLS_DIR = _HERE / "base_SOP" / "tools"


def _load(path: Path, name: str):
    """Load a patch-local module by path (these are standalone CLIs)."""
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class SkillsBenchVerifier:
    """Score ONE SkillsBench item by running its own pytest verifier.

    Reuses ``verify_skills.verify_task`` verbatim rather than reimplementing the
    grading contract. That matters: the cwd the verifier runs from, the workspace
    the run_id selects, and the reward.txt-only reward channel are all decisions
    already made (and paid for in bugs) in that script, and a second
    implementation here would drift from the offline number this is supposed to
    predict.
    """

    verifier_id = "skillsbench"

    def __init__(self, tasks_root: Optional[Path] = None):
        # Same derivation verify_skills uses, so both agree without a second
        # source of truth for where the dataset lives.
        self._tasks_root = Path(tasks_root) if tasks_root is not None else (
            _HERE.parent.parent.parent / "dataset" / "skillsbench" / "tasks"
        )
        # (item_id, run_id) -> (fingerprint, VerifierScore). Bounded by the item
        # count, and each entry is a scalar plus a short tuple, so it costs
        # nothing to keep for the life of the process.
        self._memo: dict[tuple[str, str], tuple[tuple, VerifierScore]] = {}
        self._lock = threading.Lock()

    @staticmethod
    def _fingerprint(rootfs: Path) -> Optional[tuple]:
        """Cheap identity of a rootfs's CONTENT: (files, bytes, newest mtime).

        Stat-only, no reads, no hashing — measured 0.08-0.14s over 14k-25k files,
        against a ``test.sh`` of 2.3-160s. Any write the agent made moves at least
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
                    # count below will differ from a quiet run's.
                    continue
                files += 1
                total += st.st_size
                if st.st_mtime > newest:
                    newest = st.st_mtime
        except OSError:
            return None
        return (files, total, round(newest, 3))

    def score(self, task: Any, final_answer: Optional[str]) -> VerifierScore:
        """Run this item's verifier and return its scalar.

        ``final_answer`` is deliberately unused: a SkillsBench submission is the
        writable rootfs the agent left behind, not written text. Scoring the prose
        would measure something the benchmark never grades.
        """
        context = getattr(task, "context", None) or {}
        item_id = str(context.get("item_id") or "").strip()
        if not item_id:
            return VerifierScore.unjudgeable(
                "no-item-id", verifier_id=self.verifier_id
            )

        task_dir = self._tasks_root / item_id
        if not task_dir.is_dir():
            return VerifierScore.unjudgeable(
                f"task-dir-missing:{item_id}", verifier_id=self.verifier_id
            )
        # An item with no verifier/ directory genuinely CANNOT be scored. This is
        # the "unjudgeable" case: a property of the item, and it must never be
        # reported as a 0.
        if not (task_dir / "verifier").is_dir():
            return VerifierScore.unjudgeable(
                f"no-verifier-dir:{item_id}", verifier_id=self.verifier_id
            )

        verify = _load(_VERIFY_SCRIPT, "_ouro_skills_verify")
        taskenv = _load(_TOOLS_DIR / "_taskenv.py", "_ouro_skills_taskenv_v")
        tool = _load(_TOOLS_DIR / "run_task_bash.py", "_ouro_skills_tool_v")

        if not taskenv.load_sandbox().sandbox_available():
            # No sandbox => the grader cannot run at all. A harness fault, so
            # ERROR (not UNJUDGEABLE: the item is fine, our host is not).
            return VerifierScore.errored(
                "sandbox-unavailable", verifier_id=self.verifier_id
            )

        run_id = str(context.get("run_id") or "")

        # MEMO on the workspace's content. A replan re-scores the same item, and
        # an attempt that wrote nothing to the rootfs cannot have changed its
        # score, so re-running test.sh would buy an identical number for up to
        # 160s. Resolving the rootfs here is the same lookup verify_task does.
        rootfs = verify.agent_rootfs(taskenv, tool, item_id, run_id)
        key = (item_id, run_id)
        stamp = self._fingerprint(rootfs) if rootfs is not None else None
        if stamp is not None:
            with self._lock:
                cached = self._memo.get(key)
            if cached is not None and cached[0] == stamp:
                logger.info(
                    f"skillsbench verifier: reusing the score for {item_id} — "
                    f"its workspace is byte-for-byte what was already graded "
                    f"({stamp[0]} files, {stamp[1]} bytes). Skipped test.sh."
                )
                return cached[1]

        result = verify.verify_task(
            taskenv, tool, task_dir, item_id, False, run_id
        )
        score = self._to_score(result, item_id)
        # Only a REAL score is worth remembering. Caching an ERROR would turn one
        # timeout into a permanent verdict for the item, and an UNJUDGEABLE
        # (missing workspace) is about a state that a later attempt may fix.
        if stamp is not None and score.status is VerifierStatus.SCORED:
            with self._lock:
                self._memo[key] = (stamp, score)
        return score

    def _to_score(self, result: dict, item_id: str) -> VerifierScore:
        """Translate verify_task's dict into the core's four-state score.

        The mapping is where missing-vs-zero is decided, so each branch is
        explicit:

        - ``skip`` set          -> the workspace is absent or the build/image was
                                   unsupported. NOT the agent's failure and NOT a
                                   0: reported UNJUDGEABLE (item/environment
                                   could not be graded) or ERROR (grading itself
                                   blew up).
        - ``reward is None``    -> test.sh ran but wrote no reward file, i.e. the
                                   grader failed. ERROR.
        - a number              -> SCORED, verbatim. reward.txt is upstream's only
                                   scoring channel, so no derivation from ctrf.
        """
        note = str(result.get("note") or "")
        checks = self._parse_checks(note)

        skip = result.get("skip")
        if skip:
            reason = str(skip)
            # "error:..." is our grading machinery breaking; everything else
            # (no-workspace, unsupported base image, missing task dir) means the
            # item could not be graded in this environment.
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

        # A load-sensitive verifier derives its own pass bar from a live
        # measurement of this machine, so its 0 grades the box as much as the
        # agent. Surfaced in `detail` (which the Judge sees) rather than silently
        # scored, and never converted into a pass.
        detail = note
        # Names of the assertions that did not pass. Populated unconditionally;
        # whether they reach the AGENT is the core's call
        # (`verifier.expose_failed_check_names`, off for this dataset, enforced in
        # `score_task` so a patch cannot leak them by forgetting the flag). With
        # the flag off they are stripped before the Judge sees them but still land
        # in the trajectory record, which is what a case study needs: a 0 with
        # "14/15" names no cause, so every offline diagnosis of one was a guess.
        failed = tuple(
            str(x) for x in (result.get("failed_checks") or []) if str(x).strip()
        )
        return VerifierScore(
            status=VerifierStatus.SCORED,
            score=value,
            max_score=1.0,
            verifier_id=self.verifier_id,
            detail=detail,
            checks_passed=checks[0] if checks else None,
            checks_total=checks[1] if checks else None,
            failed_checks=failed,
            recorded_failed_checks=failed,
        )

    @staticmethod
    def _parse_checks(note: str) -> Optional[tuple[int, int]]:
        """(passed, total) out of verify_skills' ``tests=P/T`` diagnostic."""
        marker = "tests="
        if marker not in note:
            return None
        try:
            fragment = note.split(marker, 1)[1].split()[0]
            passed, total = fragment.split("/", 1)
            return int(passed), int(total)
        except (ValueError, IndexError):
            return None
