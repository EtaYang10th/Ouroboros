"""SkillsBench's own grader reaching the Judge — the anti-self-supervision guard.

WHAT THIS PROTECTS
------------------
Without an external anchor this dataset's Judge is measurably wrong by ~3x: in
``results/skills/trajectories_clean1``, 58 of 83 trajectories self-reported
success and only 17 of those 58 passed the offline verifier (Judge SR 66.7%
against a real 22.16%). A self-evolving loop that also self-supervises distills
lessons from those false successes and later cites them as evidence. So the
checks here are not about a nice-to-have config path: each one corresponds to a
way the anchor was, or could silently become, absent.

Every test below failed (or was meaningless) before the change it guards:

- the anchor being ON for this dataset at all, and withheld from a frozen run.
- the ceiling covering every task's own declared verifier budget. The global 900s
  was shorter than 12 of the 87 declared timeouts (7 declare 1800s), and a scorer
  that outruns the ceiling returns ERROR — a real pass became "no score" exactly
  on the slowest tasks.
- the score surviving a REPLAN. The retry Worker was built without
  ``verifier``/``verifier_policy``, so ``in_loop`` short-circuited and attempt 2+
  ran under a blind Judge. Since a replan only happens on a non-success, the
  attempts that most needed the anchor were the ones without it.
- abandoning an item the grader could not score, instead of spending two more
  container-hours on a retry chosen by that same blind Judge.

These are hermetic: no sandbox, no LLM, no dataset clone. The end-to-end check
against real workspaces (live scores matching the offline grader item for item)
is a separate, machine-dependent exercise and is not asserted here.
"""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

pytest.importorskip("yaml")

_FW = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_FW))

from ouroboros.core import patch as _patch  # noqa: E402
from ouroboros.core.verifier import (  # noqa: E402
    VerifierPolicy, VerifierScore, VerifierStatus,
)

_PATCH_DIR = Path(__file__).resolve().parents[1]
_TASKS_ROOT = (
    _FW.parent / "dataset" / "skillsbench" / "tasks"
)


def _patch_verifier_cfg() -> dict:
    """The ``verifier`` leaves skills_patch/config.yaml declares.

    Read from the YAML rather than from a live ``get_settings()``: the settings
    singleton is process-wide and other tests mutate it, so asserting on the file
    is what actually pins what a skills RUN would get.
    """
    cfg = _patch.load_patch_config(str(_PATCH_DIR / "__init__.py"))
    return (cfg.get("config_overrides") or {}).get("verifier") or {}


def _declared_verifier_timeouts() -> list[float]:
    """Every task's own ``verifier.timeout_sec``, from the cloned dataset."""
    import yaml

    out = []
    for task_dir in sorted(p for p in _TASKS_ROOT.iterdir() if p.is_dir()):
        md = task_dir / "task.md"
        if not md.is_file():
            continue
        parts = md.read_text(encoding="utf-8", errors="replace").split("---", 2)
        if len(parts) < 3:
            continue
        try:
            fm = yaml.safe_load(parts[1]) or {}
            value = float((fm.get("verifier") or {}).get("timeout_sec"))
        except (ValueError, TypeError, yaml.YAMLError):
            continue
        out.append(value)
    return out


# ── The reward can enter the loop at all ─────────────────────────────────────


def test_the_patch_turns_the_objective_anchor_on():
    """OFF here means this dataset's Judge grades its own homework."""
    cfg = _patch_verifier_cfg()
    assert cfg.get("enabled") is True, (
        "skills_patch must enable the verifier: without it the Judge's ~3x "
        "optimistic self-report is the only signal driving asset curation."
    )
    assert cfg.get("override_task_grade") is True


def test_the_reward_is_never_handed_to_a_frozen_run():
    """The grader is held out upstream, so a frozen run must stay unanchored."""
    cfg = _patch_verifier_cfg()
    assert cfg.get("allow_on_frozen") is False
    assert cfg.get("expose_failed_check_names") is True


def test_the_whole_suite_is_one_set():
    """87 independent task packages, no held-out half.

    A split here would not measure generalization — the tasks share no
    environment, no skills and no verifier — it would just silence half the
    anchor. The loader must therefore expose no split machinery.
    """
    from patch.skills_patch.dataloader.skills_loader import SkillsBenchLoader

    for attr in ("load_split_ids", "set_active_split", "is_readonly_split"):
        assert not hasattr(SkillsBenchLoader, attr), (
            f"{attr} is back: SkillsBench is evaluated as ONE whole set."
        )
    assert not (_PATCH_DIR / "splits.json").exists()
    assert not (_PATCH_DIR / "make_split.py").exists()


def test_policy_is_in_loop_when_evolving_and_blocked_when_frozen():
    """The end-to-end config decision, resolved exactly as run_eval resolves it."""
    from ouroboros.core.config import VerifierConfig

    cfg = VerifierConfig(**_patch_verifier_cfg())

    class _V:
        verifier_id = "skillsbench"

    assert VerifierPolicy.resolve(cfg, frozen=False, verifier=_V()).in_loop
    frozen = VerifierPolicy.resolve(cfg, frozen=True, verifier=_V())
    assert not frozen.in_loop and frozen.blocked_reason == "frozen-run-excluded"


# ── The ceiling does not silently discard the slowest tasks ───────────────────


@pytest.mark.skipif(not _TASKS_ROOT.is_dir(), reason="dataset not cloned")
def test_the_ceiling_covers_every_tasks_own_declared_budget():
    """A ceiling BELOW a task's declared budget converts a pass into an ERROR.

    The global default (900s) was shorter than 12 of the 87 declared timeouts, so
    the anchor went missing precisely on the tasks that take longest — the ones
    whose retries cost the most.
    """
    declared = _declared_verifier_timeouts()
    assert declared, "no task declared a verifier timeout; parsing is broken"
    ceiling = float(_patch_verifier_cfg()["timeout_sec"])
    assert ceiling >= max(declared), (
        f"verifier.timeout_sec={ceiling} is below the suite's max declared "
        f"budget {max(declared)}; those tasks would report ERROR, not a score."
    )


# ── The score survives a replan, and an unscorable item is abandoned ──────────


def _wiring():
    """Reuse the Worker fixtures next door rather than cloning them.

    Imported by path: the mocked planner/executor/manager set is nontrivial, and
    a second copy here would drift from the one those tests keep honest.
    """
    import importlib.util

    path = _FW / "tests" / "test_worker_verifier_wiring.py"
    spec = importlib.util.spec_from_file_location("_ouro_wiring_fixtures", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.asyncio
async def test_every_replan_attempt_is_still_scored():
    """The retry Worker used to be built without the verifier/policy, so attempt
    2+ was graded by an unanchored Judge. Measured: 1 scorer call for 2 attempts,
    attempt 2's verifier_score None."""
    from ouroboros.core.schemas import TaskOutcome, TaskVerdict

    W = _wiring()
    judge = W._judge()
    judge.grade_task = AsyncMock(side_effect=[
        TaskVerdict(outcome=TaskOutcome.FAILURE, diagnosis="a", memory="t"),
        TaskVerdict(outcome=TaskOutcome.FAILURE, diagnosis="b", memory="t"),
    ])
    stub = W._Stub(VerifierScore(status=VerifierStatus.SCORED, score=0.0,
                                 max_score=1.0, verifier_id="stub"))
    exp = await W._worker(judge, verifier=stub, policy=W._policy(),
                          replans=1).run(W._task())

    assert exp.attempts == 2
    assert stub.calls == 2, "the retry attempt was not scored"
    for call in judge.grade_task.await_args_list:
        score = call.kwargs.get("verifier_score")
        assert score is not None and score.status is VerifierStatus.SCORED


@pytest.mark.asyncio
async def test_an_unscorable_item_is_abandoned_not_retried():
    """ERROR means no anchor, so a retry would be chosen by the blind Judge and
    spend tens of minutes of container work on an ungradeable item."""
    from ouroboros.core.config import get_settings
    from ouroboros.core.schemas import TaskOutcome, TaskVerdict

    W = _wiring()
    settings = get_settings()
    before = settings.verifier.abandon_on_verifier_error
    try:
        settings.verifier = settings.verifier.model_copy(
            update={"abandon_on_verifier_error": True})
        judge = W._judge()
        judge.grade_task = AsyncMock(return_value=TaskVerdict(
            outcome=TaskOutcome.FAILURE, diagnosis="nope", memory="tip"))
        stub = W._Stub(VerifierScore.errored("timeout>1980s", verifier_id="stub"))
        exp = await W._worker(judge, verifier=stub, policy=W._policy(),
                              replans=2).run(W._task())

        assert exp.attempts == 1, "the replan budget was spent on an unanchored item"
        assert exp.outcome == TaskOutcome.FAILURE
        assert "[abandoned]" in exp.diagnosis, (
            "an abandoned item must be labelled, so offline reporting can tell it "
            "apart from a wrong answer"
        )
        # A lesson distilled from an episode nobody could grade must not enter the
        # shared memory pool as verified task knowledge.
        assert not exp.grade_memory
    finally:
        settings.verifier = settings.verifier.model_copy(
            update={"abandon_on_verifier_error": before})


@pytest.mark.asyncio
async def test_abandon_is_off_by_default_so_other_datasets_keep_retrying():
    from ouroboros.core.config import VerifierConfig

    assert VerifierConfig().abandon_on_verifier_error is False
    assert _patch_verifier_cfg().get("abandon_on_verifier_error") is True


# ── Cost: an unchanged workspace is not re-graded ─────────────────────────────


def _adapter(tmp_path, monkeypatch, rootfs, results):
    """A SkillsBenchVerifier whose grading call is counted, not really run.

    The memo is what is under test, so ``verify_task`` is replaced. Everything
    that decides WHETHER it is called — the fingerprint, the key, the status gate
    — is the real code.
    """
    from patch.skills_patch import verifier_adapter as va

    calls = []

    class _Verify:
        @staticmethod
        def agent_rootfs(te, tool, item_id, run_id=""):
            return rootfs

        @staticmethod
        def verify_task(te, tool, task_dir, item_id, use_oracle, run_id=""):
            calls.append(item_id)
            return results.pop(0) if len(results) > 1 else results[0]

    class _TaskEnv:
        @staticmethod
        def load_sandbox():
            return MagicMock(sandbox_available=lambda: True)

    monkeypatch.setattr(va, "_load", lambda path, name: (
        _Verify if "verify" in name else _TaskEnv
    ))
    task_dir = tmp_path / "demo-item"
    (task_dir / "verifier").mkdir(parents=True)
    return va.SkillsBenchVerifier(tasks_root=tmp_path), calls


def _task_obj(item_id="demo-item", run_id="r1"):
    from ouroboros.core.schemas import Task

    return Task(query="x", context={"item_id": item_id, "run_id": run_id})


def test_an_unchanged_workspace_is_scored_once(tmp_path, monkeypatch):
    """A replan re-scores the same item; if it wrote nothing, test.sh (measured
    2.3-160s) would return an identical number."""
    rootfs = tmp_path / "rootfs"
    (rootfs / "root").mkdir(parents=True)
    (rootfs / "root" / "answer.json").write_text("{}", encoding="utf-8")

    verifier, calls = _adapter(tmp_path, monkeypatch, rootfs,
                               [{"item_id": "demo-item", "reward": 1.0,
                                 "skip": None, "note": "tests=2/2"}])
    first = verifier.score(_task_obj(), None)
    second = verifier.score(_task_obj(), None)

    assert first.status is VerifierStatus.SCORED and first.score == 1.0
    assert second.score == first.score
    assert len(calls) == 1, "the verifier re-ran on a byte-identical workspace"


def test_a_changed_workspace_is_scored_again(tmp_path, monkeypatch):
    """Correctness outranks the saving: any write must invalidate the memo, or a
    later attempt's real improvement would be reported as the earlier failure."""
    rootfs = tmp_path / "rootfs"
    (rootfs / "root").mkdir(parents=True)
    answer = rootfs / "root" / "answer.json"
    answer.write_text("{}", encoding="utf-8")

    verifier, calls = _adapter(
        tmp_path, monkeypatch, rootfs,
        [{"item_id": "demo-item", "reward": 0.0, "skip": None, "note": ""},
         {"item_id": "demo-item", "reward": 1.0, "skip": None, "note": ""}],
    )
    assert verifier.score(_task_obj(), None).score == 0.0
    # What a productive replan looks like on disk.
    (rootfs / "root" / "extra.csv").write_text("a,b\n1,2\n", encoding="utf-8")
    assert verifier.score(_task_obj(), None).score == 1.0
    assert len(calls) == 2


def test_an_error_is_never_memoized(tmp_path, monkeypatch):
    """Caching an ERROR would freeze one timeout into a permanent verdict."""
    rootfs = tmp_path / "rootfs"
    (rootfs / "root").mkdir(parents=True)

    verifier, calls = _adapter(
        tmp_path, monkeypatch, rootfs,
        [{"item_id": "demo-item", "reward": None, "skip": None,
          "note": "no-reward-file"},
         {"item_id": "demo-item", "reward": 1.0, "skip": None, "note": ""}],
    )
    assert verifier.score(_task_obj(), None).status is VerifierStatus.ERROR
    assert verifier.score(_task_obj(), None).score == 1.0
    assert len(calls) == 2


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
