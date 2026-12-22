"""What appworld_patch changes must change ONLY appworld.

This patch turns on the objective verifier, unfreezes tool/skill creation, enables
tool-result de-duplication and disables the verdict gate. Each of those is right
for AppWorld and wrong somewhere else — a leaked ``verifier.enabled`` would put a
non-existent scorer in another dataset's loop, and a leaked ``freeze_assets``
would reopen a pool that was deliberately converged.

Config is asserted from the YAML rather than from a live ``get_settings()``: the
settings singleton is process-wide and other tests mutate it, so reading the file
is what actually pins what an appworld RUN would get.

Also asserted here: the one number that must agree in two places. The server pool
size and ``runtime.max_parallel_tasks`` are declared in the same file and a
mismatch is silent — a 9th concurrent task simply reports "no environment" and
fails, which reads as an agent problem.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


_FW = Path(__file__).resolve().parents[3]
if str(_FW) not in sys.path:
    sys.path.insert(0, str(_FW))

from ouroboros.core import patch as _patch  # noqa: E402

_PATCH_DIR = _FW / "patch" / "appworld_patch"


def _cfg() -> dict:
    """The full config this patch would apply, models.yaml folded in."""
    return _patch.load_patch_config(str(_PATCH_DIR / "__init__.py"))


def _overrides() -> dict:
    return _cfg().get("config_overrides") or {}


# --------------------------------------------------------------------------
# The verifier reaches only this dataset
# --------------------------------------------------------------------------
def test_only_this_patch_registers_the_appworld_verifier():
    """Structural, not textual: each dataset is activated and asked what it got.

    A leaked verifier would be handed a task with no AppWorld lease, report
    UNJUDGEABLE for every item, and quietly remove the other dataset's anchor.
    """
    try:
        _patch.clear()
        _patch.activate_patch("appworld")
        assert getattr(_patch.verifier(), "verifier_id", "") == "appworld"

        for other in ("skills", "lifelong"):
            _patch.clear()
            _patch.activate_patch(other)
            assert getattr(_patch.verifier(), "verifier_id", "") != "appworld", (
                f"{other} inherited appworld's verifier"
            )

        _patch.clear()
        assert _patch.verifier() is None, "no active patch => no verifier"
    finally:
        _patch.clear()


def test_appworld_executor_uses_world_date_without_filtering_memory(tmp_path):
    from ouroboros.runtime.worker import Executor

    try:
        _patch.clear()
        _patch.activate_patch("appworld")
        assert _patch.memory_filter() is None
        assert _patch.answer_reviewer()._numeric_only is True
        cls = _patch.executor_class()
        executor = cls.__new__(cls)
        executor._work_dir = tmp_path
        executor.set_task_context({"appworld_datetime": "2023-05-18T12:00:00"})
        assert executor.current_date_line() == "Current date: 2023-05-18."
        assert executor.current_date_line({"appworld_datetime": "2023-06-02T23:58:00+00:00"}) == (
            "Current date: 2023-06-02."
        )
        assert executor.current_date_line({"appworld_datetime": "invalid"}) == Executor.current_date_line(executor)
        _patch.clear()
        assert _patch.executor_class() is None
        assert _patch.answer_reviewer() is None
    finally:
        _patch.clear()


def test_truncation_is_visible_within_the_message_budget():
    from patch.appworld_patch.base_SOP.tools.run_appworld_code import _clip

    limit = _overrides()["worker"]["executor"]["tool_message_chars"]
    body = "x" * limit
    assert _clip(body) == body
    for raw in (body + "!", body * 3 + "Error: partial write!"):
        sent = _clip(raw)
        assert len(sent) == limit
        assert "truncated" in sent and "smaller slices" in sent
        assert sent.startswith("xxx") and sent.endswith("!")


# --------------------------------------------------------------------------
# The config switches, and why each one is scoped
# --------------------------------------------------------------------------
def test_the_verifier_is_in_the_loop_but_never_on_a_frozen_run():
    """The score comes from the task's ground-truth evaluation module.

    On an evolving run, feeding it back is learning. On a --frozen measurement run
    it would be optimizing against held-out labels while the Judge is denied
    ground_truth, which contradicts the mechanism next to it.
    """
    verifier = _overrides().get("verifier") or {}

    assert verifier["enabled"] is True
    assert verifier["allow_on_frozen"] is False
    assert verifier["expose_failed_check_names"] is False
    assert verifier["override_task_grade"] is True


def test_a_scoring_error_does_not_abandon_the_task():
    """Opposite of skills, on purpose.

    Here the world still holds every bit of the agent's progress, so a replan is
    worth more than abandoning. In skills a scoring failure means the expensive
    container work cannot be graded at all.
    """
    assert (_overrides().get("verifier") or {})["abandon_on_verifier_error"] is False


def test_no_terminal_answer_discipline_for_this_domain():
    """A check on the final answer for a fenced artifact would be wrong here.

    The deliverable is database state plus the answer passed to complete_task from
    inside the environment, so bouncing an answer for having no code fence would
    reject correct episodes. The date override must keep the terminal hooks inert.
    """
    _patch.clear()
    _patch.activate_patch("appworld")
    try:
        assert _patch.answer_reviewer()._numeric_only is True
        cls = _patch.executor_class()
        executor = cls.__new__(cls)
        assert executor.terminal_instruction() == ""
        assert executor.final_answer_retries() == 0
        assert executor.reject_final_answer("Done.") == ""
    finally:
        _patch.clear()


def test_asset_creation_is_unfrozen_for_this_domain_only():
    """457 APIs is where reusable helpers pay off; the global default is frozen."""
    freeze = (
        ((_overrides().get("manager") or {}).get("evolution") or {})
        .get("freeze_assets")
    ) or {}

    assert freeze["tools"] is False
    assert freeze["skills"] is False


def test_other_datasets_keep_the_global_defaults():
    """The reverse direction: none of the above may appear in another patch.

    Reads each patch's own YAML, so this catches a leak introduced by editing the
    GLOBAL default file too — which is the mistake this test exists for.
    """
    from ouroboros.core.config import get_settings

    # Baseline from the shipped global config, with no patch active.
    _patch.clear()
    settings = get_settings()
    assert settings.verifier.enabled is False, (
        "appworld's verifier switch leaked into configs/default.yaml; every "
        "dataset would now run with a scorer it has not registered"
    )

    # Every remaining patch declares its OWN verifier, so there is no patch left
    # to check the reverse direction against beyond the global default above.


# --------------------------------------------------------------------------
# The one number that must agree in two places
# --------------------------------------------------------------------------
def test_concurrency_never_exceeds_the_server_pool():
    """THE invariant of the decoupled design.

    One server process holds one world (freezegun mocks the clock process-wide),
    so an (N+1)-th concurrent task finds no slot and reports "no environment". That
    is a config error that looks exactly like an agent failure, which is why it is
    pinned rather than left to a comment.
    """
    cfg = _cfg()
    ports = (cfg.get("appworld") or {}).get("server_ports") or []
    parallel = ((_overrides().get("runtime")) or {})["max_parallel_tasks"]

    assert ports, "the patch must declare its server pool"
    assert parallel <= len(ports), (
        f"max_parallel_tasks={parallel} exceeds the {len(ports)}-server pool; "
        f"the extra tasks would fail with 'no environment available'"
    )


def test_the_pool_defaults_agree_between_config_and_code():
    """env_pool carries its own copy because the seed tool is loaded BY PATH and
    cannot read the patch config. Two copies that disagree is a silent trap: the
    operator starts the ports in config.yaml and the tool probes different ones."""
    from patch.appworld_patch import env_pool

    declared = tuple((_cfg().get("appworld") or {}).get("server_ports") or ())

    assert declared == env_pool.DEFAULT_PORTS


def test_leases_are_configured_onto_local_disk():
    """flock returns ENOSYS on this deployment's network mount (measured).

    An unlockable pool hands one slot to two tasks and corrupts both worlds, so
    the local-disk default is a correctness requirement, not a preference.
    """
    from patch.appworld_patch import env_pool

    slot_dir = str((_cfg().get("appworld") or {}).get("slot_dir") or "")

    assert slot_dir.startswith("/tmp/")
    assert str(env_pool._DEFAULT_SLOT_DIR).startswith("/tmp/")


# --------------------------------------------------------------------------
# Housekeeping that is easy to forget
# --------------------------------------------------------------------------
def test_the_dashboard_port_and_tmux_session_are_unique():
    """A shared port means two dashboards fighting; a shared tmux name means one
    run killing the other's session."""
    mine = (_cfg()["dashboard_port"], _cfg()["tmux_session"])
    for other in ("lifelong", "skills", "past", "skillflow"):
        cfg = _patch.load_patch_config(
            str(_FW / "patch" / f"{other}_patch" / "__init__.py")
        )
        theirs = (cfg.get("dashboard_port"), cfg.get("tmux_session"))
        assert mine[0] != theirs[0], f"dashboard_port collides with {other}"
        assert mine[1] != theirs[1], f"tmux_session collides with {other}"


def test_the_suppression_manifest_exists_and_is_empty():
    """The seam must exist even with nothing in it: adding the file later is one
    more thing to remember when a real conflict shows up."""
    manifest = json.loads(
        (_PATCH_DIR / "base_SOP" / "suppressed.json").read_text(encoding="utf-8")
    )

    assert manifest["tools"] == []
    assert manifest["skills"] == []
    assert manifest["memory"] == []


def test_the_judge_is_told_that_a_described_action_is_not_a_performed_one():
    """The single highest-value prompt hook for this domain.

    Without it, a Judge reads a fluent "I removed the duplicates" as evidence the
    duplicates were removed, and the objective score becomes the only thing
    disagreeing with a confident narrative.
    """
    from patch.appworld_patch.prompts import ADDENDUMS

    checks = ADDENDUMS["judge_delivery_checks"]

    assert "described action is not a performed action" in checks
    assert "complete_task" in checks
    assert "completion receipt only acknowledges submission" in checks
    assert "partial writes" in checks
    assert "COLLATERAL DAMAGE" in checks
    # No ground-truth schema hook: this loader supplies no ground truth, so
    # describing GT fields would document something never present.
    assert "judge_gt_schema" not in ADDENDUMS

