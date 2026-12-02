"""Real delivery verification: container-never-built, absent files, exit codes.

THE MEASUREMENT THESE TESTS FREEZE
----------------------------------
The old path check asked only "does this path appear as a substring of a sandbox
tool's INPUT?". Mentioning a path in a command that never ran satisfied it.
Measured on ``results/skills/trajectories_clean1``: 28 items whose container never
built (every sandbox call returned ``env_missing``) reported
``delivery_check.ok == True`` — 28 out of 28. On ``ada-bathroom-plan-repair`` the
tool returned "this task's environment could not be built (build-failed:...)" while
the Judge's diagnosis read "All JSON files are fully schema-compliant and validated
successfully". The Judge was not credulous; its evidence was false.

``ToolResult.success`` cannot be the fix: over the same runs it is ``True`` for all
680 ``env_missing`` calls and all 549 non-zero-exit calls, because the patch tools
return failures as ordinary text. So these tests pin the RESULT TEXT contract.

Each test names the regression it prevents. The false-positive direction is tested
as heavily as the true-positive one: a delivery check that fails correct runs is
worse than the bug it replaced.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ouroboros.core.delivery import (  # noqa: E402
    ENV_MISSING_MARKER,
    DeliveryContract,
    absent_required_paths,
    check_delivery,
    observe_sandbox,
)
from ouroboros.core.schemas import AgentStep, StepType, ToolResult  # noqa: E402

_CONTRACT = DeliveryContract(
    required_paths=("/root/answer.json",),
    sandbox_tools=("run_task_bash",),
)

# The verbatim message run_task_bash returns when there is no container
# (patch/skills_patch/base_SOP/tools/run_task_bash.py::_env_missing_message).
_ENV_MISSING = (
    "Error: this task's environment could not be built "
    "(build-failed:run(exit=100) E: Can not write log (Is /dev/pts mounted?)) — "
    "env_missing. Proceed with your best reasoning but note that nothing could "
    "be executed or verified."
)


def _call(output, tool="run_task_bash", script="ls /root/answer.json", success=True):
    """One sandbox tool call. ``success=True`` mirrors reality: the patch tools
    report failures in TEXT and still return success=True."""
    return AgentStep(
        step_type=StepType.ACTION,
        content=f'{tool}({{"script": "{script}"}})',
        tool_name=tool,
        tool_input={"script": script},
        tool_result=ToolResult(tool_name=tool, success=success, output=output),
    )


def _ran(exit_code=0, extra=""):
    return f"exit code: {exit_code}\noutput:\n(no output)\n\n{extra}"


# ── The 28/28 regression ─────────────────────────────────────────────────────
def test_container_never_built_is_a_hard_violation():
    """THE bug: 28 of 28 container-less items reported ok=True."""
    traj = [_call(_ENV_MISSING), _call(_ENV_MISSING)]
    report = check_delivery("All files validated successfully.", _CONTRACT, traj)
    assert report.environment_missing is True
    assert not report.ok, "an episode with no container cannot pass the check"
    assert report.env_missing_calls == 2
    assert report.environment_verified is False


def test_container_missing_evidence_tells_the_judge_it_is_infrastructure():
    """The Judge must not blame the agent or the assets for a build failure."""
    traj = [_call(_ENV_MISSING)]
    evidence = check_delivery("done", _CONTRACT, traj).as_evidence()
    assert "NO GRADED ENVIRONMENT" in evidence
    assert "INFRASTRUCTURE" in evidence
    assert "do NOT blame" in evidence


def test_mentioning_the_path_does_not_rescue_a_missing_container():
    """Precisely the old failure mode: the path is in the command text."""
    traj = [_call(_ENV_MISSING, script="cat /root/answer.json")]
    report = check_delivery("written to /root/answer.json", _CONTRACT, traj)
    assert not report.ok
    assert report.environment_missing


def test_success_flag_being_true_does_not_rescue_it_either():
    """success=True is what the real tools return; it must carry no weight."""
    traj = [_call(_ENV_MISSING, success=True)]
    assert not check_delivery("done", _CONTRACT, traj).ok


def test_a_build_that_recovers_is_not_condemned():
    """FALSE-POSITIVE GUARD: one failed build then a working container is fine."""
    traj = [_call(_ENV_MISSING), _call(_ran(0))]
    report = check_delivery("done", _CONTRACT, traj)
    assert report.environment_missing is False
    assert report.environment_verified is True
    assert report.env_missing_calls == 1 and report.ok_calls == 1


def test_no_sandbox_calls_at_all_is_not_an_absent_container():
    """Nothing observed => no claim. Only an OBSERVED absence may fail a run."""
    report = check_delivery("done", _CONTRACT, [])
    assert report.environment_missing is False
    assert report.ok


# ── Real in-container file checks ─────────────────────────────────────────────
def test_absent_required_file_is_a_violation():
    """The tool stat'd inside the rootfs and the deliverable is not there."""
    traj = [_call(_ran(0, "DELIVERY CHECK (this environment's current state, "
                          "which is what grading reads): still absent — "
                          "/root/answer.json. These paths were detected..."))]
    report = check_delivery("I wrote the answer.", _CONTRACT, traj)
    assert report.absent_paths == ["/root/answer.json"]
    assert not report.ok
    assert "does not exist in the graded environment" in report.violations[0]


def test_file_written_after_the_warning_is_credited():
    """FALSE-POSITIVE GUARD: the last observation wins, not the first."""
    traj = [
        _call(_ran(0, "DELIVERY CHECK: still absent — /root/answer.json.")),
        _call(_ran(0), script="echo x > /root/answer.json"),
    ]
    report = check_delivery("done", _CONTRACT, traj)
    assert report.absent_paths == []
    assert report.confirmed_paths == ["/root/answer.json"]
    assert report.ok


def test_absent_evidence_names_it_as_a_filesystem_fact():
    traj = [_call(_ran(0, "DELIVERY CHECK: still absent — /root/answer.json."))]
    evidence = check_delivery("done", _CONTRACT, traj).as_evidence()
    assert "REQUIRED FILE ABSENT" in evidence
    assert "filesystem fact" in evidence
    assert "Sandbox call outcomes" in evidence


def test_multiple_absent_paths_are_all_reported():
    contract = DeliveryContract(
        required_paths=("/root/a.json", "/root/b.json"),
        sandbox_tools=("run_task_bash",),
    )
    traj = [_call(_ran(0, "still absent — /root/a.json, /root/b.json."))]
    report = check_delivery("done", contract, traj)
    assert set(report.absent_paths) == {"/root/a.json", "/root/b.json"}


def test_a_path_the_tool_never_reported_stays_only_advisory():
    """The mention heuristic is a guess, so it must never fail a run alone."""
    contract = DeliveryContract(
        required_paths=("/root/never_checked.json",),
        sandbox_tools=("run_task_bash",),
    )
    traj = [_call(_ran(0), script="echo hi")]
    report = check_delivery("done", contract, traj)
    assert report.unverified_paths == ["/root/never_checked.json"]
    assert report.ok, "a heuristic finding must not be a violation"


# ── Exit-code observation ────────────────────────────────────────────────────
def test_exit_codes_are_counted():
    traj = [_call(_ran(0)), _call(_ran(1)), _call(_ran(127))]
    obs = observe_sandbox(traj, ("run_task_bash",))
    assert obs.ok_calls == 1 and obs.failed_calls == 2
    assert obs.calls == 3 and obs.env_missing_calls == 0


def test_all_commands_failing_is_reported_but_not_itself_fatal():
    """A failing command may be legitimate exploration (a probe, a grep miss)."""
    traj = [_call(_ran(1)), _call(_ran(2))]
    report = check_delivery("done", _CONTRACT, traj)
    assert report.failed_calls == 2 and report.ok_calls == 0
    assert report.environment_missing is False
    assert report.ok, "non-zero exits alone must not fail the delivery check"


def test_non_sandbox_tools_are_ignored():
    traj = [_call(_ENV_MISSING, tool="python_executor")]
    obs = observe_sandbox(traj, ("run_task_bash",))
    assert obs.calls == 0 and obs.env_missing_calls == 0


def test_env_missing_records_nothing_about_paths():
    """With no container, "absent" would conflate two different situations."""
    traj = [_call(_ENV_MISSING)]
    obs = observe_sandbox(traj, ("run_task_bash",))
    assert obs.absent_paths == frozenset()
    assert obs.checked_paths == frozenset()


def test_marker_constant_matches_the_tool_message():
    """If a patch tool renames its marker, this test breaks, not production."""
    assert ENV_MISSING_MARKER in _ENV_MISSING


# ── Untouched behavior ───────────────────────────────────────────────────────
def test_datasets_without_a_contract_are_unaffected():
    assert check_delivery("anything", None, [_call(_ENV_MISSING)]).ok


def test_fence_only_contract_ignores_environment_fields():
    """lifelong's db_bench declares a fence and no sandbox tool."""
    contract = DeliveryContract(fence_language="sql")
    report = check_delivery("```sql\nSELECT 1;\n```", contract, [])
    assert report.ok
    assert report.environment_missing is False
    assert report.as_evidence() == ""


def test_healthy_run_produces_no_evidence_at_all():
    """A clean episode must stay silent; noise here would train the Judge to
    ignore the section entirely."""
    traj = [_call(_ran(0), script="test -f /root/answer.json")]
    report = check_delivery("done", _CONTRACT, traj)
    assert report.ok and report.as_evidence() == ""


# ── Subtask-scope reuse (absent_required_paths) ───────────────────────────────
# The Worker calls this on a TERMINAL subtask to overturn a Judge SUCCESS whose
# artifact is mechanically absent. Measured on the 47-item skills run: 18 subtasks
# were graded SUCCESS while their own diagnosis said the work was not done, and 9
# lessons were distilled from them.
def test_absent_required_paths_reports_the_tool_observed_absence():
    traj = [_call(_ran(0, "DELIVERY CHECK: still absent — /root/answer.json."))]
    assert absent_required_paths(traj, _CONTRACT) == ["/root/answer.json"]


def test_absent_required_paths_credits_a_later_write():
    """FALSE-POSITIVE GUARD: same last-observation-wins rule as check_delivery."""
    traj = [
        _call(_ran(0, "DELIVERY CHECK: still absent — /root/answer.json.")),
        _call(_ran(0), script="echo x > /root/answer.json"),
    ]
    assert absent_required_paths(traj, _CONTRACT) == []


def test_absent_required_paths_excludes_the_mention_heuristic():
    """Only a real in-rootfs stat may fail a subtask; a guess must not."""
    contract = DeliveryContract(
        required_paths=("/root/never_checked.json",),
        sandbox_tools=("run_task_bash",),
    )
    assert absent_required_paths([_call(_ran(0), script="echo hi")], contract) == []


def test_absent_required_paths_is_a_noop_without_a_contract_or_trajectory():
    """Datasets that declare nothing keep their subtask verdicts untouched."""
    assert absent_required_paths([_call(_ran(0))], None) == []
    assert absent_required_paths(None, _CONTRACT) == []
    assert absent_required_paths([], _CONTRACT) == []


def test_absent_required_paths_ignores_a_fence_only_contract():
    """lifelong's db_bench / knowledge_graph declare no required_paths."""
    assert absent_required_paths(
        [_call(_ran(0, "still absent — /root/answer.json."))],
        DeliveryContract(fence_language="sql", sandbox_tools=("run_sql",)),
    ) == []


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
