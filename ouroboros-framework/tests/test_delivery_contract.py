"""Deterministic delivery-contract checks (ouroboros/core/delivery.py).

These encode the two failures the LLM Judge missed on lifelong os_interaction:
an answer that is not the gradeable artifact (36 of 84 scored runs), and work
"verified" on the host instead of in the task sandbox (28 more). Both are
mechanical questions, so they get mechanical tests -- including tests that the
checks do NOT fire on well-formed answers, since a false positive here would
downgrade a genuinely correct run.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ouroboros.core.delivery import (  # noqa: E402
    DeliveryContract,
    check_delivery,
    extract_fence,
)
from ouroboros.core.schemas import AgentStep, StepType  # noqa: E402


# ── Contract parsing ─────────────────────────────────────────────────────────
def test_contract_absent_when_context_declares_nothing():
    assert DeliveryContract.from_context(None) is None
    assert DeliveryContract.from_context({}) is None
    assert DeliveryContract.from_context({"item_id": "x"}) is None
    assert DeliveryContract.from_context({"delivery_contract": {}}) is None


def test_contract_parses_declared_fields():
    c = DeliveryContract.from_context({
        "delivery_contract": {
            "fence_language": "bash",
            "required_paths": ["/var/log/app", " "],
            "sandbox_tools": ["run_bash"],
        }
    })
    assert c is not None
    assert c.fence_language == "bash"
    assert c.required_paths == ("/var/log/app",)  # blank dropped
    assert c.sandbox_tools == ("run_bash",)


def test_no_contract_means_no_findings():
    """Datasets that declare nothing must be completely unaffected."""
    report = check_delivery("anything at all", None, [])
    assert report.ok
    assert report.as_evidence() == ""


# ── Fence extraction ─────────────────────────────────────────────────────────
def test_extract_fence_takes_the_last_block():
    """Agents show scratch attempts first; the graders take the last block."""
    text = "try:\n```bash\nfirst\n```\nfinal:\n```bash\nsecond\n```"
    assert extract_fence(text, "bash") == "second"


def test_extract_fence_tolerates_info_string():
    assert extract_fence("```bash title=x\nbody\n```", "bash") == "body"


def test_extract_fence_missing_language():
    assert extract_fence("```python\nprint(1)\n```", "bash") is None
    assert extract_fence("", "bash") is None


# ── Artifact violations ──────────────────────────────────────────────────────
_BASH = DeliveryContract(fence_language="bash")


def test_well_formed_answer_has_no_violations():
    report = check_delivery("Here it is:\n```bash\nmkdir -p /x\n```", _BASH)
    assert report.ok
    assert report.as_evidence() == ""


def test_tool_return_value_as_answer_is_a_violation():
    """The exact shape seen in the failing runs."""
    report = check_delivery("{'stdout': 'Deleted 6 files.\\n', 'returncode': 0}", _BASH)
    assert not report.ok
    assert "no ```bash" in report.violations[0]


def test_bare_path_as_answer_is_a_violation():
    report = check_delivery("/workspace/sea/.git\n", _BASH)
    assert not report.ok


def test_wrong_fence_language_is_reported_distinctly():
    """"Wrong language" is a different fix than "no fence", so say which."""
    report = check_delivery("```python\nos.mkdir('/x')\n```", _BASH)
    assert not report.ok
    assert "not the required" in report.violations[0]


def test_empty_fence_is_a_violation():
    report = check_delivery("```bash\n   \n```", _BASH)
    assert not report.ok
    assert "empty" in report.violations[0]


def test_evidence_text_names_the_consequence():
    """The Judge ignored bare format nits; the evidence must state the stakes."""
    evidence = check_delivery("nope", _BASH).as_evidence()
    assert "VIOLATION" in evidence
    assert "NOT a success" in evidence


# ── Sandbox-verification evidence ────────────────────────────────────────────
_SANDBOX = DeliveryContract(
    fence_language="bash",
    required_paths=("/var/log/app",),
    sandbox_tools=("run_bash",),
)


def _action(tool_name, content, tool_input=None):
    return AgentStep(
        step_type=StepType.ACTION,
        content=content,
        tool_name=tool_name,
        tool_input=tool_input,
    )


def test_path_touched_by_sandbox_tool_is_verified():
    traj = [_action("run_bash", 'run_bash({"script": "ls /var/log/app"})')]
    report = check_delivery("```bash\nls /var/log/app\n```", _SANDBOX, traj)
    assert report.ok
    assert report.unverified_paths == []
    assert report.sandbox_tool_calls == 1


def test_host_only_work_leaves_the_path_unverified():
    """The 28-run failure: real work, wrong machine."""
    traj = [_action("python_executor",
                    'python_executor({"code": "os.makedirs(\'/tmp/app_logs\')"})')]
    report = check_delivery("```bash\nmkdir -p /var/log/app\n```", _SANDBOX, traj)
    assert report.ok, "a malformed-artifact violation must not be claimed here"
    assert report.unverified_paths == ["/var/log/app"]
    assert report.sandbox_tool_calls == 0
    assert "UNVERIFIED IN SANDBOX" in report.as_evidence()


def test_unverified_path_is_not_a_hard_violation():
    """Path matching is heuristic, so it informs but never fails on its own."""
    traj = [_action("python_executor", 'python_executor({"code": "pass"})')]
    report = check_delivery("```bash\nmkdir -p /var/log/app\n```", _SANDBOX, traj)
    assert report.ok
    assert report.violations == []


def test_tool_name_recovered_from_action_text():
    """Some steps carry the call only in `content`, with tool_name unset."""
    traj = [AgentStep(step_type=StepType.ACTION,
                      content='run_bash({"script": "touch /var/log/app/x"})')]
    report = check_delivery("```bash\ntouch /var/log/app/x\n```", _SANDBOX, traj)
    assert report.unverified_paths == []
    assert report.sandbox_tool_calls == 1


def test_tool_input_field_is_searched_too():
    traj = [_action("run_bash", "run_bash(...)", {"script": "cd /var/log/app"})]
    report = check_delivery("```bash\ncd /var/log/app\n```", _SANDBOX, traj)
    assert report.unverified_paths == []


def test_path_check_skipped_without_a_trajectory():
    report = check_delivery("```bash\nx\n```", _SANDBOX, None)
    assert report.ok and report.unverified_paths == []


# ── Loader wiring ────────────────────────────────────────────────────────────
def test_lifelong_loader_declares_contracts_per_subset():
    from patch.lifelong_patch.dataloader.lifelong_loader import LifelongAgentBenchLoader

    os_task = LifelongAgentBenchLoader._row_to_task(
        LifelongAgentBenchLoader.__new__(LifelongAgentBenchLoader),
        "os_interaction",
        {"sample_index": 0, "instruction": "Process logs in /var/log/app",
         "initialization_command_item": {"script": "mkdir -p /var/log/app"}},
    )
    contract = DeliveryContract.from_context(os_task.context)
    assert contract is not None
    assert contract.fence_language == "bash"
    assert contract.sandbox_tools == ("run_bash",)
    assert "/var/log/app" in contract.required_paths

    db_task = LifelongAgentBenchLoader._row_to_task(
        LifelongAgentBenchLoader.__new__(LifelongAgentBenchLoader),
        "db_bench",
        {"sample_index": 1, "instruction": "Insert a row", "table_info": {}},
    )
    db_contract = DeliveryContract.from_context(db_task.context)
    assert db_contract is not None and db_contract.fence_language == "sql"


def test_absolute_path_extraction_drops_noise():
    from patch.lifelong_patch.dataloader.lifelong_loader import LifelongAgentBenchLoader

    paths = LifelongAgentBenchLoader._absolute_paths(
        "Copy /etc/app.conf to /backup/app.conf.bak using /bin/bash, not /tmp."
    )
    assert "/etc/app.conf" in paths
    assert "/backup/app.conf.bak" in paths
    # /tmp is where the agent wrongly substituted; /bin/bash is incidental.
    assert "/tmp" not in paths
    assert "/bin/bash" not in paths


# ── Patch terminal-answer discipline + Judge hook wiring ─────────────────────
def test_lifelong_terminal_sections_are_required_before_the_artifact():
    """The two prose sections are what this domain's Executor bounces on.

    The ARTIFACT is not re-checked there: check_delivery above already grades it
    against the task's own fence language, which is the stricter check.
    """
    from patch.lifelong_patch.executor import missing_sections

    complete = (
        "VERIFIED_WHERE: ran run_bash against /etc/app.conf in the task sandbox.\n"
        "FINAL_STATE: the file now has mode 0644 and one backup beside it.\n\n"
        "```bash\nchmod 644 /etc/app.conf\n```"
    )
    assert missing_sections(complete) == ()
    assert missing_sections("```bash\nchmod 644 /etc/app.conf\n```") == (
        "VERIFIED_WHERE", "FINAL_STATE",
    )
    # A header answered with a placeholder does not count as filled.
    assert "FINAL_STATE" in missing_sections(
        "VERIFIED_WHERE: ran run_bash against /etc/app.conf.\nFINAL_STATE: N/A\n"
    )


def test_judge_delivery_hook_is_spliced_as_its_own_block():
    from ouroboros.core import patch as patch_mod
    from ouroboros.core.prompts import build_judge_task_grade_system

    patch_mod.register_addendums("t", {"judge_delivery_checks": "DOMAIN RULE XYZ"})
    try:
        text = build_judge_task_grade_system()
        assert "DOMAIN RULE XYZ" in text
        assert "\n\nDOMAIN RULE XYZ" in text, "must be a standalone block"
        assert "{judge_delivery_checks}" not in text
    finally:
        patch_mod.register_addendums("t", {})


def test_placeholder_is_removed_when_no_patch_supplies_it():
    from ouroboros.core import patch as patch_mod
    from ouroboros.core.prompts import build_judge_task_grade_system

    patch_mod.register_addendums("t", {})
    try:
        text = build_judge_task_grade_system()
        assert "{judge_delivery_checks}" not in text
        assert "{judge_grade_examples}" not in text
    finally:
        patch_mod.register_addendums("t", {})


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
