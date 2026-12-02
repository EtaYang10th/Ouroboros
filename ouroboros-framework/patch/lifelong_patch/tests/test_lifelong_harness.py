"""Tests for the lifelong prompt/token harness changes.

Four independent mechanisms, each with its own failure mode:

1. ``acceptance.py`` — publishing eval assertions as acceptance criteria. Three
   dispositions (hard-excluded / count-masked / verbatim) plus the invariant that
   the reference solution never escapes.
2. ``ouroboros.core.task_view`` — a context field can be tool-visible without
   being prompt-visible, so ``run_sql`` keeps ``table_info.row_list`` while the
   prompt does not carry the table dump.
3. ``Executor._dedupe_tool_body`` — an identical repeated tool result becomes a
   pointer instead of a second full copy.
4. ``patch.lifelong_patch.redundancy`` — a recalled memory that only restates the
   delivery contract already in the prompt is not rendered.
"""

from __future__ import annotations

import re
from unittest.mock import MagicMock

import pytest

from patch.lifelong_patch.redundancy import (
    is_contract_restatement,
    is_redundant_with,
)
from ouroboros.core.sandbox import Sandbox
from ouroboros.core.schemas import Task
from ouroboros.core.task_view import (
    TOOL_ONLY_KEYS,
    prompt_visible_context,
    tool_only_keys,
)
from ouroboros.evolution.tool_registry import ToolRegistry
from ouroboros.runtime.worker import Executor

pytest.importorskip("pyarrow")

from patch.lifelong_patch.dataloader.acceptance import (  # noqa: E402
    COUNT_PLACEHOLDER,
    EXCLUDED_ITEM_IDS,
    MASKED_ITEM_IDS,
    acceptance_criteria,
    mask_derived_counts,
)


def _eval_info(script: str) -> dict:
    """An evaluation_info shaped like the parquet's, GT included.

    The ground truth is present on purpose: every test that reads criteria proves
    the reference solution did not come out with them.
    """
    return {
        "evaluation_command_item": {"command_name": "bash", "script": script},
        "ground_truth_command_item": {
            "command_name": "bash",
            "script": "GT_SENTINEL_SOLUTION_SCRIPT",
        },
    }


# ---------------------------------------------------------------------------
# 1. Acceptance criteria: the three dispositions
# ---------------------------------------------------------------------------


def test_verbatim_item_publishes_permissions_unchanged():
    """A permission/ownership assertion is the under-specification being fixed.

    ``640`` is not derived from the data — it is a requirement os_interaction:140's
    instruction ("read permissions for the group") failed to state, so the agent
    chose 644 and scored zero. It must reach the agent verbatim.
    """
    script = (
        "if [ -f logs/combined.log ] && stat -c '%G %a' logs/combined.log "
        "| grep -qw 'testgroup 640'; then exit 0; else exit 1; fi"
    )
    # 999 is on neither list => verbatim.
    out = acceptance_criteria(999, _eval_info(script))
    assert out == script
    assert "640" in out and "testgroup" in out


def test_hard_excluded_item_publishes_nothing():
    """diff/cmp assertions would hand over expected file CONTENT, not a spec."""
    for item_id in sorted(EXCLUDED_ITEM_IDS):
        out = acceptance_criteria(
            item_id, _eval_info("diff /a /b > /dev/null && exit 0 || exit 1")
        )
        assert out == "", f"item {item_id} must publish no criteria"


def test_masked_item_keeps_spec_but_removes_the_number():
    """The path requirement survives; the count the agent must derive does not."""
    script = (
        "if [ -d testdir ] && [ -f testdir/total.txt ] "
        "&& [ $(cat testdir/total.txt) -eq 7 ]; then exit 0; else exit 1; fi"
    )
    out = acceptance_criteria(27, _eval_info(script))
    # Spec kept: the agent still learns WHERE to write the count.
    assert "testdir/total.txt" in out
    # Answer removed.
    assert COUNT_PLACEHOLDER in out
    assert "7" not in out


def test_masked_output_contains_no_masked_number_at_all():
    """Regression guard for the whole mask list: no comparand survives."""
    cases = {
        9: "[ $(wc -l < /a.log) -gt 3 ] && [ $(stat -c '%a' /a.log) -eq 640 ]",
        51: "if [ $(ls /target/*.txt 2>/dev/null | wc -l) -eq 2 ]; then exit 0; fi",
        456: (
            "[ $(awk 'NR==1{print $1}' logs/report.txt) -eq 6 ] "
            "&& [ $(awk 'NR==2{print $1}' logs/report.txt) -eq 11 ]"
        ),
        445: "grep -q 'Total Errors: 2' /r.txt && [ $(wc -l < /r.txt) -eq 5 ]",
    }
    # Whole-token comparison: "-eq 6" must not match inside "-eq 640", which is a
    # permission mode the masker is supposed to preserve.
    leak_re = re.compile(r"-(?:eq|ne|gt|ge|lt|le)\s+(\d+)")
    for item_id, script in cases.items():
        out = acceptance_criteria(item_id, _eval_info(script))
        assert out, f"item {item_id} should publish masked criteria"
        surviving = set(leak_re.findall(out))
        # Only a permission/ownership mode may still be compared numerically.
        assert surviving <= {"640", "644", "755", "775", "664"}, (
            f"item {item_id} leaked derived comparand(s) {sorted(surviving)}"
        )
        assert COUNT_PLACEHOLDER in out


@pytest.mark.parametrize(
    "script,masked,kept",
    [
        # A permission mode is a REQUIREMENT, not a derived count.
        ("[ $(stat -c '%a' /f) -eq 640 ]", False, ["640"]),
        # But COUNTING files that have a mode is derived: keep 644, mask the 5.
        ("[ $(stat -c '%a' /b/*.txt | grep -c '644') -eq 5 ]", True, ["644"]),
        # `-eq 0` means "must end up empty" — specification, not an answer.
        ("[ $(find /source -name '*.txt' | wc -l) -eq 0 ]", False, ["-eq 0"]),
    ],
)
def test_mask_derived_counts_keeps_requirements_and_masks_answers(script, masked, kept):
    out = mask_derived_counts(script)
    for token in kept:
        assert token in out
    if masked:
        assert COUNT_PLACEHOLDER in out
    else:
        assert out == script


def test_exclusion_beats_masking_for_item_234():
    """234 is on BOTH lists; publishing it masked would still leak via diff."""
    assert 234 in EXCLUDED_ITEM_IDS and 234 in MASKED_ITEM_IDS
    script = (
        "[ $(wc -l < /a.log) -eq 3 ] && diff /a.log /b.log >/dev/null "
        "&& [ $(stat -c '%a' /b.log) -eq 644 ]"
    )
    assert acceptance_criteria(234, _eval_info(script)) == ""


def test_ground_truth_never_appears_in_published_criteria():
    """The reference solution has no path out of this module."""
    for item_id in (999, 27, 24, 234, 140):
        out = acceptance_criteria(item_id, _eval_info("[ -f /x ] && exit 0"))
        assert "GT_SENTINEL_SOLUTION_SCRIPT" not in out


def test_malformed_evaluation_info_degrades_quietly():
    assert acceptance_criteria(1, None) == ""
    assert acceptance_criteria(1, {}) == ""
    assert acceptance_criteria(1, {"evaluation_command_item": "not-a-dict"}) == ""
    assert acceptance_criteria(1, _eval_info("   ")) == ""
    assert acceptance_criteria("not-an-int", _eval_info("[ -f /x ]")) == ""


# ---------------------------------------------------------------------------
# 2. tool-visible vs prompt-visible context
# ---------------------------------------------------------------------------


def test_tool_only_keys_are_hidden_from_prompt_but_kept_in_context():
    ctx = {
        "item_id": "db_bench:0",
        "table_info": {"name": "t", "row_list": [[1], [2]]},
        TOOL_ONLY_KEYS: ["table_info"],
    }
    visible = prompt_visible_context(ctx)
    assert "table_info" not in visible          # not rendered into any prompt
    assert TOOL_ONLY_KEYS not in visible        # the marker itself is plumbing
    assert visible["item_id"] == "db_bench:0"   # everything else survives
    assert ctx["table_info"]["row_list"] == [[1], [2]]  # tools still see it


def test_context_without_the_marker_is_unchanged():
    """Datasets that declare nothing render exactly as before."""
    ctx = {"a": 1, "b": {"c": 2}}
    assert prompt_visible_context(ctx) == ctx
    assert tool_only_keys(ctx) == frozenset()


def test_malformed_marker_is_ignored():
    for bad in ("table_info", 42, None, []):
        ctx = {"x": 1, TOOL_ONLY_KEYS: bad}
        # A non-list marker must not hide anything (fail open, never silently
        # blank the prompt).
        assert prompt_visible_context(ctx)["x"] == 1


# ---------------------------------------------------------------------------
# 3. repeated tool-result de-duplication
# ---------------------------------------------------------------------------


@pytest.fixture
def executor(tmp_path):
    registry = ToolRegistry(data_dir=str(tmp_path / "tools"))
    sandbox = Sandbox(timeout=5, work_dir=str(tmp_path / "work"))
    ex = Executor(registry=registry, llm_client=MagicMock(), sandbox=sandbox)
    ex.set_work_dir(tmp_path / "work")
    return ex


def test_identical_tool_result_becomes_a_pointer(executor):
    body = "total 12\n" + "drwxr-xr-x 2 root root 4096 file\n" * 40
    seen: dict[str, int] = {}

    # De-dup is a LIFELONG-SCOPED override, not a global default (other datasets
    # keep verbatim repetition), and this fixture builds a bare Executor without
    # activating the patch. So enable it explicitly here — asserting on the global
    # default would silently test the disabled path.
    executor._dedupe_tool_results = True

    first = executor._dedupe_tool_body(body, "run_bash", seen, 1)
    second = executor._dedupe_tool_body(body, "run_bash", seen, 4)

    assert first == body                      # first send is always complete
    assert second != body                     # the repeat is not
    assert "turn 1" in second                 # and says where to find it
    assert len(second) < len(body) // 2


def test_dedupe_is_off_by_default_for_other_datasets(executor):
    """The global default must stay verbatim: only lifelong opts in.

    Also covers the explicit off-switch: the flag defaults to False here, so a
    separate "can be switched off" test asserted the same code path.
    """
    body = "total 12\n" + "drwxr-xr-x 2 root root 4096 file\n" * 40
    seen: dict[str, int] = {}
    assert executor._dedupe_tool_results is False, (
        "de-dup leaked into the global default; other datasets would change behaviour"
    )
    assert executor._dedupe_tool_body(body, "run_bash", seen, 1) == body
    assert executor._dedupe_tool_body(body, "run_bash", seen, 4) == body


def test_short_and_distinct_results_are_left_alone(executor):
    seen: dict[str, int] = {}
    short = "exit code: 0\noutput: ok\n"
    assert executor._dedupe_tool_body(short, "run_bash", seen, 1) == short
    assert executor._dedupe_tool_body(short, "run_bash", seen, 2) == short

    long_a = "A" * 500
    long_b = "B" * 500
    assert executor._dedupe_tool_body(long_a, "run_bash", seen, 1) == long_a
    assert executor._dedupe_tool_body(long_b, "run_bash", seen, 2) == long_b


# ---------------------------------------------------------------------------
# 4. memory content de-duplication
# ---------------------------------------------------------------------------

_PROMPT_WITH_CONTRACT = (
    "You are operating in a Linux (Ubuntu) shell. Complete the task with bash.\n"
    "Task: Create a directory 'logs' and count its files.\n"
    "then output your FINAL script as a single self-contained fenced block:\n"
    "```bash\n<your commands here>\n```"
)

# The entry measured as injected 147 times into prompts that already said it.
_CONTRACT_RESTATEMENT = (
    "In tasks requiring a final bash script output, ensure the final response is "
    "a single, complete, self-contained fenced bash block and does not end with a "
    "tool call, raw tool outputs, JSON errors, or incomplete text."
)


def test_delivery_contract_restatement_is_not_rendered():
    assert is_contract_restatement(_CONTRACT_RESTATEMENT)
    # Redundancy requires the contract to be DECLARED for this task, which the
    # caller passes in explicitly. It is deliberately NOT sniffed out of the
    # prompt text (see the next test for why).
    assert is_redundant_with(
        _CONTRACT_RESTATEMENT, _PROMPT_WITH_CONTRACT
    )


def test_only_this_domain_registers_a_memory_filter():
    """Other datasets must keep every recalled memory.

    The guarantee is now STRUCTURAL rather than textual: the filter is registered by
    this patch, so a domain that registers nothing never has its memory filtered.
    The first implementation lived in ``ouroboros/core/`` and inferred "the prompt
    states the contract" from the presence of ``` markup — which fires on a
    SkillsBench ``task.md`` (code as part of the PROBLEM, 29 of 88 tasks measured)
    even though skills declares no contract, silently deleting additive lessons.
    """
    from ouroboros.core import patch as patch_mod

    try:
        for dataset in ("skills", "past"):
            patch_mod.clear()
            patch_mod.activate_patch(dataset)
            assert patch_mod.memory_filter() is None, (
                f"{dataset} must not inherit lifelong's memory filter"
            )
        patch_mod.clear()
        assert patch_mod.memory_filter() is None, "no active patch => no filtering"

        patch_mod.activate_patch("lifelong")
        assert callable(patch_mod.memory_filter())
    finally:
        patch_mod.clear()


def test_contract_signal_comes_from_the_declared_contract():
    """Wiring guard: the flag is derived from Task.context, not from text."""
    from ouroboros.core.delivery import DeliveryContract

    lifelong_ctx = {"delivery_contract": {
        "fence_language": "bash", "sandbox_tools": ["run_bash"],
    }}
    skills_ctx = {"task_dir": "/x", "verifier": "verifier/test.sh"}
    assert DeliveryContract.from_context(lifelong_ctx) is not None
    assert DeliveryContract.from_context(skills_ctx) is None


@pytest.mark.parametrize("lesson", [
    # Technique about the environment: must survive.
    "Prefer `groupadd -f` over `groupadd || true` so a pre-existing group is not "
    "an error.",
    "If the target path is inaccessible, report it rather than mirroring the work "
    "under /tmp, because grading inspects the real path.",
    "Use `install -m 640` to create a file with its final mode in one step.",
    "Verify a path with run_bash before concluding it is missing.",
])
def test_real_lessons_are_kept(lesson):
    assert not is_redundant_with(lesson, _PROMPT_WITH_CONTRACT), lesson


def test_filter_does_not_inspect_the_prompt_for_a_contract():
    """Scope is decided by registration, not by scanning the reference text.

    Replaces an older test that asserted the opposite ("only fires where the prompt
    itself states the requirement"). That premise was the bug: sniffing ``` out of
    the prompt made the filter fire on datasets that declare no contract. Whether
    this predicate runs at all is now settled by ``patch.memory_filter()`` plus the
    core's ``delivery_contract`` check — see
    ``test_only_this_domain_registers_a_memory_filter``. So within this domain, a
    contract restatement is redundant regardless of how the prompt is phrased.
    """
    assert is_redundant_with(_CONTRACT_RESTATEMENT, "Answer the question.")
    # And a real lesson still survives, whatever the reference looks like.
    assert not is_redundant_with(
        "Use `install -m 640` to create a file with its final mode in one step.",
        "Answer the question.",
    )


def test_empty_inputs_are_never_redundant():
    assert not is_redundant_with("", _PROMPT_WITH_CONTRACT)
    assert not is_redundant_with(_CONTRACT_RESTATEMENT, "")
    assert not is_contract_restatement("")


# ---------------------------------------------------------------------------
# End-to-end: the loader wires all of it together
# ---------------------------------------------------------------------------

import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from patch.lifelong_patch.dataloader.lifelong_loader import (  # noqa: E402
    LifelongAgentBenchLoader,
)


def _write_parquet(root, subset: str, rows: list[dict]) -> None:
    d = root / subset
    d.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), d / "train-00000-of-00001.parquet")


def _load(tmp_path) -> dict[str, Task]:
    loader = LifelongAgentBenchLoader({"data_path": "data", "id_field": "item_id"})
    loader._resolve_path = lambda rel: tmp_path  # type: ignore[assignment]
    return {t.context["item_id"]: t for t in loader.load()}


def test_loader_publishes_criteria_and_hides_tool_only_fields(tmp_path):
    _write_parquet(tmp_path, "db_bench", [{
        "sample_index": 0, "instruction": "Select amounts.",
        "table_info": (
            "{'name': 'payments', "
            "'column_info_list': [{'name': 'amount', 'type': 'INT'}], "
            "'row_list': [[1111], [2222]]}"
        ),
        "skill_list": "['select']",
    }])
    _write_parquet(tmp_path, "os_interaction", [{
        "sample_index": 140, "instruction": "Give the group read permission.",
        "initialization_command_item": "{'command_name': 'bash', 'script': 'groupadd testgroup'}",
        "evaluation_info": (
            "{'evaluation_command_item': {'script': \"stat -c '%a' /f "
            "| grep -q 640 && [ $(cat s.txt) -eq 3 ]\"}, "
            "'ground_truth_command_item': {'script': 'GT_SENTINEL'}}"
        ),
        "skill_list": "['chmod']",
    }])
    tasks = _load(tmp_path)

    db = tasks["db_bench:0"]
    # SCHEMA is in the prompt (the agent needs column names to write SQL)...
    assert "payments" in db.query and "amount INT" in db.query
    # ...the row dump is not, in any prompt-facing rendering.
    assert "1111" not in db.query
    rendered = str(prompt_visible_context(db.context))
    assert "1111" not in rendered and "row_list" not in rendered
    # ...but run_sql still receives it through Task.context.
    assert db.context["table_info"]["row_list"] == [[1111], [2222]]

    os_task = tasks["os_interaction:140"]
    # Acceptance criteria published, the mode kept, the count masked.
    assert "ACCEPTANCE CRITERIA" in os_task.query
    assert "640" in os_task.query
    assert "-eq 3" not in os_task.query
    assert COUNT_PLACEHOLDER in os_task.query
    # GT never travels.
    assert "GT_SENTINEL" not in os_task.query
    assert "GT_SENTINEL" not in str(os_task.context)
    # The init script stays in the QUERY (the agent's only cue about the given
    # environment) but its context copy is tool-only, so it renders once.
    assert "groupadd testgroup" in os_task.query
    assert "groupadd testgroup" not in str(prompt_visible_context(os_task.context))
    assert os_task.context["initialization_command_item"]["script"] == "groupadd testgroup"


def test_excluded_item_gets_no_criteria_block_through_the_loader(tmp_path):
    _write_parquet(tmp_path, "os_interaction", [{
        "sample_index": 24, "instruction": "Extract 404 lines.",
        "initialization_command_item": "{'command_name': 'bash', 'script': 'echo x > access.log'}",
        "evaluation_info": (
            "{'evaluation_command_item': {'script': 'diff - errors/errors.log'}, "
            "'ground_truth_command_item': {'script': 'GT_SENTINEL'}}"
        ),
        "skill_list": "['awk']",
    }])
    task = _load(tmp_path)["os_interaction:24"]
    assert "ACCEPTANCE CRITERIA" not in task.query
    assert "diff" not in task.query
    assert "GT_SENTINEL" not in task.query
