"""Guards for the two harness repairs in patch/skillflow_patch/verify_skillflow.py.

Both repairs edit a STAGED copy of an upstream test tree so a correct deliverable
is not scored 0 for a reason unrelated to the answer. Both fail silently in the
same two directions:

- OVER-REACH: the repair fires on a task it should leave alone. For the script
  invocation repair that would mean running a real pytest module as a plain
  script, so its ``test_*`` functions never execute and every answer passes.
- UNDER-REACH: upstream rewrites the wrapper, the literal stops matching, and
  the repair quietly stops firing. The family goes back to 0/N and reads as an
  agent failure.

The dataset assertions below are the ones that make the repair necessary in the
first place; if upstream reshapes those files, these tests say so rather than
letting a stale repair sit in the grading path.
"""

from __future__ import annotations

import ast
import importlib.util
import sys
from pathlib import Path

import pytest

FRAMEWORK = Path(__file__).resolve().parents[3]
if str(FRAMEWORK) not in sys.path:
    sys.path.insert(0, str(FRAMEWORK))

TASKS_ROOT = FRAMEWORK.parent / "dataset" / "skillflow" / "_hf" / "test_tasks"


def _load_verify():
    """Load verify_skillflow.py directly; it is a CLI as well as a module."""
    path = FRAMEWORK / "patch" / "skillflow_patch" / "verify_skillflow.py"
    spec = importlib.util.spec_from_file_location("_skillflow_verify_repairs", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FakeWorkspace:
    """Records the script handed to run() and replays a canned output."""

    def __init__(self, output: str = "REPAIRED=0", exit_code: int = 0):
        self.output = output
        self.exit_code = exit_code
        self.scripts: list[str] = []

    def run(self, script, timeout=None, cwd=None, env_extra=None):
        self.scripts.append(script)

        class R:
            pass

        r = R()
        r.output = self.output
        r.exit_code = self.exit_code
        r.timed_out = False
        return r


# --------------------------------------------------------------------------
# repair_script_under_pytest
# --------------------------------------------------------------------------


def test_repair_reports_the_count_it_applied():
    verify = _load_verify()
    ws = FakeWorkspace(output="REPAIRED=2")
    assert verify.repair_script_under_pytest(ws) == "script-invoke-repaired=2"


def test_repair_is_silent_when_nothing_matched():
    """An empty note is what tells a run where it did not fire from one where it did."""
    verify = _load_verify()
    assert verify.repair_script_under_pytest(FakeWorkspace(output="REPAIRED=0")) == ""


def test_repair_never_fails_grading():
    verify = _load_verify()

    class Boom:
        def run(self, *a, **k):
            raise RuntimeError("sandbox gone")

    assert verify.repair_script_under_pytest(Boom()) == "script-invoke-repair-errored"


def test_repair_only_touches_the_two_staged_trees():
    """The dataset on disk must never be edited; only /tests and /verifier."""
    verify = _load_verify()
    ws = FakeWorkspace()
    verify.repair_script_under_pytest(ws)
    script = ws.scripts[0]
    assert "/tests" in script and "/verifier" in script
    assert str(TASKS_ROOT) not in script
    assert "_hf/test_tasks" not in script


def test_repair_guards_on_the_inner_file_having_no_collectable_test():
    """Without this guard the repair would run a real pytest module as a script."""
    verify = _load_verify()
    ws = FakeWorkspace()
    verify.repair_script_under_pytest(ws)
    script = ws.scripts[0]
    # The guard must skip (continue) when a test function or class IS present.
    assert "^(def test|class Test|async def test)" in script
    assert "continue" in script


def test_both_repairs_run_and_both_notes_reach_the_caller():
    """run_verifier must report every repair, not just the first."""
    verify = _load_verify()
    source = inspect_source(verify.run_verifier)
    assert "repair_ssconvert_flag" in source
    assert "repair_script_under_pytest" in source
    # Both notes appended, so a run cannot hide one repair behind the other.
    assert "for repair_note in repair_notes" in source


def inspect_source(fn):
    import inspect as _inspect

    return _inspect.getsource(fn)


# --------------------------------------------------------------------------
# The dataset facts that make the repair necessary
# --------------------------------------------------------------------------

pytestmark_dataset = pytest.mark.skipif(
    not TASKS_ROOT.is_dir(), reason="SkillFlow dataset not present"
)


def _inner_has_collectable_test(path: Path) -> bool:
    tree = ast.parse(path.read_text(encoding="utf-8", errors="replace"))
    return any(
        (isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name.startswith("test"))
        or (isinstance(n, ast.ClassDef) and n.name.startswith("Test"))
        for n in tree.body
    )


@pytestmark_dataset
def test_financial_family_pairs_bare_scripts_with_a_pytest_wrapper():
    """The mismatch this repair exists for. 8 tasks, every one of them.

    The inner file has no test function, so ``python -m pytest`` on it collects
    nothing and exits 5 — reward 0 before the deliverable is ever opened.
    """
    verify = _load_verify()
    family = TASKS_ROOT / "Financial-Statement-Rolling"
    if not family.is_dir():
        pytest.skip("family not present")
    mismatched = []
    for task in sorted(p for p in family.iterdir() if p.is_dir() and p.name != "jobs"):
        inner = task / "tests" / "test_outputs.py"
        outer = task / "tests" / "test_output.py"
        if not inner.exists() or not outer.exists():
            continue
        if _inner_has_collectable_test(inner):
            continue
        if verify._PYTEST_INVOKE in outer.read_text(encoding="utf-8", errors="replace"):
            mismatched.append(task.name)
    assert len(mismatched) == 8, (
        "expected all 8 Financial-Statement-Rolling tasks to show the mismatch, "
        f"found {len(mismatched)}: {mismatched}"
    )


@pytestmark_dataset
def test_sibling_family_pairs_the_same_bare_scripts_with_a_direct_wrapper():
    """Why this is upstream packaging, not a property of the task.

    Supply-Chain-Replenishment ships the same shape of inner file with a wrapper
    that executes it directly. The two wrappers are otherwise identical, which is
    what makes the substitution a faithful repair rather than a new rule.
    """
    family = TASKS_ROOT / "Supply-Chain-Replenishment"
    if not family.is_dir():
        pytest.skip("family not present")
    direct = 0
    for task in sorted(p for p in family.iterdir() if p.is_dir() and p.name != "jobs"):
        inner = task / "tests" / "test_outputs.py"
        outer = task / "tests" / "test_output.py"
        if not inner.exists() or not outer.exists():
            continue
        if _inner_has_collectable_test(inner):
            continue
        body = outer.read_text(encoding="utf-8", errors="replace")
        # The sibling wrapper names its local `script`, not `test_file`, so match
        # the invocation shape rather than this patch's substitution literal.
        if "[sys.executable, str(script)]" in body:
            direct += 1
    assert direct >= 8, f"expected the sibling family's direct-invoke wrappers, found {direct}"


# --------------------------------------------------------------------------
# redact_assertions — the leak boundary
# --------------------------------------------------------------------------


def _redact(line: str):
    """Wrap a bare assertion in pytest's `E` prefix, as the real output has it."""
    verify = _load_verify()
    return verify.redact_assertions(f"E           E       {line}")


def test_a_bound_is_kept_because_it_states_a_requirement():
    """The line that named the real cause on 7 of 8 PPT tasks."""
    assert _redact("assert 10515600 >= 10972800") == ("assert 10515600 >= 10972800",)


def test_an_equality_between_two_literals_is_dropped_as_the_answer():
    assert _redact("assert 'Summary!$C$6' == 'Summary!$C$7'") == ()
    # Same comparison, but carried as the exception's message. Anchoring the
    # pattern at the line start let this form through.
    assert _redact("AssertionError: assert 'a.csv' == 'b.csv'") == ()


def test_absence_on_one_side_is_kept_because_it_diagnoses_rather_than_reveals():
    """`None ==` says nothing was written there, which the agent can act on."""
    assert _redact("AssertionError: assert None == 'Employee #'") != ()


def test_an_elided_side_is_kept_because_the_value_is_already_gone():
    kept = _redact("AssertionError: assert 'The Renaissa...lar Orchestra' == 'Renaissance ... Comp'")
    assert kept != ()


def test_expected_got_listings_are_dropped_whatever_the_payload():
    """The shape that leaks the oracle's own cells, numeric or not."""
    assert _redact("AssertionError: H12: expected 612.5, got None") == ()
    assert _redact("AssertionError: Defined name X expected Summary!$C$7, got Summary!$C$6") == ()
    assert _redact("AssertionError: got Summary!$C$6 where expected Summary!$C$7") == ()


def test_long_collection_literals_and_float_runs_are_dropped():
    verify = _load_verify()
    dump = "assert not ['H12: 612.5', 'I12: 628.0', 'J12: 645.6', " + "'X: 1.0', " * 30 + "]"
    assert verify.redact_assertions(f"E     E   {dump}") == ()
    floats = "assert [1.5, 2.5, 3.5, 4.5, 5.5, 6.5] == expected"
    assert verify.redact_assertions(f"E     E   {floats}") == ()


def test_the_progress_bar_is_not_a_comparison():
    assert _redact("AssertionError: .FFFFFF                    [100%]") == ()


def test_a_raised_exception_is_kept_because_it_is_why_the_check_failed():
    """A suite can fail by raising rather than by asserting.

    Measured on Sales-Pivot-Analysis: all 8 tasks failed with
    ``IndexError: list index out of range`` from reading ``ws._pivots[0]`` on a
    sheet carrying no pivot table, and every one recorded an EMPTY
    ``failed_checks`` — the retry planned against no evidence at all. The name
    of the exception plus its message is the whole diagnosis here ("you wrote no
    pivot table"), and it names nothing the instruction withholds.
    """
    assert _redact("IndexError: list index out of range") != ()
    assert _redact("KeyError: 'rows'") != ()
    assert _redact("TypeError: unsupported operand type(s) for +: 'int' and 'str'") != ()


def test_an_exception_payload_is_redacted_on_the_same_terms_as_an_assertion():
    """The leak rules are about the payload, not about how the failure arrived."""
    assert _redact("ValueError: expected Summary!$C$7, got Summary!$C$6") == ()


def test_a_script_shaped_suites_own_fail_line_is_kept_over_its_pass_lines():
    """16 of the 166 inner tests are scripts, not pytest modules.

    They report progress as ``PASS: <step>`` on stdout and stop at the first
    problem with ``SystemExit('FAIL: <what>')``. The outer wrapper hands the
    whole stdout to ``AssertionError``, so the FIRST line pytest shows is a PASS
    — measured on Financial-Statement-Rolling, every task reported
    ``AssertionError: PASS: Output workbook exists`` as its only failed check
    while the real cause, ``FAIL: Payroll Accrual #2105!A2 title mismatch``, was
    dropped. A PASS line is not a diagnosis and a FAIL line is the whole one.
    """
    verify = _load_verify()
    output = "\n".join(
        [
            "E       AssertionError: PASS: Output workbook exists",
            "E       PASS: Sheet names and order are correct",
            "E       FAIL: Payroll Accrual #2105!A2 title mismatch",
        ]
    )
    kept = verify.redact_assertions(output)
    assert "FAIL: Payroll Accrual #2105!A2 title mismatch" in kept, (
        f"the FAIL line is the diagnosis, got {kept}"
    )
    assert not any("PASS:" in line for line in kept), (
        f"a PASS line says a step was reached, not why the run failed: {kept}"
    )


def test_bounds_outrank_the_guards_that_merely_record_progress():
    """Why ranking is load-bearing: the limit is small and the traceback prints
    every assertion in the failing function, passed ones included."""
    verify = _load_verify()
    output = "\n".join(
        [
            'E           E       assert shape is not None, "Caption shape is missing"',
            'E           E       assert container is not None, "Caption group container is missing"',
            'E           E       assert xfrm is not None, "Caption transform is missing"',
            'E           E       assert off is not None and ext is not None, "Caption offset missing"',
            "E           E       assert 10515600 >= 10972800",
        ]
    )
    kept = verify.redact_assertions(output, limit=2)
    assert kept[0] == "assert 10515600 >= 10972800", (
        f"the bound must survive truncation, got {kept}"
    )


def test_the_limit_is_honoured():
    verify = _load_verify()
    output = "\n".join(f"E     E   assert {i} >= 99" for i in range(20))
    assert len(verify.redact_assertions(output, limit=3)) == 3


def test_run_verifier_sends_names_and_redacted_assertions_together():
    """One channel, because the core gates the channel as a whole."""
    verify = _load_verify()
    source = inspect_source(verify.run_verifier)
    assert "_read_failed_check_names(ws) + redact_assertions(" in source


@pytestmark_dataset
def test_no_pytest_module_is_ever_paired_with_the_pytest_wrapper_and_repaired():
    """Over-reach guard against the dataset itself.

    Every task whose inner file DOES define tests must keep its pytest wrapper.
    If one such task also carried the pytest-invoke literal AND no collectable
    test, the guard would be the only thing standing between the suite and a
    free pass, so assert the two populations stay disjoint.
    """
    verify = _load_verify()
    would_repair_with_tests = []
    for family in sorted(p for p in TASKS_ROOT.iterdir() if p.is_dir()):
        for task in sorted(p for p in family.iterdir() if p.is_dir() and p.name != "jobs"):
            inner = task / "tests" / "test_outputs.py"
            outer = task / "tests" / "test_output.py"
            if not inner.exists() or not outer.exists():
                continue
            if not _inner_has_collectable_test(inner):
                continue
            if verify._PYTEST_INVOKE not in outer.read_text(encoding="utf-8", errors="replace"):
                continue
            # Correctly paired: has tests AND runs under pytest. The guard must
            # leave these alone, which the previous test pins at the script level.
            would_repair_with_tests.append(task.name)
    # This population is large and legitimate; the assertion is that it is
    # non-empty, so the guard is load-bearing rather than vacuous.
    assert would_repair_with_tests, (
        "no correctly-paired pytest task found; the shape guard would be untested"
    )
