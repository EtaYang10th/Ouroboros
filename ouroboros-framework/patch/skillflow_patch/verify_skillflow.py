#!/usr/bin/env python3
"""Offline verifier for SkillFlow (166 workflow tasks), rootless backend.

Reproduces the official SkillFlow check without a docker daemon (unavailable on
this K8s pod). For each task it:

  1. reattaches the workspace the agent actually worked in — the writable rootfs
     ``run_task_bash`` created at
     ``<work_dir>/skillflow-sandbox-<run_id>/rootfs/``. THIS is the submission:
     grading opens the deliverable file inside that rootfs, not the agent's
     written answer. The ``run_id`` comes from the trajectory the item was read
     from (see ``traj_run_id``), so ``--traj <dir>`` selects that run's ARTIFACT
     and not merely its file list;
  2. clones it (so grading never mutates the agent's result), copies in the
     task's ``tests/`` as ``/verifier`` and (for the oracle control)
     ``solution/`` as ``/oracle`` — both absent from the agent's environment by
     construction, since the shimmed build context mirrors ``environment/`` only;
  3. runs ``/verifier/test.sh`` FROM THE TASK WORKDIR, under the task's own
     declared ``[verifier].timeout_sec``, and reads the reward from
     ``/logs/verifier/reward.txt``.

Reward semantics: reward.txt is read VERBATIM and is the only scoring channel.
Every SkillFlow ``test.sh`` writes a literal 1 or 0 there from its pytest exit
code, so the distribution is binary by the suite's own design. ``ctrf.json`` is
read too but only as a DIAGNOSTIC (``tests=P/T`` in the note): the suite's outer
test is a single wrapper case, so deriving a fraction from it would report
1/1-vs-0/1 as partial credit that upstream does not award.

The cwd is part of the grading contract. ``test.sh`` resolves its own test file
relatively (``$(dirname ${BASH_SOURCE[0]})/test_output.py``) and the inner suite
reads the deliverable by absolute path, but it also does ``cd /root`` when that
directory exists — so the workdir passed here is what a relatively-resolved
artifact would be found against. Running from ``/verifier`` instead is the failure
mode that silently zeroes a correct answer on the sibling SkillsBench suite.

ENV: the graded shell is given the ENV the BUILD ended on
(``taskenv.read_env_marker``), for the verifier run AND for the oracle run. 8 of
the 166 images install their dependencies into ``/opt/venv`` and put it on PATH;
without the marker the grader's ``python3`` resolves to the system one, the task's
packages are gone, and that reads as a wrong answer rather than as a missing
environment. The oracle run needs it for the same reason and for one more: an
oracle graded under a different environment than the agent is no longer a control.

The environment is BUILT ONCE by ``ouroboros.core.taskenv`` through this patch's
``base_SOP/tools/_taskenv.py`` and shared with the agent's tool, so the practised
environment and the graded one cannot drift.

KNOWN UPSTREAM DEFECT: in ``Sales-Pivot-Analysis``, 4 of 8 tasks fail their own
verifier when run against ``solution/solve.sh`` — the reference solution omits
columns its own instruction requires. That is a ceiling on those items, not a
sandbox problem; ``--oracle`` is the control that tells the two apart.

Tasks whose agent workspace is missing are reported as ``no-workspace`` and
EXCLUDED from the denominator: that is not evidence about the agent. A task the
agent ran but got wrong scores 0 and DOES count.

Usage (from the framework root):
  python3 patch/skillflow_patch/verify_skillflow.py
  python3 patch/skillflow_patch/verify_skillflow.py --item OCR-Data-Extraction__task_family_ecommerce_orders
  python3 patch/skillflow_patch/verify_skillflow.py --family OCR-Data-Extraction --oracle
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import shlex
import sys
from pathlib import Path

# <root>/code/ouroboros-framework/patch/skillflow_patch/ -> <root>
_HERE = Path(__file__).resolve().parent
_FRAMEWORK_ROOT = _HERE.parent.parent
_DATA_ROOT = _FRAMEWORK_ROOT.parents[1]
if str(_FRAMEWORK_ROOT) not in sys.path:
    sys.path.insert(0, str(_FRAMEWORK_ROOT))

#: Where the dataset landed. Deeper than the plan's ``dataset/skillflow/tasks``
#: because the HF snapshot keeps its own ``_hf/test_tasks`` layout and moving
#: 1.6GB to flatten it would mean maintaining two copies.
_TASKS_ROOT = _DATA_ROOT / "dataset" / "skillflow" / "_hf" / "test_tasks"
_SEA_CACHE = Path(os.environ.get("OURO_SANDBOX_CACHE_DIR", "/tmp/sea/cache"))
_RESULTS_DIR = _FRAMEWORK_ROOT / "results" / "skillflow"

_TOOLS_DIR = _HERE / "base_SOP" / "tools"
_TASKENV_PATH = _TOOLS_DIR / "_taskenv.py"
_TOOL_PATH = _TOOLS_DIR / "run_task_bash.py"

# Fallback only. The operative value is the task's OWN [verifier].timeout_sec
# (300 or 600 across the 166), read per task by `verifier_timeout()`.
_DEFAULT_VERIFIER_TIMEOUT = 300
_ORACLE_TIMEOUT = 1800

#: The suite's fixed denominator, for a leaderboard-comparable mean.
SUITE_SIZE = 166


def _load(path: Path, name: str):
    """Load a module by path (these scripts run as standalone CLIs)."""
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} not found. The verifier shares the agent-side task-environment "
            f"builder so the graded environment cannot drift from the practised "
            f"one; the skillflow patch must be present."
        )
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_TASKENV_CACHE = None


def taskenv():
    """The shared task-environment module (loaded by path, cached per process)."""
    global _TASKENV_CACHE
    if _TASKENV_CACHE is None:
        _TASKENV_CACHE = _load(_TASKENV_PATH, "_ouro_skillflow_taskenv_shared")
    return _TASKENV_CACHE


def taskpkg():
    """This patch's layout/shim module."""
    from patch.skillflow_patch import taskpkg as mod

    return mod


def build_env(ws) -> dict[str, str]:
    """The ENV the task's Dockerfile ended on, as the build itself saw it.

    Read from the rootfs the grading clone inherited, so the graded shell starts
    where the built one did. Without it a task whose image installs a venv and
    puts it on PATH is graded with the sandbox's default PATH: the verifier's own
    ``python3`` resolves to the system one and the task's packages are gone, which
    reads as a wrong answer rather than as a missing environment. Values are
    already expanded — passed through verbatim, never expanded a second time.
    """
    return taskenv().read_env_marker(getattr(ws, "root", ""))


def traj_run_id(traj_dir: Path, item_id: str) -> str:
    """The ``run_id`` recorded in this item's trajectory, or "" if there is none.

    ``run_eval`` saves ``Task.context`` verbatim into the trajectory JSON, so the
    run that produced an answer is on disk next to the answer. Reading it here is
    what makes ``--traj <dir>`` select the right WORKSPACE and not just the right
    file list.
    """
    fp = Path(traj_dir) / f"{item_id}.json"
    if not fp.is_file():
        return ""
    try:
        with fp.open("r", encoding="utf-8", errors="replace") as handle:
            ctx = json.load(handle).get("context") or {}
    except (OSError, ValueError):
        return ""
    return str(ctx.get("run_id") or "").strip() if isinstance(ctx, dict) else ""


def agent_rootfs(te, tool, item_id: str, run_id: str = "") -> Path | None:
    """The writable rootfs THIS RUN's agent left behind, or None.

    Two routes, in order:

    1. the per-run MANIFEST the tool published (``skillflow-runs/<run>/<item>.json``).
       A lookup, so grading does not have to reconstruct a path from the same
       inputs the runtime used — re-derivation is what lets one run be graded on
       another's bytes, and it also breaks whenever the run's ``work_dir`` was not
       the default the verifier assumes.
    2. re-derivation through the tool's own ``workspace_dir``, for a run whose
       manifest is missing (pruned, or a direct unscoped call).
    """
    recorded = manifest_rootfs(te, tool, item_id, run_id)
    if recorded is not None:
        return recorded
    ctx = {"item_id": item_id, "work_dir": str(_SEA_CACHE / te.slug(item_id)),
           "run_id": run_id}
    root = tool.workspace_dir(te, item_id, ctx) / "rootfs"
    return root if (root / "bin").exists() else None


def manifest_rootfs(te, tool, item_id: str, run_id: str) -> Path | None:
    """The rootfs this run RECORDED for this item, if the record is still valid."""
    try:
        fp = tool.manifest_path(te, run_id, item_id)
        entry = json.loads(Path(fp).read_text(encoding="utf-8"))
    except (OSError, ValueError, AttributeError):
        return None
    if not isinstance(entry, dict) or entry.get("item_id") != item_id:
        return None
    root = Path(str(entry.get("rootfs") or ""))
    return root if root.name and (root / "bin").exists() else None


def workspace_owner(rootfs: Path) -> dict:
    """The ``state.json`` ``run_task_bash`` published beside this rootfs.

    Used only to CONFIRM ownership after resolving the path, so a mismatch is
    reported rather than silently graded.
    """
    fp = Path(rootfs).parent / "state.json"
    try:
        value = json.loads(fp.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def _read_reward(ws) -> float | None:
    """Read /logs/verifier/reward.txt from inside the rootfs. THE score.

    Deliberately verbatim, with NO ctrf.json fallback. Every SkillFlow test.sh
    writes exactly this file from its own pytest exit code, so it is the single
    authoritative channel; deriving anything else would be our number, not the
    benchmark's.
    """
    f = ws.root / "logs" / "verifier" / "reward.txt"
    if not f.exists():
        return None
    try:
        return float(f.read_text().strip())
    except (ValueError, OSError):
        return None


def _read_ctrf(ws) -> tuple[int, int] | None:
    """(passed, total) from /logs/verifier/ctrf.json — DIAGNOSTIC ONLY.

    Never feeds the score. It answers a different question that a binary
    reward.txt cannot: did a 0 mean "the verifier never ran" or "it ran and the
    assertion failed"? The grading clone is discarded at the end of
    ``verify_task``, so this has to be read here or not at all.
    """
    f = ws.root / "logs" / "verifier" / "ctrf.json"
    if not f.exists():
        return None
    try:
        summary = json.loads(f.read_text())["results"]["summary"]
        return int(summary["passed"]), int(summary["tests"])
    except (ValueError, OSError, KeyError, TypeError):
        return None


def _read_failed_check_names(ws) -> tuple[str, ...]:
    """Names of the checks that did NOT pass, from ctrf.json ``results.tests[]``.

    NAMES ONLY, never a message or an expected value — pytest puts the assertion
    diff in ``message``, and for this suite that diff is a cell-by-cell dump of
    the oracle spreadsheet, i.e. the answer key. Whether even the names reach the
    agent stays the core's decision (``verifier.expose_failed_check_names``, off
    for this dataset); this function only makes them available so the core has
    something to gate, and so they land in the trajectory for case study.
    """
    f = ws.root / "logs" / "verifier" / "ctrf.json"
    if not f.exists():
        return ()
    try:
        tests = json.loads(f.read_text())["results"]["tests"]
    except (ValueError, OSError, KeyError, TypeError):
        return ()
    if not isinstance(tests, list):
        return ()
    out: list[str] = []
    for t in tests:
        if not isinstance(t, dict):
            continue
        # Anything not explicitly passed is worth naming: "failed", "error" and
        # "skipped" are all reasons the item did not score.
        if str(t.get("status") or "").lower() != "passed":
            name = str(t.get("name") or "").strip()
            if name:
                out.append(name)
    return tuple(out)


#: An assertion line longer than this is not a bound, it is a dump. Chosen from the
#: measured distribution over one full suite's failures: 593 of 623 assertion lines
#: are under 100 characters and name a single comparison; the tail that exceeds it
#: is where a per-cell expected/got listing appears.
_ASSERT_MAX_CHARS = 200

#: Shapes that mean the message is quoting the answer key rather than a threshold.
#:
#: The ``expected ... got`` pattern is matched for ANY payload, not just numbers.
#: A suite that reports ``expected Summary!$C$7, got Summary!$C$6`` is handing over
#: the cell the oracle used, which is exactly the kind of thing the instruction
#: deliberately does not state. Dropping the whole line loses a useful hint, and
#: that is the intended trade: the equality line right beside it
#: (``assert 'Summary!$C$6' == 'Summary!$C$7'``) is a different shape and is
#: covered by ``_EQUALITY_LEAK`` below.
_LEAK_SHAPES = (
    re.compile(r"[\[\{][^\]\}]{120,}"),
    re.compile(r"(?:\d+\.\d+[,\s]+){4,}"),
    re.compile(r"\bexpected\b.{0,80}?\bgot\b", re.I | re.S),
    re.compile(r"\bgot\b.{0,80}?\bexpected\b", re.I | re.S),
)

#: A bare ``assert <actual> == <expected>`` names the value the oracle wants, so it
#: is the answer for that one check. Kept ONLY when at least one side is elided by
#: pytest (``'The Renaissa...lar Orchestra'``) or is a bound rather than a literal:
#: an inequality states a requirement, an equality states the answer.
#: Anchored on the ``assert`` keyword rather than the start of the line, because
#: pytest prefixes the same comparison with ``AssertionError:`` when it is the
#: exception's own message, and an anchor at the line start let that form through.
_EQUALITY_LEAK = re.compile(r"(?:^|:\s*)assert\s+(?P<lhs>.+?)\s==\s(?P<rhs>.+)$")
_ELIDED = "..."

#: ``None`` on either side of an equality is the absence of a value, not a value.
#: Keeping those lines is what turns "0/1 checks passed" into "nothing was written
#: at this cell", which is a diagnosis the agent can act on without being told what
#: to write there.
_ABSENCE = ("None", "''", '""', "[]", "{}", "0")

#: pytest renders the failing comparison on lines prefixed ``E``, and the one-line
#: progress bar (``.FFFF``) is not a comparison.
#:
#: ``<Name>Error``/``<Name>Exception`` is matched alongside ``assert`` because a
#: suite can fail by RAISING rather than by asserting, and an exception-only
#: failure used to yield an empty ``failed_checks`` — a retry with no evidence.
#: Measured on Sales-Pivot-Analysis: 8 of 8 tasks failed solely with
#: ``IndexError: list index out of range`` and recorded nothing.
#:
#: ``FAIL:`` is matched because the 16 script-shaped inner tests report that way
#: (see ``repair_script_under_pytest``): their wrapper hands the script's whole
#: stdout to ``AssertionError``, so the first line is whatever step last
#: succeeded. Measured on Financial-Statement-Rolling: every task recorded
#: ``AssertionError: PASS: Output workbook exists`` and dropped the line that
#: said what went wrong.
_ASSERT_LINE = re.compile(
    r"^E\s+E?\s*(?:AssertionError:\s*)?"
    r"(assert\b.*|FAIL:.*|[A-Za-z_][A-Za-z_0-9.]*(?:Error|Exception):.*)$", re.M
)

#: A ``PASS:`` line records that a step was reached, which is what ``_LOW_VALUE``
#: covers for assertions. Dropped outright rather than ranked last: it is
#: actively misleading as the sole recorded cause of a failure.
_PASS_STEP = re.compile(r"^(?:AssertionError:\s*)?PASS:", re.I)
_PROGRESS_ONLY = re.compile(r"^AssertionError:\s*[.FEsx]*\s*(\[\s*\d+%\])?\s*$")

#: A traceback prints every assertion in the failing function, including the ones
#: that PASSED on the way to the failure. Those read as ``x is not None`` and say
#: only that a step was reached. Ranking matters because the limit is small: on the
#: PPT family the four reached-and-passed guards crowded out the one line that
#: named the cause (``assert 10515600 >= 10972800``).
_LOW_VALUE = re.compile(
    r"^assert\s+\S+(\s+and\s+\S+)*\s+is\s+not\s+None|^assert\s+\S+\s*,\s*['\"]", re.I
)

#: An inequality states a BOUND the deliverable must clear, which is a requirement
#: rather than an answer, so it is the single most useful thing to hand back.
_BOUND = re.compile(r"[<>]=?|\bin\b|\blen\(")


def redact_assertions(output: str, limit: int = 6) -> tuple[str, ...]:
    """The failing comparisons from a verifier run, with answer-key shapes dropped.

    WHY THIS EXISTS
    ---------------
    ``_read_failed_check_names`` deliberately returns names only, and for this
    suite every task's name is the SAME string — the outer wrapper's single
    ``test_legacy_pytest_suite``. So a failing run told the Judge "0/1 checks
    passed" and nothing else, and the Judge had to guess a cause. Measured on one
    full suite: the recorded diagnosis for all 8 PPT tasks blamed OOXML schema or
    lost embedded media, while the real cause in 7 of them was one number — a
    caption box 10515600 EMU wide against a ``>= slide_width * 0.9`` bound of
    10972800. The retry receives the Judge's tip, so a wrong guess is what the
    second attempt plans against, and the distilled memory that outlives the run
    records the guess rather than the bound.

    WHAT IS AND IS NOT RETURNED
    ---------------------------
    Kept: a single comparison naming a bound and the value produced
    (``assert 10515600 >= 10972800``, ``KeyError: 'rows'``, ``assert None ==
    'Employee #'``). Each states a REQUIREMENT the deliverable missed, which is
    what the instruction failed to state and what the agent needs to converge.

    Dropped: anything shaped like the oracle's own content — a long collection
    literal, a run of floats, or the per-cell ``expected X, got Y`` listing that
    one family's suite emits. Those quote the answer key, and handing them back
    would let a task be solved by transcription instead of by computation.

    Whether any of this reaches the agent is still the core's decision, not this
    module's: the strings travel in ``failed_checks``, which
    ``core.verifier.score_task`` strips unless the dataset sets
    ``expose_failed_check_names``. This function only makes a useful, redacted
    payload available for that flag to gate.
    """
    out: list[str] = []
    seen: set[str] = set()
    for match in _ASSERT_LINE.finditer(output or ""):
        line = " ".join(match.group(1).split())
        if _PROGRESS_ONLY.match(line):
            continue
        if _PASS_STEP.match(line):
            continue
        if len(line) > _ASSERT_MAX_CHARS:
            continue
        if any(shape.search(line) for shape in _LEAK_SHAPES):
            continue
        # A comparison of two concrete literals IS the answer to that check, so it
        # is dropped unless one side carries no value (absence, which diagnoses
        # rather than reveals) or pytest elided a side (shape without value).
        equality = _EQUALITY_LEAK.search(line)
        if equality and _ELIDED not in line:
            sides = (equality.group("lhs").strip(), equality.group("rhs").strip())
            if not any(s in _ABSENCE for s in sides):
                continue
        if line in seen:
            continue
        seen.add(line)
        out.append(line)

    # Rank before truncating, most informative first: a bound, then anything else,
    # then the guards that merely record which step was reached. Stable within each
    # tier so the suite's own order survives.
    def rank(line: str) -> int:
        if _LOW_VALUE.match(line):
            return 2
        if _BOUND.search(line):
            return 0
        return 1

    return tuple(sorted(out, key=rank)[:limit])


def verifier_timeout(source: Path) -> int:
    """This task's declared ``[verifier].timeout_sec``, or the fallback.

    Read straight from ``task.toml`` rather than through the loader: this script
    is a standalone CLI that grades whatever packages it is pointed at, including
    ones no run ever loaded.
    """
    _, verifier = taskpkg().timeouts(source, 0.0, float(_DEFAULT_VERIFIER_TIMEOUT))
    return int(verifier) if verifier > 0 else _DEFAULT_VERIFIER_TIMEOUT


#: Upstream calls gnumeric's converter with a flag it does not have. The real
#: option is ``--recalc``; ``--recalculate`` has never existed in gnumeric (checked
#: against the 1.12.56 build these images install, whose ``--help`` lists exactly
#: ``--recalc  Recalculate all cells before writing the result``).
_SSCONVERT_WRONG = "--recalculate"
_SSCONVERT_RIGHT = "--recalc"


def repair_ssconvert_flag(ws) -> str:
    """Fix the ``ssconvert --recalculate`` typo in the STAGED test copy.

    WHY THIS IS A HARNESS REPAIR AND NOT A SCORE CHANGE
    --------------------------------------------------
    ``Weighted-Risk-Assessment``'s suite recalculates the workbook before reading
    it, because a formula written by openpyxl carries no cached value::

        subprocess.run(["ssconvert", src, tmp, "--recalculate"], check=True)

    gnumeric rejects the flag, ``check=True`` turns that into
    ``CalledProcessError``, and every test that needs a recalculated value errors
    out. The suite then writes reward 0 from its own pytest exit code — so a
    CORRECT workbook scores 0 for a reason that has nothing to do with the answer.
    Measured: all 8 of the family's tasks, 0/8, while ``--oracle`` passed 8/8
    because upstream's reference solution injects ``<v>`` cache values into the
    xlsx XML by hand and never reaches this code path. That asymmetry is what
    makes it a defect in the check rather than a property of the task: the two
    ways of producing the same workbook are not graded alike.

    Verified end to end: with only this one flag corrected and nothing else
    touched, 6 of the 8 agent workspaces from the recorded run score 1.

    Applied to the STAGED copy under ``/tests`` and ``/verifier`` only. The
    dataset on disk is never edited, so a fresh checkout still reproduces
    upstream exactly and this repair stays visible as something the harness does.

    Reported in the note (``ssconvert-flag-repaired=N``) so a run where it fired
    can be told from one where it did not.
    """
    # Only the two staged trees, and only if the literal is actually present.
    script = (
        f"n=0; for f in /tests/*.py /verifier/*.py; do "
        f'[ -f "$f" ] || continue; '
        f'if grep -q -- "{_SSCONVERT_WRONG}" "$f"; then '
        f'sed -i -- "s/{_SSCONVERT_WRONG}/{_SSCONVERT_RIGHT}/g" "$f"; '
        f"n=$((n+1)); fi; done; echo REPAIRED=$n"
    )
    # Silent on failure by design: this module is imported by the in-loop
    # verifier adapter as well as run as a CLI, so it must not write to stdout.
    # The note is the reporting channel, and a repair that did not happen simply
    # leaves the suite exactly as upstream shipped it.
    try:
        r = ws.run(script, timeout=120, cwd="/")
    except Exception:  # noqa: BLE001 — a failed repair must not fail grading
        return "ssconvert-flag-repair-errored"
    match = re.search(r"REPAIRED=(\d+)", r.output or "")
    count = int(match.group(1)) if match else 0
    return f"ssconvert-flag-repaired={count}" if count else ""


#: The wrapper form that invokes its inner file through pytest, and the form its
#: sibling families use to execute the same kind of file directly. Matched as
#: literals against the staged copy so a wrapper upstream later rewrites stops
#: being recognised rather than being silently mis-repaired.
_PYTEST_INVOKE = '[sys.executable, "-m", "pytest", str(test_file), "-q"]'
_DIRECT_INVOKE = "[sys.executable, str(test_file)]"


def repair_script_under_pytest(ws) -> str:
    """Run a bare-script inner test as a script, not under pytest.

    WHY THIS IS A HARNESS REPAIR AND NOT A SCORE CHANGE
    --------------------------------------------------
    Two shapes of inner test file ship in this suite. Most are pytest modules
    with ``test_*`` functions. Sixteen are plain scripts: the assertions run at
    module top level and a failure is a ``SystemExit``, with no test function
    anywhere in the file.

    Each shape has a matching outer wrapper, and eight tasks got the wrong one.
    ``Supply-Chain-Replenishment`` pairs its scripts with a wrapper that runs
    ``[sys.executable, str(script)]``; all 8 of ``Financial-Statement-Rolling``'s
    scripts are paired with a wrapper that runs them under
    ``python -m pytest`` instead. pytest finds no test function, collects zero
    items, and exits 5. The wrapper treats any non-zero return as a failure, so
    the reward is 0 **before the workbook is ever opened** — the inner file's own
    assertions never execute. The two wrappers are otherwise identical, down to
    the ``/tests`` preference and the ``AssertionError`` re-raise.

    That is what makes it a defect in the check rather than a property of the
    task. Measured: ``--oracle`` scores 0/8 on this family, with the pytest
    output reading ``no tests ran in 0.13s`` and no assertion text at all —
    upstream's own reference solution cannot pass it. With the invocation
    corrected and nothing else touched, the same oracle run scores 1.0 and the
    inner script's checks report ``1 passed``.

    Applied to the STAGED copy under ``/tests`` and ``/verifier`` only, and only
    when the file genuinely has no collectable test, so a wrapper correctly
    pointed at a pytest module is left alone. The dataset on disk is never
    edited.

    Reported in the note (``script-invoke-repaired=N``) so a run where it fired
    can be told from one where it did not.
    """
    # The guard is the inner file's shape, not the family name: a wrapper whose
    # target does define tests is doing the right thing and must not be touched.
    script = f"""n=0
for d in /tests /verifier; do
  w="$d/test_output.py"
  t="$d/test_outputs.py"
  [ -f "$w" ] && [ -f "$t" ] || continue
  grep -q -F -- {shlex.quote(_PYTEST_INVOKE)} "$w" || continue
  grep -qE '^(def test|class Test|async def test)' "$t" && continue
  python3 - "$w" <<'PYEOF'
import sys
p = sys.argv[1]
s = open(p, encoding="utf-8").read()
new = s.replace({_PYTEST_INVOKE!r}, {_DIRECT_INVOKE!r})
if new != s:
    open(p, "w", encoding="utf-8").write(new)
PYEOF
  n=$((n+1))
done
echo REPAIRED=$n"""
    try:
        r = ws.run(script, timeout=120, cwd="/")
    except Exception:  # noqa: BLE001 — a failed repair must not fail grading
        return "script-invoke-repair-errored"
    match = re.search(r"REPAIRED=(\d+)", r.output or "")
    count = int(match.group(1)) if match else 0
    return f"script-invoke-repaired={count}" if count else ""


def run_verifier(ws, source: Path, workdir: str,
                 ) -> tuple[float | None, str, tuple[str, ...]]:
    """Copy tests/ (+solution/) in, run test.sh, return (reward, note, failed).

    ``failed`` must be collected HERE because ``verify_task`` discards the grading
    clone on exit, and it is the only thing that answers "which assertion" without
    re-grading the item by hand.

    ``/tests`` is staged as well as ``/verifier``: this suite's outer test file
    prefers ``/tests/test_outputs.py`` when it exists, which is the path upstream's
    own harness mounts, so staging both keeps the file the suite selects identical
    to the one upstream would have run.
    """
    tests_dir = taskpkg().verifier_dir(source)
    if not tests_dir.is_dir():
        return None, "no-verifier", ()
    ws.copy_into(str(tests_dir), "/verifier")
    ws.copy_into(str(tests_dir), "/tests")
    repair_notes = [repair_ssconvert_flag(ws), repair_script_under_pytest(ws)]
    oracle = taskpkg().oracle_dir(source)
    if oracle.is_dir():
        # NOT also staged at /solution here, unlike the oracle branch in
        # verify_task: this function grades the AGENT's workspace too, and adding a
        # second copy of the answer key under a name the suite might prefer could
        # change which file an assertion reads. The /solution alias is confined to
        # the control path, where the only consumer is solve.sh itself.
        ws.copy_into(str(oracle), "/oracle")
    ws.run("mkdir -p /logs/verifier", timeout=60, cwd="/")
    # By absolute path so cwd stays the task workdir: that is the only cwd under
    # which a relatively-resolved artifact is visible.
    timeout = verifier_timeout(source)
    r = ws.run("bash /verifier/test.sh", timeout=timeout, cwd=workdir,
               env_extra=build_env(ws))
    reward = _read_reward(ws)
    note = f"test.sh-exit={r.exit_code}"
    if r.timed_out:
        note += f" TIMED-OUT(>{timeout}s)"
    if reward is None:
        note += " no-reward-file"
    ctrf = _read_ctrf(ws)
    if ctrf is not None:
        note += f" tests={ctrf[0]}/{ctrf[1]}"
    else:
        note += " no-ctrf"
    for repair_note in repair_notes:
        if repair_note:
            note += f" {repair_note}"
    # Names first, then the redacted comparisons. The names alone are the same
    # single wrapper string on every task in this suite, so they identify nothing;
    # the comparisons are what name a cause. Both travel in one channel because
    # the core gates that channel as a whole.
    failed = _read_failed_check_names(ws) + redact_assertions(r.output or "")
    return reward, note, failed


def verify_task(te, tool, source: Path, item_id: str, use_oracle: bool,
                run_id: str = "") -> dict:
    """Grade one task. Returns {item_id, reward, skip, note}.

    ``use_oracle`` replaces the agent's workspace with a freshly built one and
    runs ``solution/solve.sh`` in it — the positive control that tells a broken
    verifier apart from a wrong agent, and the only way to see the known
    Sales-Pivot-Analysis oracle defect for what it is.

    ``run_id`` selects WHICH run's workspace to grade; it comes from the
    trajectory this item was read from.
    """
    sb = te.load_sandbox()
    note_suffix = ""
    # The buildable context (FROM rewritten). Needed for the oracle control's
    # fresh build, and for the workdir when the marker is absent.
    task_dir, shim_err = taskpkg().task_dir_for(source, item_id)
    if task_dir is None:
        return {"item_id": item_id, "reward": None, "skip": shim_err}

    if use_oracle:
        base, workdir, err = te.ensure_task_rootfs(task_dir, item_id)
        if base is None:
            return {"item_id": item_id, "reward": None, "skip": err}
        source_root, note_prefix = base, "oracle "
    else:
        source_root = agent_rootfs(te, tool, item_id, run_id)
        if source_root is None:
            return {"item_id": item_id, "reward": None,
                    "skip": "no-workspace" + (f":run={run_id}" if run_id else "")}
        # Ownership is CONFIRMED, not assumed: the resolved path is only as good
        # as the run_id it was built from.
        owner = str(workspace_owner(source_root).get("run_id") or "")
        if owner != run_id:
            note_suffix = (
                f" run-id-mismatch(traj={run_id or '-'},workspace={owner or '-'})"
            )
        # The tool recorded the WORKDIR when it built the environment; the built
        # rootfs carries the marker, and the clone inherits it.
        marker = source_root / te.WORKDIR_MARKER
        workdir = (
            marker.read_text(encoding="utf-8").strip() if marker.exists()
            else te.dockerfile_workdir(task_dir)
        ) or te.DEFAULT_WORKDIR
        note_prefix = ""

    # Clone before grading: test.sh writes logs and may install packages, and the
    # agent's workspace must stay inspectable afterwards for case study.
    with sb.Workspace(source_root) as ws:
        if use_oracle:
            # solve.sh reads its own bundled data from a mount point it hardcodes.
            # 20 of the 166 scripts spell that mount `/solution` (upstream's own
            # name) rather than `/oracle`, and a `cp /solution/... ` in a script
            # run under `set -e` exits 1 before the deliverable is ever written —
            # which reads as "the oracle cannot pass its own suite" when the real
            # cause is a mount name. Staging BOTH paths costs one extra copy of a
            # directory that is already being copied and makes the control valid
            # for every task regardless of which name its script picked.
            oracle_dir = str(taskpkg().oracle_dir(source))
            ws.copy_into(oracle_dir, "/oracle")
            ws.copy_into(oracle_dir, "/solution")
            r = ws.run("bash /oracle/solve.sh", timeout=_ORACLE_TIMEOUT,
                       cwd=workdir, env_extra=build_env(ws))
            note_prefix += f"solve-exit={r.exit_code} "
        reward, note, failed_checks = run_verifier(ws, source, workdir)
    return {"item_id": item_id, "reward": reward, "skip": None,
            "failed_checks": list(failed_checks),
            "run_id": run_id, "workspace": str(source_root),
            "note": note_prefix + note + note_suffix}


def _resolve_traj_dir(arg_traj: str | None) -> Path:
    """run_eval's default output, used directly.

    No "prefer whichever dir has JSONs" fallback: that silently grades a new run
    against an old directory. Name a family's own --traj-dirname explicitly.
    """
    if arg_traj:
        return Path(arg_traj)
    return _RESULTS_DIR / "trajectories"


def _pred_item_ids(traj_dir: Path) -> list[str]:
    """item_ids with a final (non-attempt) trajectory on disk."""
    return [
        fp.stem for fp in sorted(traj_dir.glob("*.json"))
        if ".attempt" not in fp.name
    ]


def _family_item_ids(tasks_root: Path, family: str) -> list[str]:
    """A family's item_ids in difficulty order (ranking file order)."""
    pkg = taskpkg()
    family_dir = Path(tasks_root) / family
    return [
        pkg.item_id(family, name) for name in pkg.read_ranking(family_dir)
        if (family_dir / name).is_dir()
    ]


def _report(results: list[dict], out_path: Path | None) -> None:
    scored = [r for r in results if not r.get("skip") and r.get("reward") is not None]
    skipped = [r for r in results if r.get("skip") or r.get("reward") is None]
    n_pass = sum(1 for r in scored if (r["reward"] or 0) >= 1.0)
    denom = len(scored)
    acc = (n_pass / denom) if denom else 0.0
    total_reward = sum(float(r["reward"] or 0) for r in scored)
    mean_reward = (total_reward / denom) if denom else 0.0
    suite_mean = total_reward / SUITE_SIZE

    print(f"\n{'=' * 78}")
    print(f"  SkillFlow: {n_pass}/{denom} passed = {acc:.1%}  "
          f"(excluded: {len(skipped)})")
    print(f"  mean reward: {mean_reward:.4f} over the {denom} graded")
    print(f"  suite mean : {suite_mean:.2%} over the fixed {SUITE_SIZE}-task "
          f"suite (ungraded=0)")
    print(f"{'=' * 78}")
    for r in results:
        if r.get("skip") or r.get("reward") is None:
            print(f"    [SKIP] {r['item_id']:<58} {r.get('skip') or r.get('note')}")
        else:
            mark = "PASS" if (r["reward"] or 0) >= 1.0 else "fail"
            print(f"    [{mark}] {r['item_id']:<58} reward={r['reward']} "
                  f"{r.get('note', '')}")

    # A workspace published by a DIFFERENT run than the trajectory is the
    # contamination the run scoping exists to prevent. Reported as measured, but
    # called out: it is not evidence about the run being graded.
    mismatched = [r for r in scored if "run-id-mismatch" in (r.get("note") or "")]
    if mismatched:
        print(f"\n  WARNING: {len(mismatched)} graded workspace(s) were published "
              f"by a different run than the trajectory naming them:")
        for r in mismatched:
            print(f"    - {r['item_id']}: {r['note']}")

    if out_path:
        out_path.write_text(json.dumps(
            {"passed": n_pass, "scored": denom, "accuracy": acc,
             "mean_reward": mean_reward, "suite_mean_reward": suite_mean,
             "suite_size": SUITE_SIZE,
             "run_id_mismatches": [r["item_id"] for r in mismatched],
             "results": results}, indent=2), encoding="utf-8")
        print(f"\n  wrote {out_path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--traj", default=None,
                    help="trajectories dir (default: results/skillflow/trajectories/)")
    ap.add_argument("--tasks-root", default=str(_TASKS_ROOT))
    ap.add_argument("--item", default=None,
                    help="comma/space-separated item_ids (<family>__<task>); "
                         "default: all with a trajectory")
    ap.add_argument("--family", default=None,
                    help="grade a whole family in difficulty order, whether or "
                         "not it has trajectories (use with --oracle)")
    ap.add_argument("--oracle", action="store_true",
                    help="POSITIVE CONTROL: build a fresh environment and run "
                         "solution/solve.sh instead of grading the agent. A task "
                         "that fails here has a verifier/oracle problem, not an "
                         "agent problem — 4 of Sales-Pivot-Analysis's 8 do.")
    ap.add_argument("--out", default=None, help="also write a JSON summary here")
    ap.add_argument("--run-id", default=None,
                    help="grade this run's workspaces instead of the run_id "
                         "recorded in each trajectory. Only needed when the "
                         "trajectories are missing or were moved.")
    args = ap.parse_args()

    tasks_root = Path(args.tasks_root)
    traj_dir = _resolve_traj_dir(args.traj)
    if args.item:
        item_ids = [x for x in re.split(r"[,\s]+", args.item) if x]
    elif args.family:
        item_ids = _family_item_ids(tasks_root, args.family)
    else:
        item_ids = _pred_item_ids(traj_dir)

    print("=" * 78)
    print(f"  tasks_root: {tasks_root}")
    print(f"  traj_dir  : {traj_dir}")
    print(f"  mode      : {'ORACLE (positive control)' if args.oracle else 'agent'}")
    print(f"  items     : {len(item_ids)}")
    print("=" * 78)
    if not item_ids:
        print("\n  no items to verify (no trajectories found).")
        return

    te = _load(_TASKENV_PATH, "_ouro_skillflow_taskenv")
    tool = _load(_TOOL_PATH, "_ouro_skillflow_tool")
    if not te.load_sandbox().sandbox_available():
        print("\n  [fatal] userns+chroot sandbox unavailable -> cannot verify.")
        return

    pkg = taskpkg()
    results = []
    for iid in item_ids:
        family, name = pkg.split_item_id(iid)
        source = pkg.source_dir(tasks_root, family, name) if family else None
        if source is None or not source.is_dir():
            results.append({"item_id": iid, "reward": None,
                            "skip": "task-dir-missing"})
            continue
        # The trajectory is the authority on which run's workspace to grade; an
        # explicit --run-id (including an empty one) overrides it.
        rid = args.run_id if args.run_id is not None else traj_run_id(traj_dir, iid)
        print(f"  verifying {iid} (run={rid or 'legacy-unscoped'}) ...", flush=True)
        try:
            results.append(verify_task(te, tool, source, iid, args.oracle, rid))
        except Exception as e:  # noqa: BLE001
            results.append({"item_id": iid, "reward": None,
                            "skip": f"error:{type(e).__name__}:{e}"})
    _report(results, Path(args.out) if args.out else None)


if __name__ == "__main__":
    main()
