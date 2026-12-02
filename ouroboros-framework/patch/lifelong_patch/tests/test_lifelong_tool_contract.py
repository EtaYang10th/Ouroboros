"""Guards for lifelong_patch/tool_contract.py — the expired-tool-lesson filter.

The failure directions this pins:

- OVER-REACH. The guard withholds a lesson that is still true, or throws away the
  live half of a merged entry. That deletes knowledge silently, which is strictly
  worse than the problem being solved.
- INVERSION. The guard keeps firing after the tool REGRESSES. A claim that variables
  do not persist is correct in a build where they do not, so the check has to read
  the live tool rather than a hardcoded expectation — otherwise the pool would be
  stripped of a true lesson exactly when it is needed.
- DEAD PROBE. The tool module moves or its internals are renamed, the probe raises,
  and the guard quietly starts matching (or not matching) on stale assumptions.
  Nothing may be filtered in that state.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

FRAMEWORK = Path(__file__).resolve().parents[3]
if str(FRAMEWORK) not in sys.path:
    sys.path.insert(0, str(FRAMEWORK))


def _load():
    """Load tool_contract.py directly; the package __init__ installs a monkey-patch."""
    path = FRAMEWORK / "patch" / "lifelong_patch" / "tool_contract.py"
    spec = importlib.util.spec_from_file_location("_lifelong_tool_contract", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["_lifelong_tool_contract"] = module
    spec.loader.exec_module(module)
    return module


# The entries below are verbatim from the live pool, with their recall counts, so a
# reshaped guard is measured against what it actually has to handle.
STALE_VARIABLES = (
    "In stateless knowledge graph querying tools where temporary variables (like "
    "`#0`) do not persist across calls, built-in functions like `argmin` or "
    "`argmax` will fail. To prevent reference errors, extract concrete entity IDs "
    "from the tool's output to use directly in subsequent queries."
)
STALE_OVERWRITE = (
    "The `query_kg` tool automatically assigns the output of neighbor queries to "
    "`Variable #0`, overwriting any previously stored set. Consecutive queries "
    "cannot be used to store multiple active sets in memory for operations like "
    "intersection unless the tool explicitly supports custom variable naming."
)
STALE_MANUAL_INTERSECTION = (
    "When intersecting two entity sets from a knowledge graph, perform the "
    "intersection locally in memory by comparing entity IDs and verify if it is "
    "empty before querying downstream properties."
)
MERGED_MOSTLY_TRUE = (
    "When using the Freebase 'query_kg' tool, avoid passing full URIs (e.g., "
    "'http://www.w3.org/2000/01/rdf-schema#label') as relation arguments, which can "
    "break the SPARQL translation engine and trigger misleading HTTP 400 errors "
    "('Virtuoso server must be running'). Always use dot-separated relation names "
    "returned by 'get_relations', such as retrieving entity names via "
    "'type.object.name'.\n"
    "; additionally, the tool is stateless across separate calls, meaning variables "
    "(e.g., #0) do not persist and cannot be referenced in subsequent steps.\n"
    "Additionally, do not prefix relation names with a tilde (e.g., '~relation') to "
    "query reverse relations, as this also breaks the SPARQL translation engine and "
    "triggers the same HTTP 400 error."
)
STILL_TRUE_QUOTES = (
    "In the `query_kg` tool, wrapping relation names in quotes (e.g., "
    '"medicine.research_project") inside action arguments causes a SPARQL '
    "translation failure and an HTTP 400 Bad Request. Always pass relation names as "
    "bare strings without quotes."
)
STILL_TRUE_COUNT_ECHO = (
    "When a knowledge graph query returns a list of neighbors, the tool's "
    "observation metadata often explicitly states the total count of entities "
    "retrieved (e.g., 'Variable #0 created with X entity/entities'). Read this "
    "count directly from the observation."
)


def test_the_probe_reads_the_live_tool():
    """Persistence is exercised, not asserted from the source text."""
    tc = _load()
    probe = tc.probe_tool(force=True)
    assert probe is not None, "the seed tool must be loadable for the guard to work"
    persists, operators = probe
    assert persists is True, (
        "query_kg keeps #N in a module-level store keyed by item_id; if this is "
        "False the tool regressed and the pool's old lessons are true again"
    )
    assert {"argmin", "argmax", "intersection", "union", "count"} <= operators


@pytest.mark.parametrize(
    "text",
    [STALE_VARIABLES, STALE_OVERWRITE, STALE_MANUAL_INTERSECTION],
    ids=["variables-lost", "overwrites-var0", "do-intersection-by-hand"],
)
def test_expired_claims_are_recognised(text):
    tc = _load()
    assert tc.stale_clauses(text), f"not recognised: {text[:80]!r}"


@pytest.mark.parametrize(
    "text",
    [STILL_TRUE_QUOTES, STILL_TRUE_COUNT_ECHO],
    ids=["quoting-relations", "count-in-the-echo"],
)
def test_still_true_lessons_are_left_alone(text):
    """Both mention variables; neither claims the tool forgets them."""
    tc = _load()
    assert tc.stale_clauses(text) == ()
    assert tc.strip_stale_clauses(text) == text
    assert tc.contradicts_tool_contract(text) is False


def test_a_merged_entry_keeps_its_live_clauses():
    """The pool's highest-recall kg entry: 3 clauses, 1 expired."""
    tc = _load()
    stale = tc.stale_clauses(MERGED_MOSTLY_TRUE)
    assert len(stale) == 1, f"expected exactly the variables clause, got {stale}"
    kept = tc.strip_stale_clauses(MERGED_MOSTLY_TRUE)
    assert "full URIs" in kept, "the URI rule is still correct and must survive"
    assert "tilde" in kept, "the tilde rule is still correct and must survive"
    assert "do not persist" not in kept
    # Still renderable: dropping it would take two live rules with it.
    assert tc.contradicts_tool_contract(MERGED_MOSTLY_TRUE) is False


def test_an_entirely_expired_entry_has_nothing_left():
    tc = _load()
    assert tc.contradicts_tool_contract(
        "In the `query_kg` tool, variable placeholders (such as `#0`) do not persist "
        "across separate tool invocations."
    ) is True


def test_an_operator_claim_is_checked_against_the_tools_own_action_list():
    """A claim about an operator the tool really does NOT have stays untouched."""
    tc = _load()
    assert tc.stale_clauses("In query_kg, argmin will fail on a variable.") != ()
    assert tc.stale_clauses(
        "In query_kg, regex_match cannot be used on a variable."
    ) == ()


def test_a_dead_probe_filters_nothing():
    """A guard that cannot verify its claim must not act on it."""
    tc = _load()
    tc._PROBED = True
    tc._PROBE = None
    try:
        assert tc.stale_clauses(STALE_VARIABLES) == ()
        assert tc.contradicts_tool_contract(STALE_VARIABLES) is False
    finally:
        tc.probe_tool(force=True)


def test_a_regressed_tool_makes_the_old_lesson_true_again():
    """Inversion guard: with persistence gone, the claim must stop being filtered."""
    tc = _load()
    tc._PROBED = True
    tc._PROBE = (False, frozenset({"get_relations", "get_neighbors"}))
    try:
        assert tc.stale_clauses(STALE_VARIABLES) == ()
    finally:
        tc.probe_tool(force=True)


def test_the_probe_does_not_disturb_a_real_tasks_variables():
    tc = _load()
    tool = tc._load_tool()
    ctx = {"item_id": "a-real-task"}
    tool._store(ctx, ["m.real"])
    tc.probe_tool(force=True)
    got, err = tool._resolve("#0", ctx)
    assert got == ["m.real"] and not err
    assert "__tool_contract_probe__" not in tool._VARIABLE_STORE


def test_the_render_filter_routes_through_this_guard():
    """redundancy.is_redundant_with is the registered memory_filter."""
    from patch.lifelong_patch.redundancy import is_redundant_with

    fully_expired = (
        "In the `query_kg` tool, variables (such as `#0`) are transient and will be "
        "cleared from the session state between calls."
    )
    # Dropped even with an empty reference: an expired claim is wrong regardless of
    # what else was rendered.
    assert is_redundant_with(fully_expired, "") is True
    assert is_redundant_with(STILL_TRUE_QUOTES, "some rendered prompt") is False
