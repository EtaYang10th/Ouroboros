"""Turn an os_interaction eval script into ACCEPTANCE CRITERIA for the agent.

The problem being fixed
----------------------
Measured over 100 os_interaction tasks: of 23 failures, 15 were the same shape —
the instruction UNDER-SPECIFIES what the grader checks.

  os_interaction:70   instruction: "... and create a status file."
                      assertion:   [ -f /status.txt ]
                      agent wrote /backup/status.txt -> scored 0.
  os_interaction:140  instruction: "give the group read permission"
                      assertion:   stat -c '%G %a' ... | grep -qw 'testgroup 640'
                      agent chmod'd 644 -> scored 0.

Neither is a reasoning failure. The mode (640) and the location (/status.txt) are
facts only the grader knew. Publishing the assertion turns an unanswerable
question into an answerable one — the same information a human engineer gets from
a ticket's "acceptance criteria" section.

What is NOT published
---------------------
``ground_truth_command_item`` — the reference solution script — is never read by
this module. The loader passes only ``evaluation_command_item.script``.

Even so, some assertions leak more than a specification:

*Hard exclusions* (:data:`EXCLUDED_ITEM_IDS`). Six assertions byte-compare a
produced file against a freshly computed expectation (``diff``/``cmp``).
Publishing them hands over the expected file CONTENT, not a spec. Verified
mechanically: the 6 ids are exactly the items in the 500-row subset whose script
matches ``\\b(diff|cmp)\\b``. These items publish nothing.

*Masked* (:data:`MASKED_ITEM_IDS`). 42 assertions hard-code a number the agent is
supposed to DERIVE, e.g. ``[ $(cat testdir/total.txt) -eq 7 ]``. The requirement
("write the count into testdir/total.txt") is the missing spec and is kept; the
``7`` is the answer and is replaced with :data:`COUNT_PLACEHOLDER`.

*Everything else* is published verbatim. That deliberately includes the 32
permission / ownership assertions (``-eq 640``, ``grep -q 'audit 640'``): 640 is
not derived from the data, it is a requirement the instruction should have stated.
Withholding it is the bug, not the safeguard.
"""

from __future__ import annotations

import re
from typing import Any, Optional

#: Replaces a numeric literal the agent is meant to compute for itself.
COUNT_PLACEHOLDER = "<the correct count>"

#: Items whose assertion byte-compares against expected content (``diff``/``cmp``),
#: which would hand over the answer file rather than a specification. Derived by
#: scanning all 500 scripts for ``\b(diff|cmp)\b``; that scan returns exactly this
#: set, so the list is a snapshot of a mechanical criterion, not a hand-pick.
#: These items publish NO assertion at all.
EXCLUDED_ITEM_IDS: frozenset[int] = frozenset({24, 46, 205, 234, 364, 391})

#: Items whose assertion pins a count/aggregate the agent must derive. The
#: numeric comparands are masked; the rest of the assertion (paths, file names,
#: permissions) is published. Classified by reading all 500 scripts.
#: Note 234 also appears in EXCLUDED_ITEM_IDS — exclusion wins (see
#: :func:`acceptance_criteria`), so it is never published masked.
MASKED_ITEM_IDS: frozenset[int] = frozenset({
    9, 27, 50, 51, 135, 140, 172, 187, 213, 216, 224, 232, 234, 263, 265, 266,
    275, 282, 287, 288, 301, 305, 306, 330, 333, 335, 341, 342, 354, 373, 375,
    378, 395, 408, 412, 445, 447, 456, 474, 488, 490, 492,
})

# --- masking primitives ---------------------------------------------------
#
# The rule is GENERIC (it matches shell numeric-comparison syntax); the item-id
# lists above only decide WHICH items it runs on. No item's content is encoded here.

# ``stat -c`` format specifiers for permissions / ownership. A comparison whose
# left-hand side reads one of these compares a REQUIREMENT (mode 640, owner
# root:root), not a derived count, so it is left intact — publishing it is the
# whole point of this change.
_METADATA_SPEC_RE = re.compile(r"%[aAUGug]\b|%U:%G")

# ...unless that metadata read is piped into a COUNTER. ``stat -c '%a' /backup/*.txt
# | grep -c '644'`` compared with ``-eq 5`` asserts "5 files have mode 644": the 644
# is the requirement (keep) but the 5 is a derived count (mask). Without this the
# metadata exemption above would swallow the whole comparison.
_COUNTER_RE = re.compile(r"\bwc\s+-[lwcm]|\bgrep\s+(?:-\w+\s+)*-\w*c")

# A shell numeric comparison: <word-or-substitution> -eq|-ne|-gt|-ge|-lt|-le <int>.
_NUM_CMP_RE = re.compile(
    r"(?P<left>(?:\$\((?:[^()]|\([^()]*\))*\)|\$\{[^}]*\}|`[^`]*`"
    r"|\"[^\"]*\"|'[^']*'|[\w./*\[\]-]+)\s*)"
    r"(?P<op>-(?:eq|ne|gt|ge|lt|le))\s+(?P<num>\d+)"
)

# A grep pattern argument, so ``grep -q 'Total Errors: 2'`` is masked too — the
# 2 there is as much the answer as in ``-eq 2``.
_GREP_RE = re.compile(
    r"(?P<head>\bgrep\b(?:\s+-[-\w]+)*\s+)(?P<lit>'[^']*'|\"[^\"]*\"|[^\s;|&)]+)"
)

_DIGITS_RE = re.compile(r"\d+")

# Comparisons against 0 are NOT masked. ``-eq 0`` / ``-ne 0`` never encodes a
# count to be computed; it always means "this must end up empty" (e.g.
# ``[ $(find /source -name '*.txt' | wc -l) -eq 0 ]`` = "/source must be drained").
# That is specification, and masking it would remove information rather than an
# answer.
_UNMASKED_NUMBERS: frozenset[str] = frozenset({"0"})


def _looks_like_metadata(text: str) -> bool:
    """True if ``text`` reads a permission/owner and does not count the results."""
    return bool(_METADATA_SPEC_RE.search(text)) and not bool(_COUNTER_RE.search(text))


def mask_derived_counts(script: str) -> str:
    """Replace numeric literals the agent should derive with a placeholder.

    Preserves permission / ownership comparands (``stat -c '%a'`` and friends) and
    comparisons against 0. Deliberately over-masks when a number's role is
    ambiguous (e.g. ``grep -q 'sleep 2'``): losing a spec detail costs one
    clarifying tool call, whereas leaking a count would invalidate the measurement.
    """
    if not script:
        return script

    def _mask_cmp(match: re.Match[str]) -> str:
        if match.group("num") in _UNMASKED_NUMBERS:
            return match.group(0)
        if _looks_like_metadata(match.group("left")):
            return match.group(0)
        return f"{match.group('left')}{match.group('op')} {COUNT_PLACEHOLDER}"

    masked = _NUM_CMP_RE.sub(_mask_cmp, script)

    def _mask_grep(match: re.Match[str]) -> str:
        literal = match.group("lit")
        if not _DIGITS_RE.search(literal) or COUNT_PLACEHOLDER in literal:
            return match.group(0)
        # A grep fed by `stat -c '%a'` is checking a permission, not a count.
        window = masked[max(0, match.start() - 60):match.start()]
        if _looks_like_metadata(window):
            return match.group(0)
        return match.group("head") + _DIGITS_RE.sub(COUNT_PLACEHOLDER, literal)

    return _GREP_RE.sub(_mask_grep, masked)


def _extract_numbers(script: str) -> set[str]:
    """Numbers that :func:`mask_derived_counts` is expected to remove."""
    found: set[str] = set()
    for match in _NUM_CMP_RE.finditer(script):
        if match.group("num") in _UNMASKED_NUMBERS:
            continue
        if _looks_like_metadata(match.group("left")):
            continue
        found.add(match.group("num"))
    return found


def acceptance_criteria(
    sample_index: Any, evaluation_info: Optional[dict[str, Any]]
) -> str:
    """The publishable acceptance assertion for one item, or "" to publish nothing.

    Reads ONLY ``evaluation_command_item.script``. ``ground_truth_command_item``
    is never touched, so the reference solution cannot escape through this path.

    Returns "" for a hard-excluded item, a masked script for a count item, and the
    verbatim script otherwise. Masked output is SELF-CHECKED: if a number that
    should have been removed survives, the criteria are withheld rather than
    published with a leak.
    """
    if not isinstance(evaluation_info, dict):
        return ""
    try:
        index = int(sample_index)
    except (TypeError, ValueError):
        return ""
    # Exclusion beats masking: 234 is on both lists and must publish nothing.
    if index in EXCLUDED_ITEM_IDS:
        return ""

    item = evaluation_info.get("evaluation_command_item")
    if not isinstance(item, dict):
        return ""
    script = str(item.get("script", "") or "").strip()
    if not script:
        return ""

    if index not in MASKED_ITEM_IDS:
        return script

    masked = mask_derived_counts(script)
    # Self-check at the COMPARISON SITES, not over the whole string: a surviving
    # digit in `app2.log` or `/reports/2023` is a path, and demanding its absence
    # would reject a correctly masked script. What must be empty is the set of
    # maskable comparands still present after masking.
    if _extract_numbers(masked):
        # Fail CLOSED. A masking miss would silently hand over the answer, so the
        # under-specification stays unfixed for this one item instead.
        return ""
    return masked
