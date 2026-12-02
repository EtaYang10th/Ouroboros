"""Reject memories that prescribe reading the grader, at the WRITE path.

WHY A FILTER AND NOT (MORE) PROMPT TEXT
---------------------------------------
``distill_guard`` and the skill_distill_rules addendum already append an authority discipline to
both distillation prompts, and ``build_memory_distill_system()`` confirms the text
is spliced in. It is not enough, measured over two full 164-task sweeps:

    round 1 (guard active):  4 / 59 stored memories prescribe reading the grader
    round 2 (guard active): 18 / 69       "

So the share more than tripled while the guard was on. A prompt asks the model not
to write these; it does anyway, because "go read the spec that defines correctness"
reads like diligence. The only reliable place left is the write itself.

THE PATH THE PROMPTS CANNOT REACH
---------------------------------
There are TWO producers of task-level memory, and only one of them is a distiller:

1. ``MemoryVault.distill_candidates`` — goes through ``MEMORY_DISTILL_SYSTEM``,
   which carries the guard.
2. the Judge's task-level failure tip (``TaskVerdict.memory``), persisted verbatim
   in ``Manager.commit``. It is produced by the GRADE prompt, never by a distill
   prompt, so no distill addendum has ever applied to it.

Measured on round 2: 71 tasks wrote a failure tip and 15 of them (21%) prescribe
inspecting tests/rubrics/grading harnesses. That is the leak the distill guards
could not close by construction.

WHY THESE MEMORIES COST MORE THAN THEY RETURN
---------------------------------------------
On SkillFlow the prescription is unsatisfiable: a task package mounts only
``environment/`` into the container, so ``tests/`` — the suite AND its expected
output — is absent by construction. Every search such a memory motivates returns
empty and spends executor steps doing it.

Their measured usefulness is a third of everything else's:

    prescriptive memories (n=22): mean useful_count 2.45
    all others          (n=107): mean useful_count 8.57

and 13 of the 22 came from the five families that score 0/8, i.e. failing tasks
were seeding the pool for the tasks that came after them.

WHY THIS IS NOT AN ACCURACY SHORTCUT
------------------------------------
Rejecting these does not hand the agent an answer, hide a requirement, or change
what any verifier checks. It removes advice to go looking for a file that is not
there. Round 1 vs round 2 pass rate was 56.7% vs 56.7% with the pool growing
dirtier, so this is a cost-and-hygiene fix; it is judged on steps/tokens and on
pool composition, not on an expected score jump.

SCOPE, DELIBERATELY NARROW
--------------------------
Only the "locate the authority that defines correctness" shape is matched, and
only when it is being PRESCRIBED. A memory that states a concrete requirement
("the summary sheet must be named Summary") is legitimate domain knowledge and is
kept even though it came from the same failures. ``_PRESCRIPTIVE`` therefore
requires an action verb aimed at grader-ish nouns, rather than matching the nouns
alone.
"""

from __future__ import annotations

import logging
import re

from ouroboros.core.patch import AttributeOverrides

logger = logging.getLogger(__name__)
_OVERRIDES = AttributeOverrides()

_MARK = "_skillflow_memory_guard"

#: Things that only exist outside the agent's container on this benchmark.
_AUTHORITY = (
    r"test\s*(?:spec\w*|suite|file|script|case)s?"
    r"|tests?/"
    r"|test_outputs?\.py"
    r"|rubric\w*"
    r"|grading\s+(?:script|harness|code|logic)"
    r"|grader\b"
    r"|verifier(?:'s)?\s+(?:expectation|requirement|spec\w*|source|code)"
    r"|expected\s+output\s+file"
    r"|answer\s+key"
    # "benchmark/verifier evaluation criteria", with an optional qualifier between
    # the two words ("exact benchmark evaluation criteria"), which is how the
    # measured samples actually phrase it.
    r"|(?:benchmark|verifier|grading|harness)(?:'s)?\s+(?:\w+\s+){0,2}"
    r"(?:criteri\w+|expectation\w*|requirement\w*)"
)

#: Verbs that turn a noun into an instruction to go find it. Longer alternatives
#: come FIRST: Python's alternation is first-match, so putting bare ``verify``
#: ahead of ``verify against`` would make the longer form unreachable.
_PRESCRIBE = (
    r"cross-?reference|verify\s+against|look\s+(?:at|for|up)|refer\s+to"
    r"|inspect|locate|search|consult|examine|discover|review|verify"
    r"|read|find|grep|check|open"
)

#: An instruction to go reach the grading authority. Both halves must appear, in
#: either order and within a clause of each other, so a memory that merely
#: mentions "the verifier" while stating a real requirement is not caught.
#:
#: ``\b`` around the verb is load-bearing: without it ``review`` matched inside
#: "p(review) representations", which rejected a legitimate OOXML memory
#: (useful_count 10) for a word that was not a verb at all.
#:
#: The VERB->NOUN direction is the prescriptive one and gets the wide window. The
#: reverse direction is deliberately NOT matched: "... must match verifier
#: expectations" is a statement of fact about the requirement, not an instruction
#: to go read anything, and it is how much legitimate domain knowledge is phrased.
_PRESCRIPTIVE = re.compile(
    rf"\b(?:{_PRESCRIBE})\b[^.;\n]{{0,80}}?(?:{_AUTHORITY})",
    re.I,
)


def is_unreachable_authority_advice(text: str) -> bool:
    """True when ``text`` tells a future run to go read the grading authority."""
    return bool(_PRESCRIPTIVE.search(text or ""))


def _install_vault() -> None:
    """Drop rejected candidates at the vault's single write seam.

    ``prepare_store_deduped`` is the one call BOTH producers go through
    (``Manager.commit`` uses it for distilled candidates and for the Judge's
    failure tip, and ``_write_distilled_lessons`` uses it for subtask lessons), so
    one wrapper covers every path without the Manager needing to know.

    Returning None is already the "nothing to write" contract: callers check
    ``prepared`` / ``result.value`` for None, which is what a dedupe hit returns.
    """
    from ouroboros.evolution.memory_vault import MemoryVault

    if getattr(MemoryVault.prepare_store_deduped, _MARK, False):
        return

    original = MemoryVault.prepare_store_deduped

    async def prepare_store_deduped(self, memory, *args, **kwargs):
        content = getattr(memory, "content", "") or ""
        if is_unreachable_authority_advice(content):
            logger.info(
                "skillflow_patch: rejected memory prescribing the grading "
                f"authority: {content[:120]!r}"
            )
            return None
        return await original(self, memory, *args, **kwargs)

    setattr(prepare_store_deduped, _MARK, True)
    _OVERRIDES.replace(MemoryVault, "prepare_store_deduped", prepare_store_deduped)
    logger.info("skillflow_patch: memory write filter installed")


def install() -> None:
    """Install the filter. Idempotent; never raises."""
    try:
        _install_vault()
    except Exception as e:  # noqa: BLE001 — a dead guard must not kill a run
        logger.warning(f"skillflow_patch: memory_guard install failed: {e}")


def uninstall() -> None:
    _OVERRIDES.restore()
