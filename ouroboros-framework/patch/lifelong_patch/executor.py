"""This domain's terminal-answer discipline, as an Executor subclass.

What it enforces
----------------
The terminal answer must state WHERE the work was verified and WHAT the
environment looks like now, before the artifact. Both are prose sections
(``VERIFIED_WHERE``, ``FINAL_STATE``); an answer missing either is bounced back
once for a re-answer while the budget lasts.

Why prose sections need a bounce at all
---------------------------------------
Grading here replays the agent's artifact in the task's own environment, so an
answer produced on the host reads exactly like one produced in the sandbox. The
two sections are what force the distinction into the open: naming the tool and
the target path is a claim the trajectory can be checked against, and "what the
environment looks like now" has to be read off tool output that was actually run.
Measured over 1918 trajectory files, this bounced 231 of them.

The ARTIFACT is deliberately not checked here. ``ouroboros.core.delivery``'s
``check_delivery`` already covers it against this dataset's per-subset fence
language (set by the loader), which is a stricter check than one validator that
only sees the answer text could be — it knows which subset the task came from.
Re-checking it here would only add a second, weaker opinion.
"""

from __future__ import annotations

import re

from ouroboros.runtime.worker import Executor

_SECTIONS = ("VERIFIED_WHERE", "FINAL_STATE")

#: Minimum substantive length (chars, stripped) for a section body to count as
#: filled, so a header answered with "-" or "N/A" does not pass.
_MIN_SECTION_CHARS = 12

_PLACEHOLDERS = frozenset({"", "na", "n/a", "none", "-", "--", "tbd", "todo", "n a"})

TERMINAL_INSTRUCTION = """== BEFORE YOU GIVE A FINAL ANSWER ==
Your answer is graded by REPLAYING your final script in this task's sandbox and
inspecting the resulting environment state. Prose, a tool's return value, or a log
excerpt cannot be replayed and scores zero, however correct the reasoning is.

So end your final message with these sections, then the artifact:

VERIFIED_WHERE: which tool you executed in, and the exact target path/table you
operated on. Say plainly if you could not reach it and worked somewhere else -- an
honest "not verified in the sandbox" is worth far more than an unfounded claim.

FINAL_STATE: what the environment looks like now, as observed from tool output you
actually ran (not what you expect the script would do).

Then the artifact itself, as a single self-contained fenced block in the fence
language THIS task asked for (a shell script, a SQL statement, or the answer
itself -- follow the task's own instruction; do not add a fence it never asked
for). For an executable artifact it must stand alone: assume a fresh shell or a
fresh connection to the task's environment, with only the task's own
initialization already applied."""

REJECTION_TEMPLATE = """Your answer is missing: {missing}.

The grader reads the LAST fenced block in your message; without it there is
nothing to grade and the task scores zero. Re-answer with the VERIFIED_WHERE and
FINAL_STATE sections followed by the deliverable in a single fence, using the
fence language this task asked for."""


def _section_body(text: str, section: str) -> str | None:
    """Return the body of ``section`` in ``text``, or None if the header is absent.

    A body runs from its ``SECTION:`` header to the first of: another known
    section header, a blank line, the start of a fenced block or JSON object, or
    end of text. All structural boundaries (prose sections vs. the artifact).
    Header matching tolerates light markdown so cosmetic formatting never fails.
    """
    others = "|".join(re.escape(s) for s in _SECTIONS)
    pattern = re.compile(
        rf"{re.escape(section)}\s*[:：]\s*(.*?)"
        rf"(?=(?:[*_#>\-\s]*(?:{others})\s*[:：])"
        rf"|(?:\n[ \t]*\n)"
        rf"|(?:\n[ \t]*(?:\{{|```))"
        rf"|\Z)",
        flags=re.IGNORECASE | re.DOTALL,
    )
    m = pattern.search(text or "")
    return m.group(1) if m else None


def _is_substantive(body: str | None) -> bool:
    """Whether a section body carries real content rather than a placeholder."""
    if body is None:
        return False
    stripped = body.strip().strip("*_#>`").strip()
    if len(stripped) < _MIN_SECTION_CHARS:
        return False
    norm = re.sub(r"[^a-z/ ]", "", stripped.lower()).strip()
    return norm not in _PLACEHOLDERS


def missing_sections(answer: str) -> tuple[str, ...]:
    """The required sections absent or non-substantive in ``answer``."""
    return tuple(s for s in _SECTIONS if not _is_substantive(_section_body(answer, s)))


class LifelongExecutor(Executor):
    """Core Executor plus this domain's terminal-answer sections.

    Registered through ``ouroboros.core.patch``'s ``executor_class`` seam, so it
    exists only while this patch is active and the core keeps no delivery
    vocabulary of its own.
    """

    #: Times a terminal answer missing a section is bounced before accepted.
    #: Bounded so a model that keeps omitting them cannot loop forever.
    max_answer_retries = 2

    def terminal_instruction(self) -> str:
        return TERMINAL_INSTRUCTION

    def final_answer_retries(self) -> int:
        return self.max_answer_retries

    def reject_final_answer(self, answer: str) -> str:
        missing = missing_sections(answer or "")
        if not missing:
            return ""
        return REJECTION_TEMPLATE.replace("{missing}", ", ".join(missing))
