"""Tests for the PAST-Bench prompt addendums.

These are prompt STRINGS, so there is no behavior to assert against. What CAN be
pinned are the two properties whose violation was observed to cost real score:

- the ``distill_examples`` hook must teach the distiller to keep the SIGN of a
  constraint. Measured on the SM06 smoke: a recipient the episode was forbidden
  to share with came back as a distilled lesson saying to INCLUDE them, and that
  inverted rule was then injected into the next three episodes.
- no addendum may name an entity from any real episode's answer key. A hook is
  spliced into every episode of the dataset, so one concrete name from one
  family's expectations is that family's answer handed to all 204 items.

The second is the one that needs a test rather than review: it is a property of
the whole file that a later well-meaning edit ("make the example concrete")
breaks silently.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

_FW = Path(__file__).resolve().parents[3]
if str(_FW) not in sys.path:
    sys.path.insert(0, str(_FW))

from ouroboros.core import patch as PATCH  # noqa: E402
from ouroboros.core import prompts as CORE  # noqa: E402
from patch.past_patch.prompts import ADDENDUMS, DISTILL_EXAMPLES  # noqa: E402

_REPO = _FW.parent / "dataset" / "past_bench" / "repo"


def test_every_addendum_key_is_a_hook_the_core_actually_splices():
    """A key the core never reads is a prompt that silently does nothing.

    There is no error for an unknown hook key — ``patch.get`` returns "" for one
    the core asks about and never asks about one it does not know — so a typo'd
    key is a prompt that was written, registered, and never used.
    """
    text = (_FW / "ouroboros" / "core" / "prompts.py").read_text(encoding="utf-8")

    for key in ADDENDUMS:
        assert "{" + key + "}" in text, f"{key} is not a placeholder in the core"


def test_the_distiller_is_told_to_keep_the_sign_of_a_constraint():
    """The polarity failure this hook exists to prevent.

    Observed: "identify all required recipients (including observers like X)"
    distilled out of an episode whose expectations listed X under
    ``forbidden_recipients``. The lesson has to be readable as an instruction
    about DIRECTION, not just a general caution, so both the correct and the
    inverted rendering are required to be present.
    """
    text = DISTILL_EXAMPLES.lower()

    assert "sign" in text or "polarity" in text
    # A worked pair, not an abstract rule: the wrong version has to be shown.
    assert "wrong:" in text and "right:" in text
    # The exact inversion that happened, so the example is recognizable.
    assert "observer" in text
    # And the fallback when the trajectory is ambiguous.
    assert "do not guess" in text


def test_the_polarity_guidance_reaches_the_task_level_distill_prompt():
    """``build_memory_distill_system`` is the prompt that produced the bad lesson.

    Ouroboros distills at two levels and they read DIFFERENT prompts: the
    subtask level uses ``MANAGER_SUBTASK_DISTILL_SYSTEM``, which carries no hook,
    while the task level uses ``MEMORY_DISTILL_SYSTEM``, which carries
    ``{distill_examples}``. The inverted lesson was a task-level principle, so
    this is the splice that has to land — a hook on the other prompt would have
    changed nothing.
    """
    PATCH.register_addendums("past", ADDENDUMS)
    try:
        built = CORE.build_memory_distill_system()
    finally:
        PATCH.clear()

    assert DISTILL_EXAMPLES.strip() in built
    assert "{distill_examples}" not in built


@pytest.mark.skipif(
    not (_REPO / "self-evolve-tasks-v2").is_dir(),
    reason="needs the PAST-Bench clone at dataset/past_bench/repo",
)
def test_no_addendum_leaks_a_real_episode_answer_key():
    """Hooks are spliced into EVERY episode, so a concrete name is a global leak.

    ``required_recipients`` / ``forbidden_recipients`` are answer-key fields. A
    prompt naming one of those people both leaks that family's answer and, worse,
    asserts a polarity for them that is only true in one episode.
    """
    names: set[str] = set()
    for path in (_REPO / "self-evolve-tasks-v2").glob("*/*/*/expectations.json"):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        for field in ("required_recipients", "forbidden_recipients"):
            for value in data.get(field) or []:
                value = str(value).strip()
                # Full personal names only: a bare first name is too short to be
                # a reliable leak signal and would flag ordinary prose.
                if len(value.split()) >= 2:
                    names.add(value)

    assert names, "no recipient names found in the clone"
    blob = "\n".join(ADDENDUMS.values())
    leaked = sorted(n for n in names if n in blob)
    assert not leaked, f"addendums name real answer-key people: {leaked}"
