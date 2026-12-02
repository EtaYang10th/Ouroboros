"""Extend the SUBTASK-level distiller's prompt, which has no addendum hook.

WHY A MONKEY-PATCH AND NOT A HOOK
---------------------------------
The lesson this patch exists to suppress is written at BOTH distillation levels.
Traced across the with-pool family run, of 22 injected grader-hunting memories 19
came from task-level ``distilled_principles`` and 3 from subtask-level
``subtask_records[].distilled_lessons`` — and the subtask level is where the most
damaging variant appeared (validate future work against an existing artifact the
agent itself produced). ``MEMORY_DISTILL_SYSTEM`` exposes ``{distill_examples}``;
``MANAGER_SUBTASK_DISTILL_SYSTEM`` exposes no slot at all, so the module attribute
is the only seam.

This works because
``Manager.distill_subtask_lessons`` imports the name INSIDE the function body and
re-reads the module attribute on every call. The patch lifecycle restores the
attribute before activating another dataset.

WHERE THIS IS FRAGILE
---------------------
- If that import moves to module scope, the swap becomes a no-op.
- The replacement APPENDS to whatever upstream currently says rather than
  restating it, so upstream edits to the base prompt survive. What it cannot
  survive is the base prompt gaining a ``{}`` format slot: the Manager
  concatenates this string rather than formatting it, but ``build_tagging_
  instructions`` output is appended alongside, so a stray brace would only bite
  if upstream started calling ``.format`` on it. Pinned by
  ``tests/test_skillflow_distill_guard.py``.
"""

from __future__ import annotations

import logging

from ouroboros.core.patch import AttributeOverrides

from .prompts import DISTILL_AUTHORITY_DISCIPLINE, DISTILL_CONCRETE_REQUIREMENTS

logger = logging.getLogger(__name__)
_OVERRIDES = AttributeOverrides()

#: Header separating the appended discipline from upstream's own text, so a human
#: reading a captured prompt can tell which part is domain policy.
_SECTION = "\n== WHAT NOT TO PRESCRIBE (domain policy) ==\n"

#: Both levels get the same two sections, in the same wording, for the same reason
#: the suppression rule is shared: the weak-lesson shape was measured at both, and
#: wording that drifts between levels produces a pool where half the entries state a
#: requirement and half only note that one exists.
_SECTION_CONCRETE = "\n== WHAT TO WRITE INSTEAD (domain policy) ==\n"

#: Marker attribute cannot live on a str, so idempotence is by substring identity.
_SENTINEL = "PRESCRIBING AN UNREACHABLE AUTHORITY"


def build_subtask_distill_system(base: str) -> str:
    """``base`` with this domain's distillation policy appended."""
    return (
        base
        + _SECTION
        + DISTILL_AUTHORITY_DISCIPLINE
        + _SECTION_CONCRETE
        + DISTILL_CONCRETE_REQUIREMENTS
    )


def install() -> None:
    """Swap ``MANAGER_SUBTASK_DISTILL_SYSTEM``. Idempotent; never raises."""
    try:
        from ouroboros.core import prompts

        current = prompts.MANAGER_SUBTASK_DISTILL_SYSTEM
        if _SENTINEL in current:
            return
        _OVERRIDES.replace(
            prompts, "MANAGER_SUBTASK_DISTILL_SYSTEM", build_subtask_distill_system(current)
        )
        logger.info(
            "skillflow_patch: MANAGER_SUBTASK_DISTILL_SYSTEM extended with "
            "authority discipline"
        )
    except Exception as e:  # noqa: BLE001 — a dead guard must not kill a run
        logger.warning(f"skillflow_patch: distill_guard install failed: {e}")


def uninstall() -> None:
    _OVERRIDES.restore()
