"""InjectedContext - what the Manager hands the Worker before a subtask runs.

Its own module so both the read side (Delivery, which produces it) and the
Manager facade (which re-exports it for backward-compatible imports) can depend
on it without a circular import.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class InjectedContext:
    """What the Manager hands to the Worker before a subtask runs."""

    memory_context: str = ""
    skill_context: str = ""
    memory_items: list[dict[str, Any]] = field(default_factory=list)
    skill_items: list[dict[str, Any]] = field(default_factory=list)
    memory_ids: list[str] = field(default_factory=list)  # for post-hoc access feedback
    # Curated tool subset for THIS subtask. ``[]`` explicitly means no tools;
    # ``None`` is reserved for a delivery failure that requires the legacy full
    # registry fallback.
    tool_names: Optional[list[str]] = None
    raw_tool_names: Any = None
    tool_fallback_reason: str = ""
    curation_reasoning: str = ""  # why this subset (observability)
    # True IFF this subset was NOT curated: the curation LLM call or its JSON
    # parse FAILED and we fell back to raw recall candidates (no relevance
    # signal). A trajectory-visible "this was a manager fallback, not a curated
    # pick" flag. False on the normal curated path AND on the benign
    # no-candidates path (nothing to curate is not a failure).
    curation_fallback: bool = False
    # Plan-stage scene (one sentence naming what the task must accomplish or
    # decide), reused as the retrieval anchor for every subtask's deliver().
    # Empty => plain query.
    scene: str = ""
    # Plan-stage keywords (same LLM pass as scene); keyword leg of hybrid recall.
    # Empty => semantic-only recall.
    keywords: list[str] = field(default_factory=list)
