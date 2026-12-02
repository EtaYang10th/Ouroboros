"""Two views onto ``Task.context``: what TOOLS may read vs what PROMPTS may show.

Why this seam exists
--------------------
``Task.context`` serves two consumers with conflicting needs:

1. **Tools.** The Executor forwards the whole dict into any synthesized tool
   whose ``run()`` declares a ``task_context`` parameter — that is how a tool
   rebuilds per-case state (a table to query, a sandbox to reseed) from data the
   loader attached.
2. **Prompts.** Planner / Executor / Manager render the same dict into model
   context, and the Executor RESENDS it on every tool-calling turn, so anything
   in it is billed once per turn.

Some fields are required by (1) but pure cost in (2): a bulk data dump the agent
can query through a tool anyway, or an init script the loader already quoted in
the query. Deleting them breaks the tools; keeping them re-renders every turn.

The convention
--------------
A loader may list such keys under the reserved context key ``tool_only_keys``.
Those keys stay in ``Task.context`` (tools see them unchanged) and are dropped
from every prompt-facing rendering, along with the marker key itself.

The core stays domain-agnostic: it never learns WHICH fields matter, only that
the loader declared some. Contexts without the marker render exactly as before.
"""

from __future__ import annotations

from typing import Any, Optional

#: Reserved ``Task.context`` key. Value: a list of context key names that are
#: forwarded to opt-in tools but never rendered into a prompt.
TOOL_ONLY_KEYS = "tool_only_keys"


def tool_only_keys(context: Optional[dict[str, Any]]) -> frozenset[str]:
    """Names the loader declared tool-visible-only (plus the marker key itself).

    Returns an empty set for any context without the marker, so callers can
    apply the filter unconditionally.
    """
    if not isinstance(context, dict):
        return frozenset()
    raw = context.get(TOOL_ONLY_KEYS)
    if not isinstance(raw, (list, tuple, set, frozenset)):
        return frozenset()
    names = {str(k).strip() for k in raw if str(k).strip()}
    if not names:
        return frozenset()
    return frozenset(names | {TOOL_ONLY_KEYS})


def prompt_visible_context(context: Optional[dict[str, Any]]) -> dict[str, Any]:
    """The subset of ``context`` that may appear in a model-facing prompt.

    Key order is preserved so renderings stay byte-identical apart from the
    removed keys.
    """
    if not isinstance(context, dict):
        return {}
    hidden = tool_only_keys(context)
    if not hidden:
        return dict(context)
    return {k: v for k, v in context.items() if k not in hidden}
