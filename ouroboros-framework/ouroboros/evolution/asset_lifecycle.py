"""The one place tools and skills are retired, with their cascades.

Retiring a tool also retires the evolved skills that rely on it (a playbook
telling the agent to call a missing tool is worse than none). Base skills are
never removed; they are filtered out at delivery while a referenced tool is
missing, as are memories whose ``tool_refs`` name it. Retiring a skill makes the
memories folded into it promotable again.

Every caller (governance, seed pruning, suppression, the dashboard, pool
cleanup) goes through here so the cascade and the event log cannot be skipped.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

logger = logging.getLogger(__name__)


async def retire_tool(
    registry, packer, name: str, reason: str, *, vault=None, allow_base: bool = False,
    evidence: Optional[dict] = None,
) -> dict[str, Any]:
    """Remove a tool and the evolved skills that rely on it.

    ``allow_base`` is for operator actions (suppression, dashboard, pool
    cleanup); automatic governance never removes a base tool. Cascaded skills
    go through :func:`retire_skill`, so their memories (``vault``) are restored.

    Returns {"status": retired|not_found|refused_base|refused_builtin,
    "cascade": [{"kind","name","action"}...]}.
    """
    entry = registry.get(name) if registry is not None else None
    if entry is None:
        return {"status": "not_found", "cascade": []}
    if not allow_base:
        if getattr(entry, "provenance", "evolved") == "base":
            return {"status": "refused_base", "cascade": []}
        if getattr(getattr(entry, "source", None), "value", "synthesized") != "synthesized":
            return {"status": "refused_builtin", "cascade": []}
    cascade: list[dict[str, str]] = []
    referencing = getattr(packer, "skills_referencing_tool", None)
    if callable(referencing):
        for skill in referencing(name):
            if getattr(skill, "provenance", "evolved") == "base":
                cascade.append({"kind": "skill", "name": skill.name, "action": "filtered"})
                continue
            outcome = await retire_skill(
                packer, vault, skill.name, reason=f"relied on retired tool '{name}'"
            )
            if outcome["status"] == "retired":
                cascade.append({"kind": "skill", "name": skill.name, "action": "retired"})
                cascade.extend(outcome["cascade"])
    registry.unregister(name, reason=reason, evidence=evidence, cascade=cascade)
    logger.info(f"asset_lifecycle: retired tool '{name}' ({reason}); cascade={cascade}")
    return {"status": "retired", "cascade": cascade}


async def retire_skill(
    packer, vault, name: str, reason: str, *, allow_base: bool = False,
    evidence: Optional[dict] = None,
) -> dict[str, Any]:
    """Remove a skill; memories folded into it become promotable again."""
    skill = packer.get_skill(name) if packer is not None else None
    if skill is None:
        return {"status": "not_found", "cascade": []}
    if not allow_base and getattr(skill, "provenance", "evolved") == "base":
        return {"status": "refused_base", "cascade": []}
    cascade: list[dict[str, str]] = []
    if vault is not None and hasattr(vault, "clear_promotions"):
        try:
            for mid in await vault.clear_promotions(name):
                cascade.append({"kind": "memory", "name": mid, "action": "restore"})
        except Exception as e:  # noqa: BLE001 - the skill still goes
            logger.warning(f"asset_lifecycle: clearing promotions into '{name}' failed: {e}")
    if not packer.unregister(name, reason=reason, evidence=evidence, cascade=cascade):
        return {"status": "not_found", "cascade": cascade}
    return {"status": "retired", "cascade": cascade}


def missing_tools(registry, tool_names) -> list[str]:
    """The subset of ``tool_names`` not currently registered."""
    if registry is None:
        return []
    return [t for t in tool_names or [] if registry.get(t) is None]


def deliverable_skill(registry, skill) -> bool:
    """A skill is delivered only while every tool it relies on exists."""
    return not missing_tools(registry, getattr(skill, "tools", []))


def deliverable_memory(registry, memory) -> bool:
    """A memory naming a tool that was retired is not delivered."""
    return not missing_tools(registry, getattr(memory, "tool_refs", []))
