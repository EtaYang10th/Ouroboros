"""Drop retrieved memory that contradicts what a seed tool DOES TODAY.

The observation
---------------
``query_kg`` once lost its ``#N`` variables between calls: ``Executor.set_task_context``
pins a fresh shallow copy of ``Task.context`` per subtask, so a variable written into
the context by one call was gone by the next. Runs discovered this the honest way and
distilled it, producing entries like:

  "In stateless knowledge graph querying tools where temporary variables (like `#0`)
   do not persist across calls, built-in functions like `argmin` or `argmax` will
   fail. To prevent reference errors, extract concrete entity IDs from the tool's
   output to use directly in subsequent queries..."

The tool was then fixed: variables live in a module-level ``_VARIABLE_STORE`` keyed by
item_id, so ``#0`` and ``#1`` both survive, and ``argmin`` / ``argmax`` /
``intersection`` / ``union`` / ``count`` all work on them. The lessons did not change.
Measured on the current pool: 8 memories still assert that variables do not persist,
1 still asserts ``argmin``/``argmax`` will fail, 1 still advises doing set
intersection by hand instead of with the tool's own operator; their combined
``access_count`` is 343.

Why this is worth a guard rather than a cleanup
-----------------------------------------------
Deleting those ten entries fixes today and not the class. A self-evolving pool writes
lessons about tool behaviour, tools get fixed, and nothing in the retrieval path knows
a lesson has expired — the entry keeps its embedding, its recall, and its authority.
Worse, the expired advice is specifically advice to AVOID a capability, so its cost is
invisible: the run that follows it produces a plausible trajectory and simply does
more work, or, when the avoided operator was the one the question needed (a minimum, a
count, an intersection), returns the wrong shape of answer while looking careful.

Two of the kg items that no round of either arm ever solved are of exactly that shape:
the question asks for the extreme member of a set, the injected memory says the
operator that picks extremes cannot be used, and the run answers with the whole set.

The criterion used
------------------
A claim is contradicted only if it can be checked against the tool's own code, and the
check is performed against the LIVE module, never against a hardcoded expectation:

- "variables do not persist" is checked by storing two variables and resolving the
  first one back.
- "operator X is unavailable" is checked against the tool's own ``_VALID_ACTIONS``.

So when a tool regresses, the guard stops firing and the memory becomes true again,
which is the behaviour a guard about staleness has to have. If the tool module cannot
be loaded or its internals have moved, nothing is filtered: a broken probe must not
silently start deleting knowledge.

Scope: this decides what is RENDERED into a prompt. Nothing is deleted from the vault,
injection counts are unchanged, and the entries stay in the trajectory snapshot.
"""

from __future__ import annotations

import importlib.util
import logging
import re
import sys
from pathlib import Path
from typing import Optional

from ouroboros.core.patch import AttributeOverrides

logger = logging.getLogger(__name__)

_TOOL_PATH = Path(__file__).resolve().parent / "base_SOP" / "tools" / "query_kg.py"

#: Phrasings that assert the tool forgets its variables between calls. Written as
#: alternatives rather than one pattern because the claim appears in the pool in
#: several unrelated wordings, and a claim this guard fails to recognise is simply
#: left alone.
_CLAIMS_VARIABLES_LOST = (
    re.compile(r"variables?\b[^.]{0,80}?\b(do|does) not persist", re.I),
    re.compile(r"variables?\b[^.]{0,80}?\bare transient", re.I),
    re.compile(r"variables?\b[^.]{0,80}?\bwill be cleared", re.I),
    re.compile(r"\bstateless\b[^.]{0,80}?variables?", re.I),
    re.compile(r"variables?\b[^.]{0,60}?\bstateless\b", re.I),
    re.compile(r"(clears|overwriting|overwrites)\b[^.]{0,60}?"
               r"(all existing variables|previously stored set)", re.I),
)

#: Claims that a named operator cannot be used. The operator name is captured so it
#: can be checked against the tool's own action list rather than a copy of it.
_CLAIM_OPERATOR_FAILS = re.compile(
    r"\b(argmin|argmax|intersection|union|count)\b[^.]{0,80}?"
    r"\b(will fail|cannot be used|are not supported|is not supported|unsupported|"
    r"do not work|does not work)\b",
    re.I,
)

#: Advice to reimplement a tool operator by hand. Only treated as contradicted when
#: the tool really does provide that operator.
_CLAIM_DO_IT_MANUALLY = re.compile(
    r"\b(perform|do|compute)\b[^.]{0,40}?\b(intersection|union|count)\b"
    r"[^.]{0,40}?\b(locally|in memory|by hand|manually)\b",
    re.I,
)

#: Resolved once per process: (variables_persist, available_operators). None means the
#: probe could not run, and nothing is filtered.
_PROBE: Optional[tuple[bool, frozenset[str]]] = None
_PROBED = False


def _load_tool():
    """Load query_kg.py directly, without importing the patch package."""
    spec = importlib.util.spec_from_file_location("_lifelong_query_kg_probe", _TOOL_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules["_lifelong_query_kg_probe"] = module
    spec.loader.exec_module(module)
    return module


def probe_tool(force: bool = False) -> Optional[tuple[bool, frozenset[str]]]:
    """What the tool actually does: (variables survive a second store, operators).

    Exercises ``_store`` and ``_resolve`` rather than reading the source, because the
    claim is about behaviour and the storage location has already moved once. Uses a
    probe-only context key so a real task's variables are untouched.
    """
    global _PROBE, _PROBED
    if _PROBED and not force:
        return _PROBE
    _PROBED = True
    _PROBE = None
    try:
        tool = _load_tool()
        ctx = {"item_id": "__tool_contract_probe__"}
        tool._VARIABLE_STORE.pop("__tool_contract_probe__", None)
        tool._store(ctx, ["m.probe_a", "m.probe_b"])
        tool._store(ctx, ["m.probe_c"])
        first, err = tool._resolve("#0", ctx)
        second, _ = tool._resolve("#1", ctx)
        tool._VARIABLE_STORE.pop("__tool_contract_probe__", None)
        persists = bool(first) and not err and bool(second)
        operators = frozenset(str(a).lower() for a in tool._VALID_ACTIONS)
        _PROBE = (persists, operators)
    except Exception as e:  # noqa: BLE001 — a broken probe must filter nothing
        logger.warning(f"lifelong_patch: tool_contract probe failed, guard off: {e}")
        _PROBE = None
    return _PROBE


#: Clause boundaries. Deduplication merges related lessons into one entry (joined by
#: newlines, "; additionally", "Additionally,"), so an entry is frequently part true
#: and part expired: the highest-recall one in the pool (access_count 59) states the
#: still-correct URI and tilde rules either side of one expired sentence about
#: variables. Whole-entry rejection would drop two live rules to remove one dead one.
_CLAUSE_SPLIT = re.compile(r"(?:\n+|(?<=[.!?])\s+(?=[A-Z;])|\s*;\s*(?=additionally\b))",
                           re.I)


def stale_clauses(text: str) -> tuple[str, ...]:
    """The clauses of ``text`` that assert a behaviour the tool no longer has."""
    if not text or not text.strip():
        return ()
    probe = probe_tool()
    if probe is None:
        return ()
    persists, operators = probe

    stale: list[str] = []
    for clause in _CLAUSE_SPLIT.split(text):
        clause = clause.strip()
        if not clause:
            continue
        if persists and any(p.search(clause) for p in _CLAIMS_VARIABLES_LOST):
            stale.append(clause)
            continue
        match = _CLAIM_OPERATOR_FAILS.search(clause)
        if match and match.group(1).lower() in operators:
            stale.append(clause)
            continue
        match = _CLAIM_DO_IT_MANUALLY.search(clause)
        if match and match.group(2).lower() in operators:
            stale.append(clause)
    return tuple(stale)


def strip_stale_clauses(text: str) -> str:
    """``text`` with expired clauses removed; empty if nothing survives.

    Returning the surviving text rather than a verdict is what keeps a merged entry
    useful. The caller treats an empty result as "do not render this entry".
    """
    stale = stale_clauses(text)
    if not stale:
        return text
    kept = [
        clause.strip()
        for clause in _CLAUSE_SPLIT.split(text)
        if clause.strip() and clause.strip() not in stale
    ]
    return "\n".join(kept)


def contradicts_tool_contract(text: str) -> bool:
    """True if NOTHING in ``text`` survives the tool-behaviour check.

    Kept as the boolean the ``memory_filter`` seam expects (the core's filter is a
    drop/keep predicate and cannot rewrite text). An entry that is only PARTLY
    expired is reported as renderable here, because dropping it would take its live
    clauses with it; the write-side guard below is what trims those entries, so a
    partly-expired entry stops being produced going forward while the ones already
    in the pool keep their good half.
    """
    if not text or not text.strip():
        return False
    return not strip_stale_clauses(text).strip()


#: Marker so a re-import does not wrap the vault twice.
_MARK = "_lifelong_tool_contract_wrapped"
_OVERRIDES = AttributeOverrides()


def _install_vault() -> None:
    """Trim expired clauses at the vault's single write seam.

    Same seam and same reasoning as ``skillflow_patch.memory_guard``:
    ``prepare_store_deduped`` is the one call both producers go through
    (``Manager.commit`` for distilled candidates and the Judge's failure tip,
    ``_write_distilled_lessons`` for subtask lessons), so one wrapper covers every
    path.

    TRIMS rather than rejects. A rejected entry loses the clauses that are still
    true, and merged entries are the norm here: deduplication is what produced the
    pool's highest-recall kg entry, three clauses of which two remain correct.
    Returning None (drop) is reserved for an entry with nothing left.
    """
    from ouroboros.evolution.memory_vault import MemoryVault

    if getattr(MemoryVault.prepare_store_deduped, _MARK, False):
        return

    original = MemoryVault.prepare_store_deduped

    async def prepare_store_deduped(self, memory, *args, **kwargs):
        content = getattr(memory, "content", "") or ""
        stale = stale_clauses(content)
        if stale:
            kept = strip_stale_clauses(content)
            if not kept.strip():
                logger.info(
                    "lifelong_patch: rejected memory whose every clause contradicts "
                    f"current tool behaviour: {content[:120]!r}"
                )
                return None
            logger.info(
                f"lifelong_patch: trimmed {len(stale)} expired clause(s) from a "
                f"memory: {stale[0][:100]!r}"
            )
            try:
                memory.content = kept
            except Exception:  # noqa: BLE001 — a frozen model must not fail the write
                logger.warning(
                    "lifelong_patch: memory content is not writable, storing as-is"
                )
        return await original(self, memory, *args, **kwargs)

    setattr(prepare_store_deduped, _MARK, True)
    _OVERRIDES.replace(MemoryVault, "prepare_store_deduped", prepare_store_deduped)
    logger.info("lifelong_patch: tool-contract write guard installed")


def install() -> None:
    """Install the write-side guard. Idempotent; never raises."""
    try:
        _install_vault()
    except Exception as e:  # noqa: BLE001 — a dead guard must not kill a run
        logger.warning(f"lifelong_patch: tool_contract install failed: {e}")


def uninstall() -> None:
    _OVERRIDES.restore()
