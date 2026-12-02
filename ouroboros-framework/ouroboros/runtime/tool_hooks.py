"""Hooks a seed tool may declare, and the core's only way to read them.

Two hook families, same discipline: the tool answers a question only it can
answer, and the core learns no tool name, no dirname and no benchmark.

WORKSPACE HOOKS — WHY THEY EXIST
--------------------------------
A tool that keeps ONE writable environment per task cannot take concurrent
writers: the Executor's parallel subtasks would interleave inside a single
rootfs. The runner already supports serializing such calls — it FIFO-orders
every call sharing a ``resource_key`` — but the core had no way to learn a
tool's key, so it hardcoded one tool's name and one patch's workspace dirname.
Only that tool got the protection; a second patch shipping its own sandbox tool
ran unserialized even though it defined the very same hook.

A tool declares ``"workspace_scoped": True`` in its ``__TOOL_META__`` and
exposes either or both module-level functions:

- ``workspace_resource_key(task_context) -> str`` — calls returning the same
  string are run one at a time.
- ``cleanup_workspace(task_context) -> None`` — called once at task end. A tool
  whose workspace IS its graded submission simply omits this, and nothing is
  torn down.
- ``reset_workspace(task_context) -> None`` — called before a replan RETRY, so
  the next attempt starts from the environment the task shipped rather than from
  the previous attempt's leftovers. Distinct from ``cleanup_workspace`` because
  the two moments differ: cleanup is the end of the task (nothing runs after it),
  while a reset is mid-task and MUST leave the workspace re-creatable. A tool
  whose environment is stateless omits this and nothing is reset.

PREFLIGHT HOOK — WHY IT EXISTS
------------------------------
A tool that depends on an external service (an API key, an endpoint) can be
registered and still be unusable, and finding that out on task 1 of 600 pollutes
the memory pool with "tool unavailable" lessons. So the harness probes before the
run. That probe used to live in ``scripts/run_eval.py``, which meant the CORE
carried one domain's search endpoint, model name and auth header — and got the
blast radius wrong in both directions: a dataset that never searches still
reported a missing key as an issue, and a dead search backend aborted its run
outright.

A tool exposes ``preflight() -> dict`` (or a bool/str) reporting whether its own
backend answers. Only the tool knows what "reachable" means for it, including its
internal fallbacks — ``web_search`` tries Brave, then SerpAPI, then DuckDuckGo and
is fine if any answers, which is one tool's business and not a core policy.

Whether a failure is FATAL is not the tool's call either: it depends on the
dataset. :func:`run_preflight` takes the tools the run declares it cannot work
without (a loader's ``required_tools``) and fails only on those; everything else
degrades to a warning.

WHY IN-PROCESS EXEC IS SAFE HERE, AND ONLY HERE
-----------------------------------------------
Answering "what is your key" must happen BEFORE the call is dispatched, because
the key IS the lock the dispatch waits on — so it cannot be asked of the
subprocess that runs the tool. The module is therefore imported in THIS process,
which is why :func:`load_hook_module` refuses anything that is not a
``provenance == "base"`` seed: those are human-authored files under a
``base_SOP/`` tree that :meth:`SeedRegistrar._extract_tool_meta` already imports
here at startup, so no new code becomes trusted. SYNTHESIZED (``provenance ==
"evolved"``) tools are LLM-written and stay confined to the sandboxed runner;
``ToolForge`` never copies these flags onto them (it hardcodes
``provenance="evolved"`` and forwards only description/schema/dependencies/tags),
so an evolved tool cannot opt itself in.
"""

from __future__ import annotations

import importlib.util
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)

# code_path -> (mtime_ns, module). Keyed by mtime so an edited seed tool is
# re-read rather than served stale, and cached because _resource_key runs on
# EVERY synthesized tool call while a module exec costs milliseconds.
_MODULE_CACHE: dict[str, tuple[int, Any]] = {}


def _is_trusted_seed(tool_entry: Any) -> bool:
    """Whether this entry is a human-authored seed we may import (see module doc)."""
    if getattr(tool_entry, "provenance", "evolved") != "base":
        return False
    return bool(getattr(tool_entry, "code_path", None))


def _is_declared_seed(tool_entry: Any) -> bool:
    """Whether this entry opted into the WORKSPACE hooks AND is allowed to."""
    if not getattr(tool_entry, "workspace_scoped", False):
        return False
    if getattr(tool_entry, "provenance", "evolved") != "base":
        logger.warning(
            f"Tool '{getattr(tool_entry, 'name', '?')}' declares workspace_scoped "
            f"but is not a base seed; ignoring the declaration."
        )
        return False
    return bool(getattr(tool_entry, "code_path", None))


def load_hook_module(tool_entry: Any, *, require_declaration: bool = True) -> Optional[Any]:
    """Import a trusted seed tool's module in-process, or None. Never raises.

    ``require_declaration`` gates on the workspace opt-in flag. Preflight passes
    False: a tool declares that hook by DEFINING the function, and there is no
    state to serialize, so a second flag would be one more thing to forget.
    """
    allowed = _is_declared_seed if require_declaration else _is_trusted_seed
    if not allowed(tool_entry):
        return None
    code_path = str(tool_entry.code_path)
    try:
        mtime = Path(code_path).stat().st_mtime_ns
    except OSError:
        return None
    cached = _MODULE_CACHE.get(code_path)
    if cached is not None and cached[0] == mtime:
        return cached[1]
    try:
        spec = importlib.util.spec_from_file_location(
            f"_ouro_hooks_{Path(code_path).stem}", code_path
        )
        if spec is None or spec.loader is None:
            return None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    except Exception as e:  # noqa: BLE001 — a bad seed must not break dispatch
        logger.warning(f"Could not load workspace hooks from {code_path}: {e}")
        return None
    _MODULE_CACHE[code_path] = (mtime, module)
    return module


def resource_key_for(tool_entry: Any, task_context: dict[str, Any]) -> Optional[str]:
    """The tool's serialization key, or None for "no shared resource".

    None is the safe answer: it means the call runs in parallel, which is what
    every tool that declares nothing already did.
    """
    module = load_hook_module(tool_entry)
    hook = getattr(module, "workspace_resource_key", None) if module else None
    if hook is None:
        return None
    try:
        key = hook(dict(task_context or {}))
    except Exception as e:  # noqa: BLE001
        logger.warning(
            f"Tool '{getattr(tool_entry, 'name', '?')}' workspace_resource_key "
            f"failed: {e}. Running unserialized."
        )
        return None
    return str(key) or None


def declares_cleanup(tool_entry: Any) -> bool:
    """Whether this tool wants ``cleanup_workspace`` run at task end."""
    module = load_hook_module(tool_entry)
    return module is not None and getattr(module, "cleanup_workspace", None) is not None


def declares_reset(tool_entry: Any) -> bool:
    """Whether this tool wants ``reset_workspace`` run before a replan retry."""
    module = load_hook_module(tool_entry)
    return module is not None and getattr(module, "reset_workspace", None) is not None


# ---------------------------------------------------------------------------
# Preflight
# ---------------------------------------------------------------------------

@dataclass
class PreflightResult:
    """What one tool's ``preflight()`` reported.

    ``ok`` False with ``required`` True is the only fatal combination, and that
    decision is the RUN's (see :func:`run_preflight`), not the tool's.
    """

    tool: str
    ok: bool
    detail: str = ""
    required: bool = False

    def __str__(self) -> str:
        state = "ok" if self.ok else "FAILED"
        return f"{self.tool}: {state}" + (f" ({self.detail})" if self.detail else "")


@dataclass
class PreflightReport:
    """Every probed tool's verdict, plus which failures are fatal for this run."""

    results: list[PreflightResult] = field(default_factory=list)

    @property
    def failures(self) -> list[PreflightResult]:
        return [r for r in self.results if not r.ok]

    @property
    def fatal(self) -> list[PreflightResult]:
        """Failures of tools the run declared it cannot work without."""
        return [r for r in self.failures if r.required]

    def summary(self) -> str:
        return "; ".join(str(r) for r in self.results) or "no tool declared a preflight"


def _normalize(tool_name: str, raw: Any, required: bool) -> PreflightResult:
    """Coerce a tool's ``preflight()`` return into a :class:`PreflightResult`.

    Three shapes are accepted because a probe's natural answer differs: a bool
    ("my endpoint answered"), a string (a reason it did not), or a dict when the
    tool wants to report both plus detail. Anything else is treated as a pass with
    the value stringified -- a tool with an odd return type has still RUN, and
    inventing a failure from it would fail runs for a formatting mistake.
    """
    if isinstance(raw, dict):
        return PreflightResult(
            tool=tool_name,
            ok=bool(raw.get("ok", True)),
            detail=str(raw.get("detail", "") or ""),
            required=required,
        )
    if isinstance(raw, bool):
        return PreflightResult(tool=tool_name, ok=raw, required=required)
    if isinstance(raw, str):
        text = raw.strip()
        # A non-empty string is a REASON, which only exists when something is
        # wrong; "" means "nothing to report".
        return PreflightResult(
            tool=tool_name, ok=not text, detail=text, required=required
        )
    return PreflightResult(
        tool=tool_name, ok=True, detail="" if raw is None else str(raw), required=required
    )


def run_preflight(tools: Any, required_tools: Any = ()) -> PreflightReport:
    """Probe every registered seed tool that defines ``preflight()``.

    ``tools`` is the registry's entries; ``required_tools`` names the tools this
    run cannot work without (a loader's ``required_tools``), which is what makes a
    failure fatal. A tool with no probe is silently skipped -- most tools have
    nothing external to check, and absence is not a finding.

    Never raises: a probe that itself explodes is reported as that tool's failure,
    because a broken probe says nothing about the other tools.
    """
    required = {str(t) for t in (required_tools or ())}
    report = PreflightReport()
    for entry in tools or ():
        name = str(getattr(entry, "name", "") or "")
        module = load_hook_module(entry, require_declaration=False)
        probe = getattr(module, "preflight", None) if module else None
        if probe is None:
            continue
        try:
            raw = probe()
        except Exception as e:  # noqa: BLE001 - a probe fault is that tool's finding
            report.results.append(PreflightResult(
                tool=name, ok=False, detail=f"{type(e).__name__}: {e}",
                required=name in required,
            ))
            continue
        report.results.append(_normalize(name, raw, name in required))
    return report
