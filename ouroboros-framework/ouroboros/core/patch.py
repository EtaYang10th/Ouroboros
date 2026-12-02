"""Domain patch registry — the ONE seam by which task-specific content enters
the otherwise task-agnostic Ouroboros core.

Rationale
---------
Ouroboros is a general-purpose agent: the core framework must not hardcode any single
task domain's priors (e.g. domain label sets, policy names). But
real deployments DO need domain content — worked examples in prompts, an
a terminal-answer discipline, a seed asset pool, a memory-tag taxonomy. This module
lets that content live OUTSIDE the core, in a ``<name>_patch`` package that is
activated per-dataset, and be injected through named, string-only hooks.

Contract
--------
- A patch package (e.g. ``lifelong_patch``) calls :func:`register_addendums` at
  import time with a ``{hook_key: text}`` map plus optional ``seed_dir`` /
  ``memory_tags_path`` pointers.
- The core reads hooks with :func:`get`, which returns ``""`` when no patch is
  active or the key is absent — so every call site degrades to a clean,
  domain-free prompt with zero behavioral change.
- :func:`activate_patch` imports the patch package (triggering its
  self-registration) and returns a :class:`PatchInfo` the runtime uses to point
  the seed registrar / memory-tag loader at patch-supplied resources.
- Optional lifecycle hooks install runtime replacements on activation and restore
  them on a switch or :func:`clear`; the registry knows no domain-specific code.

The core NEVER learns the concrete hook TEXT or the taxonomy VALUES — it only
knows there is "a patch with named string hooks". This mirrors how
``memory_tags.json`` already externalizes the classification taxonomy.
"""

from __future__ import annotations

import importlib
import logging
from dataclasses import dataclass, field
from typing import Callable, Optional

logger = logging.getLogger(__name__)


class AttributeOverrides:
    """Restore a patch's attribute replacements when its runtime is deactivated."""

    _MISSING = object()

    def __init__(self) -> None:
        self._changes: list[tuple[object, str, object, object]] = []

    def replace(self, owner: object, name: str, value: object) -> None:
        previous = getattr(owner, name, self._MISSING)
        if previous is value:
            return
        self._changes.append((owner, name, previous, value))
        setattr(owner, name, value)

    def restore(self) -> None:
        for owner, name, previous, installed in reversed(self._changes):
            # Preserve any independent replacement made after this patch installed.
            if getattr(owner, name, self._MISSING) is not installed:
                continue
            if previous is self._MISSING:
                delattr(owner, name)
            else:
                setattr(owner, name, previous)
        self._changes.clear()


@dataclass
class PatchInfo:
    """What an activated patch exposes to the runtime.

    - ``name``: the patch name (``lifelong`` for the ``lifelong_patch`` package).
    - ``addendums``: named string hooks injected into core prompts.
    - ``seed_dir``: optional path (relative to framework root or absolute) to an
      additional base_SOP-shaped seed asset directory to register on top of the
      core seeds. ``None`` => no extra seeds.
    - ``memory_tags_path``: optional path to a ``memory_tags.json`` supplying the
      domain tagging taxonomy. ``None`` => keep whatever the config loaded.
    - ``memory_filter``: optional OPAQUE callable ``(candidate, reference) -> bool``
      answering "may this recalled memory be left out of the rendered prompt?".
      Domain-owned because deciding that a lesson is a mere restatement requires
      knowing the domain's own delivery vocabulary (e.g. which fence languages it
      grades). ``None`` => nothing is ever filtered, which is the correct default:
      a dataset that declares no filter keeps every recalled memory.
    - ``config_overrides``: optional dataset-level config overrides — a nested
      dict of ``{section: {key: value}}`` leaves that DEEP-MERGE on top of the
      ``configs/`` defaults when this patch is active. Only the leaf keys the
      patch declares are overridden; every other default is preserved. Empty
      dict => the dataset uses the plain global defaults. This is the seam by
      which e.g. lifelong/skills raise their replan budgets above the global
      default WITHOUT editing ``default.yaml``. The patch supplies these
      from its OWN ``config.yaml`` (domain config lives in the patch package).
    - ``dashboard_port``: optional monitoring-window port for this domain, so
      each dataset gets its OWN dashboard instance (start_qdrant.sh reads it).
      0 => fall back to the launcher's default port.
    - ``tmux_session``: optional dataset-level tmux session name for the eval
      run, so each dataset's run lives in its OWN session and never collides
      with another dataset's (start_qdrant.sh reads it as the default
      OURO_TMUX_SESSION). "" => fall back to the launcher's default session.
    """

    name: str
    addendums: dict[str, str] = field(default_factory=dict)
    seed_dir: Optional[str] = None
    memory_tags_path: Optional[str] = None
    config_overrides: dict = field(default_factory=dict)
    dashboard_port: int = 0
    tmux_session: str = ""
    # Domain-owned memory render filter. Opaque payload: the registry only
    # carries the callable through and never calls or inspects it. Manager is the
    # only reader.
    memory_filter: Optional[object] = None
    # Domain-owned VERDICT DETECTOR: ``(text) -> bool``, True iff the text carries
    # this benchmark's ANSWER in its own schema. Domain-owned because recognizing
    # an answer means knowing the answer schema, which the core must not learn.
    # Its one reader is the planner's consistency correction: a layer that already
    # states the answer IS the final layer. None => that correction never runs and
    # the planner's self-reported flag stands, which is the pre-feature behavior
    # and what every dataset registering no detector keeps.
    verdict_detector: Optional[object] = None
    # Domain-owned OBJECTIVE SCORER (an ouroboros.core.verifier.TaskVerifier).
    # Same opaque-payload discipline: the registry stores and forwards it and
    # never calls it. It belongs to the patch because only the dataset knows how
    # to invoke its own scorer, and the core must not learn a benchmark's grading
    # protocol. None => this dataset supplies no score, so the Judge stays
    # trajectory-only no matter what `verifier.enabled` says (the policy reports
    # `no-verifier-registered` rather than silently scoring 0).
    verifier: Optional[object] = None
    # Domain-owned FINAL-ANSWER REVIEWER: an async callable
    # ``(task, answer, trajectory) -> str`` invoked once after aggregation and
    # BEFORE the answer is graded, free to return a revised answer (or the same
    # one). Same opaque-payload discipline: the registry only forwards it.
    #
    # It exists because some domains can catch a specific wrong-answer shape only
    # once the answer exists, and catching it after grading would be pointless —
    # the grade, the objective score and the replan decision all read the answer.
    # The core knows nothing about what makes an answer wrong here; it only offers
    # the seat. None => the aggregated answer is graded unchanged, which is every
    # dataset's behavior by default.
    answer_reviewer: Optional[object] = None
    # Domain-owned Manager SUBCLASS (a type, not an instance). Same opaque-payload
    # discipline: the registry stores and forwards the class and never constructs
    # or inspects it; the single construction site (scripts/run_eval.py) asks for
    # it and falls back to the core Manager when None. This is the seam for a
    # domain that needs to change an asset-lifecycle decision the core must not
    # take a position on — e.g. whether a wrongly-graded episode's distilled
    # lessons should be revoked. None => the core Manager is used unchanged.
    manager_class: Optional[type] = None
    # Domain-owned Executor SUBCLASS (a type, not an instance). Same
    # opaque-payload discipline as manager_class: the registry stores and
    # forwards the class and never constructs or inspects it; each construction
    # site asks for it and falls back to the core Executor when None. This is the
    # seam for a domain whose TERMINAL answer has a delivery form the core must
    # not learn — the subclass overrides the Executor's terminal hooks to state
    # that form and to bounce an answer that does not carry it. The subclass must
    # keep the core Executor's constructor signature, since the call sites are
    # the core's. None => the core Executor is used unchanged.
    executor_class: Optional[type] = None
    # Seed tool name -> ouroboros.runtime.run_via.RunVia: how a forged tool with
    # that ``run_via`` executes inside this dataset's task environment.
    tool_runners: dict = field(default_factory=dict)
    # ``(step) -> list[(code, run_via)]``: which executed code in a step may seed
    # a forged tool. None => the core default (python_executor code, host-run).
    forge_source: Optional[Callable] = None
    # Paired synchronous hooks for patch-owned changes to shared runtime classes.
    activation_hook: Optional[Callable[[], None]] = None
    deactivation_hook: Optional[Callable[[], None]] = None


# Module-level singleton: the currently active patch, or None (task-agnostic).
_ACTIVE: Optional[PatchInfo] = None


def register_addendums(
    name: str,
    addendums: dict[str, str],
    *,
    seed_dir: Optional[str] = None,
    memory_tags_path: Optional[str] = None,
    memory_filter: Optional[object] = None,
    verdict_detector: Optional[object] = None,
    verifier: Optional[object] = None,
    manager_class: Optional[type] = None,
    executor_class: Optional[type] = None,
    answer_reviewer: Optional[object] = None,
    config_overrides: Optional[dict] = None,
    dashboard_port: int = 0,
    tmux_session: str = "",
    tool_runners: Optional[dict] = None,
    forge_source: Optional[Callable] = None,
    activation_hook: Optional[Callable[[], None]] = None,
    deactivation_hook: Optional[Callable[[], None]] = None,
) -> None:
    """Register a patch's prompt hooks + resource pointers (called by the patch
    package at import time). The LAST registration wins, so activating a
    different patch cleanly replaces the previous one.

    ``config_overrides`` is a nested ``{section: {key: value}}`` dict of
    dataset-level config leaves that deep-merge on top of the ``configs/``
    defaults when this patch is active (see :func:`config_overrides`). The
    registry only stores and forwards it — the runtime (run_eval / chat_runner)
    is the sole applier, so patch.py stays free of any config schema.
    """
    global _ACTIVE
    clear()
    _ACTIVE = PatchInfo(
        name=name,
        addendums=dict(addendums or {}),
        seed_dir=seed_dir,
        memory_tags_path=memory_tags_path,
        memory_filter=memory_filter,
        verdict_detector=verdict_detector,
        verifier=verifier,
        manager_class=manager_class,
        executor_class=executor_class,
        answer_reviewer=answer_reviewer,
        config_overrides=dict(config_overrides or {}),
        dashboard_port=int(dashboard_port or 0),
        tmux_session=str(tmux_session or ""),
        tool_runners=dict(tool_runners or {}),
        forge_source=forge_source,
        activation_hook=activation_hook,
        deactivation_hook=deactivation_hook,
    )
    try:
        if activation_hook is not None:
            activation_hook()
    except Exception:
        clear()
        raise
    logger.info(
        f"Patch '{name}' registered: {len(_ACTIVE.addendums)} prompt hook(s), "
        f"seed_dir={seed_dir!r}, memory_tags_path={memory_tags_path!r}, "
        f"verdict_detector={'yes' if verdict_detector is not None else 'no'}, "
        f"verifier={'yes' if verifier is not None else 'no'}, "
        f"manager_class={getattr(manager_class, '__name__', 'core')}, "
        f"executor_class={getattr(executor_class, '__name__', 'core')}, "
        f"config_overrides={'yes' if _ACTIVE.config_overrides else 'no'}, "
        f"dashboard_port={_ACTIVE.dashboard_port or '(default)'}, "
        f"tmux_session={_ACTIVE.tmux_session or '(default)'}"
    )


def memory_filter() -> Optional[object]:
    """Return the active patch's opaque memory render filter, or None.

    None means "render every recalled memory" — the safe default, and what every
    dataset that declares no filter gets.
    """
    if _ACTIVE is None:
        return None
    return _ACTIVE.memory_filter


def verdict_detector() -> Optional[object]:
    """Return the active patch's verdict detector, or None.

    None means "this dataset does not tell the core what its answer looks like",
    so the planner's self-reported ``is_final`` stands unchecked — the behavior
    every dataset without a detector keeps, unchanged.
    """
    if _ACTIVE is None:
        return None
    return _ACTIVE.verdict_detector


def verifier() -> Optional[object]:
    """Return the active patch's objective scorer, or None.

    None means "this dataset supplies no score", which is the honest default: a
    dataset with no scorer must leave the Judge trajectory-only rather than have
    a missing score read as a zero.
    """
    if _ACTIVE is None:
        return None
    return _ACTIVE.verifier


def manager_class() -> Optional[type]:
    """Return the active patch's Manager subclass, or None.

    None means "use the core Manager" — the default for every dataset that does
    not need to alter an asset-lifecycle decision. The caller constructs it with
    the core Manager's own signature, so a subclass must not change that.
    """
    if _ACTIVE is None:
        return None
    return _ACTIVE.manager_class


def executor_class() -> Optional[type]:
    """Return the active patch's Executor subclass, or None.

    None means "use the core Executor" — the default for every dataset whose
    terminal answer needs no domain-specific delivery form. The caller constructs
    it with the core Executor's own signature, so a subclass must not change that.
    """
    if _ACTIVE is None:
        return None
    return _ACTIVE.executor_class


def tool_runner(seed_tool: str):
    """The active patch's RunVia adapter for ``seed_tool``, or None."""
    if _ACTIVE is None:
        return None
    return _ACTIVE.tool_runners.get(seed_tool)


def forge_source() -> Optional[Callable]:
    """The active patch's forge-source extractor, or None (core default)."""
    if _ACTIVE is None:
        return None
    return _ACTIVE.forge_source


def answer_reviewer() -> Optional[object]:
    """Return the active patch's final-answer reviewer, or None.

    None means the aggregated answer is graded exactly as produced — the default
    for every dataset that does not need a second look at its own answer.
    """
    if _ACTIVE is None:
        return None
    return _ACTIVE.answer_reviewer


def config_overrides() -> dict:
    """Return the active patch's dataset-level config overrides, or ``{}``.

    The single accessor the runtime uses to fetch a domain's config leaves to
    deep-merge on top of the ``configs/`` defaults. Returns an empty dict when
    no patch is active or the active patch declared no overrides — so a dataset
    with no patch (or a patch with none) transparently uses the plain defaults.
    """
    if _ACTIVE is None:
        return {}
    return _ACTIVE.config_overrides


def dashboard_port() -> int:
    """Return the active patch's monitoring-window port, or 0 (use default).

    The accessor the launcher uses to pick which port a dataset's dashboard
    binds to. 0 => no patch active / patch declared none => caller falls back to
    its own default port.
    """
    if _ACTIVE is None:
        return 0
    return _ACTIVE.dashboard_port


def tmux_session() -> str:
    """Return the active patch's dataset-level tmux session name, or "".

    The accessor the launcher uses to pick which tmux session a dataset's eval
    run lives in. "" => no patch active / patch declared none => caller falls
    back to its own default session name.
    """
    if _ACTIVE is None:
        return ""
    return _ACTIVE.tmux_session


def load_patch_config(package_file: str) -> dict:
    """Load a patch package's own domain/dataset config and return it as a plain
    dict (``{}`` if absent/empty).

    A patch calls this with ``__file__`` so its config lives INSIDE the patch
    package — the natural home for per-domain settings — instead of the global
    ``configs/``. The patch config is SPLIT into two sibling files that mirror
    the global ``configs/`` layout:

    - ``config.yaml`` (≈ ``configs/default.yaml``): non-model settings —
      ``config_overrides`` (runtime/worker/manager leaves), ``dashboard_port``,
      ``tmux_session``.
    - ``models.yaml`` (≈ ``configs/models.yaml``): the domain's LLM/embedding
      overrides, written in the SAME top-level shape as the global file
      (``llm:`` / ``embedding:`` sections).

    This helper reads BOTH and folds ``models.yaml``'s ``llm`` / ``embedding``
    sections INTO the returned ``config_overrides`` (merged under their section
    names), so the caller keeps using a single ``config_overrides`` map exactly
    as before — the split is purely at the FILE level. A patch that ships no
    ``models.yaml`` behaves identically to the pre-split single-file layout.
    This helper is deliberately domain-agnostic: it just reads YAML from the
    patch dir, so patch.py stays free of any domain content.
    """
    from pathlib import Path

    import yaml  # local import: patch.py has no hard yaml dep otherwise

    here = Path(package_file).resolve().parent

    def _read(name: str) -> dict:
        path = here / name
        if not path.is_file():
            return {}
        try:
            data = yaml.safe_load(path.read_text(encoding="utf-8"))
            return data or {}
        except Exception as e:  # noqa: BLE001 — a bad patch file must not crash import
            logger.warning(f"Could not load patch config {path}: {e}")
            return {}

    cfg = _read("config.yaml")
    models = _read("models.yaml")

    # Fold models.yaml's model sections into config_overrides so the LLM/
    # embedding config deep-merges onto the global model config when the patch
    # is active — the SAME seam runtime/worker leaves already use. Only the
    # recognized model sections are folded; anything else in models.yaml is
    # ignored (models.yaml is the model file, not a general config dump).
    overrides = dict(cfg.get("config_overrides", {}) or {})
    for section in ("llm", "embedding"):
        section_cfg = models.get(section)
        if isinstance(section_cfg, dict) and section_cfg:
            overrides[section] = {**(overrides.get(section) or {}), **section_cfg}
    if overrides:
        cfg["config_overrides"] = overrides
    return cfg


def get(key: str) -> str:
    """Return the addendum text for ``key`` from the active patch.

    Returns ``""`` when no patch is active or the key is absent — every core
    prompt call site is written to degrade gracefully on an empty string.
    """
    if _ACTIVE is None:
        return ""
    return _ACTIVE.addendums.get(key, "")


def active_patch() -> Optional[PatchInfo]:
    """Return the currently active :class:`PatchInfo`, or ``None``."""
    return _ACTIVE


def clear() -> None:
    """Deactivate the patch and restore its runtime attribute replacements."""
    global _ACTIVE
    previous = _ACTIVE
    _ACTIVE = None
    if previous is not None and previous.deactivation_hook is not None:
        previous.deactivation_hook()


def activate_patch(name: str) -> Optional[PatchInfo]:
    """Import ``<name>_patch`` (triggering its self-registration) and return the
    resulting :class:`PatchInfo`.

    ``name`` is the value of a dataset's ``patch`` field (e.g. ``"lifelong"`` ->
    imports the ``lifelong_patch`` package). Empty/None name deactivates the patch
    and returns ``None``. A missing patch package is a loud
    error: a dataset that declares a patch but cannot load it must not silently
    run without its domain content.
    """
    clear()
    if not name:
        return None
    # Patch packages live under the ``patch/`` parent package
    # (``patch.<name>_patch``), so the framework root only needs the single
    # ``patch`` package on sys.path rather than each patch at the top level.
    module_name = f"patch.{name}_patch"
    try:
        import sys
        existing = sys.modules.get(module_name)
        if existing is not None:
            # Already imported this process: a plain import_module would hit the
            # module cache and SKIP the module-level register_addendums() call,
            # leaving _ACTIVE stale/None after an intervening clear(). Reload to
            # re-run self-registration so activate is idempotent across clears.
            importlib.reload(existing)
        else:
            importlib.import_module(module_name)
    except Exception as e:  # noqa: BLE001
        clear()
        raise ImportError(
            f"Dataset declares patch '{name}' but importing '{module_name}' "
            f"failed: {e}. A declared patch must be importable (is it on "
            f"sys.path? does the package call ouroboros.core.patch.register_addendums "
            f"at import time?)."
        ) from e
    if _ACTIVE is None or _ACTIVE.name != name:
        clear()
        raise ImportError(
            f"Patch package '{module_name}' imported but did not register a "
            f"patch named '{name}'."
        )
    return _ACTIVE
