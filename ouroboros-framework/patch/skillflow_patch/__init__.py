"""skillflow_patch — the SkillFlow domain patch for Ouroboros.

SkillFlow is 166 office-workflow tasks in 20 FAMILIES, each family being 8-9
variants of one workflow ordered easiest-to-hardest. Every task is a
self-contained package (``instruction.md`` + ``environment/`` with a Dockerfile and
the input files + ``tests/`` with a deterministic pytest suite and its oracle output
+ ``solution/solve.sh``), and the shape is uniform: read input files, transform,
write ONE deliverable at an exact absolute path.

What makes it worth running is the family order. The benchmark asks whether solving
the easy variants produces something reusable for the hard ones — which is the same
question this framework's skill pool is built to answer, and upstream reports the
effect going both ways (a strong model gains, a weaker one regresses through skill
inflation). So the protocol is not "166 independent items": the loader emits each
family in its ranking order and ``max_parallel_tasks: 1`` keeps them serial, so
task N runs with the assets task N-1 produced in the pool.

Like ``skills_patch`` and ``lifelong_patch`` (and unlike a fixed-label domain), this is
a GENERATION domain judged by an external deterministic verifier, so the patch is
MINIMAL:

- NO adjudication card (the deliverable is a file, not a fixed-label verdict).
- NO domain seed assets. The pool starts empty on purpose: assets appearing in it
  are the measurement.
- NO memory-tag taxonomy override (core default applies).

Ground truth is NOT handed to the Judge: authoritative pass/fail comes from the
task's own pytest suite, run against the container's final state by
``verify_skillflow.py``.

ONE EXCEPTION, NEVER ON A FROZEN RUN: this patch registers an objective scorer
(``verifier_adapter.SkillFlowVerifier``) that can feed that suite's reward to the
Judge during a run. It is OFF unless ``verifier.enabled`` is set, and the core
policy withholds it from any FROZEN run because ``tests/`` contains the oracle
output file the suite diffs against — no task's build context copies it, so it is
held out from the agent by construction.

The dataloader is discovered via the ``dataloader:`` module path in
configs/datasets.yaml (``patch.skillflow_patch.dataloader.skillflow_loader``).
"""

from pathlib import Path

from ouroboros.core import patch as _patch

from . import distill_guard as _distill_guard
from . import memory_guard as _memory_guard
from ouroboros.runtime import run_via as _run_via
from .prompts import ADDENDUMS as _ADDENDUMS

# Resolve patch-local resource paths relative to THIS file (CWD-independent).
_HERE = Path(__file__).resolve().parent

# Domain/dataset config (step budgets, dashboard port, and this dataset's model
# choice in models.yaml) lives in THIS patch package — the natural home for
# per-domain settings — not the global configs/.
_CFG = _patch.load_patch_config(__file__)

# The subtask-level distiller's prompt has no addendum slot, and it is one of the
# two places the "go read the grading script" prescription is written. Same seam
# and scoping as the memory guard; see distill_guard.py for what is measured.

# Both distill guards above are PROMPT text, and two full sweeps measured them as
# insufficient: the share of stored memories prescribing "go read the grader" rose
# from 4/59 to 18/69 with them active. One producer cannot be reached by any
# distill addendum at all — the Judge's task-level failure tip comes from the GRADE
# prompt and is persisted verbatim. So the write path is filtered too.


def _activate_runtime() -> None:
    _distill_guard.install()
    _memory_guard.install()


def _deactivate_runtime() -> None:
    _memory_guard.uninstall()
    _distill_guard.uninstall()


def _build_verifier():
    """This dataset's objective scorer, or None if it cannot be constructed.

    Registered unconditionally; whether it is ever CALLED is decided by the core's
    ``verifier.*`` config plus the frozen-run gate. Registering it is not enabling
    it, and a construction failure must degrade to a trajectory-only Judge rather
    than kill the run — this dataset's tasks each cost a container build, so
    losing a whole run to an import error would be expensive.
    """
    try:
        from .verifier_adapter import SkillFlowVerifier

        return SkillFlowVerifier()
    except Exception as exc:  # noqa: BLE001
        import logging

        logging.getLogger(__name__).warning(
            f"skillflow_patch: objective verifier unavailable ({exc}); the Judge "
            f"stays trajectory-only for this dataset."
        )
        return None


# ONE addendum (the distiller's authority discipline) and no card. seed_dir points
# at this patch's base_SOP/, which ships the run_task_bash seed tool (the only
# route into a task's environment) plus a per-patch suppressed.json — the seam by
# which each dataset chooses which base assets to retire. Setting seed_dir makes
# run_eval spin up this patch's own SeedRegistrar to load and enforce it.

_patch.register_addendums(
    "skillflow",
    _ADDENDUMS,
    seed_dir=str(_HERE / "base_SOP"),
    verifier=_build_verifier(),
    tool_runners={"run_task_bash": _run_via.bash_heredoc()},
    forge_source=_run_via.bash_forge_source("run_task_bash"),
    config_overrides=_CFG.get("config_overrides", {}),
    dashboard_port=int(_CFG.get("dashboard_port", 0) or 0),
    tmux_session=str(_CFG.get("tmux_session", "") or ""),
    activation_hook=_activate_runtime,
    deactivation_hook=_deactivate_runtime,
)
