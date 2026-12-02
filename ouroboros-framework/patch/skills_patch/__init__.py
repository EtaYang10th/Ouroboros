"""skills_patch — the SkillsBench domain patch for Ouroboros.

SkillsBench (arXiv:2602.12670) is the first benchmark for measuring how well
agents USE skills: 87 runnable tasks across 11 domains, each a self-contained
package (``task.md`` instruction + ``environment/`` with a Dockerfile and
candidate skill folders + ``verifier/`` with a deterministic pytest check +
``oracle/`` solution). Its native protocol evaluates each task under no-skill /
curated-skill / self-generated-skill conditions.

Like ``lifelong_patch`` (and unlike a fixed-label domain), this is a GENERATION
domain judged by an external deterministic verifier, so the patch is MINIMAL:

- NO adjudication card (the deliverable is an executable artifact / files, not a
  fixed-label verdict with a default).
- NO domain seed assets loaded into Ouroboros's own pools. NOTE: SkillsBench ships its
  OWN candidate skills inside each task's ``environment/skills/``; those are the
  benchmark's paired-evaluation material, not Ouroboros evolution assets, so the
  loader merely POINTS at them in context — it does not register them as seeds
  (that would conflate "skills under test" with "Ouroboros's evolved skills").
- NO memory-tag taxonomy override (core default applies).

Ground truth is NOT handed to the Judge: authoritative pass/fail comes from
SkillsBench's own pytest verifier run OFFLINE after the eval (mirroring the
other patches' offline calc_metrics), while the Judge stays a pure internal
component for amend / feedback / replan guidance.

ONE EXCEPTION, NEVER ON A FROZEN RUN: this patch registers an objective scorer
(``verifier_adapter.SkillsBenchVerifier``) that can feed the verifier's SCALAR to
the Judge during a run. It is OFF unless ``verifier.enabled`` is set, and the core
policy withholds it from any FROZEN run because the SkillsBench grader is held out
(no task Dockerfile copies ``verifier/``; 30 of 87 verifiers hardcode expected
values). This matches the existing behavior that withholds ground_truth from the
Judge under the same condition.

The dataloader is discovered via the ``dataloader:`` module path in
configs/datasets.yaml (``skills_patch.dataloader.skills_loader``).
"""

from pathlib import Path

from ouroboros.runtime import run_via as _run_via
from ouroboros.core import patch as _patch
from ouroboros.core.prompts import (
    JUDGE_ARTIFACT_AND_ENV,
    JUDGE_VERIFIER_AUTHORITY,
)

from .executor import SkillsExecutor
from .manager import SkillsManager

# Resolve patch-local resource paths relative to THIS file (CWD-independent).
_HERE = Path(__file__).resolve().parent

# Domain/dataset config (replan budget, dashboard port) lives in THIS patch
# package's own config.yaml — the natural home for per-domain settings — not the
# global configs/. Load it and forward through the patch seam.
_CFG = _patch.load_patch_config(__file__)

# Register as the active patch with NO card and no domain-authored prompt text —
# only the two opt-in core Judge rules below. seed_dir points at this patch's
# base_SOP/, which ships NO domain seed tools/skills/memory (SkillsBench needs
# none) but DOES carry a per-patch suppressed.json — the seam by which each
# dataset chooses which base assets to retire. Setting seed_dir makes run_eval
# spin up this patch's own SeedRegistrar to load + enforce it.
def _build_verifier():
    """This dataset's objective scorer, or None if it cannot be constructed.

    Registered unconditionally; whether it is ever CALLED is decided by the core's
    ``verifier.*`` config plus the frozen-run gate (the grader is held out, see
    verifier_adapter.py). Registering it is not enabling it, and a
    construction failure must degrade to a trajectory-only Judge rather than kill
    the run.
    """
    try:
        from .verifier_adapter import SkillsBenchVerifier

        return SkillsBenchVerifier()
    except Exception as exc:  # noqa: BLE001
        import logging

        logging.getLogger(__name__).warning(
            f"skills_patch: objective verifier unavailable ({exc}); the Judge "
            f"stays trajectory-only for this dataset."
        )
        return None


_patch.register_addendums(
    "skills",
    {
        # Two core rules that are opt-in rather than default text, because they
        # describe evidence sections only some datasets produce. Both apply here:
        # this dataset declares a delivery contract (run_task_bash + required
        # paths), so an "Automated delivery checks" section appears, and it
        # registers a scorer, so an "Objective verifier result" section does too.
        # Taken verbatim — no domain wording is added, since this patch ships no
        # prompts.py and the generic statement is the whole need.
        "judge_delivery_checks": JUDGE_ARTIFACT_AND_ENV,
        "judge_verifier_authority": JUDGE_VERIFIER_AUTHORITY,
        "judge_error_direction": (
            "When the automated delivery evidence says a required file is absent, "
            "copy the exact path(s) into the diagnosis and the reusable memory "
            "using this form: `missing_required_paths: [/absolute/path]`. State "
            "that the next attempt must use run_task_bash to write those files in "
            "the task environment and then check that they exist. Do not treat a "
            "calculation or partial exploration as a successful delivery while "
            "the required file is still absent."
        ),
    },
    seed_dir=str(_HERE / "base_SOP"),
    verifier=_build_verifier(),
    manager_class=SkillsManager,
    executor_class=SkillsExecutor,
    tool_runners={"run_task_bash": _run_via.bash_heredoc()},
    forge_source=_run_via.bash_forge_source("run_task_bash"),
    config_overrides=_CFG.get("config_overrides", {}),
    dashboard_port=int(_CFG.get("dashboard_port", 0) or 0),
    tmux_session=str(_CFG.get("tmux_session", "") or ""),
)
