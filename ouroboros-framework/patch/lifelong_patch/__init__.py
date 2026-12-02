"""lifelong_patch — the LifelongAgentBench domain patch for Ouroboros.

LifelongAgentBench (arXiv:2505.11942, CC BY 4.0) evaluates LLM agents as
lifelong learners across three interactive environments — Database (SQL),
Operating System (Bash), and Knowledge Graph (SPARQL-style actions) — with
skill-grounded, interdependent tasks and automatic label verification.

Unlike a fixed-label classification domain (which would need an
adjudication-card gate + policy seed assets), LifelongAgentBench is a
GENERATION domain: the agent emits SQL / bash / KG actions, and correctness is
judged by an external, deterministic verifier that runs those actions against a
real environment. So this patch stays minimal:

- NO domain seed assets yet (the core base_SOP already ships task-agnostic
  capabilities: file ops, python execution, search). Domain seed skills/memory
  can be added later if warranted, without touching the core.
- NO memory-tag taxonomy override (the core default applies).

It DOES carry a terminal-answer discipline + Judge hooks, for a reason that is
not a classification domain's. A generation domain's own failure is submitting something that is
not the gradeable artifact. When run_bash was missing from the tool pool, 36 of 84
scored os_interaction answers contained no ```bash block at all (a tool's raw
return value, or a bare path), and the Judge graded 31 of them "success" while the
offline verifier scored them zero. So the discipline here is about DELIVERY, not
decision hygiene: state where you verified and what the final state is, then emit
the artifact (see executor.py). The artifact itself is checked by
``ouroboros.core.delivery`` against this dataset's per-subset fence language.

It exists as a proper patch package (per Ouroboros's one-patch-per-dataset design) so
its dataloader has a home and future domain content has a clear seam. The
dataloader is discovered via the ``dataloader:`` module path in
configs/datasets.yaml (``lifelong_patch.dataloader.lifelong_loader``).

Ground-truth answers stay out of the prompts. The registered verifier reuses
the offline scorer and returns its final scalar to the Judge during evolution.
"""

from pathlib import Path

from ouroboros.core import patch as _patch
from ouroboros.core.prompts import JUDGE_ARTIFACT_AND_ENV, JUDGE_VERIFIER_AUTHORITY

from . import tool_contract as _tool_contract
from .executor import LifelongExecutor
from .prompts import (
    AGGREGATOR_OUTPUT_FORM,
    DISTILL_EXAMPLES,
    JUDGE_DELIVERY_CHECKS,
    JUDGE_GRADE_EXAMPLES,
    PLAN_CONTENT_SHAPES,
)
from .redundancy import is_redundant_with as _memory_render_filter
from .verifier_adapter import LifelongVerifier

# Resolve patch-local resource paths relative to THIS file (CWD-independent).
_HERE = Path(__file__).resolve().parent

# Domain/dataset config (replan budget, dashboard port) lives in THIS patch
# package's own config.yaml — the natural home for per-domain settings — not the
# global configs/. Load it and forward through the patch seam.
_CFG = _patch.load_patch_config(__file__)

# Stop lessons about superseded tool behaviour from being written. Installed at
# activation and restored on deactivation for the same reason the
# render filter is registered rather than living in the core: the claim being checked
# is about THIS patch's own seed tool. The read side is handled by the render filter
# above; this covers the write side, which is where the pool's ten expired entries
# came from.
# Register as the active patch. The hooks below are all DELIVERY-oriented (see the
# module docstring): they make the grading contract explicit to the Judge and to
# the terminal-answer gate, so an answer that cannot be replayed stops being graded
# as a success. The core stays task-agnostic — every string here lives in this
# patch's prompts.py.
_patch.register_addendums(
    "lifelong",
    {
        # The core's artifact/environment rules are generic but not universal, so
        # they ship as an opt-in constant. This benchmark IS graded by replaying an
        # artifact, so take them, then add the domain specifics.
        "judge_delivery_checks": f"{JUDGE_ARTIFACT_AND_ENV}\n\n{JUDGE_DELIVERY_CHECKS}",
        "judge_verifier_authority": JUDGE_VERIFIER_AUTHORITY,
        "judge_grade_examples": JUDGE_GRADE_EXAMPLES,
        "distill_examples": DISTILL_EXAMPLES,
        "plan_content_shapes": PLAN_CONTENT_SHAPES,
        "aggregator_output_form": AGGREGATOR_OUTPUT_FORM,
    },
    # Terminal-answer discipline (see executor.py): the sink answer must state
    # where it verified and what the environment looks like now, or be bounced
    # for a re-answer. Owned entirely here — the core Executor's hooks are "".
    executor_class=LifelongExecutor,
    # Domain-owned memory render filter (see redundancy.py). Judging that a lesson
    # merely restates this benchmark's delivery contract needs this benchmark's own
    # vocabulary, so the predicate ships here rather than in the core. Datasets that
    # register nothing keep every recalled memory.
    memory_filter=_memory_render_filter,
    # seed_dir points at this patch's base_SOP/. It currently ships NO domain
    # seed tools/skills/memory (LifelongAgentBench needs none yet), but it DOES
    # carry a per-patch suppressed.json — the seam by which each dataset chooses
    # which base assets to retire. Setting seed_dir makes run_eval spin up this
    # patch's own SeedRegistrar, which loads + enforces that manifest.
    seed_dir=str(_HERE / "base_SOP"),
    verifier=LifelongVerifier(),
    config_overrides=_CFG.get("config_overrides", {}),
    dashboard_port=int(_CFG.get("dashboard_port", 0) or 0),
    tmux_session=str(_CFG.get("tmux_session", "") or ""),
    activation_hook=_tool_contract.install,
    deactivation_hook=_tool_contract.uninstall,
)

# Contribute this domain's interactive RL environment to the core registry (see
# rl/__init__.py). The RL SCAFFOLD is core — it is a general capability, usable
# with any dataset — but a CONCRETE env is dataset knowledge, so it ships here and
# only exists once this patch is active. Registration stores a lazy loader, so the
# env module (and its sandbox/parquet use) is imported only if the run selects it;
# an inference-only run pays nothing. Importing ouroboros.rl.envs is likewise
# stdlib-only and never pulls the training stack.
from .rl import register as _register_rl_envs  # noqa: E402

_register_rl_envs()
