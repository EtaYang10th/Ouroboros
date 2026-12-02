"""Guards for skillflow_patch's distillation policy.

The policy lives in two places for one reason: the lesson it suppresses is written
at BOTH distillation levels, and only the task level has an addendum hook.

- Task level: ``MEMORY_DISTILL_SYSTEM`` carries ``{distill_examples}``, filled from
  ``skillflow_patch/prompts.py``.
- Subtask level: ``MANAGER_SUBTASK_DISTILL_SYSTEM`` carries no slot, so
  ``distill_guard.py`` rebinds the module attribute.

Both fail SILENTLY when upstream drifts. A dead hook makes a family that still
burns steps on impossible searches look like "the prompt fix did not work" when the
prompt was never delivered. These tests pin the seams, and separately pin the
content rule that keeps a distill addendum from becoming an answer key: it is in
the prompt of every task in the suite, so it must not name the subject matter of
the one family whose confusion motivated it.
"""

from __future__ import annotations

import importlib.util
import inspect
import re
import sys
from pathlib import Path

import pytest

FRAMEWORK = Path(__file__).resolve().parents[3]
if str(FRAMEWORK) not in sys.path:
    sys.path.insert(0, str(FRAMEWORK))


def _load(name: str):
    """Load a patch module directly, bypassing the package __init__.

    ``import patch.skillflow_patch.distill_guard`` would execute the package
    __init__, which calls install() for the whole pytest session and would change
    the distill prompt under every other test module.
    """
    path = FRAMEWORK / "patch" / "skillflow_patch" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"_skillflow_{name}", path)
    module = importlib.util.module_from_spec(spec)
    # distill_guard does `from .prompts import ...`; give it a package to resolve
    # against by pre-loading prompts under the same synthetic package name.
    sys.modules.setdefault(f"_skillflow_{name}", module)
    spec.loader.exec_module(module)
    return module


def _load_prompts():
    return _load("prompts")


def _load_guard():
    """Load distill_guard with its relative import satisfied."""
    prompts = _load_prompts()
    pkg_name = "_skillflow_pkg"
    if pkg_name not in sys.modules:
        import types

        pkg = types.ModuleType(pkg_name)
        pkg.__path__ = [str(FRAMEWORK / "patch" / "skillflow_patch")]
        sys.modules[pkg_name] = pkg
    sys.modules[f"{pkg_name}.prompts"] = prompts
    path = FRAMEWORK / "patch" / "skillflow_patch" / "distill_guard.py"
    spec = importlib.util.spec_from_file_location(f"{pkg_name}.distill_guard", path)
    module = importlib.util.module_from_spec(spec)
    module.__package__ = pkg_name
    sys.modules[f"{pkg_name}.distill_guard"] = module
    spec.loader.exec_module(module)
    return module


prompts_mod = _load_prompts()
guard = _load_guard()


#: The three texts carrying the policy, each as (module, attribute).
POLICY_TEXTS = {
    "DISTILL_AUTHORITY_DISCIPLINE": (prompts_mod, "DISTILL_AUTHORITY_DISCIPLINE"),
    "DISTILL_EXAMPLES": (prompts_mod, "DISTILL_EXAMPLES"),
    "SKILL_AUTHORITY_DISCIPLINE": (prompts_mod, "SKILL_AUTHORITY_DISCIPLINE"),
}


def _policy_text(name: str) -> str:
    module, attr = POLICY_TEXTS[name]
    return getattr(module, attr)


# ---------------------------------------------------------------------------
# Seam 1: the task-level hook still exists upstream
# ---------------------------------------------------------------------------
def test_memory_distill_system_still_has_the_hook_slot():
    """The task level is reached by a slot, not a swap. If upstream removes it,
    ``register_addendums`` succeeds and the text is silently dropped."""
    from ouroboros.core.prompts import MEMORY_DISTILL_SYSTEM

    assert "{distill_examples}" in MEMORY_DISTILL_SYSTEM


def test_build_memory_distill_system_consumes_the_slot():
    from ouroboros.core.prompts import build_memory_distill_system

    built = build_memory_distill_system()
    assert "{distill_examples}" not in built


def test_addendums_declares_exactly_the_expected_hooks():
    """A typo'd hook key is accepted silently by register_addendums and delivers
    nothing, so pin the keys against the names the core actually splices.

    Besides the distill hook this patch was written for, it opts into the two core
    Judge rules that only apply to datasets producing the matching evidence
    sections: this one declares a delivery contract AND registers a scorer.
    """
    assert set(prompts_mod.ADDENDUMS) == {
        "distill_examples",
        "judge_delivery_checks",
        "judge_verifier_authority",
        "skill_distill_rules",
    }
    for key in prompts_mod.ADDENDUMS:
        assert prompts_mod.ADDENDUMS[key].strip(), f"{key} is registered but empty"


def test_hook_key_is_one_the_core_actually_splices():
    src = "".join(
        (FRAMEWORK / "ouroboros" / rel).read_text()
        for rel in ("core/prompts.py", "runtime/task_assets.py")
    )
    for key in prompts_mod.ADDENDUMS:
        assert f'"{key}"' in src, f"no core splice site for hook {key!r}"


# ---------------------------------------------------------------------------
# Seam 2: the subtask-level swap
# ---------------------------------------------------------------------------
def test_subtask_distill_prompt_exists_and_has_no_slot():
    """The premise of the monkey-patch. If upstream ADDS a hook here, this patch
    should switch to it rather than keep rebinding a module attribute."""
    from ouroboros.core.prompts import MANAGER_SUBTASK_DISTILL_SYSTEM

    assert MANAGER_SUBTASK_DISTILL_SYSTEM.strip()
    assert "{distill_examples}" not in MANAGER_SUBTASK_DISTILL_SYSTEM


def test_manager_rereads_the_module_attribute_each_call():
    """The swap only works because the import is INSIDE the function body. A move
    to module scope would make install() a no-op with no error anywhere."""
    from ouroboros.runtime.manager import Manager

    src = inspect.getsource(Manager.distill_subtask_lessons)
    assert "MANAGER_SUBTASK_DISTILL_SYSTEM" in src
    assert "from ouroboros.core.prompts import" in src, (
        "subtask distiller no longer imports its prompt inside the function body; "
        "distill_guard's module-attribute swap is now dead"
    )


def test_install_appends_and_is_idempotent():
    from ouroboros.core import prompts as core_prompts

    # Importing patch.skillflow_patch runs install() at module import time, so by
    # the time this test runs the attribute may ALREADY be patched (depends on
    # whether an earlier test in the session activated this patch). Strip the
    # block first so the assertions below test install() rather than the import
    # order of the whole suite.
    patched = core_prompts.MANAGER_SUBTASK_DISTILL_SYSTEM
    original = patched.split(guard._SENTINEL)[0] if guard._SENTINEL in patched else patched
    try:
        core_prompts.MANAGER_SUBTASK_DISTILL_SYSTEM = original
        guard.install()
        once = core_prompts.MANAGER_SUBTASK_DISTILL_SYSTEM
        assert once != original
        assert once.startswith(original), "upstream text must be preserved, not replaced"
        assert guard._SENTINEL in once

        guard.install()
        assert core_prompts.MANAGER_SUBTASK_DISTILL_SYSTEM == once, (
            "second install duplicated the policy block"
        )
    finally:
        core_prompts.MANAGER_SUBTASK_DISTILL_SYSTEM = patched


def test_install_never_raises_when_the_attribute_is_gone(monkeypatch):
    from ouroboros.core import prompts as core_prompts

    monkeypatch.delattr(core_prompts, "MANAGER_SUBTASK_DISTILL_SYSTEM", raising=False)
    guard.install()  # must degrade, not kill the run


def test_appended_text_carries_no_format_slots():
    """The Manager concatenates this prompt with build_tagging_instructions output.
    A stray brace would become a KeyError the day anything calls .format on it."""
    built = guard.build_subtask_distill_system("BASE")
    appended = built[len("BASE"):]
    assert "{" not in appended and "}" not in appended


def test_both_levels_carry_the_same_policy_text():
    """The leak was measured at both levels; divergent wording between them is how
    one level quietly stops being covered."""
    assert prompts_mod.DISTILL_AUTHORITY_DISCIPLINE in prompts_mod.ADDENDUMS["distill_examples"]
    built = guard.build_subtask_distill_system("BASE")
    assert prompts_mod.DISTILL_AUTHORITY_DISCIPLINE in built


# ---------------------------------------------------------------------------
# Content rule: an addendum reaches EVERY task, so it must name no task
# ---------------------------------------------------------------------------
#: Subject matter of the family whose confusion produced the prescription, plus the
#: shape of its resolution. Any of these appearing in the addendum would put one
#: family's answer into the prompt of the other nineteen.
_FORBIDDEN_SUBJECT_TERMS = (
    "medical", "clinical", "calcium", "glucose", "mmol", "mg/dl", "thyroid",
    "electrolyte", "hepatic", "neonatal", "oncology", "harmoniz", "lab ",
    "reference range", "physiolog", "0.411",
    # Concrete names of the withheld material: naming them tells the agent exactly
    # what to look for, which is the opposite of the intent.
    "pytest", "test_", "conftest", "solve.sh", "expected_output",
)


@pytest.mark.parametrize("text_name", sorted(POLICY_TEXTS))
def test_addendum_names_no_domain_subject_matter(text_name):
    text = _policy_text(text_name).lower()
    found = [t for t in _FORBIDDEN_SUBJECT_TERMS if t in text]
    assert not found, (
        f"{text_name} leaks task-specific terms into every task's prompt: {found}"
    )


@pytest.mark.parametrize("text_name", sorted(POLICY_TEXTS))
def test_addendum_names_no_absolute_paths(text_name):
    """A path is the most direct form of answer key: it tells the agent where to
    look, in a prompt whose whole point is that looking is futile."""
    text = _policy_text(text_name)
    assert not re.search(r"(?<![\w.])/(?:\w[\w.\-]*/)+", text), (
        f"{text_name} contains an absolute path"
    )


def test_addendum_covers_both_measured_failure_modes():
    """Content check, so a future rewrite cannot drop half the policy silently.
    Mode 1: prescribing a search for the authority. Mode 2: self-produced output
    as a correctness standard."""
    text = prompts_mod.DISTILL_AUTHORITY_DISCIPLINE.lower()
    assert "unreachable authority" in text
    assert "own output" in text or "own artifact" in text
    # The narrow-the-search restatement is the loophole the first draft left open;
    # keep the explicit closure.
    assert "narrowing a search" in text or "narrow the search" in text
    # An empty result must stay the endorsed outcome.
    assert "no lesson" in text or "empty result" in text


# ---------------------------------------------------------------------------
# Third level: the skill distiller
# ---------------------------------------------------------------------------
def test_skill_prompt_covers_both_measured_failure_modes():
    """Observed as step 1 of a newly packed workflow, i.e. the same two modes
    reappearing one level up from the distiller."""
    text = prompts_mod.SKILL_AUTHORITY_DISCIPLINE.lower()
    assert "defines correctness" in text
    assert "produced itself" in text or "produced by an earlier run" in text
    # The rephrase loophole: the distiller version had to close it explicitly and
    # so does this one.
    assert "narrowing the search" in text or "narrow the search" in text


def test_skill_prompt_actually_carries_the_discipline():
    """The constant existing is not the same as it reaching the distiller."""
    assert prompts_mod.SKILL_AUTHORITY_DISCIPLINE in prompts_mod.ADDENDUMS["skill_distill_rules"]


def test_skill_discipline_adds_no_format_slots():
    """Addendum text stays brace-free so it can never become a format slot."""
    text = prompts_mod.SKILL_AUTHORITY_DISCIPLINE
    assert "{" not in text and "}" not in text


def test_addendum_is_registered_by_the_package():
    """prompts.py existing is not the same as it being wired in."""
    src = (FRAMEWORK / "patch" / "skillflow_patch" / "__init__.py").read_text()
    assert "from .prompts import ADDENDUMS" in src
    assert "_ADDENDUMS," in src, "register_addendums still receives an empty dict"
    assert "_distill_guard.install()" in src
