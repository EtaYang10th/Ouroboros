"""Patch switches must restore domain-specific runtime changes in one process."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from ouroboros.core import patch, prompts
from ouroboros.evolution.memory_vault import MemoryVault


@pytest.fixture(autouse=True)
def clean_patch():
    patch.clear()
    yield
    patch.clear()


def _runtime_attributes():
    return (prompts.MANAGER_SUBTASK_DISTILL_SYSTEM,)


@pytest.mark.parametrize(
    "other",
    ["skills", "lifelong", pytest.param("appworld", id="appworld-patch"), "past"],
)
def test_skillflow_switch_restores_prompts_and_runners(other):
    original = _runtime_attributes()
    patch.activate_patch("skillflow")
    assert _runtime_attributes() != original
    assert patch.tool_runner("run_task_bash") is not None

    patch.activate_patch(other)
    assert patch.active_patch().name == other
    assert _runtime_attributes() == original
    if other not in ("skills",):
        assert patch.tool_runner("run_task_bash") is None


def test_memory_guards_do_not_stack_across_switches(monkeypatch):
    async def store(self, memory, *args, **kwargs):
        return memory.content

    monkeypatch.setattr(MemoryVault, "prepare_store_deduped", store)

    def write(content):
        return asyncio.run(
            MemoryVault.prepare_store_deduped(object(), SimpleNamespace(content=content))
        )

    grader_advice = "Inspect the test suite before fixing regressions."
    stale_variables = "The query_kg variables do not persist across calls."
    patch.activate_patch("skillflow")
    assert write(grader_advice) is None
    assert write(stale_variables) == stale_variables

    patch.activate_patch("lifelong")
    assert write(grader_advice) == grader_advice
    assert write(stale_variables) is None

    # A patch that installs no memory guard (past) must leave the original
    # store untouched once skillflow/lifelong have been switched away.
    patch.activate_patch("past")
    assert MemoryVault.prepare_store_deduped is store
    assert write(grader_advice) == grader_advice
    assert write(stale_variables) == stale_variables


@pytest.mark.parametrize("name", ["skillflow", "lifelong"])
@pytest.mark.parametrize("deactivate", [patch.clear, lambda: patch.activate_patch("")])
def test_clear_and_empty_activation_restore_all_runtime_changes(name, deactivate):
    original = _runtime_attributes()
    original_store = MemoryVault.prepare_store_deduped
    patch.activate_patch(name)
    assert MemoryVault.prepare_store_deduped is not original_store
    deactivate()
    assert patch.active_patch() is None
    assert _runtime_attributes() == original
    assert MemoryVault.prepare_store_deduped is original_store


def test_reactivation_reinstalls_once_and_restores_again():
    original = _runtime_attributes()
    for index in range(3):
        patch.activate_patch("skillflow")
        assert prompts.MANAGER_SUBTASK_DISTILL_SYSTEM.count(
            "== WHAT NOT TO PRESCRIBE (domain policy) =="
        ) == 1
    patch.clear()
    assert _runtime_attributes() == original


def test_failed_activation_restores_partial_changes():
    owner = SimpleNamespace(value="original")
    changes = patch.AttributeOverrides()

    def activate():
        changes.replace(owner, "value", "replacement")
        raise RuntimeError("activation failed")

    with pytest.raises(RuntimeError, match="activation failed"):
        patch.register_addendums(
            "example", {}, activation_hook=activate, deactivation_hook=changes.restore
        )
    assert patch.active_patch() is None
    assert owner.value == "original"


def test_failed_import_deactivates_a_partially_registered_patch(monkeypatch):
    owner = SimpleNamespace(value="original")
    changes = patch.AttributeOverrides()

    def import_module(name):
        patch.register_addendums(
            "example", {},
            activation_hook=lambda: changes.replace(owner, "value", "replacement"),
            deactivation_hook=changes.restore,
        )
        raise RuntimeError("import failed after registration")

    monkeypatch.setattr(patch.importlib, "import_module", import_module)
    with pytest.raises(ImportError, match="import failed after registration"):
        patch.activate_patch("example")
    assert patch.active_patch() is None
    assert owner.value == "original"


def test_cleanup_preserves_an_independent_attribute_change():
    owner = SimpleNamespace(value="original")
    changes = patch.AttributeOverrides()
    changes.replace(owner, "value", "patch replacement")
    owner.value = "independent replacement"
    changes.restore()
    assert owner.value == "independent replacement"
