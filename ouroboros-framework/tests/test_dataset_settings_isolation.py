"""Independent dataset runtimes start from defaults, then honor operator settings."""

import asyncio

import pytest

from ouroboros.core import config, patch


def test_yaml_settings_honor_nested_environment_override(monkeypatch):
    monkeypatch.setenv("SEA_RUNTIME__MAX_PARALLEL_TASKS", "3")
    settings = config.OuroborosSettings.from_yaml()
    assert settings.runtime.max_parallel_tasks == 3
    assert isinstance(settings.runtime.max_parallel_tasks, int)


def test_dataset_setup_discards_previous_overrides_and_honors_environment(monkeypatch):
    baseline = config.OuroborosSettings.from_yaml()
    baseline.datasets = {"a": config.DatasetConfig(patch="a"), "b": config.DatasetConfig(patch="b")}
    monkeypatch.setattr(config, "_settings", None)
    monkeypatch.setattr(patch, "_ACTIVE", None)
    monkeypatch.setattr(
        config.OuroborosSettings, "from_yaml",
        classmethod(lambda cls: baseline.model_copy(deep=True)),
    )

    def activate(name):
        patch.register_addendums(name, {}, config_overrides=(
            {"runtime": {"max_steps": 123, "max_parallel_tasks": 99},
             "llm": {"provider": "openai", "reasoning_dialect": "ark"}}
            if name == "a" else {"runtime": {"max_parallel_tasks": 5}}
        ))
        return patch.active_patch()

    monkeypatch.setattr(patch, "activate_patch", activate)
    monkeypatch.setenv("SEA_RUNTIME__MAX_PARALLEL_TASKS", "2")
    first, _ = config.configure_dataset_settings("a")
    second, _ = config.configure_dataset_settings("b")
    assert first.runtime.max_steps == 123
    assert second.runtime.max_steps == baseline.runtime.max_steps
    assert second.llm.provider == baseline.llm.provider
    assert second.llm.reasoning_dialect == baseline.llm.reasoning_dialect
    assert first.runtime.max_parallel_tasks == second.runtime.max_parallel_tasks == 2
    assert config.get_settings() is second


def test_eval_applies_environment_cap_after_explicit_overlay(monkeypatch, tmp_path):
    from scripts import run_eval
    from ouroboros.core.schemas import Task
    from ouroboros.dataloader.base import BaseDataLoader

    baseline = config.OuroborosSettings.from_yaml()
    baseline.datasets = {"demo": config.DatasetConfig()}
    monkeypatch.setattr(config, "_settings", None)
    monkeypatch.setattr(
        config.OuroborosSettings, "from_yaml",
        classmethod(lambda cls: baseline.model_copy(deep=True)),
    )
    monkeypatch.setattr(patch, "_ACTIVE", None)
    monkeypatch.setenv("SEA_RUNTIME__MAX_PARALLEL_TASKS", "2")
    overlay = tmp_path / "overlay.yaml"
    overlay.write_text("runtime:\n  max_parallel_tasks: 99\n")

    class Loader(BaseDataLoader):
        def load(self, limit=None, random=False):
            return [Task(query="synthetic", context={"item_id": "synthetic"})]

    class ClientReached(Exception):
        pass

    def build_client():
        assert config.get_settings().runtime.max_parallel_tasks == 2
        raise ClientReached()

    monkeypatch.setattr(run_eval, "get_dataloader", lambda *args: Loader({}))
    monkeypatch.setattr(run_eval, "LLMClient", build_client)
    with pytest.raises(ClientReached):
        asyncio.run(run_eval.run_eval("demo", config_overlay=overlay))
