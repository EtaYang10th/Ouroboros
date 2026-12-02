"""Dashboard runtime setup uses one dataset and never activates patches on reads."""

import asyncio
import json
from types import SimpleNamespace

import pytest

from dashboard import chat_runner, server
from ouroboros.core import config, patch
from ouroboros.core.schemas import Experience, Task, TaskOutcome
from ouroboros.evolution.seed_registrar import SeedRegistrar as RealSeedRegistrar
from ouroboros.evolution.tool_registry import ToolRegistry as RealToolRegistry


@pytest.fixture
def synthetic_runtime(monkeypatch, tmp_path):
    from ouroboros.core import embeddings, llm
    from ouroboros.evolution import memory_vault, seed_registrar, skill_packer, tool_forge, tool_registry

    settings = config.OuroborosSettings.from_yaml()
    settings.datasets = {"demo": config.DatasetConfig(patch="demo")}
    monkeypatch.setattr(config, "_settings", settings)
    monkeypatch.setattr(
        config, "reset_settings", lambda: settings,
    )
    monkeypatch.setattr(patch, "_ACTIVE", None)
    monkeypatch.setenv("OURO_DATA_ROOT", str(tmp_path))
    monkeypatch.setenv("OURO_DASHBOARD_DATASET", "demo")
    events = []
    taxonomy = tmp_path / "taxonomy.json"
    taxonomy.write_text(json.dumps({
        "axes": {"topic": {"values": {"demo": "synthetic"}}},
        "apply_to": ["strategic"],
    }))

    class FakeManager:
        def __init__(self, **kwargs):
            self.components = kwargs

    class FakeExecutor:
        pass

    def activate(name):
        events.append(("activate", name))
        patch.register_addendums(
            name, {}, seed_dir=str(tmp_path / "seed"),
            memory_tags_path=str(taxonomy), manager_class=FakeManager,
            executor_class=FakeExecutor,
            config_overrides={
                "llm": {"default_model": "synthetic-model"},
                "runtime": {"max_parallel_tasks": 2},
            },
        )
        return patch.active_patch()

    monkeypatch.setattr(patch, "activate_patch", activate)

    class FakeClient:
        def __init__(self, *args, **kwargs):
            assert config.get_settings().llm.default_model == "synthetic-model"
            assert config.get_settings().memory_tags.enabled
            events.append(("client", self.__class__.__name__))

        async def health_check(self):
            pass

    class FakeRegistry:
        def __init__(self, **kwargs):
            self.data_dir = kwargs["data_dir"]

        def register_builtins(self):
            events.append(("builtins",))

    class FakeComponent:
        def __init__(self, **kwargs):
            self.components = kwargs

    class FakeRegistrar:
        @classmethod
        def reset_suppression_scope(cls):
            events.append(("reset_suppression",))

        def __init__(self, **kwargs):
            self.base_dir = kwargs.get("base_dir", "core")
            events.append(("construct_seed", self.base_dir))

        async def register_all(self):
            events.append(("register_seed", self.base_dir))
            return {}

    monkeypatch.setattr(llm, "LLMClient", FakeClient)
    monkeypatch.setattr(embeddings, "EmbeddingClient", FakeClient)
    monkeypatch.setattr(tool_registry, "ToolRegistry", FakeRegistry)
    monkeypatch.setattr(tool_forge, "ToolForge", FakeComponent)
    monkeypatch.setattr(skill_packer, "SkillPacker", FakeComponent)
    monkeypatch.setattr(memory_vault, "MemoryVault", FakeComponent)
    monkeypatch.setattr(seed_registrar, "SeedRegistrar", FakeRegistrar)
    return SimpleNamespace(
        runner=chat_runner.ChatRunner(), events=events,
        manager_class=FakeManager, executor_class=FakeExecutor,
    )


def test_runtime_applies_patch_before_clients_and_loads_both_seeds(synthetic_runtime, tmp_path):
    runtime = synthetic_runtime
    asyncio.run(runtime.runner._build())
    assert runtime.events[0] == ("activate", "demo")
    seed_constructs = [i for i, event in enumerate(runtime.events) if event[0] == "construct_seed"]
    seed_registers = [i for i, event in enumerate(runtime.events) if event[0] == "register_seed"]
    assert len(seed_constructs) == len(seed_registers) == 2
    assert max(seed_constructs) < min(seed_registers)
    assert runtime.runner._dataset == "demo"
    assert isinstance(runtime.runner._shared_manager, runtime.manager_class)
    assert runtime.runner._executor_class is runtime.executor_class
    assert runtime.runner._registry.data_dir == str(tmp_path / ".sea/demo/tools")
    assert runtime.runner._memory_vault.components["collection_name"].endswith("_demo")


def test_dashboard_startup_keeps_domain_suppressed_tools_removed(
    synthetic_runtime, tmp_path, monkeypatch,
):
    from ouroboros.evolution import seed_registrar, tool_registry

    core = tmp_path / "core"
    (core / "tools").mkdir(parents=True)
    (core / "tools/web_search.py").write_text(
        '__TOOL_META__ = {"name": "web_search", "description": "synthetic", '
        '"native": True, "source": "builtin", "input_schema": {"query": "str"}}'
    )
    domain = tmp_path / "seed"
    domain.mkdir()
    (domain / "suppressed.json").write_text(json.dumps({"tools": ["web_search"]}))

    class Registrar(RealSeedRegistrar):
        def __init__(self, **kwargs):
            kwargs.setdefault("base_dir", str(core))
            super().__init__(**kwargs)

    monkeypatch.setattr(tool_registry, "ToolRegistry", RealToolRegistry)
    monkeypatch.setattr(seed_registrar, "SeedRegistrar", Registrar)
    previous = RealSeedRegistrar._globally_suppressed_tools.copy()
    try:
        asyncio.run(synthetic_runtime.runner._build())
        assert synthetic_runtime.runner._registry.get("web_search") is None
        assert synthetic_runtime.runner._registry.get("python_executor") is not None
        reloaded = RealToolRegistry(data_dir=str(tmp_path / ".sea/demo/tools"))
        assert reloaded.get("web_search") is None
    finally:
        RealSeedRegistrar._globally_suppressed_tools = previous


def test_chat_trajectory_uses_resolved_dataset_and_data_root(synthetic_runtime, tmp_path):
    runner = synthetic_runtime.runner
    asyncio.run(runner._build())
    task = Task(query="synthetic", context={"item_id": "synthetic"})
    experience = Experience(
        task_id=task.id, trajectory=[], outcome=TaskOutcome.SUCCESS,
        final_answer="synthetic answer",
        planner_records=[{"synthetic": True}],
    )
    runner._save_trajectory(task, experience)
    output = tmp_path / "results/demo/trajectories/synthetic.json"
    data = json.loads(output.read_text())
    assert data["task_id"] == task.id
    assert data["planner_records"] == [{"synthetic": True}]
    assert not (tmp_path / "results/chat").exists()


def test_unknown_dataset_fails_before_building_clients(synthetic_runtime, monkeypatch):
    monkeypatch.setenv("OURO_DASHBOARD_DATASET", "missing")
    with pytest.raises(ValueError, match="not registered"):
        asyncio.run(synthetic_runtime.runner._build())
    assert synthetic_runtime.events == []


def test_taxonomy_read_does_not_activate_displayed_dataset(monkeypatch, tmp_path):
    settings = config.OuroborosSettings.from_yaml()
    settings.datasets = {"demo": config.DatasetConfig(patch="demo")}
    monkeypatch.setattr(config, "_settings", settings)
    running = patch.PatchInfo(name="running")
    monkeypatch.setattr(patch, "_ACTIVE", running)
    monkeypatch.setattr(server, "_FRAMEWORK_DIR", tmp_path)
    monkeypatch.setattr(server, "_active_dataset", lambda: "demo")
    taxonomy = tmp_path / "patch/demo_patch/memory_tags.json"
    taxonomy.parent.mkdir(parents=True)
    taxonomy.write_text("{}")

    def unexpected_activation(name):
        raise AssertionError(f"Read endpoint activated {name}")

    monkeypatch.setattr(patch, "activate_patch", unexpected_activation)
    assert server._memory_tags_path() == taxonomy
    assert patch.active_patch() is running


def test_taxonomy_uses_custom_path_of_matching_runtime(monkeypatch, tmp_path):
    settings = config.OuroborosSettings.from_yaml()
    settings.datasets = {"demo": config.DatasetConfig(patch="demo")}
    monkeypatch.setattr(config, "_settings", settings)
    monkeypatch.setattr(patch, "_ACTIVE", patch.PatchInfo(
        name="demo", memory_tags_path=str(tmp_path / "custom.json"),
    ))
    monkeypatch.setattr(server, "_active_dataset", lambda: "demo")
    assert server._memory_tags_path() == tmp_path / "custom.json"
