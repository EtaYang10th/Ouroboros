"""Exercise the standalone engine with local stores and deterministic LLM replies."""
from __future__ import annotations

import json
from pathlib import Path
import shutil
from types import SimpleNamespace

import pytest
import yaml

from ouroboros_mcp._engine.core import config as engine_config
from ouroboros_mcp._engine.core.schemas import Memory, MemoryType
from ouroboros_mcp import runtime as runtime_module
from ouroboros_mcp.runtime import DEFAULT_EMBEDDING_MODEL, Runtime, load_config, settings_overrides


@pytest.mark.parametrize("model", [
    "../../resources/models/all-MiniLM-L6-v2",
    "sentence-transformers/all-MiniLM-L6-v2",
    "/already/absolute/model",
])
def test_engine_config_resolves_local_resources_without_reading_parent_env(tmp_path, monkeypatch, model):
    private_root = tmp_path / "package" / "_engine"
    configs = private_root / "configs"
    configs.mkdir(parents=True)
    for name in ("default.yaml", "models.yaml"):
        shutil.copyfile(engine_config._CONFIG_DIR / name, configs / name)
    models = yaml.safe_load((configs / "models.yaml").read_text())
    models["embedding"]["local_model"] = model
    (configs / "models.yaml").write_text(yaml.safe_dump(models))
    (private_root.parent / ".env").write_text("OURO_STANDALONE_PARENT_ENV=must-not-load\n")
    (private_root / ".env").write_text("OURO_STANDALONE_PRIVATE_ENV=private-only\n")
    monkeypatch.delenv("OURO_STANDALONE_PARENT_ENV", raising=False)
    monkeypatch.delenv("OURO_STANDALONE_PRIVATE_ENV", raising=False)
    monkeypatch.delenv("SEA_EMBEDDING__LOCAL_MODEL", raising=False)
    monkeypatch.setattr(engine_config, "_CONFIG_DIR", configs)
    monkeypatch.chdir(tmp_path)
    settings = engine_config.OuroborosSettings.from_yaml()
    expected = str((configs / model).resolve()) if model.startswith(".") else model
    assert settings.embedding.local_model == expected
    import os
    assert "OURO_STANDALONE_PARENT_ENV" not in os.environ
    assert os.environ.pop("OURO_STANDALONE_PRIVATE_ENV") == "private-only"


def test_packaged_default_and_external_config_work_from_another_cwd(tmp_path, monkeypatch):
    for key in ("OURO_MCP_CONFIG", "OURO_MCP_POOL", "OURO_MCP_POOL_DIR"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setattr(runtime_module, "DEFAULT_CONFIG", tmp_path / "missing-root-config.yaml")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    bundled = load_config()
    assert bundled.base_dir == runtime_module.PACKAGED_CONFIG.parent
    assert bundled.pool_dir == tmp_path / "data" / "ouroboros-mcp"
    assert settings_overrides(bundled, tmp_path / "pool")["embedding"]["local_model"] == DEFAULT_EMBEDDING_MODEL
    explicit_bundled = load_config(str(runtime_module.PACKAGED_CONFIG))
    assert explicit_bundled.pool_dir == bundled.pool_dir

    external = tmp_path / "external"
    external.mkdir()
    config_file = external / "config.yaml"
    config_file.write_text("pool: {name: portable, dir: ./state}\nembedding: {local_model: ./model}\n")
    cfg = load_config(str(config_file))
    assert cfg.pool_dir == external / "state"
    assert settings_overrides(cfg, tmp_path / "pool")["embedding"]["local_model"] == str(external / "model")
    cfg.raw["embedding"]["local_model"] = "sentence-transformers/all-MiniLM-L6-v2"
    assert settings_overrides(cfg, tmp_path / "pool")["embedding"]["local_model"] == "sentence-transformers/all-MiniLM-L6-v2"


class _DeterministicLLM:
    """Replace transport only; real Manager and Judge still parse and apply replies."""

    SUBTASK_LESSON = "After a tool returns JSON, verify the required keys before reading nested values."
    TASK_LESSON = "When comparing invoice totals, convert every amount to the same currency unit."
    SKILL_NAME = "normalize_invoice_amounts"

    def __init__(self, useful_id, harmful_id):
        self.useful_id = useful_id
        self.harmful_id = harmful_id
        self.skill_available = False
        self.phases = []
        self.unexpected = []

    def _unexpected(self, phase):
        self.unexpected.append(phase)
        raise AssertionError(f"Unexpected LLM phase: {phase}")

    async def constrained_tool_call(self, messages, tool_schema=None, *, phase, **kwargs):
        self.phases.append(phase)
        if phase == "manager.curate":
            return {
                "selected_memory_ids": [self.useful_id, self.harmful_id],
                "selected_skill_names": [self.SKILL_NAME] if self.skill_available else [],
                "selected_tool_names": [],
                "reasoning": "The lessons and playbook cover invoice normalization.",
                "scene": "Normalize a formatted invoice amount and validate the result.",
                "keywords": ["invoice", "amount"],
            }
        if phase == "manager.distill_skill":
            return {
                "write_skill": True,
                "name": self.SKILL_NAME,
                "abstract": "Normalize currency-formatted invoice amounts and validate parsed results.",
                "when_to_use": "An invoice amount includes a currency symbol or grouping separators.",
                "preconditions": ["A currency-formatted amount is available."],
                "steps": ["Remove the currency symbol and grouping separators.",
                          "Call parse_amount and validate its numeric result."],
                "known_failures": ["Do not silently discard a minus sign or decimal separator."],
                "tools": ["parse_amount"],
                "reasoning": "The observed procedure generalizes to other invoices.",
            }
        if phase in {"judge.grade_task", "judge.grade_task_full_fallback"}:
            assert "1234.5" in messages[-1]["content"]
            return {"outcome": "success", "diagnosis": "The numeric amount matches the reference.", "memory": ""}
        return self._unexpected(phase)

    async def chat(self, messages, *, phase, **kwargs):
        self.phases.append(phase)
        if phase == "manager.distill_subtask":
            result = {"lessons": [{"type": "procedural", "content": self.SUBTASK_LESSON}]}
        elif phase == "memory.distill":
            result = [{"type": "strategic", "content": self.TASK_LESSON}]
        elif phase == "judge.inspect_task_assets":
            evidence = json.loads(messages[-1]["content"])
            assert evidence["ground_truth"] == "1234.5"
            assert evidence["new_candidates"] == []
            rulings = []
            for plural, kind in (("memories", "memory"), ("skills", "skill")):
                for item in evidence["old_assets"][plural]:
                    harmful = item["ref"] == self.harmful_id
                    rulings.append({
                        "kind": kind, "ref": item["ref"],
                        "contribution": "harmful" if harmful else "useful",
                        "evidence": "Skipped validation contradicts the reference." if harmful
                        else "The normalization procedure supports the correct amount.",
                    })
            # The real Judge must discard refs that were never delivered.
            rulings.append({"kind": "memory", "ref": "never-delivered",
                            "contribution": "harmful", "evidence": "Ineligible ref."})
            result = {"asset_verdicts": rulings, "candidate_reviews": []}
        else:
            return self._unexpected(phase)
        return SimpleNamespace(content="```json\n" + json.dumps(result) + "\n```")

    async def generate(self, *, phase, **kwargs):
        self.phases.append(phase)
        if phase == "memory.dedup_merge":
            result = {"decision": "new"}
        elif phase == "manager.merge_pair":
            result = {"decision": "keep"}
        else:
            return self._unexpected(phase)
        return SimpleNamespace(content=json.dumps(result))


async def test_real_runtime_evolution_and_persistence(tmp_path, monkeypatch, local_embedding_model):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    monkeypatch.setenv("SEA_MANAGER__EVOLUTION__MEMORY_GOVERNANCE__MIN_REVIEW_ACCESS", "1")
    monkeypatch.setenv("OURO_MCP_TEST_KEY", "offline-test-placeholder")
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump({
        "pool": {"name": "standalone", "dir": "./state", "qdrant": "local"},
        "env_file": "./absent.env",
        "llm": {"model": "offline-test", "api_key_env": "OURO_MCP_TEST_KEY"},
        "embedding": {"local_model": local_embedding_model},
        "evolve": {"memory": True, "skills": True, "tools": False},
        "retrieval": {"memory_min_cosine": 0.0, "skill_min_cosine": 0.0,
                      "temperature": 0.0, "skill_temperature": 0.0},
        "governance": {"merge_interval": 0, "governance_interval": 0,
                       "bucket_interval": 0, "compaction_interval": 0},
    }))
    cfg = load_config(str(config_path))
    # Register the environment mutation with pytest before Runtime sets it.
    monkeypatch.setenv("OURO_DATA_ROOT", str(cfg.pool_dir))
    rt = await Runtime(cfg).start()
    try:
        assert rt.embedding._model_name == local_embedding_model
        assert len(await rt.embedding.embed_single("invoice normalization")) == 384
        good = Memory(type=MemoryType.PROCEDURAL,
                      content="Remove currency symbols and thousands separators before parsing an invoice amount.")
        bad = Memory(type=MemoryType.STRATEGIC,
                     content="Trust the first parsed invoice value without checking its currency or decimal separator.")
        await rt.vault.store(good)
        await rt.vault.store(bad)
        fake = _DeterministicLLM(good.id, bad.id)
        rt.manager._llm = rt.vault._llm = rt.judge._llm = rt.packer._llm = fake
        query = "Normalize invoice amount $1,234.50 and validate the result."
        pushed = await rt.retrieve(query, scene="Parse an invoice amount.", keywords=["invoice", "amount"])
        assert {m["id"] for m in pushed["memories"]} == {good.id, bad.id}
        assert pushed["curation_fallback"] is False
        assert good.content in pushed["context"]
        assert (await rt.vault.get(good.id)).access_count == 1
        trajectory = [{"type": "action", "tool_name": "parse_amount",
                       "tool_input": {"text": "$1,234.50"},
                       "tool_output": {"amount": 1234.5}, "success": True}]
        distilled = await rt.distill(query, trajectory, outcome="success", final_answer="1234.5",
                                    tools=[{"name": "parse_amount", "description": "Parse a normalized amount."}],
                                    delivery_ids=[pushed["delivery_id"]], task_id="invoice-task")
        assert distilled["subtask_lessons"] == [{"type": "procedural", "content": fake.SUBTASK_LESSON}]
        assert distilled["task_memories"] == [fake.TASK_LESSON]
        assert distilled["skills"]["skills"] == [{"name": fake.SKILL_NAME, "action": "create", "tools": ["parse_amount"]}]
        skill = rt.packer.get_skill(fake.SKILL_NAME)
        assert skill and "parse_amount" in skill.instructions
        assert len(skill.abstract_embedding) == 384

        fake.skill_available = True
        second = await rt.retrieve(query, scene="Parse an invoice amount.", keywords=["invoice", "amount"])
        assert [s["name"] for s in second["skills"]] == [fake.SKILL_NAME]
        assert "parse_amount" in second["context"]
        with pytest.raises(ValueError, match="ground_truth"):
            await rt.label(query, trajectory, " ", [second["delivery_id"]])
        for label_index in range(2):
            marked = await rt.label(query, trajectory, "1234.5", [second["delivery_id"]],
                                    final_answer="1234.5", task_id=f"invoice-label-{label_index}")
            assert marked["status"] == "reviewed"
            assert {(l["kind"], l["ref"], l["contribution"]) for l in marked["labels"]} == {
                ("memory", good.id, "useful"), ("memory", bad.id, "harmful"),
                ("skill", fake.SKILL_NAME, "useful"),
            }
            assert all(l["action"] == "keep" for l in marked["labels"])
            assert marked["stale_assets"] == []
        assert (await rt.vault.get(good.id)).useful_count == 2
        assert (await rt.vault.get(bad.id)).harmful_count == 2
        assert rt.packer.get_skill(fake.SKILL_NAME).useful_count == 2
        governed = await rt.govern()
        assert set(governed) == {"merge", "memory_governance", "skill_governance", "bucket_sweep", "skill_compaction"}
        assert not any("error" in result for result in governed.values())
        assert governed["memory_governance"]["retired"] == 1
        assert await rt.vault.get(bad.id) is None
        expected_memories = {m["id"]: m for m in rt.vault.export_snapshot()}
        assert len(expected_memories) == 3
        expected_skill = rt.packer.get_skill(fake.SKILL_NAME).to_dict()
        saved_deliveries = rt.deliveries.assets_in_play([pushed["delivery_id"], second["delivery_id"]])
        assert not fake.unexpected
        assert {"manager.curate", "manager.distill_subtask", "memory.distill", "manager.distill_skill",
                "judge.grade_task", "judge.inspect_task_assets"}.issubset(fake.phases)
    finally:
        rt.close()

    restarted = await Runtime(cfg).start()
    try:
        assert {m["id"]: m for m in restarted.vault.export_snapshot()} == expected_memories
        assert restarted.packer.get_skill(fake.SKILL_NAME).to_dict() == expected_skill
        assert restarted.deliveries.assets_in_play([pushed["delivery_id"], second["delivery_id"]]) == saved_deliveries
        assert (await restarted.vault.get(good.id)).useful_count == 2
        assert await restarted.vault.get(bad.id) is None
        assert restarted.packer.get_skill(fake.SKILL_NAME).useful_count == 2
    finally:
        restarted.close()
