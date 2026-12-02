"""Real model runs expose the contract and bind inference settings to their cache."""

import asyncio
import json
from types import SimpleNamespace

import pytest
from adapters.common import canonical_bytes, hash_file, hash_record
from runtime import run_role_benchmark, run_trace_benchmark


def test_role_runner_preserves_frozen_messages_and_tool_schema(monkeypatch):
    import ouroboros.core.llm as llm_module

    captured = {}

    class Client:
        def __init__(self, max_retries):
            captured["max_retries"] = max_retries

        async def chat(self, messages, **kwargs):
            captured.update(messages=messages, kwargs=kwargs)
            return SimpleNamespace(
                model="test-agent", content='{"outcome":"success"}', tool_calls=[],
                finish_reason="stop", prompt_tokens=1, completion_tokens=1, reasoning_tokens=0,
            )

    monkeypatch.setattr(llm_module, "LLMClient", Client)
    public = {
        "messages": [
            {"role": "system", "content": "frozen instruction"},
            {"role": "user", "content": "frozen case"},
        ],
        "tool_schema": {"type": "function", "function": {"name": "record_verdict"}},
        "temperature": 0,
    }
    case = {
        "case_id": "case:" + "a" * 64, "role": "judge",
        "public_input": public, "input_sha256": hash_record(public),
    }
    result = asyncio.run(run_role_benchmark.run_case(case, model="test-agent", timeout_seconds=7))
    assert captured["messages"] == public["messages"]
    assert captured["kwargs"]["tools"] == [public["tool_schema"]]
    assert captured["kwargs"]["temperature"] == 0
    assert captured["kwargs"]["timeout"] == 7
    assert captured["max_retries"] == 0
    assert result["input_sha256"] == case["input_sha256"]
    assert result["messages_sha256"] == hash_record(public["messages"])


def test_schema_judge_receives_contract_without_mutating_frozen_input():
    public = {
        "messages": [{"role": "system", "content": "Judge the task."}],
        "output_schema": {"type": "object", "required": ["outcome"]},
    }
    before = hash_record(public)
    case = {
        "role": "judge",
        "public_input": public,
        "prompt_version": "scienceworld-jvm-trace-v1",
    }
    assert "outcome" in run_role_benchmark.role_messages(case)[1]["content"]
    assert run_role_benchmark.message_renderer_version(case) == "public-contract-v4"
    assert hash_record(public) == before


def test_prior_judge_renderer_remains_available_for_cached_responses():
    public = {
        "messages": [{"role": "system", "content": "Use the supplied answer format."}],
        "output_schema": {"type": "object", "required": ["outcome"]},
    }
    case = {"role": "judge", "public_input": public, "prompt_version": "legacy-v1"}
    assert run_role_benchmark.role_messages(
        case, renderer_version="public-contract-v2"
    ) == public["messages"]
    assert run_role_benchmark.message_renderer_version(case) == "public-contract-v4"


def test_manager_contract_separates_answer_from_schema_and_ranks_supplied_ids():
    schema = {
        "type": "object",
        "properties": {
            "selected_memory_ids": {"type": "array", "items": {"type": "string"}},
            "selected_skill_ids": {"type": "array", "items": {"type": "string"}},
            "selected_tool_ids": {"type": "array", "items": {"type": "string"}},
            "reasoning": {"type": "string"},
        },
        "required": [
            "selected_memory_ids", "selected_skill_ids", "selected_tool_ids", "reasoning"
        ],
    }
    public = {
        "messages": [{"role": "system", "content": "Choose relevant assets."}],
        "output_schema": schema,
        "budgets": {"memory": 2, "skill": 1, "tool": 0},
        "candidate_assets": [
            {"asset_id": "asset:memory:shown", "kind": "memory", "text": "candidate"}
        ],
    }
    case = {"role": "manager", "public_input": public}
    before = hash_record(public)
    contract = run_role_benchmark.role_messages(case)[1]["content"]
    assert "not itself an answer" in contract
    assert "strongest to weakest relevance" in contract
    assert "maximum counts, not targets" in contract
    assert '"selected_memory_ids": []' in contract
    assert '"memory": ["asset:memory:shown"]' in contract
    assert '"budgets": {' not in contract
    assert hash_record(public) == before


@pytest.mark.parametrize("version", ("public-contract-v2", "public-contract-v3"))
def test_response_verification_uses_frozen_historical_renderer(version):
    public = {
        "messages": [{"role": "system", "content": "Judge this trace."}],
        "output_schema": {
            "type": "object", "properties": {"outcome": {"enum": ["success", "failure"]}}
        },
    }
    case = {
        "role": "judge", "public_input": public,
        "prompt_version": "scienceworld-jvm-trace-v2",
    }
    legacy = run_role_benchmark.role_messages(case, renderer_version=version)
    if version == "public-contract-v2":
        assert legacy == public["messages"]
    else:
        assert len(legacy) == 2
    result = {
        "messages_sha256": hash_record(legacy),
        "run_config": {"message_renderer_version": version},
    }
    assert run_role_benchmark.response_messages_match(case, result)
    result.pop("run_config")
    assert run_role_benchmark.response_messages_match(case, result)
    result["run_config"] = {"message_renderer_version": "unregistered-version"}
    assert not run_role_benchmark.response_messages_match(case, result)
    result["run_config"] = {"message_renderer_version": "public-contract-v4"}
    assert not run_role_benchmark.response_messages_match(case, result)


def test_judge_shape_does_not_suggest_a_default_outcome():
    case = {
        "role": "judge",
        "public_input": {
            "messages": [{"role": "system", "content": "Assess the result."}],
            "output_schema": {
                "type": "object",
                "properties": {"outcome": {"type": "string", "enum": ["success", "failure"]}},
                "required": ["outcome"],
            },
        },
    }
    contract = run_role_benchmark.role_messages(case)[1]["content"]
    assert '"outcome": "<choose from: success, failure>"' in contract
    assert '"outcome": "success"' not in contract


def test_judge_tool_contract_uses_answer_fields_as_function_arguments():
    case = {
        "role": "judge",
        "prompt_version": "subtask-dev-v2",
        "public_input": {
            "messages": [{"role": "system", "content": "Assess the subtask."}],
            "output_schema": {
                "type": "object",
                "properties": {
                    "subtask_outcome": {
                        "type": "string", "enum": ["success", "failure", "uncertain"]
                    }
                },
                "required": ["subtask_outcome"],
            },
            "tool_schema": {
                "type": "function",
                "function": {
                    "name": "record_subtask_inspection",
                    "parameters": {"type": "object"},
                },
            },
        },
    }
    messages = run_role_benchmark.role_messages(case)
    contract = messages[1]["content"]
    assert run_role_benchmark.message_renderer_version(case) == "public-contract-v4"
    assert "Submit the answer through the supplied function record_subtask_inspection" in contract
    assert "as that function's arguments" in contract
    assert "Do not wrap your answer in output_schema or budgets" in contract


def test_worker_messages_remain_unchanged_with_legacy_version():
    public = {
        "messages": [{"role": "system", "content": "Perform the recorded operation."}],
        "output_schema": {"type": "object"},
    }
    case = {"role": "worker", "public_input": public}
    assert run_role_benchmark.role_messages(case) == public["messages"]
    assert run_role_benchmark.message_renderer_version(case) == "public-contract-v2"


def test_qwen_request_adapter_merges_only_consecutive_leading_system_messages():
    messages = [
        {"role": "system", "content": "base instruction"},
        {"role": "system", "content": "answer contract"},
        {"role": "user", "content": "case"},
        {"role": "system", "content": "later system message"},
    ]
    original = json.loads(json.dumps(messages))

    adapter = run_role_benchmark.request_message_adapter("qwen3.5-9b")
    adapted = run_role_benchmark.adapt_request_messages(messages, adapter)

    assert adapted == [
        {"role": "system", "content": "base instruction\n\nanswer contract"},
        {"role": "user", "content": "case"},
        {"role": "system", "content": "later system message"},
    ]
    assert messages == original


def test_non_qwen_profiles_leave_request_messages_unchanged():
    messages = [
        {"role": "system", "content": "base instruction"},
        {"role": "system", "content": "answer contract"},
        {"role": "user", "content": "case"},
    ]

    adapter = run_role_benchmark.request_message_adapter("gpt-6.1-sol")

    assert adapter is None
    assert run_role_benchmark.adapt_request_messages(messages, adapter) is messages


def _config(config_module, **overrides):
    return config_module.LLMConfig(
        **{
            "provider": "openai",
            "default_model": "previous-model",
            "temperature": 0.7,
            "max_tokens": 512,
            "timeout": 10,
            "api_version": "",
            "thinking": {"budget_tokens": 128},
            "enable_thinking": True,
            "nonproductive_max_retries": 3,
            "max_retries": 1,
            "api_key_env": "BENCH_TEST_OLD_KEY",
            "base_url_env": "BENCH_TEST_OLD_URL",
            "api_key": "fake-old-key",
            "base_url": "https://old.example.invalid",
            **overrides,
        }
    )


@pytest.mark.parametrize("profile", tuple(run_trace_benchmark.MODEL_PROFILES))
def test_profile_resolves_all_roles_and_builds_matching_provider_requests(monkeypatch, profile):
    import ouroboros.core.config as config_module
    import ouroboros.core.llm as llm_module

    spec = run_trace_benchmark.MODEL_PROFILES[profile]
    monkeypatch.setenv(spec["api_key_env"], "fake-profile-key")
    monkeypatch.setenv(spec["base_url_env"], "https://profile.example.invalid")
    settings = SimpleNamespace(
        llm=_config(config_module),
        role_llm={
            role: _config(config_module, default_model=f"previous-{role}")
            for role in ("judge", "manager", "worker")
        },
    )
    monkeypatch.setattr(config_module, "get_settings", lambda: settings)
    monkeypatch.setattr(llm_module, "get_settings", lambda: settings)

    identity = run_trace_benchmark.configure_profile(profile)
    client = llm_module.LLMClient(max_retries=2)
    for role in ("judge", "manager", "worker"):
        config = settings.role_llm[role]
        assert config.provider == spec["provider"]
        assert config.default_model == spec["default_model"]
        assert config.api_key == "fake-profile-key"
        assert config.base_url == "https://profile.example.invalid"
        assert config.reasoning_dialect == spec["reasoning_dialect"]
        assert config.thinking is None and config.enable_thinking is None
        assert config.nonproductive_max_retries == 0
        assert config.timeout == spec.get("timeout", 10)
        params = client._build_params(
            [{"role": "user", "content": "test"}],
            phase=f"{role}.benchmark",
            max_tokens=8192,
        )
        assert params["model"] == f"{spec['provider']}/{spec['default_model']}"
        assert params["api_key"] == "fake-profile-key"
        assert params["api_base"] == "https://profile.example.invalid"
        assert params["max_tokens"] == 8192
        assert "extra_body" not in params
    assert identity["gateway_sha256"] == hash_record(settings.llm.base_url)
    assert "fake-profile-key" not in json.dumps(identity)
    assert "https://profile.example.invalid" not in json.dumps(identity)
    assert client._stream_hard_timeout == spec.get("stream_hard_timeout", 12)


def _manifest(tmp_path, roles, *, worker_union=False, worker_system_message_count=1):
    schema = {
        "type": "object",
        "properties": {"result": {"type": "string"}},
        "required": ["result"],
    }
    entries = []
    for index, role in enumerate(roles):
        messages = [{"role": "system", "content": "Complete the frozen local task."}]
        if role == "worker":
            messages.extend(
                {"role": "system", "content": f"Additional worker instruction {n}."}
                for n in range(1, worker_system_message_count)
            )
        messages.append({"role": "user", "content": f"Task {index}"})
        public = {
            "messages": messages,
            "output_schema": schema,
        }
        if role == "manager":
            public["budgets"] = {"memory": 2, "skill": 1, "tool": 0}
        if role == "worker":
            fixture = {
                "environment_kind": "recorded_observations_v1",
                "observations": [],
                "submission_schema": {**schema, "type": ["object", "array"]}
                if worker_union
                else schema,
            }
            fixture_ref = f"data/fixtures/public/worker-{index}.json"
            fixture_path = tmp_path / fixture_ref
            fixture_path.parent.mkdir(parents=True, exist_ok=True)
            fixture_path.write_bytes(canonical_bytes(fixture))
            public.update(
                {
                    "environment_ref": fixture_ref,
                    "environment_sha256": hash_file(fixture_path),
                    "tool_schemas": [],
                }
            )
        case = {
            "case_id": "case:" + hash_record([index, role]),
            "role": role,
            "input_sha256": hash_record(public),
            "public_input": public,
        }
        case_ref = f"data/cases/{index}.json"
        case_path = tmp_path / case_ref
        case_path.parent.mkdir(parents=True, exist_ok=True)
        case_path.write_bytes(canonical_bytes(case))
        entries.append(
            {
                "case_id": case["case_id"],
                "role": role,
                "case_ref": case_ref,
                "case_sha256": hash_file(case_path),
            }
        )
    source_index = tmp_path / "data/source_index.jsonl"
    source_index.write_bytes(b"{}\n")
    manifest = {
        "manifest_id": "fake-model-run",
        "source_index_ref": "data/source_index.jsonl",
        "source_index_sha256": hash_file(source_index),
        "cases": entries,
    }
    path = tmp_path / "data/manifest.json"
    path.write_bytes(canonical_bytes(manifest))
    return path, entries


def _fake_client(monkeypatch):
    import ouroboros.core.llm as llm_module

    state = {"active": 0, "peak": 0, "calls": [], "retries": []}

    class Client:
        def __init__(self, max_retries):
            state["retries"].append(max_retries)

        async def chat(self, messages, **kwargs):
            state["active"] += 1
            state["peak"] = max(state["peak"], state["active"])
            state["calls"].append({"messages": messages, **kwargs})
            try:
                await asyncio.sleep(0.01)
                return SimpleNamespace(
                    model="fake-model",
                    content='{"result":"complete"}',
                    tool_calls=[],
                    finish_reason="stop",
                    prompt_tokens=5,
                    completion_tokens=3,
                    reasoning_tokens=0,
                )
            finally:
                state["active"] -= 1

    monkeypatch.setattr(llm_module, "LLMClient", Client)
    return state


def test_qwen_profile_sends_adapted_messages_and_preserves_renderer_hash(
    tmp_path, monkeypatch
):
    manifest, entries = _manifest(tmp_path, ["manager"])
    state = _fake_client(monkeypatch)
    profile_identity = {"profile": "qwen3.5-9b", "default_model": "qwen3.5-9b"}
    monkeypatch.setattr(
        run_trace_benchmark, "configure_profile", lambda profile: profile_identity
    )
    output = tmp_path / "results"

    summary = asyncio.run(
        run_trace_benchmark.run_manifest(
            manifest,
            output,
            mode="model",
            model="qwen3.5-9b",
            profile="qwen3.5-9b",
            root=tmp_path,
        )
    )

    assert summary["completed"] == 1 and summary["failed"] == 0
    entry = entries[0]
    case = json.loads((tmp_path / entry["case_ref"]).read_text())
    rendered = run_role_benchmark.role_messages(case)
    adapted = run_role_benchmark.adapt_request_messages(
        rendered,
        run_role_benchmark.request_message_adapter("qwen3.5-9b"),
    )
    stored = json.loads((output / f"{entry['case_id']}.json").read_text())

    assert state["calls"][0]["messages"] == adapted
    assert stored["messages_sha256"] == hash_record(rendered)
    assert stored["request_messages_sha256"] == hash_record(adapted)
    assert stored["request_message_adapter"] == "qwen-leading-system-merge-v1"
    assert run_role_benchmark.response_messages_match(case, stored)
    assert stored["request_sha256"] == hash_record(
        {
            "input_sha256": case["input_sha256"],
            "messages_sha256": hash_record(rendered),
            "message_renderer_version": run_role_benchmark.message_renderer_version(case),
            "runner_version": run_trace_benchmark.MODEL_RUNNER_VERSION,
            "mode": "model",
            "model": "qwen3.5-9b",
            "timeout_seconds": 90,
            "max_steps": 16,
            "max_tokens": 16384,
            "profile": profile_identity,
            "environment": None,
            "request_messages_sha256": hash_record(adapted),
            "request_message_adapter": "qwen-leading-system-merge-v1",
            "answer_policy": run_trace_benchmark.answer_policy("qwen3.5-9b", None),
            "sampling": {"presence_penalty": 1.5},
        }
    )
    cached = asyncio.run(
        run_trace_benchmark.run_manifest(
            manifest,
            output,
            mode="model",
            model="qwen3.5-9b",
            profile="qwen3.5-9b",
            root=tmp_path,
        )
    )
    assert cached["cached"] == 1 and cached["completed"] == 0
    assert len(state["calls"]) == 1


def test_qwen_worker_uses_adapted_messages_and_keeps_original_renderer_hash(
    tmp_path, monkeypatch
):
    manifest, entries = _manifest(
        tmp_path, ["worker"], worker_system_message_count=2
    )
    state = _fake_client(monkeypatch)
    monkeypatch.setattr(
        run_trace_benchmark,
        "configure_profile",
        lambda profile: {"profile": profile, "default_model": "qwen3.5-9b"},
    )
    output = tmp_path / "results"

    summary = asyncio.run(
        run_trace_benchmark.run_manifest(
            manifest,
            output,
            mode="model",
            model="qwen3.5-9b",
            profile="qwen3.5-9b",
            root=tmp_path,
        )
    )

    entry = entries[0]
    case = json.loads((tmp_path / entry["case_ref"]).read_text())
    rendered = run_role_benchmark.role_messages(case)
    adapted = run_role_benchmark.adapt_request_messages(
        rendered,
        run_role_benchmark.request_message_adapter("qwen3.5-9b"),
    )
    stored = json.loads((output / f"{entry['case_id']}.json").read_text())

    assert summary["completed"] == 1 and summary["failed"] == 0
    assert state["calls"][0]["messages"] == adapted
    assert stored["messages_sha256"] == hash_record(rendered)
    assert stored["request_messages_sha256"] == hash_record(adapted)
    assert stored["request_message_adapter"] == "qwen-leading-system-merge-v1"
    assert run_role_benchmark.response_messages_match(case, stored)


def test_concurrent_model_batch_respects_bound_and_forwards_the_inference_budget(
    tmp_path, monkeypatch
):
    manifest, entries = _manifest(tmp_path, ["manager"] * 6 + ["judge", "worker"])
    state = _fake_client(monkeypatch)
    output = tmp_path / "results"
    kwargs = {
        "mode": "model",
        "model": "fake-model",
        "root": tmp_path,
        "concurrency": 3,
        "max_tokens": 24576,
        "max_steps": 4,
    }
    result = asyncio.run(run_trace_benchmark.run_manifest(manifest, output, **kwargs))
    assert result["completed"] == 8 and result["failed"] == 0
    assert 1 < state["peak"] <= 3
    assert len(state["calls"]) == 8
    assert state["retries"] == [2]
    assert {call["phase"] for call in state["calls"]} == {
        "judge.benchmark",
        "manager.benchmark",
        "worker.benchmark",
    }
    assert all(call["max_tokens"] == 24576 for call in state["calls"])
    manager_calls = [call for call in state["calls"] if call["phase"] == "manager.benchmark"]
    for call in manager_calls:
        contract = call["messages"][1]["content"]
        assert (
            'Per-kind budgets (maximum selected counts): {"memory": 2, "skill": 1, "tool": 0}'
            in contract
        )
        assert "output_schema (format specification only" in contract
    for entry in entries:
        stored = json.loads((output / f"{entry['case_id']}.json").read_text())
        assert stored["status"] == "ok"
        assert stored["run_config"]["max_tokens"] == 24576
        assert stored["requested_model"] == "fake-model"
    cached = asyncio.run(run_trace_benchmark.run_manifest(manifest, output, **kwargs))
    assert cached["cached"] == 8 and cached["completed"] == 0
    assert len(state["calls"]) == 8


def test_model_cache_changes_with_budget_profile_and_rendered_contract(tmp_path, monkeypatch):
    manifest, _ = _manifest(tmp_path, ["manager"])
    state = _fake_client(monkeypatch)
    monkeypatch.setattr(
        run_trace_benchmark,
        "configure_profile",
        lambda profile: {"profile": profile, "default_model": "fake-model"},
    )
    output = tmp_path / "results"
    kwargs = {
        "mode": "model",
        "model": "fake-model",
        "root": tmp_path,
        "max_tokens": 4096,
        "profile": "route-a",
    }

    def run():
        return asyncio.run(run_trace_benchmark.run_manifest(manifest, output, **kwargs))

    assert run()["completed"] == 1
    assert run()["cached"] == 1
    kwargs["max_tokens"] = 8192
    assert run()["completed"] == 1
    kwargs["profile"] = "route-b"
    assert run()["completed"] == 1
    original = run_role_benchmark.role_messages

    def render_contract(case):
        return [
            *original(case),
            {"role": "system", "content": "Updated public formatting contract."},
        ]

    monkeypatch.setattr(run_role_benchmark, "role_messages", render_contract)
    monkeypatch.setattr(run_trace_benchmark, "role_messages", render_contract)
    assert run()["completed"] == 1
    assert run()["cached"] == 1
    assert len(state["calls"]) == 4
    assert state["calls"][-1]["messages"][-1]["content"] == ("Updated public formatting contract.")


def test_worker_cache_changes_when_wire_schema_changes(tmp_path, monkeypatch):
    manifest, _ = _manifest(tmp_path, ["worker"], worker_union=True)
    state = _fake_client(monkeypatch)
    renderer = run_trace_benchmark._wire_schema
    monkeypatch.setattr(run_trace_benchmark, "_wire_schema", lambda value: value)
    kwargs = {"mode": "model", "model": "fake-model", "root": tmp_path}
    output = tmp_path / "results"

    def run():
        return asyncio.run(run_trace_benchmark.run_manifest(manifest, output, **kwargs))

    assert run()["completed"] == 1
    monkeypatch.setattr(run_trace_benchmark, "_wire_schema", renderer)
    assert run()["completed"] == 1
    assert run()["cached"] == 1
    assert len(state["calls"]) == 2
    assert isinstance(state["calls"][0]["tools"][-1]["function"]["parameters"]["type"], list)
    assert "anyOf" in state["calls"][1]["tools"][-1]["function"]["parameters"]
