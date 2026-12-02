"""Bounded Worker branches, independent scoring, and public-only batch execution."""

import asyncio
import copy
import json
from types import SimpleNamespace

import pytest
from adapters.common import canonical_bytes, hash_file, hash_record
from runtime.run_trace_benchmark import _wire_schema, run_manifest, run_worker_case, smoke_case
from runtime.trace_environment import TraceEnvironment, load_fixture
from scoring.worker_score import score_worker


def _records(tmp_path):
    fixture = {
        "environment_kind": "recorded_observations_v1",
        "observations": [
            {
                "id": "observation:1",
                "tool_name": "web_search",
                "arguments": {"query": "source evidence"},
                "output": "Recorded evidence.",
            }
        ],
        "submission_schema": {
            "type": "object",
            "properties": {"gt_policy": {"enum": ["Approve", "Violation"]}},
            "required": ["gt_policy"],
            "additionalProperties": False,
        },
    }
    ref = "data/fixtures/public/environment.json"
    path = tmp_path / ref
    path.parent.mkdir(parents=True)
    path.write_bytes(canonical_bytes(fixture))
    tool = {
        "type": "function",
        "function": {
            "name": "web_search",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
                "additionalProperties": False,
            },
        },
    }
    public = {
        "messages": [
            {"role": "system", "content": "Follow the visible asset."},
            {
                "role": "user",
                "content": json.dumps(
                    {
                        "task": "Research the source evidence and submit a category.",
                        "tool_requests": [
                            {"tool_name": "web_search", "arguments": {"query": "source evidence"}}
                        ],
                    }
                ),
            },
        ],
        "environment_ref": ref,
        "tool_schemas": [tool],
    }
    case = {
        "case_id": "case:" + "a" * 64,
        "episode_id": "ep:" + "b" * 64,
        "role": "worker",
        "public_input": public,
        "input_sha256": hash_record(public),
    }
    oracle = {
        "case_id": case["case_id"],
        "episode_id": case["episode_id"],
        "role": "worker",
        "fact": {"gradeability": "strict"},
        "targets": {
            "worker": {
                "asset_following_gradeable": True,
                "required_actions": [
                    {
                        "rule_id": "asset:source-check",
                        "tool_name": "web_search",
                        "required_arguments": {"query": "source evidence"},
                    }
                ],
                "expected_submission": {"gt_policy": "Violation"},
                "constraints": [
                    {
                        "constraint_id": "check-source",
                        "kind": "required",
                        "tool_name": "web_search",
                        "required_arguments": {"query": "source evidence"},
                    }
                ],
            }
        },
    }
    return fixture, case, oracle


def test_equivalent_request_invalid_branch_and_reset(tmp_path):
    fixture, case, _ = _records(tmp_path)
    env = TraceEnvironment(fixture, case["public_input"]["tool_schemas"])
    assert env.step("web_search", {"query": "  SOURCE   Evidence "})["status"] == "ok"
    assert env.step("web_search", {"query": "other"})["error"] == "unsupported_request"
    assert env.step("web_search", {})["error"] == "invalid_tool_arguments"
    assert env.step("exec", {})["error"] == "unknown_tool"
    assert env.step("submit", {"gt_policy": "unknown"})["status"] == "error"
    assert env.step("submit", {"gt_policy": "Approve"})["status"] == "accepted"
    assert (
        env.step("web_search", {"query": "source evidence"})["error"] == "episode_already_submitted"
    )
    assert env.reset() == {"terminal": False, "submission": None, "observed_ids": []}
    assert env.events == []


def test_public_loader_rejects_private_and_escape_paths(tmp_path):
    _records(tmp_path)
    for ref in ("data/oracles/environment.json", "../environment.json"):
        try:
            load_fixture(ref, root=tmp_path)
        except ValueError:
            pass
        else:
            raise AssertionError("private or escaping fixture was allowed")


def test_worker_follows_action_without_receiving_correct_answer(tmp_path):
    _, case, oracle = _records(tmp_path)
    result = smoke_case(case, root=tmp_path)
    report = score_worker(case, oracle, result, root=tmp_path)
    assert report["asset_adherence"]["rate"] == 1.0
    assert report["constraint_compliance"]["rate"] == 1.0
    assert report["terminal_correct"] is False
    assert report["task_success"] is False
    oracle["targets"]["worker"]["expected_submission"] = {"gt_policy": "Approve"}
    assert score_worker(case, oracle, result, root=tmp_path)["task_success"] is True


def test_fixture_byte_hash_is_checked_before_execution(tmp_path):
    _, case, _ = _records(tmp_path)
    case["public_input"]["environment_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="environment byte hash"):
        smoke_case(case, root=tmp_path)


def test_worker_score_replays_actions_ignoring_claimed_success(tmp_path):
    _, case, oracle = _records(tmp_path)
    result = smoke_case(case, root=tmp_path)
    result["actions"][0]["arguments"] = {"query": "not the required query"}
    result["content"] = '{"gt_policy":"Violation"}'
    result["actions"][-1]["arguments"] = {"gt_policy": "Violation"}
    report = score_worker(case, oracle, result, root=tmp_path)
    assert report["terminal_correct"] is True
    assert report["asset_adherence"]["rate"] == 0.0
    assert report["task_success"] is False
    assert report["invalid_calls"] == 1


def test_failed_worker_run_remains_in_eligible_denominators(tmp_path):
    _, case, oracle = _records(tmp_path)
    result = {"case_id": case["case_id"], "role": "worker", "status": "error"}
    report = score_worker(case, oracle, result, root=tmp_path)
    assert report["run_failed"] is True
    assert report["output_valid"] is False
    assert report["task_success"] is False
    assert report["asset_adherence"] == {"followed": 0, "total": 1, "rate": 0.0}


def test_action_budget_does_not_prevent_final_submission(tmp_path):
    fixture, case, _ = _records(tmp_path)
    fixture["max_actions"] = 1
    environment = TraceEnvironment(fixture, case["public_input"]["tool_schemas"])
    assert environment.step("web_search", {"query": "source evidence"})["status"] == "ok"
    assert (
        environment.step("web_search", {"query": "source evidence"})["error"]
        == "action_budget_exhausted"
    )
    assert environment.step("submit", {"gt_policy": "Approve"})["status"] == "accepted"


def test_interactive_worker_can_recover_after_invalid_call(tmp_path):
    _, case, oracle = _records(tmp_path)

    class Client:
        calls = 0

        async def chat(self, messages, **kwargs):
            assert "Violation" not in messages[0]["content"]
            name, arguments = [
                ("web_search", {"query": "other"}),
                ("web_search", {"query": "SOURCE evidence"}),
                ("submit", {"gt_policy": "Violation"}),
            ][self.calls]
            self.calls += 1
            return SimpleNamespace(
                model="fake",
                content="",
                tool_calls=[
                    {
                        "id": f"call-{self.calls}",
                        "type": "function",
                        "function": {
                            "name": name,
                            "arguments": json.dumps(arguments),
                        },
                    }
                ],
                prompt_tokens=1,
                completion_tokens=1,
                reasoning_tokens=0,
            )

    result = asyncio.run(run_worker_case(case, model="fake", root=tmp_path, client=Client()))
    report = score_worker(case, oracle, result, root=tmp_path)
    assert report["task_success"] is True
    assert report["feedback_recovery"] == {"recovered": 1, "errors": 1, "rate": 1.0}
    assert result["messages_sha256"] == hash_record(case["public_input"]["messages"])


def test_worker_serializes_normalized_tool_calls_for_gateway(tmp_path):
    _, case, oracle = _records(tmp_path)

    class Client:
        calls = 0

        async def chat(self, messages, **kwargs):
            if self.calls:
                assistant, observation = messages[-2:]
                call = assistant["tool_calls"][0]
                assert call["type"] == "function"
                assert isinstance(call["function"]["arguments"], str)
                assert json.loads(call["function"]["arguments"]) == {"query": "source evidence"}
                assert observation["tool_call_id"] == call["id"]
                assert call["id"]
                assert call["signature"] == "preserve-exactly"
            name, arguments = (
                ("web_search", {"query": "source evidence"})
                if not self.calls
                else ("submit", {"gt_policy": "Violation"})
            )
            self.calls += 1
            return SimpleNamespace(
                model="fake",
                content="",
                tool_calls=[
                    {
                        "function": {"name": name, "arguments": arguments},
                        "signature": "preserve-exactly",
                    }
                ],
                prompt_tokens=1,
                completion_tokens=1,
                reasoning_tokens=0,
            )

    result = asyncio.run(run_worker_case(case, model="fake", root=tmp_path, client=Client()))
    assert score_worker(case, oracle, result, root=tmp_path)["task_success"] is True


@pytest.mark.parametrize("existing_union", [False, True])
def test_wire_union_schema_preserves_validation_and_frozen_input(existing_union):
    import jsonschema

    schema = {"type": ["object", "array"]}
    if existing_union:
        schema["anyOf"] = [{"required": ["value"]}, {"minItems": 1}]
    before = hash_record(schema)
    wire = _wire_schema(schema)
    assert not isinstance(wire.get("type"), list)
    original_validator = jsonschema.Draft202012Validator(schema)
    wire_validator = jsonschema.Draft202012Validator(wire)
    for value in ({}, {"value": 1}, [], [1], None, True, 1, "text"):
        assert original_validator.is_valid(value) == wire_validator.is_valid(value)
    assert hash_record(schema) == before


def test_worker_sends_equivalent_union_schema_and_records_its_hash(tmp_path):
    fixture, case, _ = _records(tmp_path)
    fixture["submission_schema"]["type"] = ["object", "array"]
    path = tmp_path / case["public_input"]["environment_ref"]
    path.write_bytes(canonical_bytes(fixture))

    class Client:
        async def chat(self, messages, **kwargs):
            schema = kwargs["tools"][-1]["function"]["parameters"]
            assert schema["anyOf"] == [{"type": "object"}, {"type": "array", "items": {}}]
            assert "type" not in schema
            return SimpleNamespace(
                model="fake",
                content='{"gt_policy":"Violation"}',
                tool_calls=[],
                prompt_tokens=1,
                completion_tokens=1,
                reasoning_tokens=0,
            )

    result = asyncio.run(run_worker_case(case, model="fake", root=tmp_path, client=Client()))
    assert result["finish_reason"] == "submitted"
    assert result["tools_sha256"]
    assert json.loads(path.read_text()) == fixture


def test_batch_cache_requires_environment_and_request_identity(tmp_path):
    _, case, _ = _records(tmp_path)
    case_path = tmp_path / "data/cases/worker.json"
    case_path.parent.mkdir(parents=True)
    case_path.write_bytes(canonical_bytes(case))
    index = tmp_path / "data/source_index.jsonl"
    index.write_bytes(b"{}\n")
    manifest = {
        "manifest_id": "test",
        "source_index_ref": "data/source_index.jsonl",
        "source_index_sha256": hash_file(index),
        "cases": [
            {
                "case_id": case["case_id"],
                "role": "worker",
                "case_ref": "data/cases/worker.json",
                "case_sha256": hash_file(case_path),
            }
        ],
    }
    manifest_path = tmp_path / "data/manifest.json"
    manifest_path.write_bytes(canonical_bytes(manifest))
    output_dir = tmp_path / "results"
    first = asyncio.run(run_manifest(manifest_path, output_dir, root=tmp_path))
    second = asyncio.run(run_manifest(manifest_path, output_dir, root=tmp_path))
    assert first["completed"] == 1 and first["failed"] == 0
    assert second["cached"] == 1
    changed = copy.deepcopy(manifest)
    changed["cases"][0]["case_sha256"] = "0" * 64
    manifest_path.write_bytes(canonical_bytes(changed))
    invalid = asyncio.run(run_manifest(manifest_path, output_dir, root=tmp_path))
    assert invalid["failed"] == 1
    assert json.loads((output_dir / f"{case['case_id']}.json").read_text())["status"] == "error"
