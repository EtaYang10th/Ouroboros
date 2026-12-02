"""Wrapper spelling can be tolerated without changing the requested operation."""

import copy

import pytest
from adapters.common import canonical_bytes, hash_record
from runtime.trace_environment import TraceEnvironment, arguments_match
from scoring.worker_score import score_worker

WRAPPER = "past_service_call"
OPERATION = "notes_list"
LEAF = {"status": "active"}
REQUEST = {"tool_name": OPERATION, "arguments": LEAF}
DELIVERY = {"tool_name": WRAPPER, "result": {"notes": []}}


def _records(tmp_path):
    fixture = {
        "environment_kind": "recorded_observations_v1",
        "observations": [
            {
                "id": "record:notes",
                "tool_name": WRAPPER,
                "arguments": copy.deepcopy(REQUEST),
                "output": {
                    "tool_name": WRAPPER,
                    "arguments": copy.deepcopy(REQUEST),
                    "content": '{"notes":[]}',
                },
            }
        ],
        "submission_schema": {
            "type": "object",
            "properties": {"tool_name": {"type": "string"}, "result": {"type": "object"}},
            "required": ["tool_name", "result"],
            "additionalProperties": False,
        },
    }
    ref = "data/fixtures/public/wrapper.json"
    path = tmp_path / ref
    path.parent.mkdir(parents=True)
    path.write_bytes(canonical_bytes(fixture))
    public = {
        "environment_ref": ref,
        "messages": [{"role": "user", "content": "Retrieve the requested notes."}],
        "tool_schemas": [
            {
                "type": "function",
                "function": {
                    "name": WRAPPER,
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "tool_name": {"type": "string"},
                            "arguments": {"type": "object"},
                        },
                        "required": ["tool_name", "arguments"],
                        "additionalProperties": False,
                    },
                },
            }
        ],
    }
    case = {
        "case_id": "case:" + "a" * 64,
        "role": "worker",
        "input_sha256": hash_record(public),
        "public_input": public,
    }
    predicate = {"tool_name": WRAPPER, "required_arguments": copy.deepcopy(REQUEST)}
    oracle = {
        "case_id": case["case_id"],
        "role": "worker",
        "fact": {"gradeability": "strict"},
        "targets": {
            "worker": {
                "expected_submission": DELIVERY,
                "asset_following_gradeable": True,
                "required_actions": [{"rule_id": "retrieve", **predicate}],
                "constraints": [{"constraint_id": "retrieve", "kind": "required", **predicate}],
            }
        },
    }
    return fixture, case, oracle


@pytest.mark.parametrize(
    "tool_name,arguments",
    [
        (OPERATION, LEAF),
        (WRAPPER, {"tool_name": WRAPPER, "arguments": REQUEST}),
        (WRAPPER, {"tool_name": OPERATION, "arguments": REQUEST}),
        (WRAPPER, {"arguments": REQUEST}),
    ],
)
def test_equivalent_wrapper_requests_preserve_operation_and_leaf_arguments(
    tmp_path, tool_name, arguments
):
    fixture, case, _ = _records(tmp_path)
    before = hash_record(fixture)
    env = TraceEnvironment(fixture, case["public_input"]["tool_schemas"])
    assert env.step(tool_name, arguments)["status"] == "ok"
    assert env.events[0]["tool_name"] == WRAPPER
    assert env.events[0]["arguments"] == REQUEST
    assert env.events[0]["protocol_normalization"]["code"] == "worker_wrapper_request"
    assert env.events[0]["protocol_normalization"]["original_arguments"] == arguments
    assert hash_record(fixture) == before


@pytest.mark.parametrize(
    "tool_name,arguments",
    [
        (WRAPPER, {"tool_name": OPERATION, "arguments": {"status": "inactive"}}),
        (WRAPPER, {"tool_name": "kb_search", "arguments": REQUEST}),
        (WRAPPER, {"tool_name": WRAPPER, "arguments": {"status": "active"}}),
        (
            WRAPPER,
            {
                "tool_name": WRAPPER,
                "arguments": {
                    "tool_name": OPERATION, "arguments": {**LEAF, "extra": "real value"}
                },
            },
        ),
        ("unrelated_tool", LEAF),
    ],
)
def test_wrong_operation_or_leaf_values_remain_invalid(tmp_path, tool_name, arguments):
    fixture, case, _ = _records(tmp_path)
    env = TraceEnvironment(fixture, case["public_input"]["tool_schemas"])
    assert env.step(tool_name, arguments)["status"] == "error"
    assert "protocol_normalization" not in env.events[0]


def test_submission_alias_uses_successfully_replayed_public_observation(tmp_path):
    fixture, case, oracle = _records(tmp_path)
    # Claimed output/status is ignored; scoring independently replays both calls.
    result = {
        "case_id": case["case_id"],
        "role": "worker",
        "input_sha256": case["input_sha256"],
        "environment_sha256": hash_record(fixture),
        "actions": [
            {"tool_name": WRAPPER, "arguments": REQUEST, "status": "error"},
            {"tool_name": "submit", "arguments": {**DELIVERY, "tool_name": OPERATION}},
        ],
    }
    report = score_worker(case, oracle, result, root=tmp_path)
    assert report["task_success"] is True
    assert report["protocol_normalization"][0]["code"] == "worker_submission_tool_alias"
    assert result["actions"][-1]["arguments"]["tool_name"] == OPERATION
    result["actions"][-1]["arguments"]["result"] = {"notes": ["incorrect"]}
    assert score_worker(case, oracle, result, root=tmp_path)["terminal_correct"] is False
    result["actions"][0]["arguments"] = {
        "tool_name": OPERATION, "arguments": {"status": "inactive"}
    }
    report = score_worker(case, oracle, result, root=tmp_path)
    assert report["task_success"] is False
    assert report["asset_adherence"]["rate"] == 0
    assert report["protocol_normalization"] == []


def test_ambiguous_observations_still_fail_after_wrapper_normalization(tmp_path):
    fixture, case, _ = _records(tmp_path)
    other = copy.deepcopy(fixture["observations"][0])
    other.update(id="record:conflict", output={"tool_name": WRAPPER, "content": "different"})
    fixture["observations"].append(other)
    env = TraceEnvironment(fixture, case["public_input"]["tool_schemas"])
    request = {"tool_name": WRAPPER, "arguments": REQUEST}
    assert env.step(WRAPPER, request)["error"] == "ambiguous_recorded_observation"
    env.step("submit", {**DELIVERY, "tool_name": OPERATION})
    assert env.submission["tool_name"] == OPERATION


def test_native_alias_is_not_reinterpreted_as_wrapper_submission(tmp_path):
    fixture, case, _ = _records(tmp_path)
    native = {
        "type": "function",
        "function": {"name": OPERATION, "parameters": {"type": "object"}},
    }
    env = TraceEnvironment(fixture, [*case["public_input"]["tool_schemas"], native])
    env.step(WRAPPER, REQUEST)
    env.step("submit", {**DELIVERY, "tool_name": OPERATION})
    assert env.submission["tool_name"] == OPERATION


def test_normalization_audit_is_revalidated_after_saved_action_replay(tmp_path):
    fixture, case, oracle = _records(tmp_path)
    env = TraceEnvironment(fixture, case["public_input"]["tool_schemas"])
    env.step(WRAPPER, {"tool_name": WRAPPER, "arguments": REQUEST})
    env.step("submit", {**DELIVERY, "tool_name": OPERATION})
    result = {
        "case_id": case["case_id"],
        "role": "worker",
        "input_sha256": case["input_sha256"],
        "environment_sha256": hash_record(fixture),
        "actions": copy.deepcopy(env.events),
    }
    report = score_worker(case, oracle, result, root=tmp_path)
    assert report["task_success"] is True
    assert [item["code"] for item in report["protocol_normalization"]] == [
        "worker_wrapper_request", "worker_submission_tool_alias"
    ]
    result["actions"][0]["protocol_normalization"]["original_arguments"] = {
        "tool_name": "wrong_operation", "arguments": LEAF
    }
    with pytest.raises(ValueError, match="unverified Worker protocol normalization"):
        score_worker(case, oracle, result, root=tmp_path)


def test_already_supported_wrapped_request_keeps_its_original_branch(tmp_path):
    fixture, case, _ = _records(tmp_path)
    nested = {"tool_name": OPERATION, "arguments": REQUEST}
    observed = fixture["observations"][0]
    observed["equivalent_arguments"] = [copy.deepcopy(nested)]
    conflict = copy.deepcopy(observed)
    conflict.update(id="record:conflicting-canonical", output={"content": "different"})
    conflict.pop("equivalent_arguments")
    fixture["observations"].append(conflict)
    env = TraceEnvironment(fixture, case["public_input"]["tool_schemas"])
    assert env.step(WRAPPER, nested)["status"] == "ok"
    assert env.events[0]["arguments"] == nested
    assert "protocol_normalization" not in env.events[0]
    env.step("submit", {**DELIVERY, "tool_name": OPERATION})
    assert env.submission == DELIVERY


def test_fixture_match_requires_all_nested_arguments_but_predicates_remain_subsets(tmp_path):
    fixture, case, _ = _records(tmp_path)
    unfiltered = copy.deepcopy(fixture["observations"][0])
    unfiltered.update(id="record:unfiltered", output={"content": "all notes"})
    unfiltered["arguments"]["arguments"] = {}
    fixture["observations"].append(unfiltered)
    env = TraceEnvironment(fixture, case["public_input"]["tool_schemas"])
    assert env.step(WRAPPER, REQUEST)["observation_id"] == "record:notes"
    assert env.step(WRAPPER, unfiltered["arguments"])["observation_id"] == "record:unfiltered"
    assert arguments_match(REQUEST, {"tool_name": OPERATION, "arguments": {}})


def test_ambiguous_public_records_can_be_selected_explicitly_and_replayed(tmp_path):
    fixture, case, _ = _records(tmp_path)
    other = copy.deepcopy(fixture["observations"][0])
    other.update(id="record:other-state", output={"content": "other public state"})
    fixture["observations"].append(other)
    before = hash_record(fixture)
    env = TraceEnvironment(fixture, case["public_input"]["tool_schemas"])
    error = env.step(WRAPPER, REQUEST)
    assert error["error"] == "ambiguous_recorded_observation"
    assert error["record_ids"] == ["record:notes", "record:other-state"]
    selected = {**REQUEST, "record_id": "record:other-state"}
    output = env.step(WRAPPER, selected)
    assert output["observation_id"] == "record:other-state"
    assert output["output"] == other["output"]
    assert env.events[-1]["arguments"] == selected
    replay = TraceEnvironment(fixture, case["public_input"]["tool_schemas"])
    assert replay.step(env.events[-1]["tool_name"], env.events[-1]["arguments"]) == output
    assert hash_record(fixture) == before


@pytest.mark.parametrize("record_id", ["record:missing", "", 7, None])
def test_invalid_record_selector_does_not_fall_back_to_another_record(tmp_path, record_id):
    fixture, case, _ = _records(tmp_path)
    env = TraceEnvironment(fixture, case["public_input"]["tool_schemas"])
    result = env.step(WRAPPER, {**REQUEST, "record_id": record_id})
    assert result["status"] == "error"
    assert result["error"] in {"unknown_record_id", "invalid_record_id"}


def test_record_selector_cannot_bypass_the_requested_operation_or_arguments(tmp_path):
    fixture, case, _ = _records(tmp_path)
    env = TraceEnvironment(fixture, case["public_input"]["tool_schemas"])
    request = {
        "tool_name": OPERATION,
        "arguments": {"status": "inactive"},
        "record_id": "record:notes",
    }
    assert env.step(WRAPPER, request)["error"] == "record_id_request_mismatch"


def test_wire_record_selector_schema_preserves_native_fields_and_frozen_schema(tmp_path):
    from runtime.trace_environment import replay_tool_schemas

    _, case, _ = _records(tmp_path)
    original = case["public_input"]["tool_schemas"]
    before = hash_record(original)
    wire = replay_tool_schemas(original)
    assert wire[0]["function"]["parameters"]["properties"]["record_id"] == {"type": "string"}
    assert "record_id" not in wire[0]["function"]["parameters"]["required"]
    assert "record_ids" in wire[0]["function"]["description"]
    assert hash_record(original) == before
    native = copy.deepcopy(original)
    native[0]["function"]["parameters"]["properties"]["record_id"] = {"type": "integer"}
    assert replay_tool_schemas(native) == native


def test_native_record_id_argument_is_not_interpreted_as_replay_metadata(tmp_path):
    fixture, case, _ = _records(tmp_path)
    schema = case["public_input"]["tool_schemas"][0]["function"]["parameters"]
    schema["properties"]["record_id"] = {"type": "integer"}
    request = {**REQUEST, "record_id": 7}
    fixture["observations"][0]["arguments"] = request
    env = TraceEnvironment(fixture, case["public_input"]["tool_schemas"])
    assert env.step(WRAPPER, request)["observation_id"] == "record:notes"


def test_record_selector_survives_wrapper_normalization_and_independent_scoring(tmp_path):
    fixture, case, oracle = _records(tmp_path)
    env = TraceEnvironment(fixture, case["public_input"]["tool_schemas"])
    original = {
        "tool_name": WRAPPER,
        "arguments": REQUEST,
        "record_id": "record:notes",
    }
    assert env.step(WRAPPER, original)["observation_id"] == "record:notes"
    assert env.events[0]["arguments"] == {**REQUEST, "record_id": "record:notes"}
    assert env.events[0]["protocol_normalization"]["original_arguments"] == original
    env.step("submit", DELIVERY)
    result = {
        "case_id": case["case_id"],
        "role": "worker",
        "input_sha256": case["input_sha256"],
        "environment_sha256": hash_record(fixture),
        "actions": copy.deepcopy(env.events),
    }
    assert score_worker(case, oracle, result, root=tmp_path)["task_success"] is True


@pytest.mark.parametrize("leaf", [{}, {"status": "active"}])
@pytest.mark.parametrize("depth", [1, 2])
def test_repeated_arguments_envelope_at_operation_leaf_is_recovered(tmp_path, leaf, depth):
    fixture, case, _ = _records(tmp_path)
    canonical = {"tool_name": OPERATION, "arguments": copy.deepcopy(leaf)}
    fixture["observations"][0]["arguments"] = copy.deepcopy(canonical)
    nested = copy.deepcopy(leaf)
    for _ in range(depth):
        nested = {"arguments": nested}
    request = {"tool_name": OPERATION, "arguments": nested}
    env = TraceEnvironment(fixture, case["public_input"]["tool_schemas"])
    assert env.step(WRAPPER, request)["observation_id"] == "record:notes"
    event = env.events[0]
    assert event["arguments"] == canonical
    assert event["protocol_normalization"]["original_arguments"] == request


@pytest.mark.parametrize(
    "inner",
    [
        {"arguments": {"status": "inactive"}},
        {"arguments": {"status": "active"}, "extra": "not metadata"},
        {"arguments": {"status": "active", "extra": "not metadata"}},
        {"arguments": []},
        {"arguments": {"tool_name": "wrong_operation", "arguments": LEAF}},
    ],
)
def test_leaf_arguments_envelope_does_not_drop_values_or_change_operation(tmp_path, inner):
    fixture, case, _ = _records(tmp_path)
    request = {"tool_name": OPERATION, "arguments": inner}
    env = TraceEnvironment(fixture, case["public_input"]["tool_schemas"])
    assert env.step(WRAPPER, request)["status"] == "error"
    assert "protocol_normalization" not in env.events[0]


def test_real_arguments_parameter_is_preserved_when_public_branch_supports_it(tmp_path):
    fixture, case, _ = _records(tmp_path)
    nested = {"tool_name": OPERATION, "arguments": {"arguments": LEAF}}
    native = copy.deepcopy(fixture["observations"][0])
    native.update(id="record:native-arguments", arguments=nested, output={"content": "native"})
    fixture["observations"].append(native)
    env = TraceEnvironment(fixture, case["public_input"]["tool_schemas"])
    assert env.step(WRAPPER, nested)["observation_id"] == "record:native-arguments"
    assert env.events[0]["arguments"] == nested
    assert "protocol_normalization" not in env.events[0]
