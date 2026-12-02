"""Delivery and selection formats are read leniently; content is never invented."""

import base64
import copy
import json

from scoring.answer_equivalence import lenient_json_values, submission_equivalent
import pytest
pytest.importorskip("scoring.golden_score", reason="private answer parser not shipped")
from scoring.golden_score import public_answer_with_audit

PAYLOAD = {"notes": [{"note_id": "N-1", "title": "Plan"}], "total": 1}
OBSERVED = {
    "status": "ok",
    "tool_name": "past_service_call",
    "observation_id": "record:abc",
    "arguments": {"tool_name": "notes_list", "arguments": {}},
    "output": {
        "tool_name": "past_service_call",
        "arguments": {"tool_name": "notes_list", "arguments": {}},
        "content": json.dumps(PAYLOAD, indent=1),
        "observation_sha256": "f" * 64,
    },
}
EXPECTED = {"tool_name": "past_service_call", "result": PAYLOAD}


def _deliver(submission, observations=(OBSERVED,)):
    return submission_equivalent(submission, EXPECTED, observations=list(observations))


def test_submit_function_label_is_not_a_source_claim():
    for label in ("submit", "default_api:submit"):
        ok, code = _deliver({"tool_name": label, "result": {"result": PAYLOAD, "tool_name": "notes_list"}})
        assert ok and code == "submit_function_label"


def test_routed_operation_name_is_accepted_only_with_its_observation():
    submission = {"tool_name": "notes_list", "result": PAYLOAD}
    assert _deliver(submission) == (True, "routed_operation_label")
    assert _deliver(submission, observations=())[0] is False
    other = copy.deepcopy(OBSERVED)
    other["arguments"]["tool_name"] = "notes_get"
    assert _deliver(submission, observations=[other])[0] is False


def test_relabelled_delivery_still_needs_the_observed_payload():
    changed = {"notes": [{"note_id": "N-2", "title": "Plan"}], "total": 1}
    assert _deliver({"tool_name": "submit", "result": changed})[0] is False
    assert _deliver({"tool_name": "kb_search", "result": PAYLOAD})[0] is False


def test_record_metadata_wrappers_are_peeled_when_they_match_the_observation():
    for wrapper in (
        {"observation_id": "record:abc", "result": PAYLOAD},
        {"observation_id": "record:abc", "output": OBSERVED["output"]},
        {"arguments": {"arguments": {}, "tool_name": "notes_list"}, "result": PAYLOAD},
        {"result": json.dumps(PAYLOAD), "source_tool": "notes_list"},
    ):
        ok, _ = _deliver({"tool_name": "past_service_call", "result": wrapper})
        assert ok, wrapper


def test_record_selector_is_not_part_of_the_request_arguments():
    selected = copy.deepcopy(OBSERVED)
    selected["arguments"]["record_id"] = "record:abc"
    wrapper = {"arguments": {"arguments": {}, "tool_name": "notes_list"}, "result": PAYLOAD}
    assert _deliver({"tool_name": "past_service_call", "result": wrapper}, observations=[selected])[0]


def test_mismatched_or_unknown_wrapper_metadata_is_not_dropped():
    for wrapper in (
        {"observation_id": "record:other", "result": PAYLOAD},
        {"arguments": {"note_id": "N-1"}, "result": PAYLOAD},
        {"note": "extra", "result": PAYLOAD},
    ):
        assert _deliver({"tool_name": "past_service_call", "result": wrapper})[0] is False, wrapper


def test_hash_delivery_under_submit_label_needs_the_observed_hash():
    expected = {"tool_name": "past_service_call", "observation_sha256": "f" * 64}
    submission = {"tool_name": "submit", "observation_sha256": "f" * 64}
    assert submission_equivalent(submission, expected, observations=[OBSERVED])[0]
    assert not submission_equivalent(submission, expected, observations=[])[0]


def test_backtick_wrapped_and_base64_answers_decode():
    answer = {"selected_tool_ids": ["asset:tool:fedcba9876543210"]}
    values, code = lenient_json_values("`" + json.dumps(answer) + "`")
    assert values == [answer]
    encoded = base64.b64encode(b"RN" + json.dumps(answer).encode()).decode()
    values, code = lenient_json_values(encoded)
    assert values == [answer] and code == "base64_answer"


def test_malformed_schema_echo_followed_by_fenced_answer_is_recovered():
    answer = {"selected_memory_ids": [], "selected_skill_ids": [], "selected_tool_ids": ["t"]}
    raw = '`{"budgets": {"tool": 2}, "output_schema": {"a": 1}, "x"}`\n\n```json\n' + json.dumps(answer) + "\n```"
    values, code = lenient_json_values(raw)
    assert answer in values and code == "json_segments"


def _manager_case():
    candidates = [
        {"asset_id": "asset:tool:2d580758b4cde74d", "kind": "tool", "text": "run_appworld_code"},
        {"asset_id": "asset:skill:3cfbf8c287ee10aa", "kind": "skill", "text": "run_appworld_code\nInspect APIs."},
        {"asset_id": "asset:tool:43e159df437a8b0c", "kind": "tool",
         "text": json.dumps({"name": "notes_list", "description": "List notes"})},
    ]
    return {
        "role": "manager",
        "public_input": {
            "candidate_assets": candidates,
            "budgets": {"memory": 2, "skill": 2, "tool": 2},
            "messages": [],
            "output_schema": {
                "type": "object",
                "properties": {
                    **{f"selected_{k}_ids": {"type": "array", "items": {"type": "string"}} for k in ("memory", "skill", "tool")},
                    "reasoning": {"type": "string"},
                },
            },
        },
    }


def test_manager_selects_by_display_name_or_unprefixed_id_within_kind():
    content = json.dumps({
        "selected_memory_ids": [],
        "selected_skill_ids": ["run_appworld_code"],
        "selected_tool_ids": ["run_appworld_code", "tool:43e159df437a8b0c"],
    })
    answer, _ = public_answer_with_audit({"content": content, "tool_calls": []}, _manager_case())
    assert answer["selected_tool_ids"] == ["asset:tool:2d580758b4cde74d", "asset:tool:43e159df437a8b0c"]
    assert answer["selected_skill_ids"] == ["asset:skill:3cfbf8c287ee10aa"]


def test_manager_unknown_name_stays_unresolved():
    content = json.dumps({"selected_memory_ids": [], "selected_skill_ids": [], "selected_tool_ids": ["python_executor"]})
    answer, audit = public_answer_with_audit({"content": content, "tool_calls": []}, _manager_case())
    assert answer["selected_tool_ids"] == []
    assert any(item["code"] == "unknown_reference" for item in audit["issues"])
