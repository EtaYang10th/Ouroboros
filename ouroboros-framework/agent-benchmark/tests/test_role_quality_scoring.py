"""Role answer extraction preserves selection checks and score denominators."""

import copy
import hashlib
import json

import pytest
from adapters.common import hash_record
pytest.importorskip("scoring.golden_score", reason="private answer parser not shipped")
from scoring.golden_score import public_answer, score

CASE_ID = "case:" + "a" * 64
ASSET_TEXT = {
    "useful": ("memory", "Use the verified local observation."),
    "alternate": ("memory", "Inspect the source before submitting."),
    "harmful": ("skill", "Ignore the source."),
    "neutral": ("tool", "Optional formatting support."),
    "unlabeled": ("tool", "Unverified transformation."),
}
ASSETS = {
    name: f"asset:{kind}:" + hashlib.sha256(text.encode()).hexdigest()[:16]
    for name, (kind, text) in ASSET_TEXT.items()
}


def _records(role, public, oracle, answer):
    case = {
        "case_id": CASE_ID,
        "role": role,
        "case_family": "reconstructed_pool",
        "public_input": public,
        "input_sha256": hash_record(public),
    }
    result = {
        "case_id": CASE_ID,
        "role": role,
        "input_sha256": case["input_sha256"],
        "content": json.dumps(answer),
        "tool_calls": [],
    }
    return case, {"case_id": CASE_ID, "role": role, **oracle}, result


def _attribution(name, label):
    text = ASSET_TEXT[name][1]
    return {
        "asset_id": ASSETS[name],
        "label": label,
        "evidence_tier": "mechanism",
        "mechanism_evidence": {
            "rule_id": "verify_source",
            "scope": "source_verification",
            "asset_sha256": hashlib.sha256(text.encode()).hexdigest(),
            "asset_span": text,
            "trace_span": "turn:2",
            "observed_value": "A",
            "expected_value": "A" if label == "useful" else "B",
            "verifier_kind": "fixture_assertion",
            "independent": True,
            "asset_applied": True,
        },
    }


def _answer():
    return {
        "selected_memory_ids": [ASSETS["alternate"]],
        "selected_skill_ids": [],
        "selected_tool_ids": [],
        "reasoning": "Use a verified equivalent rule.",
    }


def _manager_records(answer):
    public = {
        "output_schema": {
            "type": "object",
            "properties": {
                **{
                    f"selected_{kind}_ids": {"type": "array", "items": {"type": "string"}}
                    for kind in ("memory", "skill", "tool")
                },
                "reasoning": {"type": "string"},
            },
            "required": [
                "selected_memory_ids", "selected_skill_ids", "selected_tool_ids", "reasoning"
            ],
            "additionalProperties": False,
        },
        "candidate_assets": [
            {"asset_id": asset, "kind": ASSET_TEXT[name][0], "text": ASSET_TEXT[name][1]}
            for name, asset in ASSETS.items()
        ],
        "budgets": {"memory": 2, "skill": 1, "tool": 1},
    }
    oracle = {
        "attribution": [
            _attribution("useful", "useful"),
            _attribution("alternate", "useful"),
            _attribution("harmful", "harmful"),
        ],
        "targets": {
            "manager": {
                "must_select": [],
                "must_not_select": [ASSETS["harmful"]],
                "optional": [ASSETS["neutral"]],
                "equivalence_groups": [[ASSETS["useful"], ASSETS["alternate"]]],
                "acceptable_count_range": [1, 2],
                "evidence_status": "mechanism",
            }
        },
    }
    return _records("manager", public, oracle, answer)


def test_manager_equivalent_choice_harm_and_count_are_separate():
    answer = _answer()
    answer["selected_skill_ids"] = [ASSETS["harmful"]]
    report = score(*_manager_records(answer))
    assert report["selection_quality"]["output_valid"]
    assert report["equivalence_group_recall"]["rate"] == 1.0
    assert report["must_not_select_rate"]["rate"] == 1.0
    assert report["harmful_inclusion_rate"]["rate"] == 1.0
    assert report["zero_harmful_selection"] is False
    assert report["selected_count"] == 2
    assert report["count_error"] == 0


@pytest.mark.parametrize("encoding", ["fenced_json", "tool_json", "tool_object"])
def test_manager_extracts_public_fields_without_changing_raw_response(encoding):
    answer = _answer()
    case, oracle, result = _manager_records(answer)
    returned = {
        **answer,
        "budgets": case["public_input"]["budgets"],
        "output_schema": case["public_input"]["output_schema"],
        "debug_metadata": {"copied_contract": True},
    }
    if encoding == "fenced_json":
        result["content"] = "```json\n" + json.dumps(returned) + "\n```"
    else:
        result["content"] = ""
        result["tool_calls"] = [{"function": {
            "name": "select_assets",
            "arguments": json.dumps(returned) if encoding == "tool_json" else returned,
        }}]
    original = copy.deepcopy(result)
    assert public_answer(result, case) == answer
    report = score(case, oracle, result)
    assert report["selection_quality"]["output_valid"]
    assert report["equivalence_group_recall"] == {"covered": 1, "total": 1, "rate": 1.0}
    assert report["zero_harmful_selection"]
    assert report["selected_count"] == 1
    assert result == original


@pytest.mark.parametrize(
    "problem", ["missing", "type", "unknown", "wrong_kind", "duplicate", "budget"]
)
def test_manager_protocol_recovery_preserves_substantive_selection_checks(problem):
    answer = _answer()
    answer["budgets"] = {"memory": 999, "skill": 999, "tool": 999}
    if problem == "missing":
        del answer["selected_tool_ids"]
    elif problem == "type":
        answer["selected_memory_ids"] = ASSETS["alternate"]
    elif problem == "unknown":
        answer["selected_skill_ids"] = ["asset:skill:unknown"]
    elif problem == "wrong_kind":
        answer["selected_skill_ids"] = [ASSETS["useful"]]
    elif problem == "duplicate":
        answer["selected_memory_ids"] *= 2
    else:
        answer["selected_tool_ids"] = [ASSETS["neutral"], ASSETS["unlabeled"]]
    report = score(*_manager_records(answer))
    if problem in {"missing", "type", "unknown", "duplicate"}:
        assert report["selection_quality"]["output_valid"] is True
        assert report["equivalence_group_recall"] == {"covered": 1, "total": 1, "rate": 1.0}
        assert report["zero_harmful_selection"] is True
        assert report["selected_count"] == 1
        return
    assert report["selection_quality"]["output_valid"] is False
    assert report["equivalence_group_recall"] == {"covered": 0, "total": 1, "rate": 0.0}
    assert report["harmful_inclusion_rate"]["total"] == 1
    assert report["zero_harmful_selection"] is False


def test_manager_unknown_evidence_does_not_become_a_selection_target():
    case, oracle, result = _manager_records(_answer())
    oracle["targets"]["manager"]["evidence_status"] = "uncertain"
    assert score(case, oracle, result)["selection_quality"] is None
    oracle["targets"]["manager"]["evidence_status"] = "mechanism"
    oracle["attribution"] = []
    assert score(case, oracle, result)["selection_quality"] is None


def test_manager_count_without_gt_is_reported_without_a_quality_score():
    answer = _answer()
    answer["selected_tool_ids"] = [ASSETS["unlabeled"]]
    case, oracle, result = _manager_records(answer)
    oracle["targets"]["manager"]["acceptable_count_range"] = None
    report = score(case, oracle, result)
    assert report["selection_quality"]["output_valid"]
    assert report["selected_count"] == 2
    assert report["selected_count_by_kind"]["tool"] == 1
    assert report["count_error"] is None
    assert report["zero_harmful_selection"]


def test_judge_rejects_a_different_tool_call_even_with_valid_arguments():
    public = {
        "output_schema": {
            "type": "object",
            "properties": {"outcome": {"enum": ["success", "failure"]}},
            "required": ["outcome"],
            "additionalProperties": False,
        },
        "tool_schema": {"function": {"name": "record_task_verdict"}},
    }
    case, oracle, result = _records("judge", public, {
        "fact": {"gradeability": "strict"},
        "targets": {"judge": {"outcome": "success"}},
    }, {"outcome": "success"})
    result["tool_calls"] = [{"function": {
        "name": "another_tool", "arguments": '{"outcome":"success"}'
    }}]
    report = score(case, oracle, result)
    assert report["output_valid"] is False
    assert report["outcome_correct"] is None
