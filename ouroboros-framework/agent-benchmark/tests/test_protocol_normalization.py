"""Role decisions survive format differences without invented semantic answers."""

import copy
import json

import pytest
from adapters.common import hash_record
from runtime.run_role_benchmark import role_messages
pytest.importorskip("scoring.golden_score", reason="private answer parser not shipped")
from scoring.golden_score import (
    protocol_answer_valid,
    public_answer,
    public_answer_with_audit,
    score,
)

MEMORY = "asset:memory:abcdef0123456789"
SKILL = "asset:skill:1234567890abcdef"
TOOL = "asset:tool:fedcba9876543210"


def _case(role):
    properties = (
        {
            **{
                f"selected_{kind}_ids": {"type": "array", "items": {"type": "string"}}
                for kind in ("memory", "skill", "tool")
            },
            "reasoning": {"type": "string"},
        }
        if role == "manager"
        else {
            "subtask_outcome": {"enum": ["success", "failure", "uncertain"]},
            "diagnosis": {"type": "string"},
            "diagnosis_claims": {
                "type": "object",
                "properties": {"outcome": {"enum": ["success", "failure", "uncertain"]}},
                "required": ["outcome"],
            },
            **{f"{label}_assets": {"type": "array"} for label in ("useful", "harmful", "neutral")},
            "constraints": {"type": "array"},
            "confidence": {"type": "number"},
        }
    )
    return {
        "role": role,
        "public_input": {
            "output_schema": {
                "type": "object",
                "properties": properties,
                "required": list(properties),
                "additionalProperties": False,
            },
            "candidate_assets": [
                {"asset_id": asset, "kind": kind, "asset_ref": f"{kind}:0"}
                for asset, kind in ((MEMORY, "memory"), (SKILL, "skill"), (TOOL, "tool"))
            ],
            "visible_asset_ids": [MEMORY, SKILL, TOOL],
            "visible_constraint_ids": ["deliver_result"],
            "budgets": {"memory": 1, "skill": 1, "tool": 1},
            "messages": [],
        },
    }


def _result(answer):
    return {"content": json.dumps(answer), "tool_calls": []}


def _manager_answer():
    return {
        "selected_memory_ids": [MEMORY],
        "selected_skill_ids": [],
        "selected_tool_ids": [TOOL],
        "reasoning": "The source rule applies.",
    }


@pytest.mark.parametrize(
    "wrapper", ["direct", "singleton", "nested", "fenced", "tool", "tool_singleton"]
)
def test_format_equivalent_manager_answers_preserve_decisions_and_raw_result(wrapper):
    expected = _manager_answer()
    result = _result(expected)
    if wrapper == "singleton":
        result = _result([expected])
    elif wrapper == "nested":
        result = _result({"result": {"answer": [expected]}})
    elif wrapper == "fenced":
        result["content"] = "Response:\n```json\n" + result["content"] + "\n```"
    elif wrapper in {"tool", "tool_singleton"}:
        result = {
            "content": "",
            "tool_calls": [
                {
                    "function": {
                        "name": "select_assets",
                        "arguments": expected if wrapper == "tool" else json.dumps([expected]),
                    }
                }
            ],
        }
    original = copy.deepcopy(result)
    answer, audit = public_answer_with_audit(result, _case("manager"))
    assert answer == expected
    assert protocol_answer_valid(answer, _case("manager"), audit)
    assert result == original


def test_manager_singletons_aliases_public_refs_and_unknown_ids_are_audited():
    result = _result(
        {
            "selected_memories": "memory:0",
            "selected_tools": ["fedcba", "unknown"],
            "output_schema": _case("manager")["public_input"]["output_schema"],
        }
    )
    answer, audit = public_answer_with_audit(result, _case("manager"))
    assert answer["selected_memory_ids"] == [MEMORY]
    assert answer["selected_tool_ids"] == [TOOL]
    assert answer["selected_skill_ids"] == []
    assert "selected_skill_ids" in audit["defaulted_fields"]
    assert any(item["code"] == "unknown_reference" for item in audit["issues"])
    assert protocol_answer_valid(answer, _case("manager"), audit)


def test_contract_echo_is_not_an_empty_manager_selection():
    case = _case("manager")
    result = _result(
        {
            "budgets": case["public_input"]["budgets"],
            "output_schema": case["public_input"]["output_schema"],
        }
    )
    answer, audit = public_answer_with_audit(result, case)
    assert answer is None
    assert audit["status"] == "unrecoverable"
    assert not protocol_answer_valid(answer, case, audit)


def test_two_different_answers_are_not_selected_by_the_parser():
    first = _manager_answer()
    second = {**first, "selected_memory_ids": []}
    answer, audit = public_answer_with_audit(_result([first, second]), _case("manager"))
    assert answer is None
    assert audit["issues"] == [{"code": "ambiguous_answer"}]


def test_judge_outcome_recovered_from_unique_explicit_list_claim():
    case = _case("judge")
    answer, audit = public_answer_with_audit(
        _result(
            {
                "diagnosis_claims": [{"outcome": "failure"}, {"outcome": "failure"}],
                "useful_assets": [{"asset_id": TOOL, "evidence": "turn:0"}],
            }
        ),
        case,
    )
    assert answer["subtask_outcome"] == "failure"
    assert answer["diagnosis_claims"] == {"outcome": "failure"}
    assert "subtask_outcome" in audit["available_fields"]
    assert "confidence" in audit["defaulted_fields"]
    assert protocol_answer_valid(answer, case, audit)


def test_judge_conflicting_claims_keep_main_outcome_and_other_asset_decisions():
    case = _case("judge")
    answer, audit = public_answer_with_audit(
        _result(
            {
                "subtask_outcome": "uncertain",
                "diagnosis_claims": [{"outcome": "success"}, {"outcome": "uncertain"}],
                "useful_assets": [
                    {"asset_id": TOOL, "evidence": "turn:0"},
                    {"asset_id": MEMORY, "evidence": "rule A"},
                ],
                "harmful_assets": [{"asset_id": MEMORY, "evidence": "rule B"}],
            }
        ),
        case,
    )
    assert answer["subtask_outcome"] == "uncertain"
    assert answer["diagnosis_claims"] == {}
    assert "diagnosis_claims" in audit["unresolved_fields"]
    assert answer["useful_assets"] == [{"asset_id": TOOL, "evidence": "turn:0"}]
    assert answer["harmful_assets"] == []
    assert any(item["code"] == "conflicting_asset_labels" for item in audit["issues"])
    assert protocol_answer_valid(answer, case, audit)


def test_missing_judge_outcome_is_not_invented_from_prose_or_conflicting_claims():
    case = _case("judge")
    answer, audit = public_answer_with_audit(
        _result(
            {
                "diagnosis": "outcome: success. The worker appears to have completed it.",
                "diagnosis_claims": [{"outcome": "success"}, {"outcome": "failure"}],
                "useful_assets": [],
            }
        ),
        case,
    )
    assert "subtask_outcome" not in answer
    assert "subtask_outcome" not in audit["available_fields"]
    assert protocol_answer_valid(answer, case, audit)


def test_ambiguous_public_id_prefix_does_not_choose_a_candidate():
    case = _case("manager")
    other = "asset:memory:abcdef0999999999"
    case["public_input"]["candidate_assets"].append({"asset_id": other, "kind": "memory"})
    answer, audit = public_answer_with_audit(_result({"selected_memory_ids": ["abcdef0"]}), case)
    assert answer["selected_memory_ids"] == []
    assert any(item["code"] == "ambiguous_reference" for item in audit["issues"])


def test_wrong_kind_and_over_budget_decisions_are_preserved_for_role_scoring():
    case = _case("manager")
    answer = public_answer(_result({"selected_memory_ids": [MEMORY, SKILL]}), case)
    assert answer["selected_memory_ids"] == [MEMORY, SKILL]


def test_missing_diagnostic_claims_do_not_create_consistency_evidence():
    answer, audit = public_answer_with_audit(_result({"outcome": "success"}), _case("judge"))
    assert answer["subtask_outcome"] == "success"
    assert answer["diagnosis_claims"] == {}
    assert "diagnosis_claims" in audit["defaulted_fields"]
    assert "diagnosis_claims" not in audit["available_fields"]


def test_judge_unknown_constraint_does_not_discard_valid_outcome_or_constraint():
    answer, audit = public_answer_with_audit(
        _result(
            {
                "subtask_outcome": "success",
                "constraints": [
                    {"constraint_id": "deliver_result", "satisfied": True, "evidence": "turn:1"},
                    {"constraint_id": "not_in_public_input", "satisfied": False, "evidence": ""},
                ],
            }
        ),
        _case("judge"),
    )
    assert answer["subtask_outcome"] == "success"
    assert answer["constraints"] == [
        {"constraint_id": "deliver_result", "satisfied": True, "evidence": "turn:1"}
    ]
    assert any(item["code"] == "unknown_reference" for item in audit["issues"])


def test_native_judge_verdict_uses_only_a_public_reference_mapping():
    case = _case("judge")
    answer, audit = public_answer_with_audit(
        _result(
            {
                "subtask_outcome": "success",
                "asset_verdicts": {
                    "asset_ref": "tool:0",
                    "contribution": "useful",
                    "evidence": "turn:0",
                },
            }
        ),
        case,
    )
    assert answer["useful_assets"] == [{"asset_id": TOOL, "evidence": "turn:0"}]
    assert "useful_assets" in audit["available_fields"]
    assert "harmful_assets" in audit["available_fields"]
    assert "neutral_assets" in audit["available_fields"]


def test_explicit_empty_native_judge_verdicts_are_complete_empty_classification():
    answer, audit = public_answer_with_audit(_result({"asset_verdicts": []}), _case("judge"))
    assert answer["useful_assets"] == answer["harmful_assets"] == answer["neutral_assets"] == []
    assert all(
        f"{label}_assets" in audit["available_fields"] for label in ("useful", "harmful", "neutral")
    )
    assert protocol_answer_valid(answer, _case("judge"), audit)


def test_public_native_verdict_schema_normalizes_to_complete_canonical_categories():
    case = _case("judge")
    schema = case["public_input"]["output_schema"]
    for label in ("useful", "harmful", "neutral"):
        del schema["properties"][f"{label}_assets"]
    schema["properties"]["asset_verdicts"] = {"type": "array"}
    answer, audit = public_answer_with_audit(
        _result(
            {
                "asset_verdicts": [
                    {"asset_ref": "tool:0", "contribution": "useful", "evidence": "turn:0"},
                ]
            }
        ),
        case,
    )
    assert answer["useful_assets"] == [{"asset_id": TOOL, "evidence": "turn:0"}]
    assert answer["harmful_assets"] == answer["neutral_assets"] == []
    assert "asset_verdicts" not in answer
    assert all(
        f"{label}_assets" in audit["available_fields"] for label in ("useful", "harmful", "neutral")
    )


def test_scoring_auxiliary_conflict_does_not_zero_an_explicit_correct_outcome():
    case = _case("judge")
    case.update(
        {
            "case_id": "protocol-fixture",
            "case_family": "long_asset_search",
            "input_sha256": hash_record(case["public_input"]),
        }
    )
    result = _result(
        {
            "subtask_outcome": "success",
            "diagnosis_claims": [{"outcome": "success"}, {"outcome": "failure"}],
        }
    )
    result.update(
        {
            "case_id": case["case_id"],
            "role": "judge",
            "input_sha256": case["input_sha256"],
            "messages_sha256": hash_record(role_messages(case)),
        }
    )
    oracle = {
        "case_id": case["case_id"],
        "role": "judge",
        "fact": {"gradeability": "strict"},
        "targets": {"judge": {"outcome": "success", "diagnosis_gradeable": True}},
    }
    report = score(case, oracle, result)
    assert report["output_valid"]
    assert report["outcome_correct"] is True
    assert report["verdict_diagnosis_consistency"] is None
    assert report["outcome_brier"] is None
