"""Scores reflect decisions, not output syntax."""

import json

from runtime.trace_environment import arguments_match
from scoring.answer_equivalence import (
    free_text_outcome,
    lenient_json_values,
    submission_equivalent,
    values_equivalent,
)
import pytest
pytest.importorskip("scoring.golden_score", reason="private answer parser not shipped")
from scoring.golden_score import public_answer_with_audit

MANAGER_CASE = {
    "role": "manager",
    "public_input": {
        "candidate_assets": [
            {"asset_id": "asset:memory:aaaaaaaaaaaaaaaa", "kind": "memory", "text": "m"},
            {"asset_id": "asset:tool:bbbbbbbbbbbbbbbb", "kind": "tool", "text": "t"},
        ],
        "budgets": {"memory": 2, "skill": 2, "tool": 2},
        "messages": [],
        "output_schema": {
            "type": "object",
            "properties": {
                "selected_memory_ids": {"type": "array", "items": {"type": "string"}},
                "selected_skill_ids": {"type": "array", "items": {"type": "string"}},
                "selected_tool_ids": {"type": "array", "items": {"type": "string"}},
                "reasoning": {"type": "string"},
            },
        },
    },
}
JUDGE_CASE = {
    "role": "judge",
    "public_input": {
        "visible_asset_ids": [],
        "messages": [],
        "output_schema": {
            "type": "object",
            "properties": {
                "subtask_outcome": {"type": "string", "enum": ["success", "failure", "uncertain"]},
                "diagnosis": {"type": "string"},
                "confidence": {"type": "number"},
            },
        },
    },
}


def test_truncated_and_python_literal_answers_decode():
    values, code = lenient_json_values('{"selected_tool_ids": ["a", "b"], "reasoning": "cut')
    assert values == [{"selected_tool_ids": ["a", "b"], "reasoning": "cut"}]
    assert code == "truncated_answer_repair"
    values, code = lenient_json_values("{'subtask_outcome': 'failure', 'confidence': 0.7}")
    assert values == [{"subtask_outcome": "failure", "confidence": 0.7}]
    assert code == "python_literal_answer"


def test_answer_nested_under_output_schema_is_recovered():
    content = json.dumps(
        {"output_schema": {"selected_memory_ids": ["asset:memory:aaaaaaaaaaaaaaaa"], "selected_tool_ids": []}}
    )
    answer, audit = public_answer_with_audit({"content": content}, MANAGER_CASE)
    assert answer["selected_memory_ids"] == ["asset:memory:aaaaaaaaaaaaaaaa"]
    assert audit["status"] == "normalized"


def test_echoed_schema_and_answer_template_are_not_decisions():
    schema_echo = json.dumps({"output_schema": JUDGE_CASE["public_input"]["output_schema"]})
    answer, audit = public_answer_with_audit({"content": schema_echo}, JUDGE_CASE)
    assert answer is None and audit["status"] == "unrecoverable"
    template = json.dumps({"subtask_outcome": "<choose from: success, failure, uncertain>", "diagnosis": ""})
    answer, audit = public_answer_with_audit({"content": template}, JUDGE_CASE)
    assert answer is None


def test_outcome_stated_in_prose_is_recovered_only_when_unambiguous():
    enum = ["success", "failure", "uncertain"]
    fields = ("subtask_outcome", "outcome")
    assert free_text_outcome("After review, subtask_outcome: **failure**.", enum, fields) == "failure"
    assert free_text_outcome("outcome: success ... outcome: failure", enum, fields) is None
    assert free_text_outcome("The run looks fine.", enum, fields) is None
    answer, _ = public_answer_with_audit({"content": "Outcome: failure"}, JUDGE_CASE)
    assert answer["subtask_outcome"] == "failure"


def test_code_arguments_ignore_trailing_whitespace_only():
    assert arguments_match({"code": "print(1)"}, {"code": "print(1)\n"})
    assert arguments_match({"script": "ls\r\ncat a  \n"}, {"script": "ls\ncat a"})
    assert not arguments_match({"code": "print(2)"}, {"code": "print(1)\n"})
    assert not arguments_match({"code": "  print(1)"}, {"code": "print(1)"})


def test_values_equivalent_accepts_form_but_not_content_changes():
    assert values_equivalent({"results": [{"a": 1}]}, {"a": 1})
    assert values_equivalent("1/4", 0.25)
    assert values_equivalent("25%", 0.25)
    assert values_equivalent({"x": "a  b"}, {"x": "a b"})
    assert not values_equivalent({"a": 1, "b": 2}, {"a": 1})
    assert not values_equivalent([1, 2], [2, 1])
    assert not values_equivalent(0.25, 0.3)


def test_submission_wrapped_in_observation_envelope_is_delivered():
    expected = {"tool_name": "lookup", "result": {"results": [{"label": "rye", "id": None}]}}
    envelope = {
        "tool_name": "lookup",
        "result": {"arguments": {}, "content": "{'results': [{'label': 'rye', 'id': None}]}", "observation_sha256": "x"},
    }
    assert submission_equivalent(envelope, expected) == (True, "observation_envelope")
    unwrapped = {"tool_name": "lookup", "result": {"label": "rye", "id": None}}
    assert submission_equivalent(unwrapped, expected) == (True, "equivalent_value")
    wrong = {"tool_name": "lookup", "result": {"label": "rye whiskey", "id": None}}
    assert submission_equivalent(wrong, expected) == (False, None)
    other_tool = {"tool_name": "search", "result": expected["result"]}
    assert submission_equivalent(other_tool, expected)[0] is False


def test_hash_delivery_requires_the_exact_recorded_hash():
    digest = "a" * 64
    expected = {"tool_name": "run", "observation_sha256": digest}
    assert submission_equivalent({"tool_name": "run", "observation_sha256": digest}, expected)[0]
    assert submission_equivalent(
        {"tool_name": "run", "observation_sha256": "a" * 16}, expected
    ) == (False, None)


class _Response:
    def __init__(self, content="", tool_calls=None, finish_reason="stop"):
        self.content, self.tool_calls, self.finish_reason = content, tool_calls or [], finish_reason
        self.model, self.prompt_tokens, self.completion_tokens, self.reasoning_tokens = "m", 1, 1, 0


class _Client:
    def __init__(self, responses):
        self.responses, self.calls = list(responses), []

    async def chat(self, messages, **kwargs):
        self.calls.append({"messages": messages, **kwargs})
        return self.responses.pop(0)


def _judge_case():
    from adapters.common import hash_record

    public = {**JUDGE_CASE["public_input"], "messages": [{"role": "user", "content": "Judge."}],
              "visible_constraint_ids": [], "gt_visible": False, "temperature": 0}
    return {"case_id": "case:x", "role": "judge", "prompt_version": "native-task-trace-v1",
            "public_input": public, "input_sha256": hash_record(public)}


def test_tool_answer_mode_forces_the_answer_function():
    import asyncio

    from runtime.run_role_benchmark import ANSWER_FUNCTION, run_case

    client = _Client([_Response(tool_calls=[{"function": {"name": ANSWER_FUNCTION, "arguments": '{"subtask_outcome":"failure"}'}}])])
    result = asyncio.run(run_case(_judge_case(), client=client, answer_mode="tool"))
    call = client.calls[0]
    assert call["tools"][0]["function"]["name"] == ANSWER_FUNCTION
    assert call["tool_choice"]["function"]["name"] == ANSWER_FUNCTION
    assert result["answer_mode"] == "tool"
    answer, _ = public_answer_with_audit(result, _judge_case())
    assert answer["subtask_outcome"] == "failure"


def test_empty_answer_is_retried_once_without_thinking():
    import asyncio

    from runtime.run_role_benchmark import ANSWER_RETRY_PROMPT, run_case

    client = _Client([_Response(finish_reason="length"), _Response('{"subtask_outcome": "success"}')])
    result = asyncio.run(run_case(_judge_case(), client=client, answer_retry=True,
                                  retry_kwargs={"enable_thinking": False}))
    assert len(client.calls) == 2
    assert client.calls[1]["messages"][-1]["content"] == ANSWER_RETRY_PROMPT
    assert client.calls[1]["enable_thinking"] is False
    assert result["answer_retry"]["first_finish_reason"] == "length"
    assert json.loads(result["content"])["subtask_outcome"] == "success"
    client = _Client([_Response('{"subtask_outcome": "success"}')])
    asyncio.run(run_case(_judge_case(), client=client, answer_retry=True))
    assert len(client.calls) == 1


def test_qwen_profiles_default_to_tool_answers_and_others_keep_cache_identity():
    from runtime.run_trace_benchmark import DEFAULT_ANSWER_POLICY, answer_policy

    assert answer_policy("qwen3.5-9b", None)["answer_mode"] == "tool"
    assert answer_policy("gemini-3.7-flash", None) == DEFAULT_ANSWER_POLICY
    assert answer_policy("qwen3.5-9b", "content")["answer_mode"] == "content"


def test_qwen35_sends_model_card_presence_penalty():
    import asyncio

    from runtime.run_role_benchmark import run_case
    from runtime.run_trace_benchmark import SAMPLING

    assert SAMPLING["qwen3.5-9b"] == {"presence_penalty": 1.5}
    assert "qwen3.8-27b" not in SAMPLING
    client = _Client([_Response('{"subtask_outcome": "success"}')])
    asyncio.run(run_case(_judge_case(), client=client, sampling=SAMPLING["qwen3.5-9b"]))
    assert client.calls[0]["presence_penalty"] == 1.5
