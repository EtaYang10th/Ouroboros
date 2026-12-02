"""Planning format recovery and the persisted record of failed attempts."""

import json
from unittest.mock import AsyncMock, patch

import pytest

from ouroboros.core.schemas import LLMResponse, Task
from ouroboros.runtime.worker import Planner


@pytest.mark.parametrize("raw, descriptions, is_final", [
    ('Plan:\n```JSON\n{"is_final": "false", "subtasks": [{"description": "inspect evidence"}]}\n```',
     ["inspect evidence"], False),
    ('{"description": "inspect evidence"}', ["inspect evidence"], False),
    ('{"description": "inspect evidence"}\n{"description": "compare sources"}',
     ["inspect evidence", "compare sources"], False),
])
def test_supported_structured_variations(raw, descriptions, is_final):
    planner = Planner(llm_client=AsyncMock())
    with patch("ouroboros.runtime.worker._patch.verdict_detector", return_value=None):
        subtasks, _, _, final = planner._parse_subtasks(raw)
    assert [subtask.description for subtask in subtasks] == descriptions
    assert final is is_final
    assert planner.last_parse_error == ""


@pytest.mark.parametrize("raw", [
    '{"subtasks": [{"description": null}]}',
    '{"subtasks": [{"description": ""}]}',
    '{"subtasks": [{"description": {}}]}',
    '{"subtasks": [{"description": []}]}',
    '{"subtasks": [{"description": "valid"}, null]}',
    '{"is_final": "maybe", "subtasks": [{"description": "inspect evidence"}]}',
    '{"subtasks": [{"description": "partial"}]',
    '{"subtasks": [{"description": "first"}]} {"subtasks": [{"description": "second"}]}',
])
def test_invalid_plan_requests_correction_instead_of_partial_acceptance(raw):
    planner = Planner(llm_client=AsyncMock())
    assert planner._parse_subtasks(raw) == ([], [], {}, False)
    assert planner.last_parse_error


@pytest.mark.asyncio
async def test_correction_preserves_raw_failure_and_recovers():
    malformed = '{"subtasks": [{"description": "truncated"}]'
    corrected = json.dumps({"is_final": True, "subtasks": [{"description": "deliver answer"}]})
    llm = AsyncMock()
    llm.chat.side_effect = [LLMResponse(content=malformed), LLMResponse(content=corrected)]
    planner = Planner(llm_client=llm)
    subtasks, final = await planner.plan_next(Task(query="solve"))
    assert [subtask.description for subtask in subtasks] == ["deliver answer"]
    assert final is True
    assert llm.chat.await_count == 2
    correction_messages = llm.chat.call_args_list[1].kwargs["messages"]
    assert correction_messages[-2]["content"] == malformed
    assert "could not be parsed" in correction_messages[-1]["content"]
    assert planner.last_plan_record["status"] == "parsed"
    assert planner.last_plan_record["attempts"][0]["raw_response"] == malformed
    assert planner.last_plan_record["attempts"][0]["parse_error"]
    assert planner.last_plan_record["attempts"][1]["parse_error"] == ""


@pytest.mark.asyncio
async def test_correction_is_bounded_and_fallback_is_explicit(caplog):
    llm = AsyncMock()
    llm.chat.return_value = LLMResponse(content="not a plan")
    planner = Planner(llm_client=llm)
    task = Task(query="solve")
    subtasks, final = await planner.plan_next(task, remaining_depth=1)
    assert [subtask.description for subtask in subtasks] == [task.query]
    assert final is True
    assert llm.chat.await_count == 2
    assert planner.last_plan_record["status"] == "fallback"
    assert len(planner.last_plan_record["attempts"]) == 2
    assert task.id in caplog.text
    assert "fallback after correction failed" in caplog.text


@pytest.mark.parametrize("finish_reason", ["length", "content_filter"])
@pytest.mark.asyncio
async def test_incomplete_provider_output_gets_correction_even_with_valid_json(finish_reason):
    valid_prefix = '{"is_final": true, "subtasks": [{"description": "partial answer"}]}'
    corrected = '{"is_final": true, "subtasks": [{"description": "complete answer"}]}'
    llm = AsyncMock()
    llm.chat.side_effect = [
        LLMResponse(content=valid_prefix, finish_reason=finish_reason),
        LLMResponse(content=corrected, finish_reason="stop"),
    ]
    planner = Planner(llm_client=llm)
    subtasks, _ = await planner.plan_next(Task(query="solve"))
    assert subtasks[0].description == "complete answer"
    assert finish_reason in planner.last_plan_record["attempts"][0]["parse_error"]


@pytest.mark.asyncio
async def test_failed_correction_request_preserves_first_response_and_falls_back():
    malformed = '{"subtasks": [{"description": "truncated"}]'
    llm = AsyncMock()
    llm.chat.side_effect = [LLMResponse(content=malformed), RuntimeError("synthetic request failure")]
    planner = Planner(llm_client=llm)
    task = Task(query="solve")
    subtasks, _ = await planner.plan_next(task)
    assert [subtask.description for subtask in subtasks] == [task.query]
    assert planner.last_plan_record["status"] == "fallback"
    assert planner.last_plan_record["attempts"][0]["raw_response"] == malformed
    assert "synthetic request failure" in planner.last_plan_record["attempts"][1]["request_error"]
