"""Offline checks for the Dynamic Cheatsheet curator."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from build_sheet import process_dynamic_cheatsheet


def test_updates_full_sheet_with_upstream_budget_and_no_scores():
    record = {
        "item_id": "example_1",
        "query": "Find the total",
        "trajectory": [{"step_type": "tool", "tool_result": {"output": "Read every page"}}],
        "verifier_score": {"private": "hidden-verifier"},
        "official_score": {"private": "hidden-score"},
    }
    state = {"cheatsheet": "Check dates"}
    usage = {}
    reply = SimpleNamespace(content="Check dates and pages", prompt_tokens=7, completion_tokens=4)
    llm = SimpleNamespace(chat=AsyncMock(return_value=reply))
    asyncio.run(process_dynamic_cheatsheet(record, state, llm, usage))
    llm.chat.assert_awaited_once()
    kwargs = llm.chat.call_args.kwargs
    assert kwargs["max_tokens"] == 4096
    prompt = " ".join(message["content"] for message in kwargs["messages"])
    assert "Check dates" in prompt and "Read every page" in prompt
    assert "hidden-verifier" not in prompt and "hidden-score" not in prompt
    assert state["cheatsheet"] == reply.content
    assert usage["calls"] == 1 and usage["accounted_tokens"] == 11


def test_empty_response_preserves_prior_sheet():
    llm = SimpleNamespace(chat=AsyncMock(return_value=SimpleNamespace(content=" ")))
    state = {"cheatsheet": "Keep this"}
    with pytest.raises(ValueError, match="empty text"):
        asyncio.run(process_dynamic_cheatsheet({"item_id": "example_1"}, state, llm, {}))
    assert state["cheatsheet"] == "Keep this"
