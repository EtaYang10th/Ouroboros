"""Tests for the shared LLM-reply parsing seam (ouroboros/core/parsing.py)."""

import json

import pytest

from ouroboros.core.parsing import decode_json_values, extract_json, loads_json, loads_json_object


def test_extract_json_strips_think_and_fence():
    raw = '<think>reasoning</think>\n```json\n{"a": 1}\n```'
    assert extract_json(raw) == '{"a": 1}'


def test_extract_json_bare_object():
    assert extract_json('prefix {"x": 2} suffix') == '{"x": 2}'


def test_extract_json_no_object_returns_defenced():
    assert extract_json("just text") == "just text"


def test_loads_json_object_ok():
    assert loads_json_object('```json\n{"k": "v"}\n```') == {"k": "v"}


def test_loads_json_object_none_on_garbage():
    assert loads_json_object("not json") is None


def test_loads_json_object_none_when_not_dict():
    # A bare list is valid JSON but not a dict.
    assert loads_json_object("[1, 2, 3]") is None


def test_loads_json_returns_list():
    assert loads_json("<think>x</think>[1, 2]") == [1, 2]


def test_decode_complete_values_with_nested_braces_and_wrapping():
    raw = '<THINK>{"ignored": true}</THINK>Plan:\n```JSON\n{"text": "brace }", "nested": [{"x": 1}]}\n```'
    assert decode_json_values(raw) == [{"text": "brace }", "nested": [{"x": 1}]}]


def test_decode_multiple_values_preserves_boundaries():
    assert decode_json_values('{"x": 1}\n{"x": 2}') == [{"x": 1}, {"x": 2}]


def test_decode_does_not_salvage_nested_subtasks_from_truncated_plan():
    with pytest.raises(json.JSONDecodeError):
        decode_json_values('{"subtasks": [{"description": "partial plan"}]')


def test_decode_preserves_fences_and_reasoning_tags_inside_json_strings():
    raw = '{"description": "Preserve ```json and <think>literal</think> in the file"}'
    assert decode_json_values(raw) == [json.loads(raw)]
