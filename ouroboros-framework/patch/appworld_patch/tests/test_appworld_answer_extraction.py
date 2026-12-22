"""Tests for the AppWorld submitted-answer normalization."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

_FW = Path(__file__).resolve().parents[3]
if str(_FW) not in sys.path:
    sys.path.insert(0, str(_FW))

from patch.appworld_patch import answer_extraction as ax  # noqa: E402


def _reply(asks, answer):
    return json.dumps({"asks_for_answer": asks, "answer": answer})


@pytest.mark.parametrize("submitted,raw,expected", [
    ("$1,029.00", _reply(True, "1029"), "1029"),
    ("7 activities are completed.", _reply(True, "7"), "7"),
    ("Zoey James, with 25 followers.", _reply(True, "Zoey James"), "Zoey James"),
    ("Classical — 12 liked songs.", _reply(True, "Classical"), "Classical"),
    ("Total paid: $144.00. Matching: 2023-01-01 $29.00", _reply(True, "144"), "144"),
    ("Top artists: Noah Bennett, Oceanic Odyssey, Eliana Harper.",
     _reply(True, "Noah Bennett, Oceanic Odyssey, Eliana Harper"),
     "Noah Bennett, Oceanic Odyssey, Eliana Harper"),
])
def test_a_value_wrapped_in_prose_is_extracted(submitted, raw, expected):
    changed, answer = ax.parse_extraction(raw, submitted)
    assert changed and answer == expected


def test_an_already_exact_answer_is_not_resubmitted():
    assert ax.parse_extraction(_reply(True, "7"), "7") == (False, "7")


def test_an_action_only_errand_drops_the_submitted_text():
    assert ax.parse_extraction(_reply(False, None), "Playlist updated and verified.") == (True, None)


def test_an_action_only_errand_with_no_answer_is_left_alone():
    assert ax.parse_extraction(_reply(False, None), None) == (False, None)


def test_a_value_not_in_the_submitted_text_is_rejected():
    assert ax.parse_extraction(_reply(True, "1592"), "sent $1,072.00; received $520.00") == (
        False, "sent $1,072.00; received $520.00")


def test_a_list_item_not_in_the_submitted_text_is_rejected():
    raw = _reply(True, "Noah Bennett, Aria Sterling")
    assert ax.parse_extraction(raw, "Noah Bennett, Oceanic Odyssey")[0] is False


@pytest.mark.parametrize("raw", ["not json", json.dumps({"answer": "7"}),
                                 _reply(True, ""), _reply(True, None), _reply(True, True)])
def test_a_malformed_extraction_keeps_the_original(raw):
    assert ax.parse_extraction(raw, "7 done") == (False, "7 done")


def test_the_resubmission_keeps_the_status_and_the_exact_value():
    code = ax.resubmit_code("Zoey James", "success")
    assert 'status="success"' in code
    literal = code.split("_ouro_json.loads(", 1)[1].rsplit(")", 2)[0]
    assert json.loads(json.loads(literal)) == "Zoey James"
    assert json.loads(json.loads(ax.resubmit_code(None, "success").split("loads(", 1)[1].rsplit(")", 2)[0])) is None


class _Client:
    def __init__(self, active):
        self.active = active
        self.codes = []

    def execute(self, url, task_id, code):
        self.codes.append(code)
        if "show_active_task" in code:
            return SimpleNamespace(ok=True, text=json.dumps(self.active))
        return SimpleNamespace(ok=True, text="")


class _LLM:
    def __init__(self, content):
        self.content = content
        self.calls = 0

    async def chat(self, messages, **kwargs):
        self.calls += 1
        return SimpleNamespace(content=self.content)


def _extractor(monkeypatch, tmp_path, active, llm_content):
    monkeypatch.setenv("OURO_APPWORLD_SLOT_DIR", str(tmp_path / "slots"))
    monkeypatch.setenv("OURO_APPWORLD_PORTS", "19301")
    llm = _LLM(llm_content)
    ext = ax.AnswerExtractor(llm_factory=lambda: llm)
    ext._client = _Client(active)
    ext._pool.acquire("t1_1", "r1")
    return ext, llm


def _task():
    return SimpleNamespace(
        query="How many? \n\nYOU ARE ACTING ON BEHALF OF: X",
        context={"item_id": "t1_1", "run_id": "r1"},
    )


def test_the_world_answer_is_rewritten(monkeypatch, tmp_path):
    ext, llm = _extractor(monkeypatch, tmp_path,
                          {"status": "success", "answer": "7 activities"}, _reply(True, "7"))
    out = asyncio.run(ext(_task(), "final text", []))
    assert out == "final text"
    assert llm.calls == 1
    assert "complete_task" in ext._client.codes[-1]


def test_an_uncompleted_task_is_not_completed_by_the_extractor(monkeypatch, tmp_path):
    ext, llm = _extractor(monkeypatch, tmp_path,
                          {"status": None, "answer": None}, _reply(True, "7"))
    asyncio.run(ext(_task(), "x", []))
    assert llm.calls == 0
    assert all("complete_task" not in c for c in ext._client.codes)


def test_no_lease_means_no_call(monkeypatch, tmp_path):
    ext, llm = _extractor(monkeypatch, tmp_path,
                          {"status": "success", "answer": "7 x"}, _reply(True, "7"))
    task = SimpleNamespace(query="q", context={"item_id": "other_1", "run_id": "r1"})
    asyncio.run(ext(task, "x", []))
    assert llm.calls == 0 and ext._client.codes == []


def test_the_instruction_excludes_the_harness_notice():
    assert ax.AnswerExtractor._instruction(_task()) == "How many?"


@pytest.mark.parametrize("instruction,raw,expected", [
    ("How much did I spend?", "$1,029.00", 1029),
    ("What was the cost?", " $ 144.30 ", 144.3),
    ("How many hours did it last?", "4 hours", 4),
    ("How long, in minutes?", "4 hours", "4 hours"),
    ("How much did I spend?", "$0", 0),
    ("How much did I spend?", "$17 or $35", "$17 or $35"),
    ("How much did I spend?", "$1,00", "$1,00"),
    ("How much did I spend?", "$0.1234567890123456789", "$0.1234567890123456789"),
    ("How much did I spend?", 144, 144),
    ("What is the song title?", "$144", "$144"),
    ("What was the cost? Include the dollar symbol.", "$12", "$12"),
    ("Send the money.", None, None),
])
def test_scalar_formats(instruction, raw, expected):
    from patch.appworld_patch.scalar_answers import normalize_scalar

    value = normalize_scalar(instruction, raw)
    assert value == expected
    assert normalize_scalar(instruction, value) == value


@pytest.mark.parametrize("status,submitted,rewritten", [
    ("success", "$833.00", True),
    ("fail", "$833.00", False),
    ("success", "Paid $833 and $50", False),
    (None, "$833.00", False),
    ("success", None, False),
])
def test_numeric_mode_reads_only_the_submitted_value(monkeypatch, tmp_path, status, submitted, rewritten):
    ext, llm = _extractor(monkeypatch, tmp_path, {"status": status, "answer": submitted}, "")
    ext._numeric_only = True
    task = _task()
    task.query = "How much was requested?"
    assert asyncio.run(ext(task, "The answer is $99.", [])) == "The answer is $99."
    assert llm.calls == 0
    writes = [code for code in ext._client.codes if "complete_task" in code]
    assert writes == ([ax.resubmit_code(833, "success")] if rewritten else [])
