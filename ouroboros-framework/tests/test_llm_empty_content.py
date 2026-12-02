"""An empty message content must not kill a task.

The Azure gateway rejects any message whose ``content`` is ``""`` or ``None``
with ``400 ... code -4003``. Its own error text states the rule:
"每个content中，至少要包含非空文本、图片、视频、语音中的一项" — every content must
carry at least one of non-empty text, image, video, audio. Verified against the
live endpoint: ``""`` and ``None`` are rejected, ``" "`` and ``"."`` accepted.

That shape is produced by the executor on every ordinary turn: a model reply
carrying ONLY tool calls has ``content == ""``, and the executor appends it
verbatim (``response.content or ""``), so the NEXT request contains an empty
assistant message and is refused. The task then dies mid-flight with its
container work already paid for — 2 of 12 items in the near-miss rerun and 1 of
87 in the August sweep.

A retry cannot fix it (the request is deterministically invalid) and
``_is_retriable_error`` rightly refuses to retry a 400, so the repair belongs
where params are built, on the one path every call goes through.
"""

from __future__ import annotations

from ouroboros.core.llm import LLMClient


def _sanitize(messages):
    return LLMClient._sanitize_messages(messages)


def test_empty_and_none_content_are_filled():
    out = _sanitize([
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": ""},
        {"role": "assistant", "content": None},
    ])
    assert out[0]["content"] == "hi", "real text must be untouched"
    assert out[1]["content"].strip() == "", "filler must not add readable text"
    assert out[1]["content"] != ""
    assert out[2]["content"] != ""
    assert out[2]["content"] is not None


def test_the_executor_shape_that_actually_failed():
    """A tool-call-only assistant turn is the real-world trigger."""
    msgs = [
        {"role": "user", "content": "List /root."},
        # exactly what worker.py appends: `response.content or ""` plus tool_calls
        {"role": "assistant", "content": "", "tool_calls": [{
            "id": "c1", "type": "function",
            "function": {"name": "run_task_bash", "arguments": '{"script":"ls"}'},
        }]},
        {"role": "tool", "tool_call_id": "c1", "content": "file.txt"},
    ]
    out = _sanitize(msgs)
    assert out[1]["content"] != "", "the empty assistant content must be filled"
    assert out[1]["tool_calls"] == msgs[1]["tool_calls"], (
        "tool_calls must survive verbatim — they are the turn's real payload"
    )
    assert out[2]["content"] == "file.txt"


def test_non_empty_content_is_never_rewritten():
    msgs = [
        {"role": "system", "content": "You are careful."},
        {"role": "assistant", "content": "   "},   # whitespace already passes
        {"role": "user", "content": "0"},          # falsy but NOT empty
    ]
    assert _sanitize(msgs) == msgs


def test_multimodal_list_content_is_left_alone():
    """An image part satisfies the gateway's rule; rewriting could break it."""
    msgs = [{"role": "user", "content": [
        {"type": "text", "text": ""},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAA"}},
    ]}]
    assert _sanitize(msgs) == msgs


def test_sanitizer_does_not_mutate_the_caller_list():
    """The caller keeps its own conversation; only the request is adjusted."""
    original = {"role": "assistant", "content": ""}
    msgs = [original]
    out = _sanitize(msgs)
    assert original["content"] == "", "the caller's message must not be mutated"
    assert out[0]["content"] != ""


def test_build_params_applies_the_sanitizer():
    """Wiring test: the fix is useless if the one chokepoint skips it."""
    client = LLMClient()
    params = client._build_params(
        messages=[{"role": "assistant", "content": ""}],
        model=None, temperature=None, max_tokens=None, tools=None,
    )
    assert params["messages"][0]["content"] != "", (
        "_build_params must sanitize, or every caller has to remember to"
    )


def test_empty_message_list_is_passed_through():
    assert _sanitize([]) == []
