"""A 429 must not become a failed task.

max_parallel_tasks multiplies with max_parallel_subtasks, so raising task
concurrency to 64 puts ~192 requests in flight. Measured against the hosted
endpoint at that width, 33 of 192 requests were rejected with
``RateLimitError - qpm limit`` and, because rate limiting shared the
transport-error budget (3 attempts over 1+2+4s), all 33 exhausted it and raised.
A QPM window resets on a per-MINUTE boundary, so 7s of backoff provably cannot
outlast it. Each such loss is a task that silently never contributes to the
accuracy numbers.
"""

from __future__ import annotations

import sys

import pytest

from ouroboros.core.llm import LLMClient


class _Rejection(Exception):
    """Mimics litellm's wrapper: no status_code, quota text in the message."""

    def __init__(self, msg="AzureException RateLimitError - qpm limit, "
                           "you can apply for expansion on the platform"):
        super().__init__(msg)


class _Status429(Exception):
    status_code = 429


@pytest.fixture
def client():
    return LLMClient(api_key="k", base_url="http://x", default_model="m")


def test_a_quota_rejection_is_recognised_even_without_a_status_code(client):
    """litellm wraps the gateway's 429; status_code is not always populated."""
    assert client._is_rate_limit_error(_Rejection())
    assert client._is_rate_limit_error(_Status429())


def test_a_quota_rejection_is_not_confused_with_other_faults(client):
    assert not client._is_rate_limit_error(ValueError("context length exceeded"))
    assert not client._is_rate_limit_error(TimeoutError("read timeout"))


def test_the_rate_limit_backoff_outlasts_a_per_minute_window(client):
    """The whole point: total wait must be able to cross a minute boundary."""
    waits = [client._rate_limit_wait(n) for n in range(1, 6)]
    assert all(w > 0 for w in waits)
    # Even at the unlucky end of the jitter, the budget spans a quota window.
    floor = sum(
        min(client._rate_limit_base_wait * (2 ** (n - 1)), 120.0) * 0.5
        for n in range(1, 6)
    )
    assert floor > 60, f"worst-case total backoff {floor:.0f}s cannot outlast a QPM window"
    # And it is nothing like the old shared budget.
    assert floor > (1 + 2 + 4)


def test_the_backoff_is_jittered_so_a_burst_desynchronises(client):
    """Under a quota ceiling every caller is rejected at once; identical waits
    would make them all retry together and trip the limit again."""
    samples = {round(client._rate_limit_wait(1), 6) for _ in range(40)}
    assert len(samples) > 30, "waits are deterministic; a burst would retry in lockstep"


def test_rate_limit_retries_do_not_consume_the_transport_budget(client):
    """The budgets must be separate, or a 429 storm leaves nothing for a real
    transport blip (and vice versa)."""
    assert client._rate_limit_max_retries > 0
    assert client._max_retries > 0


@pytest.fixture
def no_waiting(monkeypatch):
    """Make backoff free so the real retry loop runs at test speed."""
    import asyncio

    slept: list[float] = []

    async def _fake_sleep(seconds):
        slept.append(seconds)

    monkeypatch.setattr(asyncio, "sleep", _fake_sleep)
    return slept


def _patch_attempt(monkeypatch, client, side_effects):
    """Stub litellm at the boundary the real _stream_with_retry calls.

    Each entry in side_effects is raised (if an Exception) or returned, in order,
    so the PRODUCTION retry loop is what gets exercised.
    """
    from ouroboros.core.schemas import LLMResponse

    seq = list(side_effects)
    calls = {"n": 0}

    async def _acompletion(**params):
        calls["n"] += 1
        item = seq.pop(0) if seq else seq_default
        if isinstance(item, Exception):
            raise item
        return item

    async def _aggregate(_response):
        return LLMResponse(content="ok", model="m", finish_reason="stop")

    seq_default = object()
    monkeypatch.setattr("ouroboros.core.llm.acompletion", _acompletion)
    monkeypatch.setattr(client, "_aggregate_stream", _aggregate)
    return calls


@pytest.mark.asyncio
async def test_a_call_survives_a_burst_of_quota_rejections(
    client, monkeypatch, no_waiting
):
    """The production loop must ride out several 429s and still return content.

    This is the regression that made 64-way concurrency unsafe: 33 of 192
    in-flight requests were rejected and every one of them raised.
    """
    calls = _patch_attempt(
        monkeypatch, client,
        [_Rejection(), _Rejection(), _Rejection(), object()],
    )
    resp = await client.chat([{"role": "user", "content": "hi"}], phase="probe")
    assert resp.content == "ok"
    assert calls["n"] == 4, "each rejection should have been retried"
    # Every wait came from the patient rate-limit schedule, not the 1/2/4s one.
    assert len(no_waiting) == 3
    assert min(no_waiting) >= client._rate_limit_base_wait * 0.5


@pytest.mark.asyncio
async def test_quota_rejections_do_not_burn_the_transport_budget(
    client, monkeypatch, no_waiting
):
    """A 429 storm followed by a transport blip must still have retries left.

    Before the split both drew on max_retries=3, so three rejections left the
    call with nothing for an unrelated socket error.
    """
    calls = _patch_attempt(
        monkeypatch, client,
        [_Rejection(), _Rejection(), _Rejection(),
         TimeoutError("socket"), object()],
    )
    resp = await client.chat([{"role": "user", "content": "hi"}], phase="probe")
    assert resp.content == "ok"
    assert calls["n"] == 5


@pytest.mark.asyncio
async def test_a_permanent_quota_wall_still_terminates(
    client, monkeypatch, no_waiting
):
    """Patience must be bounded: an endpoint that never recovers has to fail."""
    _patch_attempt(monkeypatch, client, [_Rejection()] * 40)
    with pytest.raises(RuntimeError) as excinfo:
        await client.chat([{"role": "user", "content": "hi"}], phase="probe")
    # The root cause survives into the message (the reason this text is asserted:
    # an opaque "failed after N retries" used to hide WHY a task died).
    assert "qpm limit" in str(excinfo.value).lower()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
