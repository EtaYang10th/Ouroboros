"""Tests for core/ infrastructure: sandbox, LLM client, embeddings + vector store.

Grouped by module. Markers keep the heavy paths opt-in:
- LLMClient tests need network/API (they exercise a real endpoint).
- Vector store tests are marked @pytest.mark.qdrant (need a running Qdrant).
The sandbox tests and the pure embedding/cosine tests are fully hermetic.
"""

import asyncio
import logging
import subprocess
import threading
import time

import pytest

from ouroboros.core.embeddings import (
    EmbeddingClient,
    QdrantVectorStore,
    cosine_similarity,
)
from ouroboros.core.llm import LLMClient
from ouroboros.core.sandbox import Sandbox


# ===========================================================================
# Sandbox (core/sandbox.py) — fully hermetic
# ===========================================================================

@pytest.fixture
def sandbox():
    """Create a sandbox instance with short timeout for tests."""
    return Sandbox(timeout=10, max_output_length=1000)


# Every sandbox case below spawns a REAL subprocess, so the happy paths are
# parametrized into one test rather than kept as six near-identical ones
# (simple / multiline / import were all "code runs, stdout captured"; error /
# syntax-error were both "failure surfaces in stderr").

async def test_execute_captures_stdout(sandbox):
    """Baseline: output, empty stderr, zero exit, and a measured duration."""
    result = await sandbox.execute("print('hello world')")

    assert result.success is True
    assert result.stdout.strip() == "hello world"
    assert result.stderr == ""
    assert result.exit_code == 0
    assert result.execution_time > 0


@pytest.mark.parametrize(
    "code,expected",
    [
        pytest.param("x = 5\ny = 10\nprint(x + y)", "15", id="multiline"),
        pytest.param(
            'import json\nprint(json.dumps({"key": "value"}))', '"key"', id="stdlib-import"
        ),
    ],
)
async def test_execute_runs_real_code(sandbox, code, expected):
    result = await sandbox.execute(code)

    assert result.success is True
    assert expected in result.stdout


@pytest.mark.parametrize(
    "code,expected_in_stderr",
    [
        pytest.param("raise ValueError('test error')", "test error", id="runtime-error"),
        pytest.param("def foo(", "SyntaxError", id="syntax-error"),
    ],
)
async def test_execute_surfaces_failures(sandbox, code, expected_in_stderr):
    result = await sandbox.execute(code)

    assert result.success is False
    assert result.exit_code != 0
    assert expected_in_stderr in result.stderr


async def test_execute_timeout(sandbox):
    """Timeout kills long-running code instead of hanging the caller.

    The 1s budget is the shortest that still reliably outlives interpreter
    startup on a loaded host; this test necessarily blocks for it.
    """
    sandbox_short = Sandbox(timeout=1)
    result = await sandbox_short.execute(
        "import time\ntime.sleep(10)\nprint('should not reach here')"
    )

    assert result.success is False
    assert result.timed_out is True
    assert "timed out" in result.stderr.lower()


async def test_execute_timeout_terminates_child_processes(tmp_path):
    """A timed-out command must not leave its child running on the host."""
    work_dir = tmp_path / "sandbox-work"
    marker = work_dir / "child-terminated"
    child_code = (
        "import pathlib, signal, sys, time\n"
        f"marker = pathlib.Path({str(marker)!r})\n"
        "def stop(*_):\n"
        "    marker.write_text('terminated')\n"
        "    raise SystemExit(0)\n"
        "signal.signal(signal.SIGTERM, stop)\n"
        "time.sleep(60)\n"
    )
    code = (
        "import subprocess, sys\n"
        f"child_code = {child_code!r}\n"
        "child = subprocess.Popen([sys.executable, '-c', child_code])\n"
        "child.wait()\n"
    )
    sandbox = Sandbox(timeout=1, work_dir=str(work_dir))

    result = await sandbox.execute(code)

    assert result.timed_out is True
    assert marker.read_text() == "terminated"


async def test_execute_timeout_kills_unresponsive_child_processes(tmp_path):
    """The forced-kill phase must also reach children that ignore SIGTERM."""
    psutil = pytest.importorskip("psutil")
    work_dir = tmp_path / "sandbox-work"
    pid_file = work_dir / "child.pid"
    child_code = "import signal, time\nsignal.signal(signal.SIGTERM, signal.SIG_IGN)\ntime.sleep(60)\n"
    code = (
        "import pathlib, subprocess, sys\n"
        f"child_code = {child_code!r}\n"
        "child = subprocess.Popen([sys.executable, '-c', child_code])\n"
        f"pathlib.Path({str(pid_file)!r}).write_text(str(child.pid))\n"
        "child.wait()\n"
    )
    sandbox = Sandbox(timeout=1, work_dir=str(work_dir))

    result = await sandbox.execute(code)

    assert result.timed_out is True
    child_pid = int(pid_file.read_text())
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        try:
            child = psutil.Process(child_pid)
            if child.status() == psutil.STATUS_ZOMBIE:
                break
        except psutil.NoSuchProcess:
            break
        await asyncio.sleep(0.05)
    try:
        child = psutil.Process(child_pid)
        assert child.status() == psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        pass


async def test_execute_output_truncation():
    """Test that long output is truncated."""
    sandbox = Sandbox(max_output_length=50)
    code = "print('x' * 200)"
    result = await sandbox.execute(code)

    assert result.success is True
    assert len(result.stdout) <= 70  # 50 + truncation message
    assert "[truncated]" in result.stdout


async def test_execute_with_test(sandbox):
    """Test execute_with_test combines code and test."""
    code = """
def add(a, b):
    return a + b
"""
    test_code = """
assert add(2, 3) == 5
assert add(-1, 1) == 0
print('all tests passed')
"""
    result = await sandbox.execute_with_test(code, test_code)

    assert result.success is True
    assert "all tests passed" in result.stdout


# ===========================================================================
# GPU detection (core/sandbox._detect_gpus) — hermetic, subprocess mocked
#
# An empty result makes every execution set CUDA_VISIBLE_DEVICES="", so a probe
# that fails for a FIXABLE reason silently downgrades a whole batch to CPU. The
# old handler was `except (FileNotFoundError, Exception): pass`, i.e. a bare
# `except Exception`. These pin which failures must be reported and which may
# stay silent, and that the return value is always a safe list.
# ===========================================================================

class _FakeCompleted:
    def __init__(self, rc, out="", err=""):
        self.returncode, self.stdout, self.stderr = rc, out, err


def _detect_with(monkeypatch, *, side_effect=None, return_value=None):
    from ouroboros.core import sandbox as sandbox_mod

    def fake_run(*_a, **_kw):
        if side_effect is not None:
            raise side_effect
        return return_value

    monkeypatch.setattr(subprocess, "run", fake_run)
    return sandbox_mod._detect_gpus()


def test_missing_nvidia_smi_is_silent(monkeypatch, caplog):
    """A CPU-only host is the ordinary case, not a fault worth warning about."""
    with caplog.at_level(logging.WARNING, logger="ouroboros.core.sandbox"):
        assert _detect_with(monkeypatch, side_effect=FileNotFoundError()) == []
    assert caplog.text == ""


@pytest.mark.parametrize("side_effect", [
    subprocess.TimeoutExpired(cmd="nvidia-smi", timeout=5),
    PermissionError(13, "Permission denied"),
])
def test_probe_exception_is_reported_not_swallowed(monkeypatch, caplog, side_effect):
    with caplog.at_level(logging.WARNING, logger="ouroboros.core.sandbox"):
        assert _detect_with(monkeypatch, side_effect=side_effect) == []
    assert "GPU detection" in caplog.text


def test_driver_fault_reports_nvidia_smi_stderr(monkeypatch, caplog):
    """The actionable reason lives in nvidia-smi's own stderr."""
    fake = _FakeCompleted(9, "", "Failed to initialize NVML: version mismatch")
    with caplog.at_level(logging.WARNING, logger="ouroboros.core.sandbox"):
        assert _detect_with(monkeypatch, return_value=fake) == []
    assert "exited 9" in caplog.text
    assert "NVML" in caplog.text


def test_unparseable_output_is_reported(monkeypatch, caplog):
    """Measured on this very host: nvidia-smi exits 0 with a non-numeric notice,
    which the old handler turned into an indistinguishable "no GPU"."""
    fake = _FakeCompleted(0, "this host has no GPU, use the worker launcher\n")
    with caplog.at_level(logging.WARNING, logger="ouroboros.core.sandbox"):
        assert _detect_with(monkeypatch, return_value=fake) == []
    assert "could not parse" in caplog.text


def test_healthy_multi_gpu_host_parses_quietly(monkeypatch, caplog):
    fake = _FakeCompleted(0, "0\n1\n2\n3\n4\n5\n6\n7\n")
    with caplog.at_level(logging.WARNING, logger="ouroboros.core.sandbox"):
        assert _detect_with(monkeypatch, return_value=fake) == [0, 1, 2, 3, 4, 5, 6, 7]
    assert caplog.text == ""


# ===========================================================================
# LLM client (core/llm.py) — exercises a real endpoint (network required)
#
# Every test that actually reaches the endpoint MUST carry @pytest.mark.llm so
# a bare `pytest` run stays hermetic and free (conftest skips the marker unless
# --run-llm or OURO_LLM_API_KEY is set).
# ===========================================================================

@pytest.fixture
def llm_client():
    """Create an LLM client instance."""
    return LLMClient()


def test_llm_build_params_routes_role_configs(monkeypatch):
    """Role-specific configs select different provider/model/env-backed creds."""
    from types import SimpleNamespace

    import ouroboros.core.llm as llm_mod
    from ouroboros.core.config import LLMConfig, RoleLLMConfig

    monkeypatch.setenv("TEST_GLOBAL_KEY", "global-key")
    monkeypatch.setenv("TEST_GLOBAL_BASE", "https://global.example")
    monkeypatch.setenv("TEST_MANAGER_KEY", "manager-key")
    monkeypatch.setenv("TEST_MANAGER_BASE", "https://manager.example")
    monkeypatch.setenv("TEST_JUDGE_KEY", "judge-key")
    monkeypatch.setenv("TEST_JUDGE_BASE", "https://judge.example")

    global_cfg = LLMConfig(
        provider="azure",
        api_key_env="TEST_GLOBAL_KEY",
        base_url_env="TEST_GLOBAL_BASE",
        default_model="global-model",
        temperature=0.7,
        max_tokens=1000,
        timeout=30,
        api_version="2024-03-01-preview",
        thinking={"budget_tokens": 1024},
        nonproductive_max_retries=2,
        max_retries=3,
    )
    manager_cfg = RoleLLMConfig(
        **{
            **global_cfg.model_dump(),
            "role": "manager",
            "provider": "openai",
            "api_key_env": "TEST_MANAGER_KEY",
            "base_url_env": "TEST_MANAGER_BASE",
            "default_model": "manager-model",
            "api_version": "",
            "thinking": None,
        }
    )
    judge_cfg = RoleLLMConfig(
        **{
            **global_cfg.model_dump(),
            "role": "judge",
            "api_key_env": "TEST_JUDGE_KEY",
            "base_url_env": "TEST_JUDGE_BASE",
            "default_model": "judge-model",
            "api_version": "2024-02-01",
        }
    )

    monkeypatch.setattr(
        llm_mod,
        "get_settings",
        lambda: SimpleNamespace(
            llm=global_cfg,
            role_llm={"manager": manager_cfg, "judge": judge_cfg},
        ),
    )
    client = LLMClient()
    messages = [{"role": "user", "content": "hi"}]

    manager_params = client._build_params(messages=messages, phase="manager.curate")
    assert manager_params["model"] == "openai/manager-model"
    assert manager_params["api_key"] == "manager-key"
    assert manager_params["api_base"] == "https://manager.example"
    assert "api_version" not in manager_params
    assert "extra_body" not in manager_params

    judge_params = client._build_params(messages=messages, phase="judge.grade_task")
    assert judge_params["model"] == "azure/judge-model"
    assert judge_params["api_key"] == "judge-key"
    assert judge_params["api_base"] == "https://judge.example"
    assert judge_params["api_version"] == "2024-02-01"

    worker_params = client._build_params(messages=messages, phase="executor")
    assert worker_params["model"] == "azure/global-model"
    assert worker_params["api_key"] == "global-key"
    assert worker_params["api_base"] == "https://global.example"
    assert worker_params["api_version"] == "2024-03-01-preview"
    assert worker_params["extra_body"]["thinking"] == {"budget_tokens": 1024}


@pytest.mark.llm
async def test_chat_basic(llm_client):
    """Test basic chat completion returns a valid response."""
    messages = [{"role": "user", "content": "Say 'hello' and nothing else."}]
    # Reasoning models (azure default: gemini) draw thinking tokens from the
    # same max_tokens budget as the visible answer, so a tiny cap leaves nothing
    # for content. Use a realistic floor that fits the model class.
    response = await llm_client.chat(messages, max_tokens=512)

    assert response.content != ""
    assert "hello" in response.content.lower()
    assert response.total_tokens > 0


@pytest.mark.llm
async def test_chat_token_tracking(llm_client):
    """Test that token usage is tracked cumulatively."""
    messages = [{"role": "user", "content": "Reply with the word 'test'."}]

    await llm_client.chat(messages, max_tokens=256)
    assert llm_client.total_requests == 1
    assert llm_client.total_prompt_tokens > 0

    await llm_client.chat(messages, max_tokens=256)
    assert llm_client.total_requests == 2


@pytest.mark.llm
async def test_chat_stream(llm_client):
    """Test streaming chat returns content chunks."""
    messages = [{"role": "user", "content": "Count from 1 to 5."}]

    chunks = []
    # Realistic budget for reasoning models (thinking shares the max_tokens pool).
    async for chunk in llm_client.chat_stream(messages, max_tokens=512):
        chunks.append(chunk)

    full_response = "".join(chunks)
    assert len(chunks) > 0
    assert len(full_response) > 0


@pytest.mark.llm
async def test_chat_with_tools(llm_client):
    """Test tool calling returns structured tool call requests."""
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get the current weather for a location",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "location": {
                            "type": "string",
                            "description": "City name",
                        }
                    },
                    "required": ["location"],
                },
            },
        }
    ]

    messages = [{"role": "user", "content": "What's the weather in Tokyo?"}]
    response, tool_calls = await llm_client.tool_call(messages, tools)

    # The model should attempt to call the weather tool
    assert len(tool_calls) > 0
    assert tool_calls[0].name == "get_weather"
    assert "location" in tool_calls[0].arguments


@pytest.mark.llm
async def test_token_summary(llm_client):
    """Test token summary property."""
    messages = [{"role": "user", "content": "Hi"}]
    await llm_client.chat(messages, max_tokens=8)

    summary = llm_client.token_summary
    assert "total_prompt_tokens" in summary
    assert "total_completion_tokens" in summary
    assert "total_requests" in summary
    assert summary["total_requests"] == 1


# ===========================================================================
# LLMClient non-productive-turn retry (core/llm.py) — fully hermetic
# Verifies the malformed_function_call / empty-turn retry without any network:
# we stub acompletion + _aggregate_stream so each "attempt" yields a scripted
# LLMResponse and assert how many attempts the retry loop consumed.
# ===========================================================================

from ouroboros.core.schemas import LLMResponse  # noqa: E402


def _resp(content="", finish_reason="stop", tool_calls=None):
    return LLMResponse(
        content=content,
        finish_reason=finish_reason,
        tool_calls=tool_calls or [],
    )


def test_is_nonproductive_classification():
    """Only malformed_function_call / truly-empty turns are non-productive."""
    nonprod = LLMClient._is_nonproductive
    # malformed_function_call -> botched tool call, empty turn
    assert nonprod(_resp(finish_reason="malformed_function_call")) is True
    # truly empty (no content, no tool_calls)
    assert nonprod(_resp(content="", finish_reason="stop")) is True
    assert nonprod(_resp(content="   \n ", finish_reason="stop")) is True
    # a stop+text answer is NOT non-productive (caller can use it)
    assert nonprod(_resp(content="here is my answer", finish_reason="stop")) is False
    # a tool call is productive even with empty content / malformed reason
    assert nonprod(_resp(tool_calls=[{"id": "x"}])) is False
    assert nonprod(
        _resp(finish_reason="malformed_function_call", tool_calls=[{"id": "x"}])
    ) is False
    # deterministic empties (length / content_filter) are NOT retried: a plain
    # re-request yields the same result, so they must not be treated as transient.
    assert nonprod(_resp(content="", finish_reason="length")) is False
    assert nonprod(_resp(content="", finish_reason="content_filter")) is False


def _patch_stream(monkeypatch, client, scripted):
    """Make _stream_with_retry see `scripted` (a list of LLMResponse) one per
    attempt, with zero real network and zero sleeps. acompletion is stubbed to a
    sentinel; _aggregate_stream pops the next scripted response."""
    seq = list(scripted)
    calls = {"n": 0}

    async def fake_acompletion(**kwargs):
        return object()  # sentinel; consumed by fake _aggregate_stream

    async def fake_aggregate(self, _response):
        calls["n"] += 1
        return seq.pop(0)

    async def no_sleep(_seconds):
        return None

    import ouroboros.core.llm as llm_mod
    monkeypatch.setattr(llm_mod, "acompletion", fake_acompletion)
    monkeypatch.setattr(LLMClient, "_aggregate_stream", fake_aggregate)
    monkeypatch.setattr(llm_mod.asyncio, "sleep", no_sleep)
    return calls


async def test_nonproductive_retry_recovers(monkeypatch):
    """A malformed turn followed by a good tool-call turn -> retried once, the
    good turn is returned."""
    client = LLMClient()
    client._nonproductive_max_retries = 2
    calls = _patch_stream(monkeypatch, client, [
        _resp(finish_reason="malformed_function_call"),          # attempt 1: bad
        _resp(tool_calls=[{"id": "a", "function": {"name": "f"}}]),  # attempt 2: good
    ])
    out = await client._stream_with_retry({"model": "x", "messages": []})
    assert out.tool_calls and out.tool_calls[0]["id"] == "a"
    assert calls["n"] == 2


async def test_retry_records_every_attempt_and_reasoning(monkeypatch):
    client = LLMClient()
    client._nonproductive_max_retries = 1
    first = _resp(finish_reason="malformed_function_call")
    first.prompt_tokens = 10
    first.completion_tokens = 2
    first.reasoning_tokens = 3
    second = _resp(content="ok")
    second.prompt_tokens = 11
    second.completion_tokens = 4
    second.reasoning_tokens = 5
    _patch_stream(monkeypatch, client, [first, second])

    await client._stream_with_retry(
        {"model": "x", "messages": []}, phase="executor"
    )
    assert len(client.call_log) == 2
    stats = client.aggregate_calls(client.call_log)["_all"]
    assert stats["prompt_tokens"] == 21
    assert stats["completion_tokens"] == 6
    assert stats["reasoning_tokens"] == 8
    assert stats["accounted_tokens"] == 35


async def test_nonproductive_retry_exhausts_then_returns_last(monkeypatch):
    """If every turn is non-productive, retries are bounded and the last
    response is returned as-is (never raises, never loops forever)."""
    client = LLMClient()
    client._nonproductive_max_retries = 2
    calls = _patch_stream(monkeypatch, client, [
        _resp(finish_reason="malformed_function_call"),
        _resp(content="", finish_reason="stop"),
        _resp(finish_reason="malformed_function_call"),
    ])
    out = await client._stream_with_retry({"model": "x", "messages": []})
    # 1 initial + 2 extra non-productive retries = 3 attempts, then give up.
    assert calls["n"] == 3
    assert not out.tool_calls


async def test_nonproductive_disabled_returns_immediately(monkeypatch):
    """nonproductive_max_retries=0 disables the behavior: a bad turn is returned
    without any retry."""
    client = LLMClient()
    client._nonproductive_max_retries = 0
    calls = _patch_stream(monkeypatch, client, [
        _resp(finish_reason="malformed_function_call"),
    ])
    out = await client._stream_with_retry({"model": "x", "messages": []})
    assert calls["n"] == 1
    assert out.finish_reason == "malformed_function_call"


async def test_productive_turn_not_retried(monkeypatch):
    """A normal stop+text answer is returned on the first attempt (NOT retried,
    so legitimate final answers are never re-requested)."""
    client = LLMClient()
    client._nonproductive_max_retries = 2
    calls = _patch_stream(monkeypatch, client, [
        _resp(content="final answer", finish_reason="stop"),
    ])
    out = await client._stream_with_retry({"model": "x", "messages": []})
    assert calls["n"] == 1
    assert out.content == "final answer"


# ===========================================================================
# LLMClient stream HARD timeout (core/llm.py) — the "half-dead socket" fix.
# A peer that half-closes the connection after the handshake and then sends NO
# bytes makes `acompletion()`/`async for chunk in response` hang forever (httpx's
# per-read `timeout` never fires when no read is pending). The application-level
# asyncio.wait_for deadline must fire, close the response socket, and retry.
# ===========================================================================


def test_timeout_error_is_retriable():
    """asyncio.TimeoutError (== TimeoutError on 3.11+) from the hard-deadline
    breaker must be classed retriable, else the retry loop would break out."""
    assert LLMClient._is_retriable_error(asyncio.TimeoutError()) is True
    assert LLMClient._is_retriable_error(TimeoutError()) is True


class _HTTPish(Exception):
    """Minimal stand-in for a provider SDK error carrying an HTTP status."""

    def __init__(self, status):
        super().__init__(f"status {status}")
        self.status_code = status


def test_retriable_classification_by_status():
    """Which statuses are worth another attempt, pinned.

    401 is here on purpose: on the Azure gateway it shows up as a transient
    token-refresh blip while the same key keeps serving other calls, and calling
    it terminal threw away a whole task (tens of minutes of container work) per
    occurrence. A real credential fault still fails, 7s later.
    """
    for status in (401, 408, 409, 429, 500, 502, 503, 504):
        assert LLMClient._is_retriable_error(_HTTPish(status)) is True, status
    # Deterministic client errors: a retry reproduces them exactly.
    for status in (400, 403, 404, 422):
        assert LLMClient._is_retriable_error(_HTTPish(status)) is False, status
    # No status at all (socket error) -> transient.
    assert LLMClient._is_retriable_error(Exception("connection reset")) is True
    # Gateway relabels a dropped upload as a 400; the request was never read.
    broken = _HTTPish(400)
    broken.args = ('AzureException - Post "https://gw/...": net/http: HTTP/1.x '
                   'transport connection broken: http: ContentLength=18017 with Body length 0',)
    assert LLMClient._is_retriable_error(broken) is True


async def test_stream_hard_timeout_fires_and_retries(monkeypatch):
    """First attempt's stream never returns -> hard timeout fires -> the socket
    is closed -> the attempt is retried and the second (fast) attempt succeeds."""
    closed = {"n": 0}

    class FakeStream:
        """Stand-in for litellm's streaming response; records that it was closed
        so we can assert the socket is released on the timed-out attempt."""
        async def aclose(self):
            closed["n"] += 1

    attempts = {"n": 0}

    async def fake_acompletion(**kwargs):
        return FakeStream()

    async def fake_aggregate(self, _response):
        attempts["n"] += 1
        if attempts["n"] == 1:
            # Simulate a half-dead stream: await something that never completes.
            await asyncio.Event().wait()
        return _resp(content="recovered", finish_reason="stop")

    async def no_sleep(_seconds):
        return None

    import ouroboros.core.llm as llm_mod
    monkeypatch.setattr(llm_mod, "acompletion", fake_acompletion)
    monkeypatch.setattr(LLMClient, "_aggregate_stream", fake_aggregate)
    monkeypatch.setattr(llm_mod.asyncio, "sleep", no_sleep)

    client = LLMClient()
    client._nonproductive_max_retries = 0
    client._max_retries = 3
    client._stream_hard_timeout = 0.05  # tiny deadline so the test is fast

    out = await client._stream_with_retry({"model": "x", "messages": []})
    assert out.content == "recovered"
    assert attempts["n"] == 2          # first hung + timed out, second recovered
    assert closed["n"] >= 1            # the hung attempt's socket was closed


async def test_stream_hard_timeout_exhausts_and_raises(monkeypatch):
    """If EVERY attempt hangs, the hard timeout keeps firing and the loop
    eventually raises (never hangs forever), preserving the timeout as cause."""
    class FakeStream:
        async def aclose(self):
            return None

    async def fake_acompletion(**kwargs):
        return FakeStream()

    async def fake_aggregate(self, _response):
        await asyncio.Event().wait()  # never returns

    async def no_sleep(_seconds):
        return None

    import ouroboros.core.llm as llm_mod
    monkeypatch.setattr(llm_mod, "acompletion", fake_acompletion)
    monkeypatch.setattr(LLMClient, "_aggregate_stream", fake_aggregate)
    monkeypatch.setattr(llm_mod.asyncio, "sleep", no_sleep)

    client = LLMClient()
    client._nonproductive_max_retries = 0
    client._max_retries = 2
    client._stream_hard_timeout = 0.03

    with pytest.raises(RuntimeError):
        await client._stream_with_retry({"model": "x", "messages": []})


# ===========================================================================
# LLMClient call_log task attribution (core/llm.py) — fully hermetic
# call_log records are tagged with the current task_id (a ContextVar), so
# per-task profiling survives task-level concurrency (interleaved calls).
# ===========================================================================

def test_record_call_tags_current_task_id():
    from ouroboros.core.llm import reset_current_task_id, set_current_task_id

    client = LLMClient.__new__(LLMClient)  # bypass __init__ (no network)
    client.call_log = []
    client._call_log_cap = 5000

    resp = LLMResponse(content="x")
    tok = set_current_task_id("task-AAA")
    try:
        client._record_call("executor", 0.1, resp, True)
    finally:
        reset_current_task_id(tok)
    # No task bound now -> empty tag.
    client._record_call("judge", 0.2, resp, True)

    assert client.call_log[0]["task_id"] == "task-AAA"
    assert client.call_log[1]["task_id"] == ""


async def test_concurrent_tasks_dont_bleed_task_id():
    """Two coroutines each bind their own task_id; their recorded calls stay
    attributable to the right task even when interleaved."""
    from ouroboros.core.llm import reset_current_task_id, set_current_task_id

    client = LLMClient.__new__(LLMClient)
    client.call_log = []
    client._call_log_cap = 5000
    resp = LLMResponse(content="x")

    async def run_task(tid, n):
        tok = set_current_task_id(tid)
        try:
            for _ in range(n):
                client._record_call("executor", 0.01, resp, True)
                await asyncio.sleep(0)  # yield -> force interleaving
        finally:
            reset_current_task_id(tok)

    await asyncio.gather(run_task("A", 3), run_task("B", 3))

    a = [c for c in client.call_log if c["task_id"] == "A"]
    b = [c for c in client.call_log if c["task_id"] == "B"]
    assert len(a) == 3 and len(b) == 3
    assert len(client.call_log) == 6


# ===========================================================================
# Embeddings + vector store (core/embeddings.py)
# Pure cosine/embedding tests are hermetic; vector store needs @qdrant.
# ===========================================================================

@pytest.fixture
def embedding_client():
    """Create an embedding client instance."""
    return EmbeddingClient()


@pytest.fixture
def vector_store():
    """Create a vector store for testing (uses test collection)."""
    store = QdrantVectorStore(collection_name="ouro_test_collection")
    yield store
    # Cleanup: delete test collection after tests
    try:
        store._client.delete_collection("ouro_test_collection")
    except Exception:
        pass


# --- health_check dimension guard (hermetic: embed is stubbed) ---
# The guard used to compare the probe vector against `self._dimensions`, which is
# READ FROM the model — so the condition was necessarily false and checked
# nothing. Qdrant collections are sized from configs/models.yaml instead, so the
# comparison that matters is model-vs-yaml.


async def test_health_check_rejects_a_dimension_that_contradicts_the_config(monkeypatch):
    client = EmbeddingClient()

    async def _fake_embed_single(text):
        return [0.0] * 128  # model says 128 ...

    monkeypatch.setattr(client, "embed_single", _fake_embed_single)
    from ouroboros.core.config import get_settings
    monkeypatch.setattr(get_settings().embedding, "dimensions", 384)  # ... yaml says 384

    with pytest.raises(RuntimeError, match="dimension MISMATCH"):
        await client.health_check()


async def test_health_check_passes_when_model_and_config_agree(monkeypatch):
    client = EmbeddingClient()

    async def _fake_embed_single(text):
        return [0.0] * 384

    monkeypatch.setattr(client, "embed_single", _fake_embed_single)
    from ouroboros.core.config import get_settings
    monkeypatch.setattr(get_settings().embedding, "dimensions", 384)

    await client.health_check()  # must not raise


async def test_health_check_rejects_an_empty_vector(monkeypatch):
    client = EmbeddingClient()

    async def _fake_embed_single(text):
        return []

    monkeypatch.setattr(client, "embed_single", _fake_embed_single)
    with pytest.raises(RuntimeError, match="EMPTY vector"):
        await client.health_check()


# --- Embedding must never run on the event loop ---
# The model is CPU sentence-transformers, so encode() is a blocking call in the
# tens-of-ms range. Left inline in `async def embed`, it froze the single event
# loop shared by every concurrent task, which capped real task concurrency far
# below what the API allows. It must stay on a worker thread.


async def test_embed_runs_encode_off_the_event_loop(monkeypatch):
    """encode() must be reached via a worker thread, not called inline."""
    client = EmbeddingClient()
    loop_thread = threading.get_ident()
    encode_threads = []

    class _FakeModel:
        def encode(self, texts, **kwargs):
            encode_threads.append(threading.get_ident())
            import numpy as np

            return np.zeros((len(texts), 4), dtype="float32")

    client._model = _FakeModel()
    client._dimensions = 4

    vectors = await client.embed(["a", "b"])

    assert vectors == [[0.0] * 4, [0.0] * 4]
    assert encode_threads and loop_thread not in encode_threads


async def test_embed_serves_cache_hits_without_touching_the_model():
    """A cached text must not reach encode() at all (the LRU is the cheap leg)."""
    client = EmbeddingClient()
    calls = []

    class _FakeModel:
        def encode(self, texts, **kwargs):
            calls.append(list(texts))
            import numpy as np

            return np.ones((len(texts), 4), dtype="float32")

    client._model = _FakeModel()
    client._dimensions = 4

    await client.embed(["repeated"])
    await client.embed(["repeated"])

    assert calls == [["repeated"]]


def test_embedding_thread_cap_is_applied():
    """torch defaults its pool to the host core count (256 here), and the
    resulting contention made a 12ms encode take 2900ms. The cap is what keeps
    embedding cheap enough to stay out of the way."""
    from ouroboros.core.embeddings import _cap_embedding_threads

    _cap_embedding_threads()
    import torch

    assert torch.get_num_threads() == 1


# --- Embedding Client Tests ---
# These load the real sentence-transformers model, so they carry @embedding and
# stay opt-in (--run-embedding). On a cold HF cache the first one downloads ~80MB.


@pytest.mark.embedding
async def test_embed_single(embedding_client):
    """Test embedding a single text."""
    vector = await embedding_client.embed_single("hello world")

    assert isinstance(vector, list)
    assert len(vector) == embedding_client.dimensions
    assert all(isinstance(v, float) for v in vector)


@pytest.mark.embedding
async def test_embed_batch(embedding_client):
    """Test embedding multiple texts."""
    texts = ["hello world", "foo bar", "machine learning"]
    vectors = await embedding_client.embed(texts)

    assert len(vectors) == 3
    assert all(len(v) == embedding_client.dimensions for v in vectors)


@pytest.mark.embedding
async def test_embed_empty(embedding_client):
    """Test embedding empty list returns empty."""
    vectors = await embedding_client.embed([])
    assert vectors == []


# --- Cosine Similarity Tests ---


def test_cosine_similarity_identical():
    """Test cosine similarity of identical vectors is 1.0."""
    v = [1.0, 2.0, 3.0]
    assert abs(cosine_similarity(v, v) - 1.0) < 1e-6


def test_cosine_similarity_orthogonal():
    """Test cosine similarity of orthogonal vectors is 0.0."""
    v1 = [1.0, 0.0, 0.0]
    v2 = [0.0, 1.0, 0.0]
    assert abs(cosine_similarity(v1, v2)) < 1e-6


def test_cosine_similarity_opposite():
    """Test cosine similarity of opposite vectors is -1.0."""
    v1 = [1.0, 2.0, 3.0]
    v2 = [-1.0, -2.0, -3.0]
    assert abs(cosine_similarity(v1, v2) + 1.0) < 1e-6


# --- Vector Store Tests (require Qdrant) ---


@pytest.mark.qdrant
def test_vector_store_upsert_and_search(vector_store):
    """Test basic upsert and search operations."""
    import numpy as np

    dim = 1536
    v1 = np.random.randn(dim).tolist()
    v2 = np.random.randn(dim).tolist()

    vector_store.upsert("id-1", v1, {"name": "tool_a", "score": 0.8})
    vector_store.upsert("id-2", v2, {"name": "tool_b", "score": 0.6})

    # Search should return results
    results = vector_store.search(v1, top_k=2)
    assert len(results) > 0
    assert results[0].id == "id-1"  # Most similar to itself
    assert results[0].score > 0.9


@pytest.mark.qdrant
def test_vector_store_delete(vector_store):
    """Test deletion of points."""
    import numpy as np

    dim = 1536
    v1 = np.random.randn(dim).tolist()

    vector_store.upsert("id-del", v1, {"name": "to_delete"})
    assert vector_store.count() >= 1

    vector_store.delete(["id-del"])


@pytest.mark.qdrant
def test_vector_store_filter_search(vector_store):
    """Test search with payload filters."""
    import numpy as np

    dim = 1536
    v1 = np.random.randn(dim).tolist()
    v2 = np.random.randn(dim).tolist()

    vector_store.upsert("id-f1", v1, {"type": "strategic", "score": 0.9})
    vector_store.upsert("id-f2", v2, {"type": "procedural", "score": 0.7})

    # Filter by type
    results = vector_store.search(
        v1, top_k=5, filter_conditions={"type": "strategic"}
    )
    assert all(r.payload.get("type") == "strategic" for r in results)
