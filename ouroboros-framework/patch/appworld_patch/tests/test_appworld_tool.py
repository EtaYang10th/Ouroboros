"""Tests for the AppWorld execution seed tool.

Two layers:

1. Hermetic — metadata, the workspace contract, and every degradation path. No
   server, no network: the HTTP client module is stubbed, which is also how the
   "first call initializes, later calls do not" property is observed.
2. ``appworld``-marked — real execution against a running server pool. Opt-in
   because it needs ``serve_envs.py start`` and ~5s of app loading per world.

The tool is loaded BY PATH, the same way the runtime's tool runner loads it, so
the test exercises the real import mechanism rather than a package import that
production never performs.
"""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

import pytest

_FW = Path(__file__).resolve().parents[3]
if str(_FW) not in sys.path:
    sys.path.insert(0, str(_FW))

_TOOL_PATH = _FW / "patch" / "appworld_patch" / "base_SOP" / "tools" / "run_appworld_code.py"


def _load_tool():
    """Load the tool module by path, exactly as the runtime does."""
    spec = importlib.util.spec_from_file_location("appworld_tool_test", _TOOL_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture()
def tool(tmp_path, monkeypatch):
    """The tool with a private lease dir and a throwaway port list."""
    monkeypatch.setenv("OURO_APPWORLD_SLOT_DIR", str(tmp_path / "slots"))
    monkeypatch.setenv("OURO_APPWORLD_PORTS", "19101 19102")
    return _load_tool()


class _FakeReply:
    def __init__(self, ok=True, output=None, error=""):
        self.ok = ok
        self.output = output
        self.error = error

    @property
    def text(self):
        return self.output if isinstance(self.output, str) else str(self.output or "")


class _FakeClient:
    """Records the calls made, so ordering can be asserted."""

    def __init__(self, *, init_ok=True, exec_ok=True, exec_output="ok\n"):
        self.calls: list[tuple] = []
        self._init_ok = init_ok
        self._exec_ok = exec_ok
        self._exec_output = exec_output

    def initialize(self, url, task_id, run_id):
        self.calls.append(("initialize", url, task_id, run_id))
        return _FakeReply(ok=self._init_ok, error="" if self._init_ok else "boom")

    def execute(self, url, task_id, code, timeout=None):
        self.calls.append(("execute", url, task_id, code))
        return _FakeReply(
            ok=self._exec_ok, output=self._exec_output,
            error="" if self._exec_ok else "connection refused",
        )


def _with_client(tool, monkeypatch, client):
    monkeypatch.setattr(tool, "_client", lambda: client)
    return client


# --------------------------------------------------------------------------
# 1. Hermetic: metadata and the workspace contract
# --------------------------------------------------------------------------
def test_metadata_declares_both_workspace_hooks(tool):
    """Both halves matter, for different failure modes.

    ``workspace_scoped`` is what makes the runtime serialize concurrent calls;
    without it two parallel subtasks would interleave inside ONE IPython shell.

    ``cleanup_workspace`` is what hands the leased server back at task end. Its
    only other reclaim path is "stale for an hour AND the holder is dead", so
    dropping it deadlocks any run wider than the pool.
    """
    assert tool.__TOOL_META__["name"] == "run_appworld_code"
    assert tool.__TOOL_META__["workspace_scoped"] is True
    assert tool.__TOOL_META__["provenance"] == "base"
    assert tool.__TOOL_META__["native"] is False
    assert callable(tool.workspace_resource_key)
    assert callable(tool.cleanup_workspace)


def test_the_resource_key_is_one_world(tool):
    """Scoped to (run, item): two different tasks must NOT serialize on each other.

    A key that ignored item_id would make the whole run serial; one that ignored
    run_id would let a re-run block a live run.
    """
    key = tool.workspace_resource_key({"item_id": "aaa111_1", "run_id": "r1"})

    assert key == "appworld:r1:aaa111_1"
    assert key != tool.workspace_resource_key({"item_id": "bbb222_1", "run_id": "r1"})
    assert key != tool.workspace_resource_key({"item_id": "aaa111_1", "run_id": "r2"})


def test_the_prompt_facing_description_names_what_cannot_be_guessed(tool):
    """print(), persistence and complete_task: each omission scores zero silently."""
    description = tool.__TOOL_META__["description"]

    assert "print" in description
    assert "PERSIST" in description or "persist" in description
    assert "complete_task" in description
    assert "code" in tool.__TOOL_META__["input_schema"]


# --------------------------------------------------------------------------
# 2. Hermetic: initialize once, then attach
# --------------------------------------------------------------------------
def test_the_world_is_initialized_once_and_then_reused(tool, monkeypatch):
    """THE correctness property of this tool.

    Re-initializing on the second call would reset the world to the task's start
    state, discarding everything the agent had done — and it would look like the
    agent's code simply had no effect.
    """
    client = _with_client(tool, monkeypatch, _FakeClient(exec_output="42\n"))
    ctx = {"item_id": "aaa111_1", "run_id": "r1"}

    assert tool.run(code="x = 42\nprint(x)", task_context=ctx) == "42\n"
    assert tool.run(code="print(x)", task_context=ctx) == "42\n"

    kinds = [c[0] for c in client.calls]
    assert kinds == ["initialize", "execute", "execute"]


def test_a_failed_initialize_hands_the_slot_back(tool, monkeypatch):
    """Otherwise a server we could not use is leased for the rest of the run.

    With a small pool that is how a run deadlocks with idle servers available.
    """
    from patch.appworld_patch import env_pool

    _with_client(tool, monkeypatch, _FakeClient(init_ok=False))
    ctx = {"item_id": "aaa111_1", "run_id": "r1"}

    out = tool.run(code="print(1)", task_context=ctx)

    assert "could not initialize" in out
    assert env_pool.find_lease("aaa111_1", "r1") is None


# --------------------------------------------------------------------------
# 3. Hermetic: degradation. Every one of these RETURNS, never raises.
# --------------------------------------------------------------------------
@pytest.mark.parametrize(
    "kwargs,expected",
    [
        pytest.param(
            {"code": "   ", "task_context": {"item_id": "aaa111_1"}},
            ["Error:", "required"], id="empty-code",
        ),
        pytest.param(
            {"code": "print(1)", "task_context": {}},
            ["Error:", "harness problem"], id="no-item-id",
        ),
    ],
)
def test_bad_input_is_explained_not_raised(tool, kwargs, expected):
    """A raise inside a tool kills the task with a traceback the agent cannot act on.

    The two cases are also labelled differently on purpose: an empty ``code`` is
    the agent's to fix, a missing ``item_id`` is not, and telling it to retry
    something unfixable wastes the whole step budget.
    """
    out = tool.run(**kwargs)

    assert isinstance(out, str)
    for fragment in expected:
        assert fragment in out


def test_an_unreachable_server_is_labelled_as_infrastructure(tool, monkeypatch):
    """The agent must not read this as "my code was wrong".

    Without the label it retries variations of correct code until the step budget
    is gone, then reports the task as done.
    """
    _with_client(tool, monkeypatch, _FakeClient(exec_ok=False))
    ctx = {"item_id": "aaa111_1", "run_id": "r1"}

    out = tool.run(code="print(1)", task_context=ctx)

    assert "did not run your code" in out
    assert "NOT something your code can fix" in out
    assert "do not claim the task was completed" in out


def test_an_exhausted_pool_names_the_real_cause(tool, monkeypatch):
    """Concurrency above the pool size, which is a config error, not a bug."""
    _with_client(tool, monkeypatch, _FakeClient())
    tool.run(code="print(1)", task_context={"item_id": "a_1", "run_id": "r"})
    tool.run(code="print(1)", task_context={"item_id": "b_1", "run_id": "r"})

    out = tool.run(code="print(1)", task_context={"item_id": "c_1", "run_id": "r"})

    assert "held by another task" in out
    assert "max_parallel_tasks" in out


def test_an_unlockable_pool_refuses_rather_than_double_booking(tool, monkeypatch):
    """Refusing to run is better than two tasks sharing one world."""
    from patch.appworld_patch import env_pool

    _with_client(tool, monkeypatch, _FakeClient())

    def _enosys(*_a, **_k):
        raise OSError(38, "Function not implemented")

    monkeypatch.setattr(env_pool.fcntl, "flock", _enosys)

    out = tool.run(code="print(1)", task_context={"item_id": "a_1", "run_id": "r"})

    assert "cannot be locked" in out


def test_silent_code_is_reported_as_ran_not_failed(tool, monkeypatch):
    """AppWorld returns only what was printed, so "" is a normal result.

    Reading silence as failure makes an agent re-run a mutation it already
    applied, which is exactly what the collateral-damage tests penalize.
    """
    _with_client(tool, monkeypatch, _FakeClient(exec_output=""))

    out = tool.run(code="x = 1", task_context={"item_id": "a_1", "run_id": "r"})

    assert "ran and printed nothing" in out
    assert "print" in out


def test_a_huge_observation_is_clipped_with_an_explanation(tool, monkeypatch):
    """Every tool result is resent on each later turn, so an unbounded dump is
    re-billed for the rest of the episode."""
    _with_client(tool, monkeypatch, _FakeClient(exec_output="x" * 50_000))

    out = tool.run(code="print(big)", task_context={"item_id": "a_1", "run_id": "r"})

    assert len(out) < 50_000
    assert "truncated" in out


def test_preflight_fails_when_no_server_answers(tool):
    """Fatal by design: the loader lists this tool in required_tools.

    Discovering the outage on task 1 of 168 instead fills the memory pool with
    lessons about a transient environment failure.
    """
    result = tool.preflight()

    assert result["ok"] is False
    assert "serve_envs.py start" in result["detail"]


# --------------------------------------------------------------------------
# 4. Live: a real server pool (opt-in with --run-appworld)
# --------------------------------------------------------------------------
_LIVE_TASK = "82e2fac_1"  # train split, so it has full ground truth


def _live_pool_reason() -> str:
    """Why the live layer cannot run, or "" when it can."""
    if not os.environ.get("OURO_TESTS_RUN_APPWORLD"):
        return "live AppWorld tests are opt-in (--run-appworld)"
    try:
        from patch.appworld_patch import env_pool
    except Exception as exc:  # noqa: BLE001
        return f"env_pool unavailable: {exc}"
    if not env_pool.reachable_ports(timeout=5.0):
        return "no environment server answered (serve_envs.py start)"
    return ""


_needs_pool = pytest.mark.skipif(bool(_live_pool_reason()), reason=_live_pool_reason())


@pytest.mark.appworld
@_needs_pool
def test_live_state_persists_across_calls():
    """The property the whole decoupled design exists to provide.

    If it failed, an agent could not build up a login token and reuse it, which is
    the shape of nearly every task here.
    """
    live = _load_tool()
    ctx = {"item_id": _LIVE_TASK, "run_id": "pytest_live"}
    try:
        assert "3" in live.run(code="marker = 1 + 2\nprint(marker)", task_context=ctx)
        assert "8" in live.run(code="print(marker + 5)", task_context=ctx)
        # The environment's own API surface is reachable and documented in-world.
        apps = live.run(
            code="print(apis.api_docs.show_app_descriptions())", task_context=ctx
        )
        assert "supervisor" in apps
    finally:
        from patch.appworld_patch import env_pool

        env_pool.release(_LIVE_TASK, "pytest_live")


@pytest.mark.appworld
@_needs_pool
def test_live_a_bad_api_call_is_an_observation_not_a_crash():
    """raise_on_failure=False is what makes a 4xx correctable by the agent.

    With it on, one bad id aborts the whole execute with a traceback and the
    episode loses a step for nothing.
    """
    live = _load_tool()
    ctx = {"item_id": _LIVE_TASK, "run_id": "pytest_live_err"}
    try:
        out = live.run(
            code="print(apis.spotify.show_song(song_id='not-an-int'))",
            task_context=ctx,
        )
        assert isinstance(out, str) and out.strip()
        # The failure is described in the observation, and the tool did not
        # report it as an infrastructure problem.
        assert "NOT something your code can fix" not in out
    finally:
        from patch.appworld_patch import env_pool

        env_pool.release(_LIVE_TASK, "pytest_live_err")


def test_forged_tools_are_held_to_appworld_code_rules():
    """The env only sees the run_via wrapper, so the patch checks the tool source."""
    pytest.importorskip("appworld")
    from ouroboros.runtime import run_via
    from patch.appworld_patch import _appworld_syntax_check

    adapter = run_via.RunVia(wrap=lambda p: {"code": p}, check=_appworld_syntax_check)
    assert adapter.vet("def run(n: int):\n    return {'n': n}\n") == (True, "")
    ok, why = adapter.vet("import subprocess\ndef run():\n    return subprocess.run(['id'])\n")
    assert not ok and "subprocess" in why
    # The wrapper alone passes AppWorld's own check, which is why this one exists.
    assert _appworld_syntax_check(run_via.program("import subprocess\n", {}))[0]
