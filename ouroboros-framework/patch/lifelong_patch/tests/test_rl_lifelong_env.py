"""Tests for the LifelongOSEnv interactive closed loop + reward + rollout.

The env under test ships in ``patch/lifelong_patch/rl/envs/`` (dataset-specific
content belongs to its patch); the reward and rollout it is driven with come from
the dataset-agnostic core scaffold.

Two layers, mirroring test_lifelong_run_bash:
  1. Hermetic: reward logic, fence extraction, and the FULL rollout loop driven
     over a FAKE sandbox (monkeypatched) so the multi-turn transition + terminal
     eval-exit reward are verified with no sandbox needed.
  2. Sandbox-gated (skipif sandbox/rootfs absent): a real episode through the
     userns+chroot sandbox, proving env feedback is genuine.
"""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path

import pytest

from ouroboros.rl.rewards import ExitCodeReward
from ouroboros.rl.rollout import run_episode
from patch.lifelong_patch.rl.envs.lifelong_os import LifelongOSEnv, extract_bash_fence

#: Where the env's monkeypatchable sandbox loader lives, now that the env ships
#: inside the patch that owns this benchmark rather than in the core.
_SANDBOX_LOADER = "patch.lifelong_patch.rl.envs.lifelong_os._load_sandbox"

_TOOL_DIR = (
    Path(__file__).resolve().parents[3]
    / "patch" / "lifelong_patch" / "base_SOP" / "tools"
)


def _sandbox_available() -> bool:
    # ensure_rootfs() can pull an image; don't probe unless the sandbox tests
    # were actually requested (see conftest --run-sandbox).
    if not os.environ.get("OURO_TESTS_RUN_SANDBOX"):
        return False
    spec = importlib.util.spec_from_file_location("_sb_probe_rl", _TOOL_DIR / "_sandbox.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.sandbox_available() and mod.ensure_rootfs("ubuntu:24.04") is not None


def _needs_sandbox(fn):
    """Opt-in mark (`sandbox`) plus this box's capability check."""
    fn = pytest.mark.skipif(
        not _sandbox_available(),
        reason="userns+chroot sandbox / rootfs not available on this box",
    )(fn)
    return pytest.mark.sandbox(fn)


# --------------------------------------------------------------------------
# Hermetic: reward + fence
# --------------------------------------------------------------------------
def test_extract_bash_fence_last_block():
    text = "scratch\n```bash\necho a\n```\nfinal\n```bash\necho b\n```"
    assert extract_bash_fence(text) == "echo b"
    assert extract_bash_fence("no fence here") is None


def test_reward_terminal_and_shaping():
    r = ExitCodeReward(success_reward=1.0, failure_reward=0.0, step_shaping_value=0.1)
    assert r.terminal(success=True, eval_exit=0, has_fence=True) == 1.0
    assert r.terminal(success=False, eval_exit=1, has_fence=True) == 0.0
    # No final fence => failure even if "success" flag were set.
    assert r.terminal(success=True, eval_exit=0, has_fence=False) == 0.0
    # Shaping only rewards a clean (exit 0) intermediate command.
    assert r.step_shaping(0) == 0.1
    assert r.step_shaping(1) == 0.0
    # And shaping is opt-in: the default reward is sparse.
    assert ExitCodeReward().step_shaping(0) == 0.0


# --------------------------------------------------------------------------
# Hermetic: full rollout loop over a FAKE sandbox
# --------------------------------------------------------------------------
class _FakeRun:
    def __init__(self, exit_code, output="", timed_out=False):
        self.exit_code = exit_code
        self.output = output
        self.timed_out = timed_out


class _FakeWorkspace:
    """Records every script run; returns exit 0 for init/agent, and a scripted
    exit code for the eval script so we can assert reward wiring."""

    def __init__(self, eval_exit=0):
        self.runs = []
        self._eval_exit = eval_exit

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def run(self, script, timeout=120, cwd="/root", env_extra=None):
        self.runs.append(script)
        # The eval script is the one containing our sentinel.
        if "EVAL_SENTINEL" in script:
            return _FakeRun(self._eval_exit, output="graded")
        return _FakeRun(0, output=f"ran: {script[:40]}")


class _FakeSandbox:
    def __init__(self, ws):
        self._ws = ws

    def sandbox_available(self):
        return True

    def ensure_os_rootfs(self):
        return Path("/fake/rootfs")

    def ensure_rootfs(self, image):
        return Path("/fake/rootfs")

    def Workspace(self, rootfs):  # noqa: N802 - mirrors real API
        return self._ws


def _install_fake_sandbox(monkeypatch, ws):
    # Signature mirrors the real _load_sandbox(sandbox_module=None): the env passes
    # its configured module path through, so a zero-arg stub would not match.
    monkeypatch.setattr(
        _SANDBOX_LOADER,
        lambda sandbox_module=None: _FakeSandbox(ws),
    )


def _make_task(eval_ok=True):
    return {
        "item_id": "os_interaction:testcase",
        "instruction": "create /tmp/foo",
        "init_script": "echo init",
        "eval_script": "EVAL_SENTINEL; test -f /tmp/foo",
    }


def test_rollout_closes_loop_success(monkeypatch):
    """A scripted policy: probe once, then emit a final fence. Env runs the eval
    script; exit 0 => reward 1.0, success True. Verifies the full loop."""
    ws = _FakeWorkspace(eval_exit=0)
    _install_fake_sandbox(monkeypatch, ws)
    env = LifelongOSEnv(_make_task(), max_turns=5, reward_fn=ExitCodeReward())

    def policy(obs, history):
        if not history:
            return "ls /tmp"           # intermediate command -> real feedback
        return "```bash\ntouch /tmp/foo\n```"  # terminal fence

    traj = run_episode(env, policy, item_id="os_interaction:testcase", max_turns=5)
    env.close()

    assert traj.success is True
    assert traj.total_reward == 1.0
    assert traj.terminal_info.get("eval_exit") == 0
    # Loop actually executed: init + intermediate ls + final touch + eval script.
    assert any("echo init" in s for s in ws.runs)
    assert any(s.strip() == "ls /tmp" for s in ws.runs)
    assert any("touch /tmp/foo" in s for s in ws.runs)
    assert any("EVAL_SENTINEL" in s for s in ws.runs)


def test_rollout_failure_when_eval_nonzero(monkeypatch):
    """The eval script's exit code, not the agent's, decides the reward."""
    ws = _FakeWorkspace(eval_exit=1)
    _install_fake_sandbox(monkeypatch, ws)
    env = LifelongOSEnv(_make_task(), max_turns=3, reward_fn=ExitCodeReward())

    traj = run_episode(env, lambda o, h: "```bash\ntrue\n```",
                       item_id="os_interaction:testcase", max_turns=3)
    env.close()
    assert traj.success is False
    assert traj.total_reward == 0.0
    assert traj.terminal_info.get("eval_exit") == 1


def test_intermediate_feedback_then_budget_terminates(monkeypatch):
    """A policy that never emits a fence terminates on the turn budget, and the
    env still grades the final state (upstream semantics: grade FINAL env)."""
    ws = _FakeWorkspace(eval_exit=0)
    _install_fake_sandbox(monkeypatch, ws)
    env = LifelongOSEnv(_make_task(), max_turns=2, reward_fn=ExitCodeReward())

    traj = run_episode(env, lambda o, h: "echo working", item_id="x", max_turns=5)
    env.close()
    # max_turns=2: turn1 intermediate, turn2 budget-terminal.
    assert traj.turns[-1].done is True
    assert traj.terminal_info.get("note", "").startswith("budget")


def test_env_missing_sandbox_raises(monkeypatch):
    """RL env must HARD-fail when the sandbox is unavailable (no fabricated
    reward), unlike the inference tool which degrades gracefully."""
    class _Unavailable(_FakeSandbox):
        def sandbox_available(self):
            return False

    monkeypatch.setattr(
        _SANDBOX_LOADER,
        lambda sandbox_module=None: _Unavailable(_FakeWorkspace()),
    )
    env = LifelongOSEnv(_make_task())
    with pytest.raises(RuntimeError):
        env.reset()


# --------------------------------------------------------------------------
# Sandbox-gated: a real episode through the userns+chroot sandbox
# --------------------------------------------------------------------------
@_needs_sandbox
def test_real_episode_success():
    """Real sandbox: init creates nothing; agent touches a file; eval checks it."""
    task = {
        "item_id": "os_interaction:rl_real",
        "instruction": "create /tmp/rl_marker",
        "init_script": "",
        "eval_script": "test -f /tmp/rl_marker",
    }
    env = LifelongOSEnv(task, max_turns=4, reward_fn=ExitCodeReward())

    def policy(obs, history):
        if not history:
            return "echo probe"
        return "```bash\ntouch /tmp/rl_marker\n```"

    traj = run_episode(env, policy, item_id=task["item_id"], max_turns=4)
    env.close()
    assert traj.success is True
    assert traj.total_reward == 1.0


# The failure mirror (eval_script pointing at an absent file) lived here as a
# second real-sandbox episode, but its assertions were a strict subset of
# test_rollout_failure_when_eval_nonzero's over the fake sandbox. One real episode
# is enough to prove the sandbox wiring is genuine; the exit-code -> reward mapping
# is better asserted hermetically.
