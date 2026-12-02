"""LifelongAgentBench OS/Bash interactive environment (execute-and-observe closed loop).

Implements the CORE contract (:class:`ouroboros.rl.envs.InteractiveEnv`) for this
benchmark's os_interaction subset. It lives in the patch, not the core, because
everything specific here — the bash task semantics, the rootless sandbox it runs
in, the eval-script grading convention — is LifelongAgentBench knowledge. The
core RL scaffold only knows "some env registered under a name" (see
``patch/lifelong_patch/rl/__init__.py`` for the registration).

This is the FIRST env wired for Worker RL, chosen because the execution pieces
already exist and are proven in the pure-inference path:

  - the rootless userns+chroot sandbox (this patch's ``base_SOP/tools/_sandbox.py``),
    which the ``run_bash`` seed tool and the offline OS scorer both use, and
  - the upstream OS task semantics (one persistent container per sample: run the
    init script once, then agent bash commands, then the eval script; grade by
    the eval script's exit code — see calc_metrics_lab.score_os).

The env gives the same environment feedback the seed tools give in inference: the
agent issues bash, SEES the real stdout/stderr + exit code, and can self-correct over
multiple turns; the episode terminates when the agent emits a final ```bash
fence (or the turn budget runs out), at which point the eval script is run in
the SAME workspace and its exit code becomes the terminal reward.

Isolation: this module imports NOTHING from rLLM/veRL/vLLM.

The sandbox is supplied as a PATH (``sandbox_module``), defaulting to the one the
``run_bash`` seed tool and the offline scorer already share so RL practises where
inference practises. It is a parameter rather than a hardcoded import because a
different deployment can point at its own sandbox implementation without editing
this file.
"""

from __future__ import annotations

import importlib.util
import logging
import re
from pathlib import Path
from typing import Any, Optional

from ouroboros.rl.envs import EnvStep, InteractiveEnv

logger = logging.getLogger(__name__)

# .../lifelong_patch/rl/envs/lifelong_os.py -> .../lifelong_patch
_PATCH_ROOT = Path(__file__).resolve().parents[2]

#: Default sandbox implementation: the one run_bash and the OS scorer share, so
#: an RL rollout runs in the same environment inference does. A patch-internal
#: path (this file and the sandbox helper belong to the same patch), overridable
#: per-run via configs/rl.yaml ``env_config.sandbox_module``.
DEFAULT_SANDBOX_MODULE = _PATCH_ROOT / "base_SOP" / "tools" / "_sandbox.py"

_MAX_OUTPUT_CHARS = 4000

#: path -> loaded module, so repeated episodes do not re-exec the helper.
_SANDBOX_CACHE: dict[str, Any] = {}


def _load_sandbox(sandbox_module: Optional[str] = None):
    """Load a sandbox helper by file path (cached per path, per process).

    Loaded by path rather than imported because the helper sits under
    ``base_SOP/tools/``, an asset directory that is not an importable package.

    A relative override from ``configs/rl.yaml`` resolves against the FRAMEWORK
    ROOT (the same convention the rest of that file uses for paths), so the run's
    working directory does not change which sandbox is loaded.
    """
    if sandbox_module:
        path = Path(sandbox_module).expanduser()
        if not path.is_absolute():
            path = (_PATCH_ROOT.parents[1] / path).resolve()
    else:
        path = DEFAULT_SANDBOX_MODULE
    key = str(path)
    if key in _SANDBOX_CACHE:
        return _SANDBOX_CACHE[key]
    if not path.is_file():
        raise FileNotFoundError(
            f"Sandbox helper not found at {path}. An interactive OS env needs a "
            f"rootless sandbox implementation; set env_config.sandbox_module in "
            f"configs/rl.yaml, or install the patch that ships the default one."
        )
    spec = importlib.util.spec_from_file_location("_rl_env_sandbox", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _SANDBOX_CACHE[key] = mod
    return mod


def _clip(text: str) -> str:
    if len(text) <= _MAX_OUTPUT_CHARS:
        return text
    return text[:_MAX_OUTPUT_CHARS] + f"\n... [output truncated at {_MAX_OUTPUT_CHARS} chars]"


def extract_bash_fence(text: str) -> Optional[str]:
    """Return the LAST ```bash ... ``` block body, or None.

    Mirrors calc_metrics_lab._extract_fence: the agent's FINAL artifact is the
    last fenced block; falls back to a bare ``` fence when no lang tag is used.
    """
    if not text:
        return None
    blocks = re.findall(r"```bash\s*\n(.*?)```", text, re.DOTALL)
    if not blocks:
        blocks = re.findall(r"```\s*\n(.*?)```", text, re.DOTALL)
    return blocks[-1].strip() if blocks else None


class LifelongOSEnv(InteractiveEnv):
    """One OS/Bash task episode over the rootless userns+chroot sandbox.

    Task spec (a plain dict, produced by ouroboros.rl.data.load_parquet_tasks):
      - ``item_id``: e.g. ``os_interaction:12`` (episode / sandbox key).
      - ``instruction``: the natural-language task text shown to the agent.
      - ``init_script``: bash run ONCE to seed the environment (may be empty).
      - ``eval_script``: bash whose exit code (0 => pass) grades the FINAL state.
        Held by the ENV only; never shown to the agent (no answer leak).

    The reward function is injected (see ouroboros.rl.rewards) so the reward
    policy lives in one place and the env stays a pure transition function.
    """

    name = "lifelong_os"

    def __init__(
        self,
        task: dict[str, Any],
        *,
        max_turns: int = 8,
        step_timeout: int = 180,
        init_timeout: int = 120,
        reward_fn=None,
        sandbox_module: Optional[str] = None,
    ):
        self._task = dict(task or {})
        self._item_id = str(self._task.get("item_id", "") or "task:unknown")
        self._instruction = str(self._task.get("instruction", "") or "")
        self._init_script = str(self._task.get("init_script", "") or "")
        self._eval_script = str(self._task.get("eval_script", "") or "")
        self._max_turns = int(max_turns)
        self._step_timeout = int(step_timeout)
        self._init_timeout = int(init_timeout)
        self._reward_fn = reward_fn
        self._sandbox_module = sandbox_module

        self._sb = None
        self._ws = None
        self._turn = 0
        self._done = False
        # Per-step transcript for attribution/logging (never fed to the model).
        self.history: list[dict[str, Any]] = []

    # ------------------------------------------------------------------ reset
    def reset(self) -> str:
        """Build the sandbox, run the init script once, return the task prompt.

        Raises RuntimeError when the sandbox is unavailable — RL cannot train on
        an env whose feedback signal is fabricated, so a missing sandbox is a
        hard error here (unlike the inference tool, which degrades gracefully so
        the agent can still emit a best-effort answer).
        """
        self._sb = _load_sandbox(self._sandbox_module)
        if not self._sb.sandbox_available():
            raise RuntimeError(
                f"{type(self).__name__} requires the rootless userns+chroot sandbox, "
                "which is unavailable (user namespaces unusable). Cannot produce real "
                "env feedback."
            )
        rootfs = self._sb.ensure_os_rootfs() or self._sb.ensure_rootfs("ubuntu:24.04")
        if rootfs is None:
            raise RuntimeError(
                f"{type(self).__name__} could not obtain an OS rootfs (skopeo/network?)."
            )
        self._ws = self._sb.Workspace(rootfs)
        self._ws.__enter__()  # clone rootfs; held open across turns
        if self._init_script.strip():
            ri = self._ws.run(self._init_script, timeout=self._init_timeout)
            if ri.exit_code not in (0, None) and not ri.timed_out:
                logger.warning(
                    "LifelongOSEnv[%s]: init script exited %s (env may be incomplete).",
                    self._item_id, ri.exit_code,
                )
        self._turn = 0
        self._done = False
        return self._build_prompt()

    def _build_prompt(self) -> str:
        setup = (
            f"\nThe environment was initialized with:\n```bash\n{self._init_script}\n```\n"
            if self._init_script.strip() else ""
        )
        return (
            "You are operating in a Linux (Ubuntu) shell. Complete the task with bash.\n"
            f"{setup}\n"
            f"Task: {self._instruction}\n\n"
            "Issue bash commands to inspect and change the environment; you will "
            "see the real stdout/stderr and exit code after each command and can "
            "self-correct. Filesystem changes persist across commands. When the "
            "task is done, emit your FINAL commands in a single ```bash fence."
        )

    # ------------------------------------------------------------------- step
    def step(self, action: str) -> EnvStep:
        """Apply one agent turn.

        Terminal when the action contains a ```bash fence (the agent's final
        answer) OR the turn budget is exhausted. On a terminal step the env runs
        the eval script in the SAME workspace and computes the reward. On a
        non-terminal step the action is treated as an intermediate bash command
        whose real output is returned so the agent can iterate.
        """
        if self._done:
            return EnvStep(observation="(episode already done)", done=True, reward=0.0)
        if self._ws is None:
            raise RuntimeError("LifelongOSEnv.step called before reset().")

        self._turn += 1
        budget_exhausted = self._turn >= self._max_turns
        final_bash = extract_bash_fence(action)

        # Terminal turn: a final fence OR the budget ran out.
        if final_bash is not None or budget_exhausted:
            return self._finish(final_bash, reason="fence" if final_bash else "budget")

        # Intermediate turn: run the action as a command, return real feedback.
        cmd = action.strip()
        if not cmd:
            obs = "No command issued. Send bash to run, or a ```bash fence to finish."
            self.history.append({"turn": self._turn, "action": "", "exit_code": None})
            return EnvStep(observation=obs, done=False, reward=0.0, info={"empty": True})

        r = self._ws.run(cmd, timeout=self._step_timeout)
        exit_code = 124 if r.timed_out else r.exit_code
        self.history.append({"turn": self._turn, "action": cmd, "exit_code": exit_code})
        obs = self._render_obs(r, exit_code)
        # Optional dense shaping for a cleanly-executing intermediate command.
        shaping = 0.0
        if self._reward_fn is not None:
            shaping = self._reward_fn.step_shaping(exit_code)
        return EnvStep(observation=obs, done=False, reward=shaping,
                       info={"exit_code": exit_code})

    def _render_obs(self, r, exit_code: int) -> str:
        if getattr(r, "timed_out", False):
            return _clip(
                f"Command timed out after {self._step_timeout}s and was killed. "
                f"Partial output:\n{r.output or ''}\nSimplify and try again."
            )
        tail = "The command succeeded." if exit_code == 0 else "The command exited non-zero; fix and retry."
        return _clip(f"exit code: {exit_code}\noutput:\n{r.output or '(no output)'}\n\n{tail}")

    def _finish(self, final_bash: Optional[str], reason: str) -> EnvStep:
        """Run the agent's final bash + the eval script; compute terminal reward."""
        self._done = True
        eval_exit: Optional[int] = None
        note = reason
        if final_bash:
            self._ws.run(final_bash, timeout=self._step_timeout)
        if self._eval_script.strip():
            re_ = self._ws.run(self._eval_script, timeout=self._init_timeout)
            eval_exit = 124 if re_.timed_out else re_.exit_code
            note = f"{reason};eval-exit={eval_exit}"
        else:
            note = f"{reason};no-eval-script"

        success = (eval_exit == 0)
        if self._reward_fn is not None:
            reward = self._reward_fn.terminal(success=success, eval_exit=eval_exit,
                                              has_fence=final_bash is not None)
        else:
            reward = 1.0 if success else 0.0
        self.history.append({
            "turn": self._turn, "terminal": True, "reason": reason,
            "eval_exit": eval_exit, "reward": reward,
        })
        obs = (
            "Episode finished. "
            + ("Final commands executed. " if final_bash else "No final fence emitted. ")
            + (f"Evaluation exit code: {eval_exit}." if eval_exit is not None else "No eval script.")
        )
        return EnvStep(observation=obs, done=True, reward=reward,
                       info={"success": success, "eval_exit": eval_exit, "note": note})

    # ------------------------------------------------------------------ close
    def close(self) -> None:
        if self._ws is not None:
            try:
                self._ws.__exit__(None, None, None)  # remove the cloned rootfs
            except Exception:  # noqa: BLE001 — cleanup best-effort
                pass
            self._ws = None
