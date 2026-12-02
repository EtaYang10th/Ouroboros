"""Minimal Gym-like contract for Ouroboros interactive RL environments.

Kept intentionally tiny and dependency-free (stdlib only). A concrete env
implements :meth:`InteractiveEnv.reset` (start an episode for one task) and
:meth:`InteractiveEnv.step` (apply one agent action, return the observation +
whether the episode is done + the reward-so-far signal).

This is the seam a training backend adapts. It is NOT rLLM/veRL-specific — the
rLLM backend wraps this, but the env can be exercised standalone in a unit test.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class EnvStep:
    """Result of one environment step.

    - ``observation``: text the agent sees next turn (tool-style output).
    - ``done``: whether the episode has terminated (env said stop, or the agent
      submitted a final answer, or the turn budget is exhausted).
    - ``reward``: the reward attributable to THIS step. For the sparse OS task
      the intermediate steps carry only the (usually 0) shaping term; the
      authoritative terminal reward is delivered on the ``done`` step via the
      env's reward function.
    - ``info``: free-form diagnostics (exit codes, notes) — never fed to the
      model, only for logging/attribution.
    """

    observation: str
    done: bool = False
    reward: float = 0.0
    info: dict[str, Any] = field(default_factory=dict)


class InteractiveEnv:
    """Abstract interactive environment for a single task episode.

    Lifecycle:
        env = SomeEnv(task, cfg)
        obs = env.reset()            # returns the initial prompt/observation
        while not done:
            step = env.step(action)  # action is the agent's raw text output
            obs, done = step.observation, step.done
        env.close()                  # release the sandbox

    A subclass MUST be safe to ``close()`` even if ``reset()`` failed.
    """

    #: Human-readable env id (matches configs/rl.yaml ``env:``).
    name: str = "base"

    def reset(self) -> str:
        """Start a fresh episode; return the initial observation/prompt."""
        raise NotImplementedError

    def step(self, action: str) -> EnvStep:
        """Apply one agent action (raw text) and return an :class:`EnvStep`."""
        raise NotImplementedError

    def close(self) -> None:
        """Release any held resources (sandbox rootfs clone, etc.). Idempotent."""

    # Context-manager sugar so callers can ``with SomeEnv(...) as env:``.
    def __enter__(self) -> "InteractiveEnv":
        return self

    def __exit__(self, *exc) -> Optional[bool]:
        self.close()
        return False
