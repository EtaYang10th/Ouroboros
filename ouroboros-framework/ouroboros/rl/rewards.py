"""Reward functions for Worker RL — the ENV HARD SIGNAL.

The Worker channel's reward is the tool / environment success signal. Where the
environment ends an episode by running a grading script, the hard signal is that
script's EXIT CODE (0 => pass) — the same criterion the offline scorer uses, so
RL trains against the notion of success the benchmark actually reports.

Dataset-agnostic: "did the grader exit 0" is a property of the env contract, not
of any one benchmark.

Kept dependency-free (a plain dataclass) so it can be used by the env in a bare
environment without the training stack.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class ExitCodeReward:
    """Exit-code reward for an env graded by a script's exit status.

    - ``terminal``: the sparse authoritative reward. success_reward when the
      grading script exits 0, else failure_reward. A missing final fenced block
      is always a failure (nothing was committed to grade), matching the offline
      scorer's treatment of an unfenced answer.
    - ``step_shaping``: an OPTIONAL dense bonus for a cleanly-executing (exit 0)
      intermediate command, to give the agent gradient before the terminal
      signal arrives. Off by default (0.0) so the default reward is purely the
      benchmark-faithful terminal outcome; turn it on in configs/rl.yaml only if
      sparse reward proves too hard to bootstrap.
    """

    success_reward: float = 1.0
    failure_reward: float = 0.0
    step_shaping_value: float = 0.0

    def terminal(self, *, success: bool, eval_exit, has_fence: bool) -> float:
        if not has_fence:
            return self.failure_reward
        return self.success_reward if success else self.failure_reward

    def step_shaping(self, exit_code) -> float:
        if self.step_shaping_value == 0.0:
            return 0.0
        return self.step_shaping_value if exit_code == 0 else 0.0

    @classmethod
    def from_config(cls, cfg) -> "ExitCodeReward":
        """Build from an :class:`ouroboros.rl.config.RLConfig`."""
        return cls(
            success_reward=cfg.success_reward,
            failure_reward=cfg.failure_reward,
            step_shaping_value=cfg.step_shaping,
        )
