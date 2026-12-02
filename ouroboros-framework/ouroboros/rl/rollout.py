"""Worker rollout driver — turns a policy + an env into a scored trajectory.

This is the piece a training backend feeds trajectories from. It is backend-
AGNOSTIC on purpose: it drives any :class:`ouroboros.rl.envs.InteractiveEnv`
with any ``policy`` callable ``policy(observation, history) -> action_text``.
That lets us:

  - unit-test the full multi-turn closed loop with a trivial scripted policy
    (no LLM, no rLLM), and
  - later drop in the rLLM-served model as the policy without changing the loop.

The rollout records a :class:`Trajectory` (the turn-by-turn transcript + the
per-step rewards + the terminal reward), which is exactly the shape rLLM's
role-bucketed advantage computation wants (one trajectory tagged
``@rllm.rollout(name="worker")``). Nothing here imports rLLM/veRL/vLLM.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Callable

from .envs.base import InteractiveEnv

logger = logging.getLogger(__name__)

# A policy maps (observation, history) -> the agent's raw text action.
Policy = Callable[[str, list], str]


@dataclass
class Turn:
    """One agent turn in a rollout."""

    observation: str          # what the agent saw (prompt on turn 0, else env obs)
    action: str               # what the agent produced
    reward: float             # reward attributed to this step
    done: bool
    info: dict[str, Any] = field(default_factory=dict)


@dataclass
class Trajectory:
    """A full episode: the ordered turns + the total reward + the outcome.

    ``total_reward`` sums per-step rewards (shaping) and the terminal reward.
    ``success`` mirrors the env's terminal ``info["success"]`` when present.
    ``role`` tags which policy channel produced it (Worker here); this is the
    label rLLM buckets advantage by.
    """

    item_id: str
    role: str = "worker"
    turns: list[Turn] = field(default_factory=list)
    total_reward: float = 0.0
    success: bool = False
    terminal_info: dict[str, Any] = field(default_factory=dict)


def run_episode(
    env: InteractiveEnv,
    policy: Policy,
    *,
    item_id: str = "",
    max_turns: int = 8,
    role: str = "worker",
) -> Trajectory:
    """Drive one episode to termination and return its :class:`Trajectory`.

    The loop: reset -> (policy acts -> env steps)* until done or max_turns. The
    env itself also enforces its own turn budget, so ``max_turns`` here is a
    belt-and-suspenders cap.
    """
    traj = Trajectory(item_id=item_id, role=role)
    obs = env.reset()
    for _ in range(max_turns):
        action = policy(obs, traj.turns)
        step = env.step(action)
        traj.turns.append(Turn(
            observation=obs, action=action, reward=step.reward,
            done=step.done, info=step.info,
        ))
        traj.total_reward += step.reward
        obs = step.observation
        if step.done:
            traj.success = bool(step.info.get("success", False))
            traj.terminal_info = dict(step.info)
            break
    return traj
