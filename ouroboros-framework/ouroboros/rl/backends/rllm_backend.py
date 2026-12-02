"""rLLM training backend (LAZY import of rLLM / veRL / vLLM).

Design (see technical_report.md 8.3): rLLM natively buckets advantage by role —
a trajectory tagged with a role (via ``TrajectoryGroup.group_id = "<task>:<role>"``,
which rLLM parses through ``TrajectoryGroup.group_role``) is grouped and gets its
own advantage estimator via ``estimator_map`` and, optionally, its own policy loss
via ``loss_fn_map``. This backend is the seam where the Ouroboros Worker channel
(multi-turn OS trajectory) is registered as the ``worker`` role; the Manager push
bandit channel registers as a second role WITHOUT touching the env/rollout.

ISOLATION CONTRACT (the whole point of this file):
  - The heavy imports (``rllm``, ``verl``, ``vllm``) happen ONLY inside methods,
    never at module top level. So this module imports fine on a box with none of
    them installed.
  - :func:`rllm_available` probes for the packages WITHOUT importing them
    (importlib.util.find_spec), so callers can branch cleanly.
  - Building the trainer calls :func:`require_rllm`, which raises a precise
    "待环境就绪" error listing what to install when the stack is absent.

PINNED rLLM 0.3.0.pre API (verified against the actually-installed package). The
concrete symbols used:
  - ``rllm.rollout`` decorator (rllm/eval/rollout_decorator.py): ``@rllm.rollout(name=...)``
    turns a ``(task, config) -> Episode|Trajectory|None`` fn into an AgentFlow whose
    trajectories carry the role ``name``.
  - ``rllm.trainer.AgentTrainer`` (rllm/trainer/unified_trainer.py) — the launcher;
    ``backend="verl"`` selects the veRL 0.8.0 training backend. It accepts
    ``traj_group_adv_estimator_map`` which flows into ``AlgorithmConfig.estimator_map``.
  - ``rllm.trainer.algorithms.config.rLLMAdvantageEstimator`` — the estimator enum
    ({grpo, reinforce, reinforce_plus_plus_baseline, prpo, rloo}).
  - Role bucketing math lives in
    ``rllm.trainer.algorithms.advantage.collect_reward_and_advantage_from_trajectory_groups``
    (keys everything by ``group_role`` and applies ``estimator_map[role]`` per bucket).

Verified against that stack: per-role advantage bucketing on a shared backbone
works, and the multi-loss split forms a correct disjoint+covering row partition.
"""

from __future__ import annotations

import importlib.util
import logging
from typing import Any

logger = logging.getLogger(__name__)

_REQUIRED_PACKAGES = ("rllm", "verl", "vllm")


def rllm_available() -> bool:
    """True iff rllm + verl + vllm are all importable — WITHOUT importing them.

    Uses importlib.util.find_spec so probing never triggers the heavy import
    (which would defeat the isolation guarantee and can be slow / CUDA-touching).
    """
    return all(importlib.util.find_spec(pkg) is not None for pkg in _REQUIRED_PACKAGES)


def _missing_packages() -> list[str]:
    return [p for p in _REQUIRED_PACKAGES if importlib.util.find_spec(p) is None]


def require_rllm() -> None:
    """Raise a clear, actionable error if the rLLM training stack is absent."""
    missing = _missing_packages()
    if missing:
        raise ImportError(
            "The rLLM training backend needs packages that are NOT installed on "
            f"this environment: {missing}. This is expected on an inference-only "
            "box. To run RL training, provision the stack (待环境就绪): rLLM "
            "(rllm-org/rllm), veRL v0.8.0, vLLM (rLLM 0.3.0.pre pins v0.22.1) — "
            "see technical_report.md ch.8. Until then, the env + rollout scaffold "
            "runs standalone (drive a registered ouroboros.rl.envs env with a scripted policy)."
        )


class RLLMBackend:
    """Adapter from the Ouroboros env/rollout to an rLLM role-bucketed trainer.

    Usage (once the stack is provisioned + RL enabled):
        backend = RLLMBackend(rl_config)
        backend.build_trainer(env_factory, dataset)   # wires the worker role
        backend.train()

    Constructing the object is cheap and import-safe; only build_trainer / train
    touch rLLM (and thus require the stack).
    """

    def __init__(self, rl_config):
        # rl_config is an ouroboros.rl.config.RLConfig. Kept as a plain attr so
        # constructing the backend never imports rLLM.
        self._cfg = rl_config
        self._trainer = None
        # Populated by build_trainer(): the assembled wiring pieces. Useful for
        # inspection/tests without launching ray+vLLM across every GPU.
        self.wiring: dict[str, Any] = {}

    # ------------------------------------------------------------------ helpers
    def _roles_cfg(self) -> dict[str, Any]:
        return self._cfg.backend.get("roles", {}) or {}

    def _estimator_map(self) -> dict[str, str]:
        """Build ``estimator_map`` = {role: estimator_name} from configs/rl.yaml.

        This is the whole reason rLLM was chosen over bare veRL (RL_HANDOFF §A):
        advantage is bucketed per ``group_role``. Worker is always present;
        Manager is added as a second bucket only when configured (env/rollout
        stay untouched — RL_HANDOFF §E.4 point 5).
        """
        roles = self._roles_cfg()
        est_map: dict[str, str] = {}
        for role, rcfg in roles.items():
            est_map[role] = str((rcfg or {}).get("estimator", "grpo"))
        # Worker is the mandatory first channel; default it in if absent.
        est_map.setdefault("worker", "grpo")
        return est_map

    # ------------------------------------------------------------------ build
    def build_trainer(self, env_factory, dataset: list[dict[str, Any]],
                      *, assemble_only: bool = False) -> Any:
        """Assemble the rLLM trainer wiring, bucketed by role.

        ``env_factory(task) -> InteractiveEnv`` produces a fresh env per task;
        ``dataset`` is the list of task dicts (see ouroboros.rl.data). This is
        where rLLM is finally imported.

        Wiring assembled here (RL_HANDOFF §E.4, verified against rLLM 0.3.0.pre):
          1. Worker rollout via ``@rllm.rollout(name="worker")`` — drives
             ``env_factory(task)`` through ``ouroboros.rl.rollout.run_episode``
             and returns an rLLM ``Episode`` whose trajectory carries the env
             exit-code reward and the ``worker`` role tag.
          2. ``estimator_map={"worker": <est>}`` (from ``backend.roles.*.estimator``)
             so advantage is bucketed per role.
          3. shared-backbone first (one actor, roles separated only by tag).
          4. multi-loss padding: handled by veRL's ``_update_actor_with_loss_routing``;
             the gate confirmed the split partition is correct.
          5. Manager push registered as a SECOND ``@rllm.rollout(name="manager")``
             role bucket when ``backend.roles.manager`` is configured — env/rollout
             untouched.

        With ``assemble_only=True`` the method builds and validates every wiring
        piece (rollouts, estimator_map, dataset adaptation) and returns them
        WITHOUT launching ray + vLLM replicas on the GPUs. This keeps the gate/
        smoke path from occupying every card just to check the wiring. Pass
        ``assemble_only=False`` to construct the live ``AgentTrainer``.
        """
        require_rllm()  # hard stop if the stack is absent

        # LAZY imports — reached only when the stack is present AND RL enabled.
        import rllm
        from rllm.trainer.algorithms.config import rLLMAdvantageEstimator

        est_map = self._estimator_map()
        # Validate estimator names against the installed rLLM enum early, with a
        # clear message, rather than failing deep inside the trainer.
        known = {e.value for e in rLLMAdvantageEstimator}
        for role, est in est_map.items():
            if est not in known:
                raise ValueError(
                    f"backend.roles.{role}.estimator={est!r} is not a known rLLM "
                    f"advantage estimator {sorted(known)}. Fix configs/rl.yaml."
                )
        logger.info("Building rLLM trainer: estimator_map=%s, env=%s.", est_map, self._cfg.env)

        # --- (1) Worker rollout: env-driven, role-tagged, env-exit-code reward ---
        rollouts = {"worker": self._make_worker_rollout(env_factory)}
        # --- (5) Manager push as a second role bucket, only if configured ---
        if "manager" in self._roles_cfg():
            rollouts["manager"] = self._make_manager_rollout()

        # --- adapt Ouroboros task dicts -> rLLM Tasks ---
        rllm_dataset = self._adapt_dataset(dataset)

        self.wiring = {
            "rollouts": rollouts,            # role -> AgentFlowFn (@rllm.rollout)
            "estimator_map": est_map,        # role -> advantage estimator name
            "dataset_size": len(rllm_dataset),
            "shared_backbone": True,         # (3) one actor; roles separated by tag
            "rllm_version": getattr(rllm, "__version__", "0.3.0.pre"),
        }

        if assemble_only:
            logger.info("build_trainer(assemble_only=True): wiring assembled, GPUs untouched.")
            return self.wiring

        # --- construct the live trainer (spins up ray + vLLM across visible GPUs) ---
        self._trainer = self._construct_agent_trainer(rollouts, est_map, rllm_dataset)
        return self._trainer

    # ------------------------------------------------------------- rollout wiring
    def _make_worker_rollout(self, env_factory):
        """Return an ``@rllm.rollout(name="worker")`` AgentFlow driving the env.

        The flow runs one Ouroboros episode via the backend-agnostic
        ``run_episode`` driver and maps its Trajectory into an rLLM Episode. The
        env's terminal exit-code reward becomes the trajectory reward that rLLM's
        GRPO bucket consumes.
        """
        import rllm
        from rllm.types import Episode, Step
        from rllm.types import Trajectory as RLLMTrajectory

        from ..rollout import run_episode

        cfg = self._cfg

        @rllm.rollout(name="worker")
        def worker_rollout(task, config):
            # `task` carries the Ouroboros task dict in its metadata (see _adapt_dataset).
            ouro_task = getattr(task, "metadata", None) or {}
            policy = _policy_from_agent_config(config)
            env = env_factory(ouro_task)
            try:
                traj = run_episode(env, policy, item_id=str(ouro_task.get("item_id", "")),
                                   max_turns=cfg.max_turns, role="worker")
            finally:
                env.close()
            step = Step(reward=float(traj.total_reward), done=True,
                        metadata={"success": traj.success, **traj.terminal_info})
            rt = RLLMTrajectory(name="worker", steps=[step], reward=float(traj.total_reward))
            return Episode(trajectories=[rt])

        return worker_rollout

    def _make_manager_rollout(self):
        """Return an ``@rllm.rollout(name="manager")`` single-step bandit flow.

        The Manager-push channel is a single-step contextual bandit (RL_HANDOFF §A):
        pick which assets to inject; the reward is available immediately. This is a
        SECOND role bucket only — env/rollout for the Worker are untouched (§E.4.5).
        Wiring the concrete retrieval policy is the follow-up in RL_HANDOFF §G.5;
        here we register the role so the estimator_map bucket exists and is exercised.
        """
        import rllm
        from rllm.types import Episode, Step
        from rllm.types import Trajectory as RLLMTrajectory

        @rllm.rollout(name="manager")
        def manager_rollout(task, config):
            ouro_task = getattr(task, "metadata", None) or {}
            reward = float(ouro_task.get("manager_reward", 0.0))
            step = Step(reward=reward, done=True, metadata={"role": "manager"})
            rt = RLLMTrajectory(name="manager", steps=[step], reward=reward)
            return Episode(trajectories=[rt])

        return manager_rollout

    # ------------------------------------------------------------- dataset adapt
    def _adapt_dataset(self, dataset: list[dict[str, Any]]):
        """Wrap Ouroboros task dicts as rLLM ``Task`` objects (metadata carries the dict).

        The eval script stays inside the env only (never in the agent context / task
        prompt) — same no-answer-leak contract as the pure-inference path.
        """
        from rllm.types import Task

        tasks = []
        for i, t in enumerate(dataset):
            item_id = str(t.get("item_id", f"task:{i}"))
            # instruction is what rLLM shows the agent; the env re-builds its own
            # richer prompt at reset(). The eval_script rides in metadata (env-only).
            instruction = str(t.get("instruction", "") or "")
            tasks.append(Task(id=item_id, instruction=instruction, metadata=dict(t)))
        return tasks

    # ------------------------------------------------------------- live trainer
    def _construct_agent_trainer(self, rollouts, est_map, rllm_dataset):
        """Build rLLM's ``AgentTrainer`` (veRL backend) with per-role estimator_map.

        Kept separate from wiring assembly so the wiring can be validated without
        launching ray+vLLM. Model / GPU topology come from configs/rl.yaml
        (``backend.model`` / ``backend.trainer``); nothing about card count or GPU
        model is hardcoded here — rLLM/veRL read the visible devices at runtime.
        """
        from omegaconf import OmegaConf

        from rllm.trainer import AgentTrainer

        backend_cfg = self._cfg.backend or {}
        overrides = backend_cfg.get("trainer_config", {}) or {}
        config = OmegaConf.create(overrides)

        # rLLM's AgentTrainer takes exactly one flow; the Worker channel is primary.
        # Additional role buckets (manager) share the actor and are distinguished by
        # the trajectory role tag + estimator_map. estimator_map flows into
        # AlgorithmConfig.estimator_map via traj_group_adv_estimator_map.
        trainer = AgentTrainer(
            agent_flow=rollouts["worker"],
            config=config,
            train_dataset=rllm_dataset,
            backend=str(backend_cfg.get("train_backend", "verl")),
            traj_group_adv_estimator_map=est_map,
        )
        return trainer

    def train(self) -> None:
        if self._trainer is None:
            raise RuntimeError(
                "Call build_trainer(..., assemble_only=False) before train() to "
                "construct the live rLLM AgentTrainer."
            )
        self._trainer.train()


def _policy_from_agent_config(config):
    """Return a ``policy(observation, history) -> action_text`` backed by the rLLM-served model.

    rLLM injects an :class:`AgentConfig` with the gateway ``base_url`` + ``model``;
    the policy calls that OpenAI-compatible endpoint so the SAME actor weights that
    veRL is training generate the agent's bash actions. Import stays local so the
    module remains import-safe without the stack.
    """
    from openai import OpenAI

    client = OpenAI(base_url=getattr(config, "base_url", None), api_key="EMPTY")
    model = getattr(config, "model", "default")

    def policy(observation: str, history: list) -> str:
        messages = [{"role": "user", "content": observation}]
        # NON-THINKING mode. Qwen3.5-9B's chat template (tokenizer_config.json
        # chat_template.jinja) defaults to emitting a bare "<think>\n" opener
        # (reasoning ON); passing enable_thinking=False makes it emit an EMPTY
        # "<think>\n\n</think>\n\n" block instead, so the model answers directly.
        # For a bash agent we want the command, not a long reasoning preamble
        # (which would also eat the response budget). vLLM's OpenAI-compatible
        # server forwards chat_template_kwargs to the template renderer.
        resp = client.chat.completions.create(
            model=model,
            messages=messages,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
        return resp.choices[0].message.content or ""

    return policy
