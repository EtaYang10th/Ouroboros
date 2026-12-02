#!/usr/bin/env python3
"""Opt-in entry point for the ISOLATED Ouroboros RL path.

This is the ONLY script that imports ``ouroboros.rl``. It is never invoked by
the pure-inference path (run_eval.py / chat / dataset scoring). It refuses to do
anything unless RL is explicitly enabled (configs/rl.yaml enabled: true OR
OURO_RL_ENABLED=1), so an accidental invocation on an inference box is a clean,
loud no-op rather than a silent RL run.

Which environment runs is entirely up to configs/rl.yaml: ``patch:`` names the
domain patch that owns the env and ``env:`` names the env itself. This script
activates the patch first (that import is what registers the env) and only then
resolves the name, so nothing here is bound to a benchmark.

Two modes:
  --smoke   Drive the configured env's closed loop with a SCRIPTED policy (no
            rLLM, no LLM) to prove the interactive env-feedback loop
            works end to end. This is the milestone this round targets.
  --train   Build the rLLM backend and train. Requires the rLLM/veRL/vLLM stack;
            raises a clear "待环境就绪" error when absent (expected on this box).

Usage:
    OURO_RL_ENABLED=1 python scripts/run_rl.py --smoke --limit 1
    OURO_RL_ENABLED=1 python scripts/run_rl.py --train
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

# Make the framework importable when run as a script.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("run_rl")


def _scripted_os_policy(observation: str, history: list) -> str:
    """A trivial deterministic policy for the smoke loop (no model).

    Turn 0: probe the environment. Then: emit a final ```bash fence that simply
    runs `true` (exit 0). This exercises the FULL closed loop — reset, an
    intermediate command with real feedback, a terminal fence, and eval-script
    grading — without needing an LLM. It is NOT meant to solve tasks.
    """
    if not history:
        return "ls -la / && echo probe"
    return "```bash\ntrue\n```"


def run_smoke(limit: int) -> int:
    from ouroboros.rl import require_rl_enabled
    from ouroboros.rl.data import load_parquet_tasks
    from ouroboros.rl.rewards import ExitCodeReward
    from ouroboros.rl.rollout import run_episode

    cfg = require_rl_enabled()
    reward_fn = ExitCodeReward.from_config(cfg)
    # Activates configs/rl.yaml's `patch:` before looking up `env:` — concrete envs
    # register from inside their patch, so the registry is empty until then.
    env_cls = cfg.resolve_env_class()
    spec = cfg.task_spec()
    tasks = load_parquet_tasks(spec, limit=limit)
    if not tasks:
        logger.error(
            "No %s tasks found — cannot run smoke. Check dataset.parquet_root in "
            "configs/rl.yaml.", spec.subset,
        )
        return 1

    logger.info(
        "RL smoke: driving %d %s episode(s) with a scripted policy.",
        len(tasks), env_cls.__name__,
    )
    for task in tasks:
        env = env_cls(
            task,
            max_turns=cfg.max_turns,
            step_timeout=cfg.step_timeout,
            init_timeout=cfg.init_timeout,
            reward_fn=reward_fn,
            sandbox_module=cfg.sandbox_module,
        )
        try:
            traj = run_episode(env, _scripted_os_policy, item_id=task["item_id"],
                               max_turns=cfg.max_turns)
        finally:
            env.close()
        logger.info(
            "  [%s] turns=%d total_reward=%.3f success=%s eval_exit=%s",
            traj.item_id, len(traj.turns), traj.total_reward, traj.success,
            traj.terminal_info.get("eval_exit"),
        )
    logger.info("RL smoke complete: interactive env-feedback loop exercised end to end.")
    return 0


def run_train() -> int:
    from ouroboros.rl import require_rl_enabled
    from ouroboros.rl.backends import RLLMBackend, rllm_available
    from ouroboros.rl.data import load_parquet_tasks
    from ouroboros.rl.rewards import ExitCodeReward

    cfg = require_rl_enabled()
    if not rllm_available():
        logger.error(
            "rLLM/veRL/vLLM not installed on this environment — training is "
            "待环境就绪. The env + rollout scaffold runs today via --smoke."
        )
        return 2
    reward_fn = ExitCodeReward.from_config(cfg)
    env_cls = cfg.resolve_env_class()  # activates `patch:` first, then resolves `env:`
    tasks = load_parquet_tasks(cfg.task_spec())

    def env_factory(task):
        return env_cls(task, max_turns=cfg.max_turns, step_timeout=cfg.step_timeout,
                       init_timeout=cfg.init_timeout, reward_fn=reward_fn,
                       sandbox_module=cfg.sandbox_module)

    backend = RLLMBackend(cfg)
    backend.build_trainer(env_factory, tasks)  # raises NotImplementedError (scaffold)
    backend.train()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Ouroboros RL (isolated, opt-in).")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true", help="scripted-policy env-loop smoke (no rLLM)")
    mode.add_argument("--train", action="store_true", help="build rLLM backend and train (needs stack)")
    parser.add_argument("--limit", type=int, default=1, help="max episodes for --smoke")
    args = parser.parse_args()

    if args.smoke:
        return run_smoke(args.limit)
    return run_train()


if __name__ == "__main__":
    raise SystemExit(main())
