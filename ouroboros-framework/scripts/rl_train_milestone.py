#!/usr/bin/env python3
"""Milestone-1 REAL-env Worker-RL training driver (Qwen3.5-9B + LoRA, 8xA100).

This is the "real env" successor to scripts/rl_train_smoke.py. Where the smoke
used a tiny model + a FAKE env + a scripted policy just to prove the training
LINK stands up, this script wires the ACTUAL milestone:

  - REAL env:    whichever env configs/rl.yaml selects — its `patch:` is activated
                 first (that import registers the env), then `env:` is resolved.
                 The shipped config selects the LifelongAgentBench OS/Bash env:
                 rootless userns+chroot sandbox, real bash, eval-script exit code
                 => sparse reward.
  - REAL policy: rLLM injects a gateway-backed model (the SAME actor weights veRL
                 is training) via _policy_from_agent_config — no scripted policy.
  - REAL data:   a few dozen tasks selected by
                 ouroboros.rl.data.select_milestone_tasks from the parquet layout
                 in rl.yaml's `dataset:` block (hard-excludes the skills that
                 block declares ungradeable; orders by historical 0.2-0.8 band).
  - REAL config: everything (model path, 8-GPU topology, LoRA rank/alpha,
                 rollout.n=4, sparse reward) comes from configs/rl.yaml. NOTHING
                 about the model or card count is hardcoded here (project rule).

Success criteria this run is meant to surface (all via veRL's own console
logger, trainer.logger=[console] in rl.yaml.trainer_config):
  (1) within-group reward variance: a task group with both 0 and 1 rewards;
  (2) actor grad_norm > 0 and LoRA weights updating (grad_norm in the log);
  (3) train reward mean vs step (reward/mean in the log).

GPU DISCIPLINE (hard rule — see scripts/rl_cleanup_gpu.sh):
  * This script NEVER auto-launches the 8-GPU run. The default mode is the no-GPU
    wiring self-check. Only an explicit --train constructs the live AgentTrainer,
    and only --train --go actually calls trainer.train().
  * After ANY real run, release every GPU: bash scripts/rl_cleanup_gpu.sh.
  * If a mean SM utilisation stays <=10% the cluster reclaims cards within 3h, so
    a real run must keep all 8 cards busy; the assemble path occupies none.

Usage:
  # Run from the framework root. rl_envs/train is the rLLM/veRL/vLLM venv.
  # No-GPU wiring self-check (default):
  OURO_RL_ENABLED=1 rl_envs/train/bin/python \
      scripts/rl_train_milestone.py

  # Real 8-GPU training (user triggers manually; occupies all visible cards):
  OURO_RL_ENABLED=1 rl_envs/train/bin/python \
      scripts/rl_train_milestone.py --train --go --limit 40
  bash scripts/rl_cleanup_gpu.sh    # ALWAYS, afterwards
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

# --- RL hard switch + vLLM/verl runtime knobs (mirror rLLM's own train.sh) --- #
os.environ.setdefault("OURO_RL_ENABLED", "1")
os.environ.setdefault("VLLM_ATTENTION_BACKEND", "FLASH_ATTN")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:False")
os.environ.setdefault("VLLM_USE_V1", "1")
os.environ.setdefault("VLLM_ALLOW_LONG_MAX_MODEL_LEN", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

# The ONLY path constant here (framework root, so imports resolve when run as a
# script). Model / card count / LoRA all live in configs/rl.yaml, never here.
FW = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(FW))

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("rl_train_milestone")


def _build_verl_config(cfg, limit: int):
    """Hydra-compose rLLM's `unified` base, then apply the rl.yaml overrides.

    The backend's own _construct_agent_trainer does NOT compose the unified base
    (it just wraps backend.trainer_config in OmegaConf), so here — like the smoke
    — we compose rLLM's `unified` config and layer configs/rl.yaml on top:
      * model path + gateway model name (from backend.model.path);
      * 8-GPU topology (from backend.trainer);
      * LoRA rank/alpha/target_modules (from backend.lora) — veRL 0.8.0 field
        names actor_rollout_ref.model.{lora_rank,lora_alpha,target_modules};
      * every dotted key in backend.trainer_config verbatim.
    Returns an OmegaConf DictConfig ready for rLLM's AgentTrainer(config=...).
    """
    from hydra import compose, initialize_config_dir
    import rllm.trainer.config as cfgpkg

    b = cfg.backend or {}
    model_path = str((b.get("model") or {}).get("path", ""))
    # A relative model path in configs/rl.yaml is relative to the framework root.
    if model_path and not Path(model_path).expanduser().is_absolute():
        model_path = str(FW / model_path)
    topo = b.get("trainer") or {}
    lora = b.get("lora") or {}
    tc = b.get("trainer_config") or {}

    overrides = [
        f"actor_rollout_ref.model.path={model_path}",
        # gateway pins request body.model to config.model.name — align to the
        # served model path so the OpenAI-compatible call is not a 404.
        f"+model.name={model_path}",
        f"trainer.n_gpus_per_node={int(topo.get('n_gpus_per_node', 8))}",
        f"trainer.nnodes={int(topo.get('nnodes', 1))}",
        # LoRA (rank>0 enables it in veRL 0.8.0 FSDP path).
        f"actor_rollout_ref.model.lora_rank={int(lora.get('rank', 0))}",
        f"actor_rollout_ref.model.lora_alpha={int(lora.get('alpha', 16))}",
        f"actor_rollout_ref.model.target_modules={lora.get('target_modules', 'all-linear')}",
        # vLLM must load real weights (not `dummy`) so LoRA rollouts are faithful.
        # veRL 0.8.0 auto-derives the vLLM max_lora_rank from lora_rank
        # (get_vllm_max_lora_rank), so there is NO rollout.max_lora_rank field.
        "actor_rollout_ref.rollout.load_format=safetensors",
        "actor_rollout_ref.rollout.layered_summon=True",
    ]
    # Fold in every dotted override from configs/rl.yaml.trainer_config.
    overrides += [f"{k}={_omega_str(v)}" for k, v in tc.items()]

    cfg_dir = str(Path(cfgpkg.__file__).parent)
    with initialize_config_dir(config_dir=cfg_dir, version_base=None):
        return compose(config_name="unified", overrides=overrides)


def _omega_str(v) -> str:
    """Render a python value as a hydra-override RHS (lists/bools stay literal)."""
    if isinstance(v, bool):
        return "true" if v else "false"
    return str(v)


def _make_env_factory(cfg, reward_fn):
    """Return ``env_factory(task) -> env`` with the sparse reward injected.

    The env class comes from the registry, resolved AFTER activating the patch that
    owns it (``configs/rl.yaml``'s ``patch:`` then ``env:``), so this script is not
    bound to one benchmark.
    """
    env_cls = cfg.resolve_env_class()

    def env_factory(task):
        return env_cls(
            task,
            max_turns=cfg.max_turns,
            step_timeout=cfg.step_timeout,
            init_timeout=cfg.init_timeout,
            reward_fn=reward_fn,
            sandbox_module=cfg.sandbox_module,
        )

    return env_factory


def _load_tasks(limit: int, require_band: bool, cfg):
    """Select training tasks (hard skill filter + difficulty-band ordering).

    The parquet layout comes from ``cfg`` and only from there: the loader has no
    built-in dataset, so a missing ``dataset:`` key raises rather than silently
    selecting rows from somewhere else.
    """
    from ouroboros.rl.data import select_milestone_tasks

    tasks = select_milestone_tasks(
        cfg.task_spec(), limit=limit, require_band=require_band
    )
    if not tasks:
        logger.error(
            "No tasks selected — check dataset.parquet_root / filters in configs/rl.yaml."
        )
    else:
        logger.info("Selected %d milestone tasks; first ids: %s",
                    len(tasks), [t["item_id"] for t in tasks[:8]])
    return tasks


def run_assemble_only(limit: int, require_band: bool) -> int:
    """No-GPU wiring self-check: build_trainer(assemble_only=True) + validate.

    Proves the milestone wiring stands up WITHOUT launching ray/vLLM: real env
    factory, real dataset adaptation, estimator_map, and the worker rollout are
    all constructed. Nothing here touches CUDA.
    """
    from ouroboros.rl import require_rl_enabled
    from ouroboros.rl.backends import RLLMBackend, rllm_available
    from ouroboros.rl.rewards import ExitCodeReward

    cfg = require_rl_enabled()
    reward_fn = ExitCodeReward.from_config(cfg)
    tasks = _load_tasks(limit, require_band, cfg)
    if not tasks:
        return 1

    backend = RLLMBackend(cfg)
    env_factory = _make_env_factory(cfg, reward_fn)

    if not rllm_available():
        # rLLM/veRL/vLLM absent (or rLLM's editable source got wiped). Fall back
        # to a stack-free wiring check: estimator_map + dataset adaptation do NOT
        # import rLLM, so they still prove the config/data adapt correctly. The
        # full assemble (which imports rLLM) is 待环境就绪.
        logger.warning(
            "rLLM training stack NOT importable here — running the stack-free "
            "subset of the wiring check (estimator_map + dataset adapt). Run this "
            "on the training venv (rl_envs/train) with rLLM present for the full "
            "build_trainer(assemble_only=True)."
        )
        # estimator_map is stack-free; _adapt_dataset imports rllm.types.Task so
        # it is deferred to the full check on the stack-present venv.
        est_map = backend._estimator_map()
        print("=== stack-free wiring check ===")
        print("  estimator_map :", est_map)
        print("  dataset_size  :", len(tasks))
        print("  reward (sparse):", cfg.success_reward, cfg.failure_reward, cfg.step_shaping)
        print("  model.path    :", (cfg.backend.get("model") or {}).get("path"))
        print("  n_gpus/nnodes :", cfg.backend.get("trainer"))
        print("  lora          :", cfg.backend.get("lora"))
        ok = est_map.get("worker") == "grpo" and len(tasks) > 0
        print("\nSTACK-FREE CHECK =>", "PASS" if ok else "FAIL")
        return 0 if ok else 1

    # Full assemble: imports rLLM but launches NO GPUs (assemble_only=True).
    wiring = backend.build_trainer(env_factory, tasks, assemble_only=True)
    print("=== assembled wiring (assemble_only=True, GPUs untouched) ===")
    print("  rllm_version   :", wiring["rllm_version"])
    print("  roles wired    :", sorted(wiring["rollouts"].keys()))
    print("  estimator_map  :", wiring["estimator_map"])
    print("  dataset_size   :", wiring["dataset_size"])
    print("  shared_backbone:", wiring["shared_backbone"])
    print("  model.path     :", (cfg.backend.get("model") or {}).get("path"))
    print("  n_gpus/nnodes  :", cfg.backend.get("trainer"))
    print("  lora           :", cfg.backend.get("lora"))
    ok = (
        wiring["estimator_map"].get("worker") == "grpo"
        and wiring["dataset_size"] > 0
        and "worker" in wiring["rollouts"]
        and wiring["shared_backbone"] is True
    )
    print("\nASSEMBLE-ONLY CHECK =>", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def run_train(limit: int, require_band: bool, go: bool) -> int:
    """Construct the LIVE AgentTrainer (spins up ray + vLLM on ALL visible GPUs).

    Only calls trainer.train() when ``go`` is True. Without --go this constructs
    the trainer (a dry construct) and stops, so a mis-invocation does not burn a
    full training run. ALWAYS run scripts/rl_cleanup_gpu.sh afterwards.
    """
    from ouroboros.rl import require_rl_enabled
    from ouroboros.rl.backends import RLLMBackend, rllm_available
    from ouroboros.rl.rewards import ExitCodeReward

    cfg = require_rl_enabled()
    if not rllm_available():
        logger.error(
            "rLLM/veRL/vLLM not importable — cannot train. Use the training venv "
            "(rl_envs/train) with rLLM's editable source present. 待环境就绪."
        )
        return 2

    reward_fn = ExitCodeReward.from_config(cfg)
    tasks = _load_tasks(limit, require_band, cfg)
    if not tasks:
        return 1

    # Build the veRL config (rLLM `unified` base + rl.yaml overrides) and hand it
    # to rLLM's AgentTrainer via the backend's live path. We reuse the backend's
    # wiring (worker rollout + estimator_map + dataset adapt) but pass our
    # composed verl config (backend._construct_agent_trainer only wraps
    # trainer_config, which lacks the unified base compose).
    import rllm
    from rllm.trainer import AgentTrainer
    from rllm.data import Dataset

    backend = RLLMBackend(cfg)
    env_factory = _make_env_factory(cfg, reward_fn)
    worker_flow = backend._make_worker_rollout(env_factory)
    est_map = backend._estimator_map()
    rllm_tasks = backend._adapt_dataset(tasks)
    train_dataset = Dataset(data=rllm_tasks, name="ouro_milestone", split="train")

    @rllm.evaluator
    def ouro_eval(task, episode):
        traj = episode.trajectories[0]
        return float(traj.reward if traj.reward is not None else 0.0)

    verl_cfg = _build_verl_config(cfg, limit)
    logger.info("Constructing AgentTrainer (boots ray + vLLM across ALL visible GPUs)...")
    trainer = AgentTrainer(
        agent_flow=worker_flow,
        evaluator=ouro_eval,
        config=verl_cfg,
        train_dataset=train_dataset,
        backend=str((cfg.backend or {}).get("train_backend", "verl")),
        traj_group_adv_estimator_map=est_map,
    )
    if not go:
        logger.info("Trainer constructed. --go NOT set => NOT calling train(). "
                    "Re-run with --train --go to actually train. "
                    "Then: bash scripts/rl_cleanup_gpu.sh")
        return 0
    logger.warning("Starting trainer.train() — this occupies all visible GPUs. "
                   "Run scripts/rl_cleanup_gpu.sh when it finishes.")
    trainer.train()
    logger.info("train() returned. REMEMBER: bash scripts/rl_cleanup_gpu.sh")
    return 0


def _main() -> int:
    p = argparse.ArgumentParser(description="Milestone-1 real-env Worker RL (isolated, opt-in).")
    p.add_argument("--train", action="store_true",
                   help="construct the live AgentTrainer (boots ray+vLLM on ALL GPUs); "
                        "without it, run the no-GPU wiring self-check")
    p.add_argument("--go", action="store_true",
                   help="with --train: actually call trainer.train() (else just construct)")
    p.add_argument("--limit", type=int, default=40, help="max tasks to select (default 40)")
    p.add_argument("--require-band", action="store_true",
                   help="keep ONLY tasks with history strictly in the 0.2-0.8 band (small set)")
    args = p.parse_args()

    if args.train:
        return run_train(args.limit, args.require_band, args.go)
    return run_assemble_only(args.limit, args.require_band)


if __name__ == "__main__":
    raise SystemExit(_main())
