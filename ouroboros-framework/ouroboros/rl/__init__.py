"""ouroboros.rl — the PHYSICALLY ISOLATED reinforcement-learning scaffold.

Why this package exists (read before touching anything here)
------------------------------------------------------------
The RL path (Worker multi-turn trajectory RL + Manager push bandit, see
technical_report.md ch.7-8) must NEVER be on the pure-inference default import
chain. A deployment that only does eval / chat / dataset scoring must be able to:

  - NOT install rLLM / veRL / vLLM,
  - NOT set any RL flag,

and run byte-for-byte as before.

This package is DATASET-AGNOSTIC and stays in the core on purpose: RL is a general
capability, not a per-dataset patch. A concrete dataset contributes its own
environment through :func:`ouroboros.rl.envs.register_env` from INSIDE its patch
(e.g. ``patch/lifelong_patch/rl/``) and supplies the parquet layout through its
own ``rl.yaml``'s ``dataset:`` block. Nothing here names a benchmark, and the
env registry ships empty. The parquet layout ships in the patch too, as its own
``patch/<name>_patch/rl.yaml`` — the same two-file split as its ``config.yaml``,
so ``configs/rl.yaml`` holds only the switch, the rollout budget, the reward shape
and the training backend.

How isolation is enforced
--------------------------
1. **Nothing in ``ouroboros/`` core imports ``ouroboros.rl``.** Importing this
   package is a deliberate opt-in that only RL entry points (e.g. a future
   ``scripts/run_rl.py``) do. Grep-verifiable: no core module names
   ``ouroboros.rl``.

2. **This ``__init__`` has ZERO heavy imports.** Importing ``ouroboros.rl``
   itself pulls in nothing but stdlib + this package's own light config reader.
   rLLM / veRL / vLLM are imported LAZILY, only inside
   ``ouroboros.rl.backends.*`` at the moment a backend is actually built — so
   ``import ouroboros.rl`` succeeds even when those packages are absent.

3. **A hard runtime switch.** :func:`rl_enabled` is False unless the operator
   flips ``configs/rl.yaml``'s ``enabled: true`` OR sets ``OURO_RL_ENABLED=1``.
   Every RL entry point calls :func:`require_rl_enabled` first, so no rollout /
   env / backend code can run by accident even if someone imports this package.

Together these mean: the RL scaffold can grow freely under this directory
without ever adding a dependency, import, or behavior to the inference path.
"""

from __future__ import annotations

from .config import RLConfig, load_rl_config, rl_enabled, require_rl_enabled

__all__ = [
    "RLConfig",
    "load_rl_config",
    "rl_enabled",
    "require_rl_enabled",
]
