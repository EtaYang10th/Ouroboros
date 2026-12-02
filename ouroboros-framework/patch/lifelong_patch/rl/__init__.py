"""LifelongAgentBench's RL contributions to the (dataset-agnostic) core scaffold.

The RL scaffold itself lives in the core (``ouroboros.rl``) because driving an
interactive environment, scoring by a grader's exit code and handing trajectories
to a training backend are general capabilities — any benchmark, including an
internal one, plugs into them. What is NOT general is the CONCRETE environment: a
rootless-sandbox bash env whose task rows come from LifelongAgentBench's
os_interaction parquet is this dataset's knowledge, so it ships here.

The seam is the core env registry: :func:`ouroboros.rl.envs.register_env` maps a
name to a lazy loader, and ``configs/rl.yaml``'s ``env:`` selects one by name.
This package's :func:`register` performs that registration; the patch's top-level
``__init__`` calls it at import time, so activating the lifelong patch is what
makes ``env: lifelong_os`` resolvable. Nothing in the core mentions this dataset.

Registration is LAZY: the loader closure is stored, not called, so importing this
package costs nothing — the env module (and hence pyarrow/sandbox use) is only
imported if the run actually selects ``lifelong_os``.
"""

from __future__ import annotations

#: The name ``configs/rl.yaml``'s ``env:`` must carry to select this env.
ENV_NAME = "lifelong_os"


def _load_lifelong_os_env() -> type:
    """Import and return the env CLASS (called lazily on first get_env)."""
    from .envs.lifelong_os import LifelongOSEnv

    return LifelongOSEnv


def register() -> None:
    """Register this patch's interactive env with the core RL registry.

    Safe to call repeatedly: ``register_env`` replaces an existing entry under
    the same name, so re-activating the patch (which reloads the package) is
    idempotent. Importing ``ouroboros.rl.envs`` here is cheap — that module is
    stdlib-only and never pulls the training stack.
    """
    from ouroboros.rl.envs import register_env

    register_env(ENV_NAME, _load_lifelong_os_env)


__all__ = ["ENV_NAME", "register"]
