"""Interactive RL environments (execute-and-observe closed loop) + their registry.

Each environment exposes a minimal Gym-like contract — ``reset()`` and
``step()`` — that a Worker rollout drives and that a training backend can wrap.

DATASET-AGNOSTIC BY CONSTRUCTION. This package defines the CONTRACT
(:class:`InteractiveEnv`) and a name -> class registry; it does not know which
datasets exist, and the registry starts EMPTY. Concrete environments live in the
domain patch that owns their benchmark (e.g. ``patch/lifelong_patch/rl/envs/``)
and register themselves when that patch is activated; ``configs/rl.yaml``'s
``env:`` then selects one by name. That keeps RL a general capability (any
benchmark, including an internal one, can plug in an env) instead of hardcoding
one benchmark into the core.

Consequence an entry point must respect: ACTIVATE THE PATCH BEFORE RESOLVING THE
ENV NAME. Nothing is registered until the owning patch has been imported, so a
``get_env`` call that runs first sees an empty registry.

Nothing here imports rLLM/veRL/vLLM — an environment is pure Python plus
whatever sandbox it chooses, so it is testable without the training stack.
"""

from __future__ import annotations

from typing import Callable

from .base import EnvStep, InteractiveEnv

#: name -> zero-arg factory returning the env CLASS. A factory (not the class
#: itself) so registering never forces an import of the env's dependencies.
_REGISTRY: dict[str, Callable[[], type]] = {}


class EnvNotRegistered(KeyError):
    """Raised by :func:`get_env` for a name no patch has registered.

    Subclasses KeyError so an ``except KeyError`` written against the older
    behavior still catches it, while giving callers a specific type to match.
    """

    def __str__(self) -> str:
        # KeyError.__str__ is repr(args[0]), which quotes the text and escapes
        # newlines — unreadable for a multi-line actionable message.
        return str(self.args[0]) if self.args else ""


def register_env(name: str, loader: Callable[[], type]) -> None:
    """Register an environment class under ``name``.

    ``loader`` is called lazily on first :func:`get_env`, so an env whose module
    pulls in heavy or dataset-specific machinery costs nothing until selected.
    Re-registering the same name replaces the entry (idempotent reload).
    """
    if not name:
        raise ValueError("register_env: name must be non-empty")
    _REGISTRY[str(name)] = loader


def get_env(name: str) -> type:
    """Return the env class registered under ``name``.

    Raises :class:`EnvNotRegistered` naming what IS registered. The two likely
    causes are a typo in ``configs/rl.yaml``'s ``env:`` and a patch that was
    never activated (envs only appear once their owning patch is imported), so
    the message covers both instead of leaving a bare KeyError.
    """
    key = str(name or "").strip()
    if key not in _REGISTRY:
        raise EnvNotRegistered(_unknown_env_message(name))
    return _REGISTRY[key]()


def _unknown_env_message(name: str) -> str:
    """Build the actionable 'no such env' text (shared with entry points)."""
    known = ", ".join(sorted(_REGISTRY))
    if known:
        return (
            f"Unknown RL env '{name}'. Currently registered: {known}. "
            f"Either configs/rl.yaml's `env:` has a typo, or the patch owning "
            f"'{name}' was not activated — set `patch:` in configs/rl.yaml to the "
            f"patch that registers it."
        )
    return (
        f"Unknown RL env '{name}': NO env is registered at all. Concrete "
        f"environments ship inside a domain patch (patch/<name>_patch/rl/) and "
        f"register themselves only when that patch is activated. Set `patch:` in "
        f"configs/rl.yaml to the patch that owns '{name}', so the entry point "
        f"activates it before resolving `env:`."
    )


__all__ = [
    "EnvStep",
    "EnvNotRegistered",
    "InteractiveEnv",
    "register_env",
    "get_env",
]
