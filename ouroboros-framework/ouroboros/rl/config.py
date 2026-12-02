"""RL scaffold configuration + the hard isolation switch.

Deliberately dependency-light: stdlib + PyYAML (already a core dep) only. This
module is safe to import with rLLM/veRL/vLLM ABSENT — it never touches them.

The switch has three inputs, in precedence order:
  1. ``OURO_RL_ENABLED`` env var, if set: "1"/"true"/"yes"/"on" => ON,
     "0"/"false"/"no"/"off" => OFF. This wins over the file so an operator can
     force the state without editing YAML (e.g. in CI or a one-off run).
  2. ``configs/rl.yaml``'s top-level ``enabled:`` flag.
  3. Default: OFF.

Because the core never imports this module, the *pure-inference* path is
unaffected regardless of the switch — the switch only guards code that lives
under ``ouroboros.rl`` and is reached exclusively through RL entry points.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)

# configs/rl.yaml lives next to the other configs. Layout:
#   <root>/ouroboros/rl/config.py -> <root>/configs/rl.yaml
_FRAMEWORK_ROOT = Path(__file__).resolve().parent.parent.parent
_CONFIG_PATH = _FRAMEWORK_ROOT / "configs" / "rl.yaml"

#: A patch's own RL config, mirroring how ``configs/rl.yaml`` sits beside
#: ``configs/default.yaml``: ``patch/<name>_patch/rl.yaml`` is the dataset half of
#: the RL config, exactly as ``patch/<name>_patch/config.yaml`` is the dataset half
#: of the runtime config. See :func:`load_patch_rl_config`.
_PATCH_CONFIG_NAME = "rl.yaml"

#: Sections a patch's ``rl.yaml`` may supply. Both are DATASET knowledge:
#: ``dataset`` names the benchmark's parquet layout and columns, ``env_config``
#: points at files the patch itself ships. Everything else in the global file
#: (the switch, the backend, the model, the GPU topology) is deployment
#: infrastructure and stays there.
_PATCH_SECTIONS = ("dataset", "env_config")

_TRUE = {"1", "true", "yes", "on"}
_FALSE = {"0", "false", "no", "off"}


def _env_switch() -> Optional[bool]:
    """Return True/False from OURO_RL_ENABLED, or None when unset/unrecognized."""
    raw = os.environ.get("OURO_RL_ENABLED")
    if raw is None:
        return None
    val = raw.strip().lower()
    if val in _TRUE:
        return True
    if val in _FALSE:
        return False
    logger.warning("OURO_RL_ENABLED=%r not recognized; ignoring.", raw)
    return None


def load_patch_rl_config(patch_name: str) -> dict[str, Any]:
    """Read ``patch/<patch_name>_patch/rl.yaml``, or ``{}``.

    The dataset half of the RL config lives in the patch that owns the benchmark,
    for the same reason its replan budget does: ``parquet_root``, the column
    names, the excluded-skill list and the sandbox path are all facts about ONE
    benchmark, and a global file listing them made the scaffold look bound to it.

    Only :data:`_PATCH_SECTIONS` are read; anything else in the file is ignored
    rather than silently merged, so a patch cannot reach into the training
    backend or flip the isolation switch. A missing or malformed file degrades to
    ``{}`` — the global file then supplies whatever it supplied before.
    """
    if not patch_name:
        return {}
    path = _FRAMEWORK_ROOT / "patch" / f"{patch_name}_patch" / _PATCH_CONFIG_NAME
    if not path.is_file():
        return {}
    try:
        import yaml  # local import: keep module import cheap

        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except Exception as e:  # noqa: BLE001 — a bad patch file must not break isolation
        logger.warning("Could not read patch RL config %s: %s (ignoring).", path, e)
        return {}
    if not isinstance(data, dict):
        return {}
    out: dict[str, Any] = {}
    for section in _PATCH_SECTIONS:
        value = data.get(section)
        if isinstance(value, dict) and value:
            out[section] = dict(value)
    ignored = sorted(set(data) - set(_PATCH_SECTIONS))
    if ignored:
        logger.warning(
            "Patch RL config %s: ignoring key(s) %s — a patch may only supply %s "
            "(the training backend and the isolation switch stay global).",
            path, ignored, list(_PATCH_SECTIONS),
        )
    return out


@dataclass
class RLConfig:
    """Parsed ``configs/rl.yaml`` (all fields defaulted so a missing file works).

    Only the RL scaffold reads this. Kept a plain dataclass (not pydantic) so
    this module has no import-time coupling to ``ouroboros.core.config`` and can
    be loaded in a bare RL environment.
    """

    enabled: bool = False
    #: Which registered environment to drive (see ouroboros.rl.envs.get_env).
    #: No default benchmark: naming one here would make the scaffold look tied to
    #: it. An empty value means "not configured" and the entry point must say so.
    env: str = ""
    #: Which domain patch OWNS ``env`` — the ``<patch>_patch`` package's short
    #: name, same spelling as ``configs/datasets.yaml``'s ``patch:``. Concrete envs
    #: live in their dataset's patch and register themselves on import, so this
    #: must be activated BEFORE ``env`` is resolved — see
    #: :meth:`resolve_env_class`. Empty => no patch to activate, meaning ``env``
    #: must have been registered by some other means (e.g. a test).
    patch: str = ""
    rollout: dict[str, Any] = field(default_factory=dict)
    reward: dict[str, Any] = field(default_factory=dict)
    backend: dict[str, Any] = field(default_factory=dict)
    #: Where the task rows live + which columns carry what. Consumed by
    #: ouroboros.rl.data.ParquetTaskSpec.from_config, which REQUIRES the keys that
    #: decide which rows get selected — an empty block is an error, not a default.
    #: Supplied by the OWNING PATCH's ``rl.yaml`` (see
    #: :func:`load_patch_rl_config`); the global file may override single leaves.
    dataset: dict[str, Any] = field(default_factory=dict)
    #: Per-env knobs passed to the env constructor (e.g. sandbox_module). Same
    #: two-file split as ``dataset``: patch-supplied, globally overridable.
    env_config: dict[str, Any] = field(default_factory=dict)

    # ---- convenience accessors (typed getters with sane fallbacks) ----
    @property
    def max_turns(self) -> int:
        return int(self.rollout.get("max_turns", 8))

    @property
    def sandbox_module(self) -> Optional[str]:
        """Optional override for the env's sandbox implementation path."""
        val = self.env_config.get("sandbox_module")
        return str(val) if val else None

    def task_spec(self):
        """Build the parquet task spec from the ``dataset:`` block.

        Raises ``ouroboros.rl.data.MissingDatasetConfig`` when a row-selecting key
        is absent, rather than falling back to any built-in layout.
        """
        from ouroboros.rl.data import ParquetTaskSpec

        return ParquetTaskSpec.from_config(self.dataset)

    def activate_patch(self):
        """Import the patch named by ``patch:`` so its RL envs register.

        This is the ORDERING guarantee the env registry needs: the registry ships
        empty and a concrete env only appears once its owning patch package has
        been imported, so every entry point must do this before touching ``env:``.
        Returns the ``PatchInfo`` (or None when no patch is configured).

        Importing ``ouroboros.core.patch`` here does NOT break RL isolation — the
        dependency runs patch-ward (RL -> core), never core -> RL.
        """
        if not self.patch:
            return None
        from ouroboros.core.patch import activate_patch

        return activate_patch(self.patch)

    def resolve_env_class(self) -> type:
        """Activate the owning patch, then return the env class for ``env:``.

        The single correct order in one place, so no entry point can get it wrong.
        A missing ``env:`` is reported here rather than as a lookup failure for
        the empty name.
        """
        from ouroboros.rl.envs import get_env

        if not str(self.env or "").strip():
            raise ValueError(
                "configs/rl.yaml has no `env:` — RL needs an interactive "
                "environment to drive. Set `env:` to a name some patch registers "
                "(and `patch:` to that patch), e.g.\n\n  patch: \"<patch name>\"\n"
                "  env: \"<env name>\""
            )
        self.activate_patch()
        return get_env(self.env)

    @property
    def step_timeout(self) -> int:
        return int(self.rollout.get("step_timeout", 180))

    @property
    def init_timeout(self) -> int:
        return int(self.rollout.get("init_timeout", 120))

    @property
    def success_reward(self) -> float:
        return float(self.reward.get("success_reward", 1.0))

    @property
    def failure_reward(self) -> float:
        return float(self.reward.get("failure_reward", 0.0))

    @property
    def step_shaping(self) -> float:
        return float(self.reward.get("step_shaping", 0.0))


def load_rl_config(path: Optional[Path] = None) -> RLConfig:
    """Load ``configs/rl.yaml`` into an :class:`RLConfig`.

    A missing/empty/malformed file degrades to defaults (RL OFF) rather than
    raising — the isolation guarantee must hold even with no RL config present.
    The ``OURO_RL_ENABLED`` env override is folded into ``enabled`` here so all
    readers see one consistent value.
    """
    cfg_path = path or _CONFIG_PATH
    data: dict[str, Any] = {}
    if cfg_path.is_file():
        try:
            import yaml  # local import: keep module import cheap

            data = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
        except Exception as e:  # noqa: BLE001 — a bad file must not break isolation
            logger.warning("Could not read RL config %s: %s (using defaults).", cfg_path, e)
            data = {}

    # The dataset half of the config comes from the patch that owns the
    # benchmark; the global file may still override individual leaves (an
    # operator pointing a run at a different parquet root, say), so patch values
    # go in FIRST and the global file wins on any key it repeats.
    patch_name = str(data.get("patch", "") or "")
    patch_data = load_patch_rl_config(patch_name)

    def _section(name: str) -> dict[str, Any]:
        merged = dict(patch_data.get(name, {}) or {})
        merged.update(dict(data.get(name, {}) or {}))
        return merged

    cfg = RLConfig(
        enabled=bool(data.get("enabled", False)),
        env=str(data.get("env", "") or ""),
        patch=patch_name,
        rollout=dict(data.get("rollout", {}) or {}),
        reward=dict(data.get("reward", {}) or {}),
        backend=dict(data.get("backend", {}) or {}),
        dataset=_section("dataset"),
        env_config=_section("env_config"),
    )

    override = _env_switch()
    if override is not None:
        cfg.enabled = override
    return cfg


def rl_enabled() -> bool:
    """True iff RL is switched ON (env override wins over the file)."""
    return load_rl_config().enabled


def require_rl_enabled() -> RLConfig:
    """Return the RLConfig, or raise if RL is not enabled.

    Every RL entry point (rollout, env build, backend build, training driver)
    MUST call this first. It is the runtime guard that makes "default = no RL"
    impossible to bypass by accident: even a stray ``import ouroboros.rl`` plus a
    direct call into a rollout will stop here unless the operator has explicitly
    opted in.
    """
    cfg = load_rl_config()
    if not cfg.enabled:
        raise RuntimeError(
            "Ouroboros RL is DISABLED. This code path is opt-in and physically "
            "isolated from pure inference. To enable it, set enabled: true in "
            "configs/rl.yaml OR export OURO_RL_ENABLED=1. (If you did not intend "
            "to run RL, you are on the wrong code path — pure inference never "
            "reaches here.)"
        )
    return cfg
