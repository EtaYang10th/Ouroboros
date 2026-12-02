"""Isolation + switch tests for the ouroboros.rl scaffold.

These guard the ONE hard requirement: the RL path is physically isolated from
pure inference. Concretely:

  1. The pure-inference core does NOT import ouroboros.rl (grep-level check over
     the core package source).
  2. Importing ouroboros.rl (and its submodules) does NOT require or import
     rLLM/veRL/vLLM — it works with them absent (as on this box).
  3. The switch defaults to OFF; require_rl_enabled() raises unless explicitly
     enabled; OURO_RL_ENABLED overrides the file.

All hermetic — no sandbox, no LLM, no training stack.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_FRAMEWORK_ROOT = Path(__file__).resolve().parent.parent
_CORE_PKG = _FRAMEWORK_ROOT / "ouroboros"


# --------------------------------------------------------------------------
# 1. The pure-inference core never references ouroboros.rl.
# --------------------------------------------------------------------------
def test_core_does_not_import_rl():
    """No module under ouroboros/ (excluding ouroboros/rl itself) mentions
    ouroboros.rl — so the inference import chain can never pull the RL path in."""
    offenders = []
    for py in _CORE_PKG.rglob("*.py"):
        # Skip the RL package itself (it is allowed to import itself).
        if "rl" in py.relative_to(_CORE_PKG).parts[:1]:
            continue
        text = py.read_text(encoding="utf-8")
        if "ouroboros.rl" in text or "from .rl" in text or "import rl" in text.replace("import rllm", ""):
            # be precise: only flag a real reference to the rl package
            if "ouroboros.rl" in text:
                offenders.append(str(py.relative_to(_FRAMEWORK_ROOT)))
    assert not offenders, f"Core modules must not import ouroboros.rl: {offenders}"


# --------------------------------------------------------------------------
# 2. Importing the RL scaffold does not pull in rLLM/veRL/vLLM.
# --------------------------------------------------------------------------
def test_importing_rl_does_not_import_training_stack():
    """Importing the whole RL surface — core scaffold, a patch-supplied env, and
    the availability probe — must leave rllm/verl/vllm absent from sys.modules,
    so the scaffold stays usable on an inference-only box.

    Merged from three tests that each imported a different subset and then
    repeated the same `heavy not in sys.modules` loop; the assertion is only
    meaningful once, over the widest import set.
    """
    # Core scaffold surface.
    import ouroboros.rl  # noqa: F401
    import ouroboros.rl.backends  # noqa: F401
    import ouroboros.rl.backends.rllm_backend  # noqa: F401
    import ouroboros.rl.config  # noqa: F401
    import ouroboros.rl.data  # noqa: F401
    import ouroboros.rl.envs  # noqa: F401
    import ouroboros.rl.envs.base  # noqa: F401
    import ouroboros.rl.rewards  # noqa: F401
    import ouroboros.rl.rollout  # noqa: F401
    # A concrete env living in its dataset's patch, plus its registration path.
    import patch.lifelong_patch.rl  # noqa: F401
    import patch.lifelong_patch.rl.envs.lifelong_os  # noqa: F401

    # The probe must answer without importing anything heavy either.
    from ouroboros.rl.backends import rllm_available

    rllm_available()

    for heavy in ("rllm", "verl", "vllm"):
        assert heavy not in sys.modules, (
            f"Importing the RL surface must NOT import {heavy!r} (it did — the "
            f"isolation contract is broken)."
        )


def test_backend_build_raises_clear_error_without_stack():
    """Building the rLLM backend on a stackless box raises a precise, actionable
    ImportError (待环境就绪) rather than a cryptic failure."""
    from ouroboros.rl.backends import RLLMBackend
    from ouroboros.rl.config import RLConfig

    backend = RLLMBackend(RLConfig(enabled=True))
    with pytest.raises(ImportError) as ei:
        backend.build_trainer(lambda t: None, [])
    msg = str(ei.value)
    assert "rllm" in msg.lower()
    assert "待环境就绪" in msg


# --------------------------------------------------------------------------
# 3. The switch: default OFF, env override wins.
# --------------------------------------------------------------------------
def test_switch_defaults_off(monkeypatch):
    monkeypatch.delenv("OURO_RL_ENABLED", raising=False)
    from ouroboros.rl.config import load_rl_config

    # The shipped configs/rl.yaml has enabled: false.
    assert load_rl_config().enabled is False


def test_require_rl_enabled_raises_when_off(monkeypatch):
    monkeypatch.setenv("OURO_RL_ENABLED", "0")
    from ouroboros.rl import require_rl_enabled

    with pytest.raises(RuntimeError) as ei:
        require_rl_enabled()
    assert "DISABLED" in str(ei.value)


def test_env_override_enables(monkeypatch):
    """The public seam: env=1 flips rl_enabled and require_rl_enabled stops raising."""
    monkeypatch.setenv("OURO_RL_ENABLED", "1")
    from ouroboros.rl import require_rl_enabled, rl_enabled

    assert rl_enabled() is True
    cfg = require_rl_enabled()  # must not raise
    assert cfg.enabled is True


def test_env_override_beats_file(monkeypatch):
    """OURO_RL_ENABLED=0 forces OFF even if the file said true (and vice versa)."""
    from ouroboros.rl.config import RLConfig, _env_switch

    monkeypatch.setenv("OURO_RL_ENABLED", "0")
    assert _env_switch() is False
    monkeypatch.setenv("OURO_RL_ENABLED", "true")
    assert _env_switch() is True
    monkeypatch.delenv("OURO_RL_ENABLED", raising=False)
    assert _env_switch() is None
    # RLConfig default is off regardless.
    assert RLConfig().enabled is False


# --------------------------------------------------------------------------
# 4. The dataset half of the RL config lives in the OWNING PATCH.
# --------------------------------------------------------------------------
def _write_global(tmp_path, payload):
    import yaml

    path = tmp_path / "rl.yaml"
    path.write_text(yaml.safe_dump(payload))
    return path


def test_dataset_block_comes_from_the_owning_patch(tmp_path):
    """A global file naming only `patch:` still gets a complete task spec.

    The parquet root, the column names and the excluded-skill list are facts
    about ONE benchmark, so they ship with it. A global file listing them made
    the scaffold look bound to that benchmark.
    """
    from ouroboros.rl.config import load_rl_config

    cfg = load_rl_config(_write_global(
        tmp_path, {"enabled": False, "patch": "lifelong", "env": "lifelong_os"}
    ))
    spec = cfg.task_spec()  # must not raise: every required key came from the patch
    assert spec.parquet_root and spec.subset and spec.item_id_prefix
    assert cfg.sandbox_module, "env_config also comes from the patch"


def test_global_file_can_override_one_leaf(tmp_path):
    """An operator can retarget a single key without editing the patch."""
    from ouroboros.rl.config import load_rl_config

    cfg = load_rl_config(_write_global(tmp_path, {
        "enabled": False, "patch": "lifelong", "env": "lifelong_os",
        "dataset": {"subset": "other_subset"},
    }))
    assert cfg.dataset["subset"] == "other_subset"
    # Everything it did NOT name still comes from the patch.
    assert cfg.dataset["item_id_prefix"]
    assert cfg.dataset["parquet_root"]


def test_patch_cannot_flip_the_switch_or_touch_the_backend(tmp_path, monkeypatch):
    """Only `dataset` / `env_config` are read out of a patch's rl.yaml.

    The isolation switch and the training backend are deployment decisions; a
    dataset package must not be able to enable RL or redirect training.
    """
    import yaml

    import ouroboros.rl.config as rl_config

    patch_dir = tmp_path / "patch" / "rogue_patch"
    patch_dir.mkdir(parents=True)
    (patch_dir / "rl.yaml").write_text(yaml.safe_dump({
        "enabled": True,
        "backend": {"name": "elsewhere"},
        "dataset": {"subset": "fine"},
    }))
    monkeypatch.setattr(rl_config, "_FRAMEWORK_ROOT", tmp_path)

    got = rl_config.load_patch_rl_config("rogue")
    assert got == {"dataset": {"subset": "fine"}}


def test_missing_patch_config_degrades_to_empty(monkeypatch, tmp_path):
    """No patch file => the global file supplies whatever it supplied before."""
    import ouroboros.rl.config as rl_config

    monkeypatch.setattr(rl_config, "_FRAMEWORK_ROOT", tmp_path)
    assert rl_config.load_patch_rl_config("absent") == {}
    assert rl_config.load_patch_rl_config("") == {}


def test_malformed_patch_config_does_not_break_isolation(monkeypatch, tmp_path):
    """A broken patch file must not raise through the config loader."""
    import ouroboros.rl.config as rl_config

    patch_dir = tmp_path / "patch" / "broken_patch"
    patch_dir.mkdir(parents=True)
    (patch_dir / "rl.yaml").write_text("dataset: [not, a, mapping\n  bad: yaml:")
    monkeypatch.setattr(rl_config, "_FRAMEWORK_ROOT", tmp_path)

    assert rl_config.load_patch_rl_config("broken") == {}


def test_dataset_keys_are_not_duplicated_across_the_two_files():
    """The split must be a MOVE, not a copy: a stale duplicate would drift.

    configs/rl.yaml may override a leaf deliberately, but the shipped file must
    not re-state the block it delegated — two sources of truth for parquet_root
    is exactly the coupling this split removes.
    """
    import yaml

    global_cfg = yaml.safe_load(
        (_FRAMEWORK_ROOT / "configs" / "rl.yaml").read_text(encoding="utf-8")
    ) or {}
    assert "dataset" not in global_cfg
    assert "env_config" not in global_cfg
    patch_cfg = yaml.safe_load(
        (_FRAMEWORK_ROOT / "patch" / "lifelong_patch" / "rl.yaml").read_text(encoding="utf-8")
    ) or {}
    assert set(patch_cfg) == {"dataset", "env_config"}
