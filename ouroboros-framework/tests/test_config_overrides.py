"""Tests for the dataset-level config-override seam.

A domain patch may carry ``config_overrides`` (a nested ``{section: {key: value}}``
dict) that deep-merges onto the ``configs/`` defaults when the patch is active
— the seam by which e.g. lifelong/skills raise their replan budgets without
editing ``default.yaml``. These tests pin the two halves:

1. ``ouroboros.core.patch`` stores + forwards the overrides opaquely.
2. ``ouroboros.core.config.apply_config_overrides`` deep-merges only the
   declared leaves onto a settings object, leaving every other default intact,
   and cleanly reverts once the patch is cleared / defaults reloaded.
"""

from ouroboros.core import patch
from ouroboros.core.config import OuroborosSettings, apply_config_overrides


def _fresh_settings() -> OuroborosSettings:
    """A settings object built from the real YAML defaults (not the singleton),
    so mutating it in a test never leaks into other tests."""
    return OuroborosSettings.from_yaml()


def test_register_and_read_config_overrides():
    """register_addendums stores config_overrides; the getter returns them."""
    try:
        patch.register_addendums(
            "lifelong",
            {},
            config_overrides={"runtime": {"max_task_replans": 3, "max_steps": 12}},
        )
        assert patch.config_overrides() == {
            "runtime": {"max_task_replans": 3, "max_steps": 12}
        }
    finally:
        patch.clear()


def test_config_overrides_empty_when_no_patch():
    patch.clear()
    assert patch.config_overrides() == {}


def test_config_overrides_empty_when_patch_declares_none():
    """A minimal patch (register with no overrides) => {}."""
    try:
        patch.register_addendums("skills", {})
        assert patch.config_overrides() == {}
    finally:
        patch.clear()


def test_dashboard_port_forwarded_and_defaults_zero():
    """register_addendums stores dashboard_port; getter returns it (0 = default)."""
    try:
        patch.register_addendums("lifelong", {}, dashboard_port=8901)
        assert patch.dashboard_port() == 8901
    finally:
        patch.clear()
    assert patch.dashboard_port() == 0  # no active patch => default


def test_real_patches_load_config_from_their_own_yaml():
    """Each patch package reads its OWN config.yaml (per-domain config lives in
    the patch, not global configs/). Activating it surfaces the declared
    runtime overrides + dashboard port."""
    expected = {
        # (runtime overrides, dashboard_port) per each patch's OWN config.yaml.
        # These are exact-match, so a domain-specific value that gets added to the
        # GLOBAL default.yaml by mistake shows up here as a missing key — which is
        # the point: this test is one of the guards against domain tuning leaking
        # into the shared defaults.
        "lifelong": (
            # max_steps 7 -> 10: this domain's rhythm is inspect/read/write/verify/fix.
            {"max_steps": 10, "max_task_replans": 2, "max_parallel_tasks": 8},
            8901,
        ),
        "skills": (
            # terminal_subtask_extra_steps: the sink subtask (the one that must
            # write the deliverable) gets 30+15 turns while the rest stay at 30.
            # Global default is 0, so this staying here is the guard.
            # max_parallel_tasks stays 4: this one is
            # capped by disk (a rootfs clone per task), not the LLM endpoint.
            {"max_steps": 30, "terminal_subtask_extra_steps": 15,
             "max_task_replans": 2, "max_parallel_tasks": 4},
            8902,
        ),
    }
    for name, (runtime_overrides, port) in expected.items():
        patch.clear()
        patch.activate_patch(name)
        assert patch.dashboard_port() == port, f"{name} port"
        ov = patch.config_overrides()
        assert ov.get("runtime", {}) == runtime_overrides
    patch.clear()


def test_skills_benchmarks_enable_memory_to_skill_promotion():
    """Both generation benchmarks opt into the memory -> skill governance path."""
    for name in ("skills", "skillflow"):
        patch.clear()
        patch.activate_patch(name)
        settings = _fresh_settings()
        apply_config_overrides(patch.config_overrides(), settings)
        governance = settings.manager.evolution.memory_governance
        assert governance.promote_enabled is True
        assert governance.promote_to_evolved_skills is True
    patch.clear()


def test_patch_models_yaml_folds_into_config_overrides():
    """A patch's own models.yaml (≈ configs/models.yaml) is folded into
    config_overrides under `llm`/`embedding` by load_patch_config, so the split
    is purely at the FILE level.

    What this pins is the PAIRING, not either leaf on its own: a key carries
    permission for its own models only, so default_model and api_key_env have to
    move together or the run fails with "no model permission".

    Backend in play: modelhub crawl (Flash pair): provider stays azure,
    api_version set.
    """
    flash_pair = ("gemini-3.5-flash", "OURO_LLM_API_KEY_2")
    for name in ("lifelong", "skills"):
        patch.clear()
        patch.activate_patch(name)
        llm_ov = patch.config_overrides().get("llm", {})
        assert (llm_ov.get("default_model"), llm_ov.get("api_key_env")) == flash_pair, name
    patch.clear()


def test_apply_overrides_only_touches_declared_leaves():
    settings = _fresh_settings()
    default_task = settings.runtime.max_task_replans
    default_depth = settings.runtime.max_plan_depth
    default_max_steps = settings.runtime.max_steps
    default_parallel = settings.runtime.max_parallel_tasks

    apply_config_overrides({"runtime": {"max_task_replans": default_task + 5}}, settings)

    # Declared leaf overridden...
    assert settings.runtime.max_task_replans == default_task + 5
    # ...every other runtime default preserved.
    assert settings.runtime.max_plan_depth == default_depth
    assert settings.runtime.max_steps == default_max_steps
    assert settings.runtime.max_parallel_tasks == default_parallel


def test_apply_overrides_multiple_leaves():
    settings = _fresh_settings()
    apply_config_overrides(
        {"runtime": {"max_task_replans": 7, "max_steps": 4}}, settings
    )
    assert settings.runtime.max_task_replans == 7
    assert settings.runtime.max_steps == 4


def test_repository_default_is_conservative_until_paired_canary():
    settings = _fresh_settings()
    assert settings.runtime.protect_handoff is True
    assert settings.worker.executor.observe_tool_result_reuse is True
    # Exception to the conservative default: frozen runs record contribution
    # markers, and this pass is what produces them.
    assert settings.judge.asset_pass_in_readonly is True
    assert settings.manager.retrieval.skill_inject_max_tokens == 8192
    assert settings.runtime.compact_task_context is False
    assert settings.judge.compact_asset_evidence is False
    assert settings.judge.compact_task_grade_evidence is False


def test_apply_overrides_deep_nested_leaf():
    """A deeply nested leaf (manager.evolution.freeze_assets.tools) is merged
    without clobbering its sibling sub-models — the mechanism lifelong uses to
    unfreeze tool/skill creation for itself only. Regression guard: a shallow
    merge here would replace manager.evolution with a raw dict and break reads."""
    settings = _fresh_settings()
    # Start from the frozen default so the flip is observable.
    settings.manager.evolution.freeze_assets.tools = True
    settings.manager.evolution.freeze_assets.skills = True
    merge_cos = settings.manager.evolution.skill_distill.merge_cosine
    gov_interval = settings.manager.evolution.memory_governance.interval

    apply_config_overrides(
        {"manager": {"evolution": {"freeze_assets": {"tools": False, "skills": False}}}},
        settings,
    )

    fa = settings.manager.evolution.freeze_assets
    assert fa.tools is False and fa.skills is False
    assert fa.memory is False  # untouched leaf keeps its default
    # Sibling sub-models under evolution survive the deep merge.
    assert settings.manager.evolution.skill_distill.merge_cosine == merge_cos
    assert settings.manager.evolution.memory_governance.interval == gov_interval


def test_apply_overrides_empty_is_noop():
    settings = _fresh_settings()
    before = settings.runtime.max_task_replans
    apply_config_overrides({}, settings)
    assert settings.runtime.max_task_replans == before


def test_apply_overrides_unknown_section_ignored():
    settings = _fresh_settings()
    before = settings.runtime.max_task_replans
    # Should not raise; just warn + skip.
    apply_config_overrides({"nonexistent_section": {"foo": 1}}, settings)
    assert settings.runtime.max_task_replans == before


def test_reloading_defaults_reverts_override():
    """The override mutates a settings instance; a fresh from_yaml() (the moral
    equivalent of clearing the patch and reloading) is back to defaults."""
    settings = _fresh_settings()
    baseline = settings.runtime.max_task_replans
    apply_config_overrides({"runtime": {"max_task_replans": baseline + 9}}, settings)
    assert settings.runtime.max_task_replans == baseline + 9
    reverted = _fresh_settings()
    assert reverted.runtime.max_task_replans == baseline


def test_end_to_end_patch_to_settings():
    """The wiring run_eval uses: activate-time overrides -> apply -> settings."""
    settings = _fresh_settings()
    baseline = settings.runtime.max_task_replans
    try:
        patch.register_addendums(
            "lifelong",
            {},
            config_overrides={"runtime": {"max_task_replans": baseline + 2}},
        )
        apply_config_overrides(patch.config_overrides(), settings)
        assert settings.runtime.max_task_replans == baseline + 2
    finally:
        patch.clear()
    # After clear, a no-op apply leaves the (already-mutated) settings alone,
    # but a fresh load is back to baseline — patches never persist to YAML.
    assert _fresh_settings().runtime.max_task_replans == baseline
