"""Tests for the reasoning-control dialect seam (LLMClient._adapt_thinking).

Callers author reasoning budgets in ONE dialect — the gemini shape
``{"budget_tokens": N}`` that ExecutorConfig/JudgeConfig/EvolutionConfig all build
— and the client translates per backend.

Why this seam has to exist: Ark accepts ``budget_tokens`` with HTTP 200 and then
ignores it. Measured on dola-seed-2.0-lite-260428 via ep-20260813230226-mg95d, a
256-token budget still spent ~900 reasoning tokens. A silently-dropped budget is
worse than a rejected one, so the translation is pinned here.
"""

import pytest

from ouroboros.core.config import LLMConfig
from ouroboros.core.llm import LLMClient


def _cfg(dialect: str) -> LLMConfig:
    return LLMConfig(
        provider="openai",
        default_model="m",
        temperature=0.7,
        max_tokens=1024,
        timeout=300,
        api_version="",
        thinking=None,
        nonproductive_max_retries=2,
        max_retries=3,
        reasoning_dialect=dialect,
    )


def test_default_dialect_is_gemini_and_passes_through_verbatim():
    """The modelhub crawl host takes the budget dict as-is; nothing may reshape it."""
    cfg = _cfg("gemini")
    assert LLMConfig(
        provider="azure", default_model="m", temperature=0.7, max_tokens=1, timeout=1,
        api_version="", thinking=None, nonproductive_max_retries=0, max_retries=1,
    ).reasoning_dialect == "gemini"

    spec = {"include_thoughts": False, "budget_tokens": 1024}
    assert LLMClient._adapt_thinking(spec, cfg) == {"thinking": spec}


@pytest.mark.parametrize(
    "budget,effort",
    [
        (512, "low"),
        (1023, "low"),
        (1024, "medium"),
        (4095, "medium"),
        (4096, "high"),
        (8192, "high"),
    ],
)
def test_ark_maps_budget_to_effort_tier(budget, effort):
    """Ark has no token-level cap, so a budget becomes the nearest coarse tier.

    The tiers are the ONLY values Ark accepts; an out-of-set value is a hard 400.
    """
    out = LLMClient._adapt_thinking({"budget_tokens": budget}, _cfg("ark"))
    assert out == {"thinking": {"type": "enabled"}, "reasoning_effort": effort}
    assert out["reasoning_effort"] in ("minimal", "low", "medium", "high")


def test_ark_zero_budget_disables_thinking():
    """budget_tokens: 0 is the one budget with an exact Ark translation."""
    out = LLMClient._adapt_thinking({"budget_tokens": 0}, _cfg("ark"))
    assert out == {"thinking": {"type": "disabled"}}


def test_ark_never_emits_budget_tokens():
    """The whole point: the field Ark silently drops must not survive translation.

    It would otherwise look configured while doing nothing.
    """
    for budget in (0, 1, 512, 4096, 100000):
        out = LLMClient._adapt_thinking({"budget_tokens": budget}, _cfg("ark"))
        assert "budget_tokens" not in out.get("thinking", {})
        assert "budget_tokens" not in out


def test_translation_applies_to_the_caller_supplied_extra_body():
    """The seam has to sit where the callers actually are.

    Executor/judge/manager do NOT pass ``thinking=``; they pass
    ``extra_body={"thinking": {"budget_tokens": N}}``. If _build_params only looked
    at config.thinking, every per-phase budget would reach Ark in the gemini shape
    and be dropped, which is exactly the bug this guards.
    """
    client = LLMClient.__new__(LLMClient)  # no settings/network needed
    ark = _cfg("ark")
    client._default_config = ark
    client._role_configs = {}
    client._api_key = "k"
    client._base_url = "http://host/api/v3"
    client._default_model = "ep-x"

    params = client._build_params(
        [{"role": "user", "content": "hi"}],
        extra_body={"thinking": {"budget_tokens": 8192}, "custom_flag": 7},
    )
    assert params["extra_body"]["reasoning_effort"] == "high"
    assert params["extra_body"]["thinking"] == {"type": "enabled"}
    # The dropped-on-Ark field must be gone...
    assert "budget_tokens" not in str(params["extra_body"])
    # ...and unrelated caller keys must survive the rewrite.
    assert params["extra_body"]["custom_flag"] == 7
    # openai route: no azure-only api_version.
    assert "api_version" not in params


def test_no_thinking_anywhere_emits_no_extra_body():
    """Absent any budget, requests stay byte-for-byte as before."""
    client = LLMClient.__new__(LLMClient)
    client._default_config = _cfg("ark")
    client._role_configs = {}
    client._api_key = "k"
    client._base_url = "http://host/api/v3"
    client._default_model = "ep-x"

    params = client._build_params([{"role": "user", "content": "hi"}])
    assert "extra_body" not in params


def test_ark_spec_without_budget_keeps_thinking_on():
    """A non-budget spec must not accidentally turn reasoning OFF.

    seed-2.0-lite leans on its chain of thought; silently disabling it would be a
    quality regression, so the no-budget case pins thinking explicitly ON.
    """
    out = LLMClient._adapt_thinking({"include_thoughts": False}, _cfg("ark"))
    assert out == {"thinking": {"type": "enabled"}}
