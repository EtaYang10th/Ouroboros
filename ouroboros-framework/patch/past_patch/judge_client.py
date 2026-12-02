"""The LLM judge PAST-Bench's graders expect, on this framework's LLM stack.

WHY THIS EXISTS
---------------
``verifier_adapter`` used to pass ``judge=None`` on the reasoning that
``communication`` (the judge's own dimension) is absent from upstream's
``task_score``. That reasoning is right about ``communication`` and wrong about the
SCORE, because five of the seven graders fold the judge into ``completion`` before
the formula ever runs::

    completion = 0.85 * completion + 0.15 * judge_score

and ``_judge_score`` returns **0.0** when no judge is supplied — not "skip the
blend". So passing None does not opt out of the judge, it scores the judge as a
hard zero. Measured over the 204-episode run: 133 episodes are on one of those
five paths, and each had its completion multiplied by 0.85, i.e. a ceiling of
``0.8*0.85 + 0.2*1.0 = 0.88`` instead of 1.0.

The remaining modes (``notes_memory``, ``plonk``, ``x_engagement``) only assign
``scores.communication``, which IS discarded — so they were never affected and
their ceiling really is 1.0. That asymmetry is the reason the old run's numbers
are not comparable across modes: 0.88-capped and 1.0-capped episodes were being
averaged together.

All 211 upstream ``task.yaml`` files carry a ``judge_rubric``, so a judge is what
upstream intends to run everywhere; withholding it is a divergence, not a default.

WHAT IT COSTS
-------------
One extra LLM call per episode on the five affected modes. That is why the judge
is a config switch (``past.judge.enabled``) rather than unconditional: a cheap
mechanism-only sweep can still turn it off, and the detail string records which
way it ran so the two are never silently mixed.

INTERFACE
---------
Upstream calls ``judge.evaluate(task_prompt, conversation, actions_summary,
rubric)`` synchronously and reads ``.score`` off the result. The verifier already
runs inside ``asyncio.to_thread`` (see ``ouroboros.core.verifier.score_task``), so
a blocking call here is correct and must NOT await the framework's async
``LLMClient`` — awaiting into a running loop from that thread is what deadlocks.

Transport is ``litellm.completion`` (the SYNC entry point), not the ``openai``
SDK, because the gateway is not reachable as a plain OpenAI base_url: the
framework routes through LiteLLM with an ``openai/<model>`` prefix and
``api_base``, and pointing ``OpenAI(base_url=...)`` at the same host 404s
(measured). Going through LiteLLM also means the judge inherits exactly the
routing the rest of the framework already proves works against this deployment.

FAILURE POLICY: a judge that cannot answer returns None, and the adapter then
falls back to upstream's own no-judge behaviour (0.0 blended in). That is a
LOWER bound, never an inflated one, and it is reported in ``detail`` as
``judge=error`` so a degraded sweep is visible rather than looking like a set of
badly-communicating agents.
"""

from __future__ import annotations

import json
import logging
import os
import re
from typing import Any, Optional

logger = logging.getLogger(__name__)

#: Upstream's own judge instruction, reproduced so the score means the same thing
#: as a score from upstream's harness. Kept verbatim rather than improved: this is
#: a comparability surface, not a place to be clever.
_SYSTEM_PROMPT = (
    "You are an evaluation judge for an AI assistant.\n"
    "You will be given a task prompt, a conversation, a summary of actions "
    "taken, and a rubric.\n"
    "Follow the rubric to score the assistant's response on a 0.0-1.0 scale.\n"
    'Respond with JSON only: {"score": <float>, "reasoning": "<brief '
    'explanation>"}\n'
)


class _Result:
    """Minimal stand-in for upstream's ``JudgeResult`` (only ``.score`` is read)."""

    __slots__ = ("score", "reasoning")

    def __init__(self, score: float, reasoning: str = "") -> None:
        self.score = score
        self.reasoning = reasoning


class PastJudge:
    """Synchronous LLM judge over the dataset's configured model.

    ``calls`` / ``failures`` are counters the adapter reports, so a sweep where
    the judge silently degraded can be told from one where it worked.
    """

    def __init__(
        self,
        model: str,
        api_key: str,
        base_url: str,
        timeout: float = 120.0,
        max_retries: int = 2,
        provider: str = "openai",
    ) -> None:
        # Same prefixing rule as LLMClient._build_params, so the judge routes the
        # way every other call on this deployment already does.
        prefix = "azure/" if provider == "azure" else "openai/"
        self._model = (
            model if model.startswith(("openai/", "azure/")) else f"{prefix}{model}"
        )
        self._api_key = api_key
        self._api_base = base_url
        self._timeout = float(timeout)
        self._max_retries = max(0, int(max_retries))
        self.calls = 0
        self.failures = 0

    @classmethod
    def from_settings(cls, cfg: Any) -> Optional["PastJudge"]:
        """Build from this dataset's ``llm`` settings, or None if unusable.

        The model and key must travel together: this deployment's two keys carry
        disjoint model permissions (see this patch's ``models.yaml``), so reading
        the key from the dataset's own ``api_key_env`` is what keeps the judge on
        a model the key is allowed to call.
        """
        try:
            llm = cfg.llm
            key = str(getattr(llm, "api_key", "") or "")
            if not key:
                key = os.environ.get(str(getattr(llm, "api_key_env", "") or ""), "")
            base_url = str(getattr(llm, "base_url", "") or "")
            if not base_url:
                base_url = os.environ.get(
                    str(getattr(llm, "base_url_env", "") or ""), ""
                )
            model = str(getattr(llm, "default_model", "") or "")
            if not (key and base_url and model):
                logger.warning(
                    "past_patch: judge disabled — missing model/key/base_url "
                    f"(model={model or '-'}, key={'set' if key else 'unset'})"
                )
                return None
            return cls(
                model=model, api_key=key, base_url=base_url,
                timeout=float(getattr(llm, "timeout", 120.0) or 120.0),
                provider=str(getattr(llm, "provider", "openai") or "openai"),
            )
        except Exception as e:  # noqa: BLE001 — a judge must never break grading
            logger.warning(f"past_patch: judge construction failed: {e}")
            return None

    @staticmethod
    def _parse(raw: str) -> Optional[float]:
        """Pull the score out of a model reply, tolerating fences and prose."""
        text = re.sub(r"^```(?:json)?\s*", "", (raw or "").strip())
        text = re.sub(r"\s*```$", "", text.strip())
        candidates = [text]
        match = re.search(r"\{.*?\}", text, re.S)
        if match:
            candidates.insert(0, match.group(0))
        for candidate in candidates:
            try:
                score = json.loads(candidate).get("score")
            except (ValueError, AttributeError):
                continue
            if isinstance(score, (int, float)):
                return max(0.0, min(1.0, float(score)))
        # Last resort: a bare number somewhere in the reply. Cheaper than losing
        # the episode's 12% to a formatting slip.
        loose = re.search(r'"?score"?\s*[:=]\s*([01]?\.?\d+)', text)
        if loose:
            try:
                return max(0.0, min(1.0, float(loose.group(1))))
            except ValueError:
                return None
        return None

    def evaluate(
        self, task_prompt: str, conversation: str, actions_summary: str, rubric: str
    ) -> Optional[_Result]:
        """Upstream's judge signature. Returns None if no score could be had.

        None (rather than 0.0) is deliberate: upstream's ``_judge_score`` already
        maps a None result to 0.0, so returning it keeps the degraded path
        identical to upstream's own no-judge behaviour instead of inventing a
        different one here.
        """
        user_msg = (
            f"## Task Prompt\n{task_prompt}\n\n"
            f"## Conversation\n{conversation}\n\n"
            f"## Actions Taken\n{actions_summary}\n\n"
            f"## Rubric\n{rubric}"
        )
        self.calls += 1
        last: Optional[Exception] = None
        for _ in range(self._max_retries + 1):
            try:
                import litellm  # noqa: PLC0415

                resp = litellm.completion(
                    model=self._model,
                    messages=[
                        {"role": "system", "content": _SYSTEM_PROMPT},
                        {"role": "user", "content": user_msg},
                    ],
                    api_key=self._api_key,
                    api_base=self._api_base,
                    # Deterministic, for the same reason the dataset pins
                    # temperature 0: family episodes are compared to each other.
                    temperature=0.0,
                    max_tokens=1024,
                    timeout=self._timeout,
                    drop_params=True,
                )
                score = self._parse(resp.choices[0].message.content or "")
                if score is not None:
                    return _Result(score)
                last = ValueError("unparseable judge reply")
            except Exception as e:  # noqa: BLE001
                last = e
        self.failures += 1
        logger.warning(f"past_patch: judge call failed ({last}); scoring it 0.0")
        return None
