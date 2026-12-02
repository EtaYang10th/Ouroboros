"""Unified LLM client built on LiteLLM.

Provides async chat completion with:
- Automatic retry with exponential backoff
- Streaming support
- OpenAI function calling (tool_call) support
- Cumulative token usage tracking
- Configurable via OuroborosSettings
"""

from __future__ import annotations

import asyncio
import contextvars
import logging
import random
import time
import uuid
from collections.abc import AsyncIterator
from typing import Any, Optional

import re

import litellm
from litellm import acompletion

# Reasoning models (e.g. DeepSeek-R1) emit their chain-of-thought inline as
# <think>...</think> before the actual answer. Downstream parsers (Manager
# distill/curate, Judge verdicts) expect clean JSON/text, so strip fully-closed
# think blocks here. No-op for models that never emit the tag (gemini/gpt).
_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def _strip_think(text: str) -> str:
    """Remove closed <think>...</think> blocks and trim surrounding whitespace.

    Only strips well-formed (closed) blocks. An unclosed <think> (e.g. output
    truncated by max_tokens) is left untouched so the caller can detect the
    malformed turn and retry rather than silently receiving empty content.
    """
    if not text or "<think>" not in text.lower():
        return text
    return _THINK_BLOCK.sub("", text).strip()

from ouroboros.core.config import LLMConfig, get_settings
from ouroboros.core.schemas import LLMResponse, ToolCallRequest

logger = logging.getLogger(__name__)

# Per-task attribution tag for the shared LLM client's call_log. Under
# task-level concurrency many tasks share ONE LLMClient and their calls
# interleave; each call record is tagged with the task_id from this ContextVar
# (per-coroutine-tree in asyncio) so the Worker can filter call_log by task.
# Unset => "unknown".
_current_task_id: contextvars.ContextVar[str] = contextvars.ContextVar(
    "ouro_current_task_id", default=""
)


def set_current_task_id(task_id: str) -> contextvars.Token:
    """Bind the current task_id for LLM call attribution. Returns a reset token."""
    return _current_task_id.set(task_id or "")


def reset_current_task_id(token: contextvars.Token) -> None:
    """Restore the previous task_id binding (pair with set_current_task_id)."""
    try:
        _current_task_id.reset(token)
    except (ValueError, LookupError):  # token from a different context; ignore
        pass

# Suppress litellm's verbose logging
litellm.suppress_debug_info = True
# Allow all params to pass through to the API (apicursor proxy supports tools natively)
litellm.drop_params = False
litellm.add_function_to_prompt = False


class LLMClient:
    """Async LLM client with retry, streaming, and token tracking.

    Usage:
        client = LLMClient()
        response = await client.chat([{"role": "user", "content": "Hello"}])
        print(response.content)
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        default_model: Optional[str] = None,
        max_retries: Optional[int] = None,
    ):
        settings = get_settings()
        self._default_config = settings.llm
        self._role_configs = settings.role_llm
        self._api_key = api_key or self._default_config.api_key
        self._base_url = base_url or self._default_config.base_url
        self._default_model = default_model or self._default_config.default_model
        self._max_retries = max_retries if max_retries is not None else settings.llm.max_retries
        # Application-level hard deadline for one streaming attempt (request +
        # full stream consumption). Guards against "half-dead" sockets where the
        # peer half-closes and sends no bytes, so httpx's per-read `timeout` never
        # fires and the coroutine hangs forever. See LLMConfig.stream_hard_timeout.
        self._stream_hard_timeout = self._default_config.stream_hard_timeout
        # How many EXTRA attempts to spend re-requesting when a turn comes back
        # non-productive (malformed_function_call / truly empty). See config.
        self._nonproductive_max_retries = self._default_config.nonproductive_max_retries
        # Rate limiting (429) needs a SEPARATE, more patient budget than other
        # transient faults: a QPM ceiling resets on a per-MINUTE boundary, so the
        # shared 1+2+4s=7s backoff can never outlast it and a saturated run turns
        # 429s into hard task failures. See _rate_limit_wait.
        self._rate_limit_max_retries = self._default_config.rate_limit_max_retries
        self._rate_limit_base_wait = self._default_config.rate_limit_base_wait

        # Cumulative token usage
        self.total_prompt_tokens: int = 0
        self.total_completion_tokens: int = 0
        self.total_reasoning_tokens: int = 0
        self.total_requests: int = 0

        # --- Per-call latency log (observability; bounded, opt-in slicing) ---
        # Every bottom-level request attempt appends one record. Successful
        # retries are therefore not collapsed into the final response's usage.
        # Records include prompt/completion/reasoning/cache tokens.
        # by task (record the length before a task, diff after) and aggregates by
        # `phase` into Experience.llm_phase_stats. Capped so a long session can't
        # grow it unbounded. Pure profiling — no effect on requests.
        self.call_log: list[dict[str, Any]] = []
        self._call_log_cap: int = 5000

    @staticmethod
    def _role_for_phase(phase: str | None) -> str:
        """Map observability phases to role-scoped LLM configs."""
        phase = phase or ""
        if phase.startswith("judge."):
            return "judge"
        if phase.startswith(("manager.", "memory.", "skill.", "toolforge.")):
            return "manager"
        return "worker"

    def _config_for_phase(self, phase: str | None) -> tuple[str, LLMConfig]:
        """Return (role, config) for a call phase, falling back to global llm."""
        role = self._role_for_phase(phase)
        return role, self._role_configs.get(role, self._default_config)

    #: Token budget -> Ark effort level. Ark accepts only minimal|low|medium|high
    #: (anything else is a hard 400 "Invalid reasoning_effort"). Ark exposes no token-level cap, so a
    #: budget can only be honored as the nearest coarse tier. Thresholds are set
    #: from the measured ladder on dola-seed-2.0-lite (reasoning_tokens observed
    #: at each level for one fixed hard prompt): minimal 0, low ~760-860,
    #: medium ~900, high ~2400-3700.
    _ARK_BUDGET_TIERS = ((1, "minimal"), (1024, "low"), (4096, "medium"))

    @classmethod
    def _adapt_thinking(
        cls, spec: dict[str, Any], config: LLMConfig
    ) -> dict[str, Any]:
        """Translate a reasoning spec into the fields the BACKEND honors.

        Callers (executor/judge/manager) all speak the gemini dialect —
        ``{"budget_tokens": N}``, optionally ``{"include_thoughts": bool}`` — because
        that is what the modelhub crawl host takes. Ark speaks a different dialect
        and, critically, FAILS SILENTLY on the gemini one: sending
        ``budget_tokens: 256`` returns 200 and the model still spends ~900 reasoning
        tokens, so a budget that looks configured does nothing. Measured on
        ``dola-seed-2.0-lite-260428`` via ep-20260813230226-mg95d.

        Ark's actual knobs:
          - ``thinking: {"type": "enabled"|"disabled"}`` — a switch, not a budget.
            ``auto`` is rejected.
          - ``reasoning_effort: minimal|low|medium|high`` — coarse tiers; observed
            reasoning_tokens 0 / ~800 / ~900 / ~2400+.
        Both are top-level request fields, not nested under ``thinking``.

        A budget therefore maps to the nearest tier rather than a token count.
        ``budget_tokens: 0`` is the one exact translation: thinking off.
        """
        if config.reasoning_dialect != "ark":
            return {"thinking": spec}

        budget = spec.get("budget_tokens")
        if budget is None:
            # Nothing budget-like to translate; keep thinking on at model default.
            return {"thinking": {"type": "enabled"}}
        if budget <= 0:
            return {"thinking": {"type": "disabled"}}

        effort = "high"
        for ceiling, tier in cls._ARK_BUDGET_TIERS:
            if budget < ceiling:
                effort = tier
                break
        return {"thinking": {"type": "enabled"}, "reasoning_effort": effort}

    def _build_params(
        self,
        messages: list[dict[str, Any]],
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        tools: Optional[list[dict[str, Any]]] = None,
        stream: bool = False,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Build the parameters dict for litellm.acompletion.

        Routing is provider-aware:
          - openai: model -> "openai/<model>"; LiteLLM hits base_url +
            /chat/completions. Used by apicursor-style proxies.
          - azure:  model -> "azure/<model>"; LiteLLM uses the Azure client
            (base_url + /openai/deployments/<model>/chat/completions?api-version=).
            Verified that the modelhub crawl host accepts this protocol.

        Gemini reasoning control (`thinking`) is a vendor-private field, so it is
        injected via `extra_body` (verbatim) rather than a top-level param —
        LiteLLM forwards extra_body to the backend untouched. Omitting it keeps
        thinking at the model's default budget (still ON, just uncapped).
        """
        phase = kwargs.pop("phase", None)
        role, config = self._config_for_phase(phase)

        is_default_config = config is self._default_config
        model_name = model or (self._default_model if is_default_config else config.default_model)
        prefix = "azure/" if config.provider == "azure" else "openai/"
        if not model_name.startswith(("openai/", "azure/")):
            model_name = f"{prefix}{model_name}"

        params: dict[str, Any] = {
            "model": model_name,
            "messages": self._sanitize_messages(messages),
            "temperature": temperature if temperature is not None else config.temperature,
            "max_tokens": max_tokens or config.max_tokens,
            "api_key": self._api_key if is_default_config else config.api_key,
            "api_base": self._base_url if is_default_config else config.base_url,
            "stream": stream,
            "timeout": config.timeout,
            "drop_params": True,  # Let API decide what it supports, not LiteLLM
            **kwargs,
        }

        # Streaming hides token usage unless explicitly requested; Ouroboros tracks
        # Token Consumption as a first-class metric, so ask for the usage chunk.
        # (Verified: the Gemini crawl host only emits usage when this is set.)
        if stream:
            params.setdefault("stream_options", {"include_usage": True})

        # Azure route needs the api-version; only set when provided.
        if config.provider == "azure" and config.api_version:
            params["api_version"] = config.api_version

        # Reasoning control. Callers (executor/judge/manager) hand the budget in
        # already wrapped as extra_body={"thinking": {...}}, and config.thinking is
        # the role-level default for calls that pass nothing. Either way the spec
        # goes through _adapt_thinking, which rewrites it into whatever the target
        # backend actually honors -- a per-call extra_body would otherwise reach an
        # Ark host in the gemini shape and be silently dropped.
        extra_body = dict(params.get("extra_body") or {})
        thinking_spec = extra_body.pop("thinking", None) or config.thinking
        if thinking_spec:
            adapted = self._adapt_thinking(thinking_spec, config)
            for key, value in adapted.items():
                extra_body.setdefault(key, value)
        if extra_body:
            params["extra_body"] = extra_body

        # Qwen3.5-native thinking control. Resolve a per-call override (popped
        # from kwargs above via **kwargs -> params) or the role config default.
        # Only inject when explicitly True/False (None => leave native default,
        # never send the field). This is a no-op for the gemini/azure path since
        # nothing sets enable_thinking there. It merges into extra_body's
        # chat_template_kwargs WITHOUT clobbering a gemini `thinking` budget.
        enable_thinking = params.pop("enable_thinking", None)
        if enable_thinking is None:
            enable_thinking = config.enable_thinking
        if enable_thinking is not None:
            extra_body = dict(params.get("extra_body") or {})
            ctk = dict(extra_body.get("chat_template_kwargs") or {})
            ctk.setdefault("enable_thinking", bool(enable_thinking))
            extra_body["chat_template_kwargs"] = ctk
            params["extra_body"] = extra_body

        if tools:
            params["tools"] = tools
            # Only set tool_choice if explicitly provided by caller
            if "tool_choice" in kwargs:
                params["tool_choice"] = kwargs.pop("tool_choice")

        return params

    #: Placeholder for a message whose content is empty. A single space is enough
    #: for the gateway's "content must be non-empty" rule and is the smallest
    #: thing that cannot change what the model reads.
    _EMPTY_CONTENT_FILLER = " "

    @classmethod
    def _sanitize_messages(
        cls, messages: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """Replace empty ``content`` with a single space.

        THE FAILURE THIS FIXES. The Azure gateway rejects any message whose
        content is "" or None with ``400 ... code -4003``, whose own text spells
        out the rule: "每个content中，至少要包含非空文本、图片、视频、语音中的一项"
        (every content must carry at least one of: non-empty text, image, video,
        audio). Measured against the live endpoint: ``""`` and ``None`` fail,
        while ``" "`` and ``"."`` succeed.

        That is trivially reachable. A turn where the model returns ONLY tool
        calls has ``content == ""``, and the executor appends it verbatim
        (``response.content or ""``) before adding the tool results — so the very
        next request carries an empty assistant message and is rejected. The whole
        task dies mid-flight, after its container work is already paid for: 2 of 12
        items in the near-miss rerun and 1 of 87 in the August sweep, i.e. ~10% of
        a batch, and it looked like a model failure rather than a request-shape bug.

        Retrying cannot help (the request is deterministically invalid), and
        ``_is_retriable_error`` correctly refuses to — which is why this belongs
        here, on the single path every call builds its params through, rather than
        in the retry classifier or in each caller.

        Only EMPTY content is touched, and only to a space: a tool-call turn keeps
        its ``tool_calls``, real text is never rewritten, and multimodal list
        content is left alone (it carries image/video parts, which the rule
        already accepts).
        """
        if not messages:
            return messages
        out: list[dict[str, Any]] = []
        patched = 0
        for msg in messages:
            if not isinstance(msg, dict):
                out.append(msg)
                continue
            content = msg.get("content")
            # A list is multimodal content (text + image parts). Empty text there
            # is the parts' business, and an image alone satisfies the rule.
            if isinstance(content, list):
                out.append(msg)
                continue
            if content is None or (isinstance(content, str) and not content):
                out.append({**msg, "content": cls._EMPTY_CONTENT_FILLER})
                patched += 1
                continue
            out.append(msg)
        if patched:
            logger.debug(
                f"_sanitize_messages: filled {patched} empty content field(s); "
                f"the gateway rejects them with 400/-4003."
            )
        return out

    async def chat(
        self,
        messages: list[dict[str, Any]],
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        tools: Optional[list[dict[str, Any]]] = None,
        **kwargs: Any,
    ) -> LLMResponse:
        """Send a chat completion request with automatic retry.

        Uses streaming internally and aggregates the result, because some
        OpenAI-compatible endpoints (e.g. apicursor.com) always return SSE
        format regardless of the stream parameter.

        `phase` (kwarg, optional): a label for WHO is making this call
        (e.g. "executor", "judge.inspect", "manager.curate", "distill"). It is
        popped here for the latency log and NEVER forwarded to the API. Lets the
        Worker attribute wall time per role without any control-flow change.
        """
        phase = kwargs.pop("phase", "unknown")
        params = self._build_params(
            messages=messages,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            tools=tools,
            stream=True,
            phase=phase,
            **kwargs,
        )

        # Retry the entire request *and* stream consumption, so a mid-stream
        # socket timeout (litellm MidStreamFallbackError / httpx.ReadTimeout)
        # also triggers a retry instead of failing the whole task.
        return await self._stream_with_retry(params, phase=phase)

    def _record_call(
        self, phase: str, elapsed_s: float, response: Optional[LLMResponse], ok: bool
    ) -> None:
        """Append one latency sample to call_log (bounded, never raises)."""
        try:
            rec = {
                "phase": phase or "unknown",
                "task_id": _current_task_id.get() or "",
                "elapsed_s": round(elapsed_s, 3),
                "prompt_tokens": getattr(response, "prompt_tokens", 0) if response else 0,
                "completion_tokens": getattr(response, "completion_tokens", 0) if response else 0,
                "total_tokens": getattr(response, "total_tokens", 0) if response else 0,
                "reasoning_tokens": getattr(response, "reasoning_tokens", 0) if response else 0,
                "cached_prompt_tokens": getattr(response, "cached_prompt_tokens", 0) if response else 0,
                "accounted_tokens": (
                    int(getattr(response, "prompt_tokens", 0) or 0)
                    + int(getattr(response, "completion_tokens", 0) or 0)
                    + int(getattr(response, "reasoning_tokens", 0) or 0)
                ) if response else 0,
                "model": getattr(response, "model", "") if response else "",
                "ok": ok,
            }
            self.call_log.append(rec)
            # Bound memory: drop the oldest half once we exceed the cap.
            if len(self.call_log) > self._call_log_cap:
                self.call_log = self.call_log[self._call_log_cap // 2:]
        except Exception:  # pragma: no cover - profiling must never break exec
            pass

    def logged_call_count(self) -> int:
        """Number of recorded LLM calls so far (a stable observability seam).

        Lets callers anchor an offset into the log without reaching for the
        ``call_log`` list attribute directly. (Named to avoid clashing with
        unittest.mock's reserved ``call_count`` on test doubles.)
        """
        return len(self.call_log)

    def recent_calls(self, offset: int = 0) -> list[dict[str, Any]]:
        """Return a shallow copy of call_log records from ``offset`` onward.

        The Worker uses this to slice out one task attempt's LLM calls for
        latency profiling without depending on the raw ``call_log`` attribute.
        """
        return list(self.call_log[offset:])

    @staticmethod
    def aggregate_calls(calls: list[dict[str, Any]]) -> dict[str, Any]:
        """Aggregate a slice of call_log records by phase.

        Returns {phase: {count, total_s, avg_s, max_s, total_tokens}} plus a
        synthetic "_all" row. Pure helper (no state); used by the Worker to fill
        Experience.llm_phase_stats for one task.
        """
        stats: dict[str, dict[str, float]] = {}
        for c in calls:
            phase = c.get("phase", "unknown")
            el = float(c.get("elapsed_s", 0.0) or 0.0)
            tok = int(c.get("total_tokens", 0) or 0)
            rtok = int(c.get("reasoning_tokens", 0) or 0)
            ptok = int(c.get("prompt_tokens", 0) or 0)
            ctok = int(c.get("completion_tokens", 0) or 0)
            cachetok = int(c.get("cached_prompt_tokens", 0) or 0)
            accounted = int(c.get("accounted_tokens", ptok + ctok + rtok) or 0)
            for key in (phase, "_all"):
                s = stats.setdefault(
                    key, {"count": 0, "total_s": 0.0, "max_s": 0.0,
                          "total_tokens": 0, "prompt_tokens": 0,
                          "completion_tokens": 0, "reasoning_tokens": 0,
                          "cached_prompt_tokens": 0, "accounted_tokens": 0}
                )
                s["count"] += 1
                s["total_s"] += el
                s["max_s"] = max(s["max_s"], el)
                s["total_tokens"] += tok
                s["prompt_tokens"] += ptok
                s["completion_tokens"] += ctok
                s["reasoning_tokens"] += rtok
                s["cached_prompt_tokens"] += cachetok
                s["accounted_tokens"] += accounted
        for s in stats.values():
            s["total_s"] = round(s["total_s"], 3)
            s["avg_s"] = round(s["total_s"] / s["count"], 3) if s["count"] else 0.0
            s["max_s"] = round(s["max_s"], 3)
        return stats

    async def chat_stream(
        self,
        messages: list[dict[str, Any]],
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        **kwargs: Any,
    ) -> AsyncIterator[str]:
        """Stream a chat completion, yielding content chunks.

        Args:
            messages: OpenAI-format message list.
            model: Override the default model.
            temperature: Sampling temperature.
            max_tokens: Max tokens to generate.

        Yields:
            String chunks of the generated content.
        """
        params = self._build_params(
            messages=messages,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            stream=True,
            **kwargs,
        )

        response = await self._call_with_retry(params)

        collected_content = ""
        async for chunk in response:
            delta = chunk.choices[0].delta if chunk.choices else None
            if delta and delta.content:
                collected_content += delta.content
                yield delta.content

        # Estimate token usage for streaming (not always available)
        self.total_requests += 1

    async def tool_call(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        **kwargs: Any,
    ) -> tuple[LLMResponse, list[ToolCallRequest]]:
        """Make a chat completion expecting tool calls.

        Args:
            messages: OpenAI-format message list.
            tools: Tool definitions in OpenAI function calling format.
            model: Override the default model.
            temperature: Sampling temperature.

        Returns:
            Tuple of (LLMResponse, list of parsed ToolCallRequests).
        """
        response = await self.chat(
            messages=messages,
            model=model,
            temperature=temperature,
            tools=tools,
            **kwargs,
        )

        tool_calls = []
        for tc in response.tool_calls:
            tool_calls.append(
                ToolCallRequest(
                    id=tc.get("id", ""),
                    name=tc.get("function", {}).get("name", ""),
                    arguments=tc.get("function", {}).get("arguments", {}),
                )
            )

        return response, tool_calls

    async def constrained_tool_call(
        self,
        messages: list[dict[str, Any]],
        tool_schema: dict[str, Any],
        *,
        max_empty_retries: int = 2,
        temperature: Optional[float] = None,
        phase: str = "unknown",
        **kwargs: Any,
    ) -> Optional[dict[str, Any]]:
        """Force ONE named-function tool call under vLLM constrained decoding.

        This is the seam that replaces "ask the model for JSON text, then
        json.loads it" for fixed-schema verdict/curation calls. By pinning
        `tool_choice` to a specific function, vLLM masks tokens against the
        function's parameter JSON schema during decoding, so any returned
        tool_call is guaranteed schema-valid JSON (enum/type enforced). This
        eradicates the free-text JSON parse failures seen on local Qwen3.5-9B.

        IMPORTANT (guarantee boundary): constrained decoding guarantees SYNTAX +
        SCHEMA validity, NOT semantic correctness. Callers MUST keep their
        existing fallback for the (rare) case this returns None.

        Handles the known qwen3-thinking + qwen3_coder-parser quirk where ~1/10
        requests come back with empty content AND no tool_call: such empty turns
        are re-requested up to `max_empty_retries` times before giving up.

        Args:
            messages: OpenAI-format message list.
            tool_schema: ONE OpenAI function tool spec
                ({"type":"function","function":{"name":..,"parameters":{..}}}).
            max_empty_retries: extra re-requests when a turn returns no tool_call.
            temperature: sampling temperature (None => role/config default).
            phase: observability label (forwarded to call_log, never to the API).

        Returns:
            The tool call's `arguments` as a dict on success, or None if every
            attempt came back without a usable tool_call (caller must fall back).
        """
        fn_name = tool_schema.get("function", {}).get("name", "")
        tool_choice = {"type": "function", "function": {"name": fn_name}}
        attempts = max(1, max_empty_retries + 1)
        for attempt in range(attempts):
            _, tool_calls = await self.tool_call(
                messages=messages,
                tools=[tool_schema],
                temperature=temperature,
                tool_choice=tool_choice,
                phase=phase,
                **kwargs,
            )
            for tc in tool_calls:
                args = tc.arguments
                # Constrained decoding yields a real dict; {"raw": ...} means the
                # arguments string still failed to parse (should not happen under
                # a valid grammar, but guard so we retry rather than trust junk).
                if isinstance(args, dict) and args and "raw" not in args:
                    return args
            if attempt < attempts - 1:
                logger.warning(
                    f"constrained_tool_call({fn_name}) returned no usable "
                    f"tool_call (attempt {attempt + 1}/{attempts}); re-requesting."
                )
        return None

    async def _call_with_retry(self, params: dict[str, Any]) -> Any:
        """Execute LLM call with exponential backoff retry."""
        last_error: Exception | None = None

        for attempt in range(self._max_retries):
            try:
                response = await acompletion(**params)
                return response
            except Exception as e:
                last_error = e
                if not self._is_retriable_error(e):
                    logger.error(f"LLM call failed with non-retriable error: {e}")
                    break
                if attempt < self._max_retries - 1:
                    wait_time = 2 ** attempt  # 1s, 2s, 4s
                    logger.warning(
                        f"LLM call failed (attempt {attempt + 1}/{self._max_retries}): {e}. "
                        f"Retrying in {wait_time}s..."
                    )
                    await asyncio.sleep(wait_time)
                else:
                    logger.error(
                        f"LLM call failed after {self._max_retries} attempts: {e}"
                    )

        raise RuntimeError(
            f"LLM call failed after {self._max_retries} retries: {last_error}"
        ) from last_error

    #: Substrings that identify a CONNECTION-level fault, whatever HTTP status the
    #: gateway chose to wrap it in. Kept narrow on purpose: each one describes a
    #: socket that never carried a request, so no prompt-shaped cause can hide
    #: behind it.
    _TRANSPORT_FAULT_MARKERS = (
        "i/o timeout",
        "dial tcp",
        "connection reset",
        "connection refused",
        "no such host",
        "transport connection broken",
    )

    @staticmethod
    def _is_retriable_error(e: Exception) -> bool:
        """Return False for deterministic client errors a retry cannot fix.

        A wrong model name (404 model-not-found) or an oversized request
        (400 context-window / max_tokens) fails identically on every attempt,
        so retrying only delays a clear failure and buries the root cause.
        Retry only transient faults: network/timeout (no HTTP status), 401, 408,
        409, 429 (rate limit), and any 5xx. Other 4xx are terminal.

        401 is in that list despite being a 4xx. On the Azure gateway it is not
        always a credential fault: a skills run was killed by
        ``401: Request is missing required authentication credential. Expected
        OAuth 2 access token`` while the SAME key was serving other calls in the
        same process, and a direct probe with it succeeded seconds later — the
        gateway's own token refresh, not our config. Treating it as terminal cost
        a whole task (tens of minutes of container work) per blip. A genuinely bad
        key still fails, just 7s later (1s+2s+4s) and with the same error text
        preserved, so the diagnosis this docstring cares about is not lost.
        """
        # The application-level hard-deadline breaker (asyncio.wait_for) raises
        # asyncio.TimeoutError when a "half-dead" stream stalls. On Python 3.11+
        # asyncio.TimeoutError IS builtins.TimeoutError, so catch both explicitly:
        # this is exactly the transient hang we WANT to retry with backoff, and it
        # carries no HTTP status (would still fall through to the None branch, but
        # be explicit so the intent survives future refactors).
        if isinstance(e, (asyncio.TimeoutError, TimeoutError)):
            return True
        # A TRANSPORT failure the gateway relabelled as a 400 (e.g. a `dial tcp
        # ...: i/o timeout` wrapped in BadRequestError). The connection never
        # opened, so the request cannot be "bad" and it is worth retrying. Status
        # alone cannot see this; the message text is the only surviving signal.
        text = str(e)
        if any(m in text for m in LLMClient._TRANSPORT_FAULT_MARKERS):
            return True
        status = (
            getattr(e, "status_code", None)
            or getattr(getattr(e, "response", None), "status_code", None)
        )
        try:
            status = int(status) if status is not None else None
        except (TypeError, ValueError):
            status = None
        if status is None:
            return True  # e.g. socket error / timeout -> transient, retry
        return status in (401, 408, 409, 429) or not (400 <= status < 500)

    @staticmethod
    def _is_rate_limit_error(e: Exception) -> bool:
        """Return True for a 429 / QPM rejection, which needs a longer backoff.

        Detected by HTTP status first, then by message text, because the Azure
        gateway wraps the quota rejection in litellm.RateLimitError whose
        status_code is not always populated (observed text: "AzureException
        RateLimitError - qpm limit, you can apply for expansion").
        """
        status = (
            getattr(e, "status_code", None)
            or getattr(getattr(e, "response", None), "status_code", None)
        )
        try:
            if status is not None and int(status) == 429:
                return True
        except (TypeError, ValueError):
            pass
        if type(e).__name__ == "RateLimitError":
            return True
        text = str(e).lower()
        return "ratelimit" in text or "rate limit" in text or "qpm limit" in text

    def _rate_limit_wait(self, rate_limit_seen: int) -> float:
        """Backoff for the Nth rate-limit rejection: exponential, with jitter.

        Jitter matters more than the exponent here. Under a QPM ceiling every
        concurrent caller is rejected at nearly the same instant, so a
        deterministic backoff makes them all retry together and trip the limit
        again. Randomizing across the window spreads the retries out.
        """
        base = self._rate_limit_base_wait * (2 ** max(0, rate_limit_seen - 1))
        base = min(base, 120.0)  # a single wait beyond 2min buys nothing
        return base * (0.5 + random.random())  # 50%-150% of the nominal wait

    @staticmethod
    def _is_nonproductive(resp: LLMResponse) -> bool:
        """True if a turn produced nothing the caller can act on AND a plain
        re-request could plausibly recover.

        Two transient backend behaviours (verified on Gemini 2.5 Pro via the
        modelhub crawl host) land here:
          1. finish_reason == "malformed_function_call": the model tried to emit
             a tool call but botched the serialization, so the gateway drops it
             and returns an empty turn.
          2. A truly empty turn that is NOT a deterministic truncation: no
             content AND no tool_calls, with a finish_reason that does not
             explain the emptiness as a fixed outcome.

        Explicitly NOT retried:
          - A normal `stop`+text answer (has content; the caller can use it —
            whether the agent SHOULD have called a tool is the Worker/Judge's
            call, not this layer's, and at this layer it is indistinguishable
            from a legitimate final answer).
          - `length` / `content_filter` empties: these are DETERMINISTIC (the
            request hit max_tokens, or was filtered). Re-requesting yields the
            same empty result — retrying is pure waste, so leave it to the
            caller (e.g. raise max_tokens) instead of burning attempts.
        """
        if resp.tool_calls:
            return False
        if resp.finish_reason == "malformed_function_call":
            return True
        # Deterministic empties: retrying cannot help.
        if resp.finish_reason in ("length", "content_filter"):
            return False
        # Truly empty for a non-deterministic reason -> transient, retry.
        return not (resp.content and resp.content.strip())

    async def _stream_with_retry(
        self, params: dict[str, Any], phase: str = "unknown"
    ) -> LLMResponse:
        """Run the request *and* consume the stream under one retry umbrella.

        Mid-stream socket timeouts surface only while iterating the response
        (in `_aggregate_stream`), which `_call_with_retry` does not cover.
        Wrapping both steps here ensures a dropped/timed-out stream is retried
        with exponential backoff rather than failing the task outright.

        On top of exception retries, a successfully-returned-but-NON-PRODUCTIVE
        turn (malformed_function_call / truly empty; see `_is_nonproductive`) is
        also re-requested up to `nonproductive_max_retries` extra times with the
        same backoff, because such turns are transient on some backends and a
        plain retry usually recovers a valid tool call. If they persist, the
        last response is returned as-is (we never raise on this — the caller can
        still handle an empty turn; raising would fail the whole task).
        """
        last_error: Exception | None = None
        # Total attempts = error-retry budget, but extended so that a stream that
        # keeps coming back non-productive gets up to nonproductive_max_retries
        # extra re-requests, and so that rate-limit rejections get their own
        # patient budget. Each kind of failure consumes only its own allowance
        # (tracked below), so a 429 storm cannot eat the transport-error budget.
        max_attempts = (
            self._max_retries
            + max(0, self._nonproductive_max_retries)
            + max(0, self._rate_limit_max_retries)
        )
        error_attempts = 0   # transport/other retriable failures consumed
        rate_limit_seen = 0  # 429 rejections consumed
        nonproductive_seen = 0

        async def _one_attempt() -> LLMResponse:
            """Open the stream and drain it fully, ALWAYS releasing the socket.

            Wrapped by asyncio.wait_for below so a "half-dead" connection (peer
            half-closed, no more bytes) cannot hang here forever. When wait_for
            times out it cancels this coroutine; the finally block then closes the
            underlying streaming response so its socket is released instead of
            lingering in CLOSE-WAIT.
            """
            response = await acompletion(**params)
            try:
                return await self._aggregate_stream(response)
            finally:
                # Best-effort close: litellm's CustomStreamWrapper may expose
                # aclose()/close() (or neither). Never let cleanup errors mask the
                # real timeout/exception being propagated.
                for closer in ("aclose", "close"):
                    fn = getattr(response, closer, None)
                    if fn is None:
                        continue
                    try:
                        res = fn()
                        if asyncio.iscoroutine(res):
                            await res
                    except Exception:  # pragma: no cover - cleanup best-effort
                        pass
                    break

        for attempt in range(max_attempts):
            attempt_start = time.monotonic()
            result: Optional[LLMResponse] = None
            try:
                # Hard application-level deadline for the WHOLE attempt (open +
                # drain). httpx's per-read `timeout` handles the normal slow-read
                # case; this only fires when NO read is pending (half-dead socket),
                # which httpx cannot detect. On timeout -> asyncio.TimeoutError,
                # caught below and retried with backoff (see _is_retriable_error).
                result = await asyncio.wait_for(
                    _one_attempt(), timeout=self._stream_hard_timeout
                )
                self._record_call(
                    phase, time.monotonic() - attempt_start, result, True
                )
                # Retry transient non-productive turns (separate budget). A turn
                # WITH content or tool_calls is returned immediately.
                if (
                    self._nonproductive_max_retries > 0
                    and nonproductive_seen < self._nonproductive_max_retries
                    and self._is_nonproductive(result)
                ):
                    nonproductive_seen += 1
                    wait_time = 2 ** min(nonproductive_seen - 1, 3)  # 1s,2s,4s,8s cap
                    logger.warning(
                        f"LLM returned a non-productive turn "
                        f"(finish_reason={result.finish_reason!r}, "
                        f"content_len={len(result.content)}, tool_calls=0; "
                        f"retry {nonproductive_seen}/{self._nonproductive_max_retries}). "
                        f"Re-requesting in {wait_time}s..."
                    )
                    await asyncio.sleep(wait_time)
                    continue
                return result
            except Exception as e:
                self._record_call(
                    phase, time.monotonic() - attempt_start, None, False
                )
                last_error = e
                # Deterministic client errors (wrong model name -> 404, oversized
                # request -> 400) fail identically every attempt: stop now and
                # surface the real cause instead of burning the retry budget.
                if not self._is_retriable_error(e):
                    logger.error(f"LLM stream failed with non-retriable error: {e}")
                    break
                # Rate limiting draws on its OWN budget with a much longer,
                # jittered wait: the quota window is per-minute, so the 1/2/4s
                # transport backoff cannot outlast it, and a task lost this way
                # is a silent hole in the metrics rather than a real failure.
                if self._is_rate_limit_error(e):
                    if rate_limit_seen < self._rate_limit_max_retries:
                        rate_limit_seen += 1
                        wait_time = self._rate_limit_wait(rate_limit_seen)
                        logger.warning(
                            f"LLM stream RATE LIMITED (429) "
                            f"(rate-limit retry {rate_limit_seen}/"
                            f"{self._rate_limit_max_retries}): {e}. "
                            f"Backing off {wait_time:.1f}s..."
                        )
                        await asyncio.sleep(wait_time)
                        continue
                    logger.error(
                        f"LLM stream still rate limited after "
                        f"{rate_limit_seen} dedicated retries: {e}"
                    )
                    break
                # Other transient faults respect the original error-retry budget.
                error_attempts += 1
                if error_attempts < self._max_retries:
                    wait_time = 2 ** (error_attempts - 1)  # 1s, 2s, 4s
                    logger.warning(
                        f"LLM stream failed (attempt {error_attempts}/{self._max_retries}): {e}. "
                        f"Retrying in {wait_time}s..."
                    )
                    await asyncio.sleep(wait_time)
                else:
                    logger.error(
                        f"LLM stream failed after {error_attempts} attempts: {e}"
                    )
                    break

        # Preserve the underlying error text so the trajectory shows the ROOT
        # cause (e.g. "model 'qwen3.5-9b' does not exist", context-window 400)
        # rather than an opaque "failed after N retries".
        raise RuntimeError(
            f"LLM stream failed within {max_attempts} max attempts: {last_error}"
        ) from last_error

    async def _aggregate_stream(self, response: Any) -> LLMResponse:
        """Aggregate a streaming response into a single LLMResponse."""
        import json as _json

        collected_content = ""
        model_name = ""
        finish_reason = ""
        prompt_tokens = 0
        completion_tokens = 0
        total_tokens = 0
        reasoning_tokens = 0
        cached_prompt_tokens = 0
        tool_calls_raw: list[dict[str, Any]] = []
        # Track tool call assembly across chunks
        tool_call_buffers: dict[int, dict[str, Any]] = {}

        async for chunk in response:
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta
            if not delta:
                continue

            # Collect content
            if delta.content:
                collected_content += delta.content

            # Collect model name
            if chunk.model:
                model_name = chunk.model

            if chunk.choices[0].finish_reason:
                finish_reason = chunk.choices[0].finish_reason

            # Collect tool calls (streamed incrementally)
            if hasattr(delta, "tool_calls") and delta.tool_calls:
                for tc in delta.tool_calls:
                    idx = tc.index if hasattr(tc, "index") else 0
                    if idx not in tool_call_buffers:
                        tool_call_buffers[idx] = {
                            "id": "",
                            "function": {"name": "", "arguments": ""},
                            "signature": "",
                        }
                    buf = tool_call_buffers[idx]
                    if hasattr(tc, "id") and tc.id:
                        buf["id"] = tc.id
                    # Gemini 3.x returns a per-tool-call "thought signature" that
                    # MUST be echoed back verbatim on the next turn or the gateway
                    # rejects the follow-up ("signature字段必须按原样回传"). Capture it
                    # here so the Worker can replay it on the assistant message.
                    sig = getattr(tc, "signature", None)
                    if sig:
                        buf["signature"] = sig
                    if hasattr(tc, "function") and tc.function:
                        if tc.function.name:
                            buf["function"]["name"] += tc.function.name
                        if tc.function.arguments:
                            buf["function"]["arguments"] += tc.function.arguments

            # Collect usage from final chunk
            if hasattr(chunk, "usage") and chunk.usage:
                prompt_tokens = chunk.usage.prompt_tokens or 0
                completion_tokens = chunk.usage.completion_tokens or 0
                total_tokens = chunk.usage.total_tokens or 0
                # Reasoning/thinking tokens (Gemini/o-series) live under
                # completion_tokens_details and are NOT in total_tokens. Grab
                # them when present so per-phase thinking cost is observable.
                details = getattr(chunk.usage, "completion_tokens_details", None)
                if details is not None:
                    reasoning_tokens = getattr(details, "reasoning_tokens", 0) or 0
                prompt_details = getattr(chunk.usage, "prompt_tokens_details", None)
                if prompt_details is not None:
                    cached_prompt_tokens = (
                        getattr(prompt_details, "cached_tokens", 0) or 0
                    )

        # Finalize tool calls
        for idx in sorted(tool_call_buffers.keys()):
            buf = tool_call_buffers[idx]
            args_str = buf["function"]["arguments"]
            try:
                args = _json.loads(args_str) if args_str else {}
            except _json.JSONDecodeError:
                args = {"raw": args_str}
            # Some backends (the Gemini crawl host) return an EMPTY id for
            # streamed tool calls. The worker uses this id to match the tool
            # result back (assistant.tool_calls[].id == tool msg tool_call_id),
            # so synthesize a stable, unique one when missing — otherwise
            # multi-tool turns collide on "" and results become unmatchable.
            call_id = buf["id"] or f"call_{idx}_{uuid.uuid4().hex[:8]}"
            tc_out: dict[str, Any] = {
                "id": call_id,
                "function": {
                    "name": buf["function"]["name"],
                    "arguments": args,
                },
            }
            # Preserve the Gemini 3.x thought signature (when present) so the
            # Worker can echo it back on the assistant message next turn.
            if buf.get("signature"):
                tc_out["signature"] = buf["signature"]
            tool_calls_raw.append(tc_out)

        # Update cumulative stats
        self.total_prompt_tokens += prompt_tokens
        self.total_completion_tokens += completion_tokens
        self.total_reasoning_tokens += reasoning_tokens
        self.total_requests += 1

        return LLMResponse(
            content=_strip_think(collected_content),
            model=model_name,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            reasoning_tokens=reasoning_tokens,
            cached_prompt_tokens=cached_prompt_tokens,
            tool_calls=tool_calls_raw,
            finish_reason=finish_reason,
        )

    @property
    def token_summary(self) -> dict[str, int]:
        """Get cumulative token usage summary."""
        return {
            "total_prompt_tokens": self.total_prompt_tokens,
            "total_completion_tokens": self.total_completion_tokens,
            "total_tokens": self.total_prompt_tokens + self.total_completion_tokens,
            "total_reasoning_tokens": self.total_reasoning_tokens,
            "accounted_tokens": (
                self.total_prompt_tokens
                + self.total_completion_tokens
                + self.total_reasoning_tokens
            ),
            "total_requests": self.total_requests,
        }

    async def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        **kwargs: Any,
    ) -> LLMResponse:
        """Convenience method: generate from system + user prompt pair.

        Args:
            system_prompt: System message content.
            user_prompt: User message content.
            model: Override the default model.
            temperature: Sampling temperature.
            max_tokens: Max tokens to generate.

        Returns:
            LLMResponse with generated content.
        """
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        return await self.chat(
            messages=messages,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            **kwargs,
        )
