"""Shared parsing seam for LLM replies.

LLM replies routinely arrive wrapped in ``<think>...</think>`` reasoning and
markdown ```` ``` ```` fences. This is the ONE place that knows how an LLM wraps
its output, so a model change that alters the wrapping is a one-line fix here
instead of a hunt through every caller that parses a reply.
"""

from __future__ import annotations

import json
import re
from typing import Any, Optional

_THINK_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL)
_OBJ_RE = re.compile(r"\{.*\}", flags=re.DOTALL)
_ARR_RE = re.compile(r"\[.*\]", flags=re.DOTALL)


def decode_json_values(raw: str) -> list[Any]:
    """Decode complete JSON objects/arrays in a wrapped structured reply.

    A malformed outer value raises rather than exposing its valid nested
    fragments as a replacement answer. Multiple top-level values are returned
    separately so the caller can validate whether that shape is meaningful.
    """
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("empty structured response")
    content = raw.strip()
    decoder = json.JSONDecoder()
    values = []
    pos = 0
    while match := re.search(r"<think>|[\[{]", content[pos:], flags=re.IGNORECASE):
        start = pos + match.start()
        if match.group().lower() == "<think>":
            closing = re.search(r"</think>", content[start:], flags=re.IGNORECASE)
            if closing is None:
                raise ValueError("unterminated reasoning block")
            pos = start + closing.end()
            continue
        value, end = decoder.raw_decode(content, start)
        values.append(value)
        pos = end
    if not values:
        raise ValueError("no JSON object or array in structured response")
    return values


def strip_llm_wrapping(raw: str) -> str:
    """Strip ``<think>`` reasoning blocks and a single markdown fence.

    The de-wrapped text with no JSON extraction — for callers that want the raw
    payload (e.g. a plain-text fallback). Never raises.
    """
    content = _THINK_RE.sub("", (raw or "").strip()).strip()
    if "```" in content:
        content = content.split("```")[1]
        if content.startswith("json"):
            content = content[4:]
        content = content.strip()
    return content


def extract_json(raw: str) -> str:
    """Return the JSON-object substring from a (possibly wrapped) LLM reply.

    Strips ``<think>`` reasoning blocks and a single markdown fence, then
    isolates the outermost ``{...}`` span. Returns the de-fenced content
    unchanged when no brace span is found. Never raises.
    """
    content = strip_llm_wrapping(raw)
    m = _OBJ_RE.search(content)
    return m.group(0) if m else content


def extract_json_array(raw: str) -> str:
    """Like :func:`extract_json` but isolates the outermost ``[...]`` span.

    For LLM replies whose payload is a JSON array (e.g. distilled-lesson lists)
    rather than an object. Returns the de-fenced content unchanged when no
    bracket span is found. Never raises.
    """
    content = strip_llm_wrapping(raw)
    m = _ARR_RE.search(content)
    return m.group(0) if m else content


def loads_json(raw: str) -> Optional[Any]:
    """Extract and ``json.loads`` an LLM reply. Returns None on any failure."""
    try:
        return json.loads(extract_json(raw))
    except (json.JSONDecodeError, ValueError, IndexError, TypeError):
        return None


def loads_json_object(raw: str) -> Optional[dict[str, Any]]:
    """Like :func:`loads_json` but returns None unless the payload is a dict."""
    data = loads_json(raw)
    return data if isinstance(data, dict) else None
