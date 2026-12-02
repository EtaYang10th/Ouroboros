"""Format-tolerant decoding and comparison, so scores reflect decisions rather than syntax."""

from __future__ import annotations

import ast
import base64
import binascii
import json
import math
import re
from typing import Any

from extraction.source_microtasks import _parsed_output

_THINK = re.compile(r"<think>[\s\S]*?(?:</think>|$)", re.IGNORECASE)
_OPEN = {"{": "}", "[": "]"}
_FENCE = re.compile(r"```(?:json|JSON)?\s*([\s\S]*?)```")
_BASE64 = re.compile(r"[A-Za-z0-9+/=\s]{40,}")
_HEX_DIGEST = re.compile(r"[0-9a-f]{64}")
_PLACEHOLDER = re.compile(
    r"^<(?:choose from:|your answer value|boolean:|number based|integer based|required constant:)",
    re.IGNORECASE,
)


def is_placeholder(value: Any) -> bool:
    """A value copied from the rendered answer shape, not a decision."""
    return isinstance(value, str) and bool(_PLACEHOLDER.match(value.strip()))


def _close_truncated(text: str) -> str | None:
    """Close strings and brackets left open when a reply was cut off."""
    stack, in_string, escaped, end = [], False, False, 0
    for index, char in enumerate(text):
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char in _OPEN:
            stack.append(_OPEN[char])
        elif char in "}]":
            if not stack or stack.pop() != char:
                return None
            if not stack:
                end = index + 1
                break
    if not stack and end:
        return text[:end]
    repaired = text + ('"' if in_string else "")
    repaired = re.sub(r",\s*$", "", repaired.rstrip())
    repaired = re.sub(r':\s*$', ": null", repaired)
    return repaired + "".join(reversed(stack))


def lenient_json_values(raw: Any) -> tuple[list[Any], str | None]:
    """Decode the reply's JSON; on failure repair truncation or Python-literal syntax.

    Returns the decoded values and the repair code, or ``([], None)``.
    """
    from ouroboros.core.parsing import decode_json_values

    if not isinstance(raw, str) or not raw.strip():
        return [], None
    try:
        return decode_json_values(raw), None
    except (ValueError, TypeError):
        pass
    text = _THINK.sub("", raw).strip()
    start = re.search(r"[\[{]", text)
    if not start:
        return _base64_values(text)
    fragment = text[start.start():]
    fragment = re.sub(r"```\s*$", "", fragment.strip()).rstrip("`").rstrip()
    for candidate, code in ((fragment, "python_literal_answer"),):
        try:
            value = ast.literal_eval(candidate)
            if isinstance(value, (dict, list)):
                return [json.loads(json.dumps(value, default=str))], code
        except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError):
            pass
    repaired = _close_truncated(fragment)
    value = None
    if repaired is not None:
        repaired = re.sub(r",(\s*[}\]])", r"\1", repaired)
        try:
            value = json.loads(repaired)
        except ValueError:
            try:
                value = ast.literal_eval(repaired)
            except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError):
                value = None
    if isinstance(value, (dict, list)):
        return [json.loads(json.dumps(value, default=str))], "truncated_answer_repair"
    return _segment_values(text)


def _segment_values(text: str) -> tuple[list[Any], str | None]:
    """Complete JSON values found separately when the reply as a whole is malformed."""
    decoder = json.JSONDecoder()
    values, end = [], 0
    blocks = [match.group(1) for match in _FENCE.finditer(text)]
    for block in [*blocks, text]:
        end = 0
        for match in re.finditer(r"[\[{]", block):
            if match.start() < end:
                continue
            try:
                value, stop = decoder.raw_decode(block, match.start())
            except ValueError:
                continue
            if isinstance(value, (dict, list)) and value not in values:
                values.append(value)
            end = stop
    return (values, "json_segments") if values else ([], None)


def _base64_values(text: str) -> tuple[list[Any], str | None]:
    """A reply that is entirely base64 is decoded once and read as JSON."""
    if not _BASE64.fullmatch(text):
        return [], None
    compact = "".join(text.split())
    try:
        decoded = base64.b64decode(compact + "=" * (-len(compact) % 4)).decode(
            "utf-8", errors="ignore"
        )
    except (binascii.Error, ValueError):
        return [], None
    start = re.search(r"[\[{]", decoded)
    if not start:
        return [], None
    values, _ = lenient_json_values(decoded[start.start():])
    return (values, "base64_answer") if values else ([], None)


def free_text_outcome(raw: Any, enum: list[str], fields: tuple[str, ...]) -> str | None:
    """An outcome stated as `field: value` in prose, when exactly one value is stated."""
    if not isinstance(raw, str):
        return None
    text = _THINK.sub("", raw)
    names = "|".join(re.escape(field) for field in fields)
    values = "|".join(re.escape(value) for value in enum)
    found = {
        match.group(1).casefold()
        for match in re.finditer(
            rf"(?:{names})[\"'`*]*\s*[:=]\s*[\"'`*]*\s*({values})\b", text, re.IGNORECASE
        )
    }
    if len(found) == 1:
        return next(value for value in enum if value.casefold() in found)
    stripped = text.strip().strip("`\"'*. \n").casefold()
    for value in enum:
        if stripped == value.casefold():
            return value
    return None


def _unwrap(value: Any) -> Any:
    for _ in range(8):
        if isinstance(value, dict) and len(value) == 1:
            value = next(iter(value.values()))
        elif isinstance(value, list) and len(value) == 1:
            value = value[0]
        else:
            break
    return value


def _number(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        text = value.strip().replace(",", "")
        fraction = re.fullmatch(r"(-?\d+(?:\.\d+)?)\s*/\s*(\d+(?:\.\d+)?)", text)
        if fraction and float(fraction[2]):
            return float(fraction[1]) / float(fraction[2])
        percent = re.fullmatch(r"(-?\d+(?:\.\d+)?)\s*%", text)
        if percent:
            return float(percent[1]) / 100
        try:
            return float(text)
        except ValueError:
            return None
    return None


def values_equivalent(left: Any, right: Any) -> bool:
    """Equal up to trivial single-key/single-item wrapping, number form, and whitespace."""
    left, right = _unwrap(left), _unwrap(right)
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            values_equivalent(left[key], right[key]) for key in left
        )
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(
            values_equivalent(a, b) for a, b in zip(left, right)
        )
    if left == right:
        return True
    numbers = _number(left), _number(right)
    if None not in numbers:
        return math.isclose(numbers[0], numbers[1], rel_tol=1e-6, abs_tol=1e-9)
    if isinstance(left, str) and isinstance(right, str):
        return " ".join(left.split()) == " ".join(right.split())
    return False


def _delivered_results(result: Any) -> list[tuple[Any, str | None]]:
    """Readings of a submitted result: as given, or the observation it wraps."""
    readings = [(result, None)]
    if isinstance(result, dict):
        for key in ("content", "output"):
            if key in result:
                parsed = _parsed_output(result[key])
                if parsed is not None:
                    readings.append((parsed, "observation_envelope"))
    elif isinstance(result, str):
        parsed = _parsed_output(result)
        if parsed is not None:
            readings.append((parsed, "serialized_result"))
    return readings


_SOURCE_FIELDS = {"tool_name", "source_tool", "source_tool_name", "source", "tool"}
_PAYLOAD_FIELDS = ("result", "output", "content", "observation", "response", "data")
_SUBMIT_LABELS = {"submit", "submit_answer", "submission"}


def _bare_name(value: Any) -> Any:
    """`default_api:submit` and `functions.submit` name the same function."""
    if not isinstance(value, str):
        return value
    return value.rsplit(":", 1)[-1].rsplit(".", 1)[-1]


def _observed_payload(observed: dict) -> Any:
    output = observed.get("output")
    if isinstance(output, dict) and "content" in output:
        return _parsed_output(output["content"])
    return _parsed_output(output)


def _successful(observations: list[dict] | None, tool_name: str) -> list[dict]:
    return [
        item
        for item in observations or []
        if item.get("status") == "ok" and item.get("tool_name") == tool_name
    ]


def _metadata_matches(key: str, value: Any, observed: dict, sources: set[str]) -> bool:
    """A wrapper field is dropped only when the observation states the same value."""
    output = observed.get("output") if isinstance(observed.get("output"), dict) else {}
    arguments = observed.get("arguments")
    if key in _SOURCE_FIELDS:
        return _bare_name(value) in sources
    if key in {"observation_id", "record_id"}:
        return value == observed.get("observation_id")
    if key == "observation_sha256":
        return value == output.get("observation_sha256")
    if key == "arguments":
        requests = [arguments, output.get("arguments")]
        requests = [
            {k: v for k, v in item.items() if k != "record_id"}
            for item in requests
            if isinstance(item, dict)
        ]
        return value in requests + [item.get("arguments") for item in requests]
    if key == "status":
        return value in {"ok", "success"}
    return False


def _source_result_readings(
    result: Any, tool_name: str, observations: list[dict] | None
) -> list[tuple[Any, str]]:
    """Remove delivery wrappers only when a public observation proves their meaning.

    Every wrapper field (source label, record ID, arguments, hash) must state the
    same value as one successful observation, and the remaining payload must be
    that observation's complete payload. Unknown metadata is never dropped.
    """
    readings = []
    for observed in _successful(observations, tool_name):
        payload = _observed_payload(observed)
        if payload is None:
            continue
        sources = {tool_name}
        arguments = observed.get("arguments")
        if isinstance(arguments, dict) and isinstance(arguments.get("tool_name"), str):
            sources.add(arguments["tool_name"])
        candidate, peeled = result, False
        for _ in range(16):
            if peeled and _payload_equivalent(candidate, payload):
                readings.append((candidate, "source_result_envelope"))
                break
            if isinstance(candidate, list) and len(candidate) == 1:
                candidate, peeled = candidate[0], True
                continue
            if isinstance(candidate, str):
                parsed = _parsed_output(candidate)
                if parsed is None:
                    break
                candidate, peeled = parsed, True
                continue
            if not isinstance(candidate, dict):
                break
            field = next(
                (
                    key
                    for key in _PAYLOAD_FIELDS
                    if key in candidate
                    and all(
                        _metadata_matches(other, candidate[other], observed, sources)
                        for other in set(candidate) - {key}
                    )
                ),
                None,
            )
            if field is None:
                break
            candidate, peeled = candidate[field], True
    return readings


def _relabel_code(label: Any, tool_name: Any, observations: list[dict] | None) -> str | None:
    """A non-source label (the submit function) or the routed operation name."""
    if label is None or _bare_name(label) in _SUBMIT_LABELS:
        return "submit_function_label"
    if _bare_name(label) == tool_name:
        return "namespaced_tool_label"
    for observed in _successful(observations, tool_name):
        arguments = observed.get("arguments")
        if isinstance(arguments, dict) and arguments.get("tool_name") == label:
            return "routed_operation_label"
    return None


def _payload_equivalent(left: Any, right: Any) -> bool:
    """Compare observation payloads without unwrapping single-key objects."""
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            _payload_equivalent(left[key], right[key]) for key in left
        )
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(
            _payload_equivalent(a, b) for a, b in zip(left, right)
        )
    if isinstance(left, (dict, list)) or isinstance(right, (dict, list)):
        return False
    return values_equivalent(left, right)


def submission_equivalent(
    submission: Any, expected: Any, *, observations: list[dict] | None = None
) -> tuple[bool, str | None]:
    """Whether a Worker submission delivers the expected record, and how it was read."""
    if submission == expected:
        return True, None
    if not isinstance(submission, dict) or not isinstance(expected, dict):
        return False, None
    tool_name = expected.get("tool_name")
    relabel = None
    if submission.get("tool_name") != tool_name:
        relabel = _relabel_code(submission.get("tool_name"), tool_name, observations)
        if relabel is None:
            return False, None
    if "observation_sha256" in expected:
        digest = expected["observation_sha256"]
        candidates = [submission.get("observation_sha256")]
        if isinstance(submission.get("result"), dict):
            candidates.append(submission["result"].get("observation_sha256"))
        if digest not in candidates:
            return False, None
        if relabel and not any(
            isinstance(item.get("output"), dict)
            and item["output"].get("observation_sha256") == digest
            for item in _successful(observations, tool_name)
        ):
            return False, None
        code = "observation_hash_in_envelope" if digest in candidates[1:] else None
        return True, relabel or code
    if "result" not in expected:
        return False, None
    readings = _delivered_results(submission.get("result"))
    readings += [
        recovered
        for reading, _ in readings
        for recovered in _source_result_readings(reading, tool_name, observations)
    ]
    for reading, code in readings:
        if not values_equivalent(reading, expected["result"]):
            continue
        if relabel and not any(
            _payload_equivalent(_observed_payload(item), reading)
            for item in _successful(observations, tool_name)
        ):
            continue
        return True, relabel or code or "equivalent_value"
    return False, None
