"""A bounded, resettable microtask environment built from frozen observations."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import jsonschema
from adapters.common import hash_file, hash_record

BENCH_ROOT = Path(__file__).resolve().parents[1]
ENVIRONMENT_KIND = "recorded_observations_v1"
WORKER_PROTOCOL_VERSION = "worker-protocol-v4-exact-record-selection"
_SERVICE_WRAPPER = "past_service_call"


def load_fixture(
    ref: str, *, root: Path = BENCH_ROOT, expected_sha256: str | None = None
) -> dict[str, Any]:
    path = (root / ref).resolve()
    parts = path.relative_to(root.resolve()).parts
    if (
        not parts
        or parts[0] != "data"
        or path.suffix != ".json"
        or {"oracle", "oracles", "graders", "tests", "solution"}.intersection(parts)
    ):
        raise ValueError("environment must be a public benchmark fixture")
    if expected_sha256 is not None and hash_file(path) != expected_sha256:
        raise ValueError("public environment byte hash mismatch")
    fixture = json.loads(path.read_text(encoding="utf-8"))
    if fixture.get("environment_kind") != ENVIRONMENT_KIND:
        raise ValueError("unknown trace environment kind")
    return fixture


def _canonical_text(value: str) -> str:
    """Line endings, trailing spaces, and surrounding blank lines carry no meaning."""
    lines = value.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    return "\n".join(line.rstrip() for line in lines).strip("\n")


def arguments_match(actual: dict, required: dict, *, exact: bool = False) -> bool:
    """Match predicates as subsets, or complete fixture requests with ``exact``."""
    if not isinstance(actual, dict) or not isinstance(required, dict):
        return False
    if exact and set(actual) != set(required):
        return False
    for key, expected in required.items():
        if key not in actual:
            return False
        value = actual[key]
        if key in {"query", "keywords"} and isinstance(value, str) and isinstance(expected, str):
            if " ".join(value.casefold().split()) != " ".join(expected.casefold().split()):
                return False
        elif isinstance(expected, dict):
            if not arguments_match(value, expected, exact=exact):
                return False
        elif isinstance(value, str) and isinstance(expected, str):
            if _canonical_text(value) != _canonical_text(expected):
                return False
        elif value != expected:
            return False
    return True


def replay_tool_schemas(tool_schemas: list[dict]) -> list[dict]:
    """Advertise the optional public record selector without changing frozen tools."""
    tools = copy.deepcopy(tool_schemas)
    for tool in tools:
        function = tool.get("function", {})
        schema = function.get("parameters", {})
        if (
            function.get("name") == "submit"
            or schema.get("type") != "object"
            or "record_id" in schema.get("properties", {})
        ):
            continue
        schema.setdefault("properties", {})["record_id"] = {"type": "string"}
        description = function.get("description", "")
        function["description"] = (
            description
            + " If a request returns ambiguous_recorded_observation, repeat the same "
            "request with record_id set to an ID in the error response's record_ids "
            "list to select a public record."
        ).strip()
    return tools


class TraceEnvironment:
    """Supported requests return recorded observations; other requests fail explicitly.

    This environment does not execute arbitrary programs or emulate the open web.
    Each observation is an independent supported branch, usable in any order.
    """

    def __init__(self, fixture: dict[str, Any], tool_schemas: list[dict] | None = None):
        if fixture.get("environment_kind") != ENVIRONMENT_KIND:
            raise ValueError("unknown trace environment kind")
        self.fixture = copy.deepcopy(fixture)
        self.submission_schema = fixture.get("submission_schema", {"type": "object"})
        self.max_actions = fixture.get("max_actions", 16)
        if type(self.max_actions) is not int or self.max_actions < 1:
            raise ValueError("invalid environment action budget")
        self.schemas = {
            item["function"]["name"]: item["function"]["parameters"]
            for item in (tool_schemas or fixture.get("tool_schemas", []))
        }
        observations = self.fixture.get("observations", [])
        if not isinstance(observations, list) or any(
            not isinstance(item, dict)
            or not isinstance(item.get("id"), str)
            or not isinstance(item.get("tool_name"), str)
            or not isinstance(item.get("arguments"), dict)
            or "output" not in item
            for item in observations
        ):
            raise ValueError("invalid recorded observations")
        if len({item["id"] for item in observations}) != len(observations):
            raise ValueError("duplicate observation IDs")
        self.record_selector_tools = {
            tool_name
            for tool_name, schema in self.schemas.items()
            if tool_name != "submit"
            and "record_id" not in schema.get("properties", {})
            and not any(
                "record_id" in variant
                for item in observations
                if item["tool_name"] == tool_name
                for variant in [item["arguments"], *item.get("equivalent_arguments", [])]
            )
        }
        self.reset()

    def reset(self) -> dict:
        self.events: list[dict] = []
        self.submission: dict | None = None
        self.terminal = False
        return self.state()

    def state(self) -> dict:
        return {
            "terminal": self.terminal,
            "submission": copy.deepcopy(self.submission),
            "observed_ids": sorted(
                {item["observation_id"] for item in self.events if "observation_id" in item}
            ),
        }

    def step(self, tool_name: str, arguments: Any) -> dict:
        normalization = None
        if not self.terminal and isinstance(arguments, dict):
            original_arguments = arguments
            has_selector = tool_name in self.record_selector_tools and "record_id" in arguments
            if has_selector:
                arguments = {key: value for key, value in arguments.items() if key != "record_id"}
            if tool_name == "submit":
                arguments, normalization = self._normalize_submission(arguments)
            else:
                tool_name, arguments, normalization = self._normalize_wrapped_request(
                    tool_name, arguments
                )
            if has_selector:
                arguments = {**arguments, "record_id": original_arguments["record_id"]}
                if normalization:
                    normalization["original_arguments"] = copy.deepcopy(original_arguments)
        event = {"tool_name": tool_name, "arguments": copy.deepcopy(arguments)}
        if normalization:
            event["protocol_normalization"] = normalization
        if self.terminal:
            result = {"status": "error", "error": "episode_already_submitted"}
        elif (
            tool_name != "submit"
            and sum(item["tool_name"] != "submit" for item in self.events) >= self.max_actions
        ):
            result = {"status": "error", "error": "action_budget_exhausted"}
        elif not isinstance(arguments, dict):
            result = {"status": "error", "error": "arguments_must_be_object"}
        else:
            result = self._execute(tool_name, arguments)
        event.update(result)
        self.events.append(event)
        return copy.deepcopy(result)

    def _normalize_wrapped_request(self, tool_name: str, arguments: dict) -> tuple:
        if _SERVICE_WRAPPER not in self.schemas:
            return tool_name, arguments, None
        if self._execute(tool_name, arguments).get("status") == "ok":
            return tool_name, arguments, None
        recorded = [
            item
            for item in self.fixture["observations"]
            if item["tool_name"] == _SERVICE_WRAPPER
        ]
        operations = {
            item["arguments"]["tool_name"]
            for item in recorded
            if isinstance(item["arguments"].get("tool_name"), str)
        }
        if tool_name != _SERVICE_WRAPPER and (
            tool_name in self.schemas or tool_name not in operations
        ):
            return tool_name, arguments, None
        variants = [
            variant
            for item in recorded
            for variant in [item["arguments"], *item.get("equivalent_arguments", [])]
        ]
        if tool_name == _SERVICE_WRAPPER and arguments in variants:
            return tool_name, arguments, None
        candidate = (
            arguments
            if tool_name == _SERVICE_WRAPPER
            else {"tool_name": tool_name, "arguments": arguments}
        )
        supported = {}
        # Remove only repeated service envelopes; all operation names and leaf
        # arguments must still match an entire public request exactly.
        for _ in range(16):
            if not isinstance(candidate, dict):
                break
            if candidate in variants:
                supported[hash_record(candidate)] = candidate
            if set(candidate) == {"arguments"} and isinstance(candidate["arguments"], dict):
                candidate = candidate["arguments"]
                continue
            if set(candidate) != {"tool_name", "arguments"}:
                break
            operation, inner = candidate["tool_name"], candidate["arguments"]
            if not isinstance(inner, dict):
                break
            if operation == _SERVICE_WRAPPER:
                candidate = inner
            elif set(inner) == {"tool_name", "arguments"} and inner["tool_name"] == operation:
                candidate = {"tool_name": operation, "arguments": inner["arguments"]}
            elif set(inner) == {"arguments"} and isinstance(inner["arguments"], dict):
                candidate = {"tool_name": operation, "arguments": inner["arguments"]}
            else:
                break
        if len(supported) != 1:
            return tool_name, arguments, None
        canonical = next(iter(supported.values()))
        return _SERVICE_WRAPPER, canonical, {
            "code": "worker_wrapper_request",
            "original_tool_name": tool_name,
            "original_arguments": copy.deepcopy(arguments),
            "normalized_tool_name": _SERVICE_WRAPPER,
        }

    def _normalize_submission(self, arguments: dict) -> tuple:
        alias = arguments.get("tool_name")
        if not isinstance(alias, str) or alias in self.schemas:
            return arguments, None
        supported = [
            event
            for event in self.events
            if event.get("status") == "ok"
            and event.get("tool_name") == _SERVICE_WRAPPER
            and isinstance(event.get("output"), dict)
            and event["output"].get("tool_name") == _SERVICE_WRAPPER
            and isinstance(event["output"].get("arguments"), dict)
            and event["output"]["arguments"].get("tool_name") == alias
        ]
        if not supported:
            return arguments, None
        canonical = {**arguments, "tool_name": _SERVICE_WRAPPER}
        return canonical, {
            "code": "worker_submission_tool_alias",
            "original_tool_name": alias,
            "normalized_tool_name": _SERVICE_WRAPPER,
            "supporting_observation_ids": sorted(
                {event["observation_id"] for event in supported}
            ),
        }

    def _execute(self, tool_name: str, arguments: dict) -> dict:
        has_selector = tool_name in self.record_selector_tools and "record_id" in arguments
        record_id = arguments.get("record_id") if has_selector else None
        if has_selector:
            if not isinstance(record_id, str) or not record_id:
                return {"status": "error", "error": "invalid_record_id"}
            arguments = {key: value for key, value in arguments.items() if key != "record_id"}
        schema = self.submission_schema if tool_name == "submit" else self.schemas.get(tool_name)
        if schema:
            try:
                jsonschema.validate(arguments, schema)
            except jsonschema.ValidationError:
                return {"status": "error", "error": "invalid_tool_arguments"}
        if tool_name == "submit":
            self.submission = copy.deepcopy(arguments)
            self.terminal = True
            return {"status": "accepted", "state_sha256": hash_record(self.state())}
        matching = []
        for item in self.fixture["observations"]:
            variants = [item["arguments"], *item.get("equivalent_arguments", [])]
            if item["tool_name"] == tool_name and any(
                arguments_match(arguments, variant, exact=True)
                for variant in variants
            ):
                matching.append(item)
        if has_selector:
            selected = next(
                (item for item in self.fixture["observations"] if item["id"] == record_id), None
            )
            if selected is None:
                return {"status": "error", "error": "unknown_record_id"}
            if selected not in matching:
                return {"status": "error", "error": "record_id_request_mismatch"}
            matching = [selected]
        if not matching:
            known = {
                item["tool_name"] for item in self.fixture["observations"]
            } | self.schemas.keys()
            return {
                "status": "error",
                "error": "unsupported_request" if tool_name in known else "unknown_tool",
            }
        if len({hash_record(item["output"]) for item in matching}) != 1:
            return {
                "status": "error",
                "error": "ambiguous_recorded_observation",
                "record_ids": sorted(item["id"] for item in matching),
            }
        item = matching[0]
        return {
            "status": "ok",
            "observation_id": item["id"],
            "output": copy.deepcopy(item["output"]),
        }
