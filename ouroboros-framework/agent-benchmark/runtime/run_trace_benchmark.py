"""Run frozen role cases, caching responses without loading private oracles."""

from __future__ import annotations

import argparse
import asyncio
import copy
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

BENCH_ROOT = Path(__file__).resolve().parents[1]
for import_root in (BENCH_ROOT, BENCH_ROOT.parent):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

from adapters.common import canonical_bytes, hash_file, hash_record  # noqa: E402
from extraction.source_microtasks import _parsed_output  # noqa: E402
from runtime.run_role_benchmark import (  # noqa: E402
    MESSAGE_RENDERER_VERSION,
    adapt_request_messages,
    load_public_case,
    message_renderer_version,
    request_message_adapter,
    role_messages,
    run_case,
)
from runtime.trace_environment import (  # noqa: E402
    WORKER_PROTOCOL_VERSION,
    TraceEnvironment,
    load_fixture,
    replay_tool_schemas,
)

SMOKE_MODEL = "public-only-scripted-smoke-v2"
MODEL_RUNNER_VERSION = "trace-model-runner-v2"
MODEL_PROFILES = {
    "gpt-6.1-sol": {
        "provider": "openai",
        "default_model": "gpt-6.1-sol",
        "api_key_env": "OPENAI_API_KEY",
        "base_url_env": "OPENAI_BASE_URL",
        "api_version": "",
        "reasoning_dialect": "openai",
    },
    "gemini-2.5-pro": {
        "provider": "azure",
        "default_model": "gemini-2.5-pro",
        "api_key_env": "OURO_LLM_API_KEY",
        "base_url_env": "OURO_LLM__BASE_URL",
        "api_version": "2024-03-01-preview",
        "reasoning_dialect": "gemini",
    },
    "gemini-3.5-flash": {
        "provider": "azure",
        "default_model": "gemini-3.5-flash",
        "api_key_env": "OURO_LLM_API_KEY_2",
        "base_url_env": "OURO_LLM__BASE_URL",
        "api_version": "2024-03-01-preview",
        "reasoning_dialect": "gemini",
    },
    "gemini-3.7-flash": {
        "provider": "azure",
        "default_model": "gemini-3.7-flash",
        "api_key_env": "OURO_LLM_API_KEY_2",
        "base_url_env": "OURO_LLM__BASE_URL",
        "api_version": "2024-03-01-preview",
        "reasoning_dialect": "gemini",
    },
    "seed-2.0-lite": {
        "provider": "openai",
        "default_model": "ep-20260813230226-mg95d",
        "api_key_env": "SEED_API_KEY",
        "base_url_env": "SEED_API_URL",
        "api_version": "",
        "reasoning_dialect": "ark",
    },
    **{
        name: {
            "provider": "openai",
            "default_model": name,
            "api_key_env": "LOCAL_LLM_API_KEY",
            "base_url_env": "LOCAL_LLM_BASE_URL",
            "api_version": "",
            "reasoning_dialect": "openai",
            "timeout": 1800,
            "stream_hard_timeout": 1920,
        }
        for name in ("qwen3.5-9b", "qwen3.8-27b")
    },
}


ANSWER_POLICIES = {
    name: {"answer_mode": "tool", "answer_retry": True, "retry_kwargs": {"enable_thinking": False}}
    for name in ("qwen3.5-9b", "qwen3.8-27b")
}
DEFAULT_ANSWER_POLICY = {"answer_mode": "content", "answer_retry": False, "retry_kwargs": {}}
# Model-card sampling values the serving stack does not apply on its own.
# Qwen3.5-9B ships no generation_config.json; its card sets presence_penalty=1.5
# for thinking mode. Qwen3.8-27B's card sets 0.0 for thinking mode (the default).
SAMPLING = {"qwen3.5-9b": {"presence_penalty": 1.5}}


def answer_policy(profile: str | None, answer_mode: str | None) -> dict:
    """Small local models answer through a constrained function call by default."""
    policy = dict(ANSWER_POLICIES.get(profile, DEFAULT_ANSWER_POLICY))
    if answer_mode:
        policy["answer_mode"] = answer_mode
    return policy


def configure_profile(name: str) -> dict:
    from ouroboros.core.config import apply_config_overrides, get_settings

    settings = get_settings()
    llm = {
        **MODEL_PROFILES[name],
        "thinking": None,
        "enable_thinking": None,
        "nonproductive_max_retries": 0,
    }
    apply_config_overrides({"llm": llm}, settings)
    apply_config_overrides(
        {"role_llm": {role: llm for role in ("judge", "manager", "worker")}}, settings
    )
    for role in ("judge", "manager", "worker"):
        config = settings.role_llm[role]
        if not config.api_key or not config.base_url:
            raise ValueError(f"credentials or gateway missing for {name}:{role}")
    return {
        "profile": name,
        **MODEL_PROFILES[name],
        "thinking": "model_default",
        "gateway_sha256": hash_record(settings.llm.base_url),
    }


def _minimal_value(schema: dict) -> Any:
    if "const" in schema:
        return schema["const"]
    if schema.get("enum"):
        return schema["enum"][0]
    kind = schema.get("type")
    if isinstance(kind, list):
        kind = next((value for value in kind if value != "null"), "null")
    if kind == "object" or "properties" in schema:
        return {
            key: _minimal_value(schema.get("properties", {}).get(key, {}))
            for key in schema.get("required", [])
        }
    if kind == "array":
        return [_minimal_value(schema.get("items", {})) for _ in range(schema.get("minItems", 0))]
    if kind == "boolean":
        return False
    if kind == "null":
        return None
    if kind in {"number", "integer"}:
        return schema.get("minimum", 0)
    return ""


def smoke_case(case: dict, *, root: Path = BENCH_ROOT) -> dict:
    """Exercise visible requests with a schema-valid default, without answer access."""
    public = case["public_input"]
    messages = role_messages(case)
    result = {
        "case_id": case["case_id"],
        "role": case["role"],
        "input_sha256": case["input_sha256"],
        "messages_sha256": hash_record(messages),
        "model": SMOKE_MODEL,
        "content": "",
        "tool_calls": [],
        "finish_reason": "stop",
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "reasoning_tokens": 0},
        "status": "ok",
    }
    if case["role"] == "worker":
        fixture = load_fixture(
            public["environment_ref"], root=root, expected_sha256=public.get("environment_sha256")
        )
        environment = TraceEnvironment(fixture, public.get("tool_schemas", []))
        visible = {}
        for message in public.get("messages", []):
            if message.get("role") == "user":
                try:
                    value = json.loads(message["content"])
                except (ValueError, TypeError):
                    continue
                if isinstance(value, dict):
                    visible.update(value)
        requested = visible.get("requested_record")
        native = requested is not None and requested.get("tool_name") in environment.schemas
        if native:
            environment.step(requested["tool_name"], requested["arguments"])
        for record in visible.get("record_catalog", []):
            if not native and requested == {
                key: record.get(key) for key in ("tool_name", "arguments")
            }:
                environment.step("inspect_record", {"record_id": record["record_id"]})
        for request in visible.get("tool_requests", []):
            environment.step(request["tool_name"], request["arguments"])
        submission = _minimal_value(environment.submission_schema)
        accepted = [event for event in environment.events if event["status"] == "ok"]
        if accepted:
            observed = accepted[-1]["output"]
            if environment.submission_schema == {"type": "object"}:
                submission = {"output": observed}
            elif "output" in submission:
                submission["output"] = observed
            elif isinstance(observed, dict):
                for field in ("tool_name", "observation_sha256"):
                    if field in submission and field in observed:
                        submission[field] = observed[field]
                if "result" in submission:
                    parsed = _parsed_output(observed.get("content"))
                    if parsed is not None:
                        submission["result"] = parsed
        environment.step("submit", submission)
        result.update({"environment_sha256": hash_record(fixture), "actions": environment.events})
    else:
        submission = _minimal_value(public["output_schema"])
    result["content"] = json.dumps(submission, ensure_ascii=False, sort_keys=True)
    return result


def _wire_schema(value: Any) -> Any:
    """Keep validation unchanged while using gateway-compatible schema syntax."""
    if isinstance(value, list):
        return [_wire_schema(item) for item in value]
    if not isinstance(value, dict):
        return value
    result = {key: _wire_schema(item) for key, item in value.items()}
    if isinstance(result.get("type"), list):
        alternatives = [_wire_schema({"type": kind}) for kind in result.pop("type")]
        if "anyOf" in result:
            result.setdefault("allOf", []).append({"anyOf": alternatives})
        else:
            result["anyOf"] = alternatives
    if result.get("type") == "array":
        result.setdefault("items", {})
    return result


def _worker_tools(public: dict, submission_schema: dict) -> list[dict]:
    return [
        *replay_tool_schemas(public["tool_schemas"]),
        {
            "type": "function",
            "function": {
                "name": "submit",
                "description": "Submit the final microtask result.",
                "parameters": submission_schema,
            },
        },
    ]


async def run_worker_case(
    case: dict,
    *,
    model: str,
    timeout_seconds: int = 90,
    max_steps: int = 16,
    root: Path = BENCH_ROOT,
    client: Any = None,
    max_tokens: int = 2048,
    request_messages: list[dict[str, Any]] | None = None,
    sampling: dict[str, Any] | None = None,
) -> dict:
    public = case["public_input"]
    fixture = load_fixture(
        public["environment_ref"], root=root, expected_sha256=public.get("environment_sha256")
    )
    environment = TraceEnvironment(fixture, public.get("tool_schemas", []))
    rendered_messages = role_messages(case)
    frozen_hash = hash_record(rendered_messages)
    messages = copy.deepcopy(
        request_messages if request_messages is not None else rendered_messages
    )
    tools = _wire_schema(_worker_tools(public, environment.submission_schema))
    if client is None:
        from ouroboros.core.llm import LLMClient

        client = LLMClient(max_retries=0)
    usage = {"prompt_tokens": 0, "completion_tokens": 0, "reasoning_tokens": 0}
    response = None
    content = ""
    call_finish_reasons = []
    for _ in range(max_steps):
        response = await asyncio.wait_for(
            client.chat(
                messages,
                model=model,
                temperature=public.get("temperature", 0),
                max_tokens=max_tokens,
                tools=tools,
                timeout=timeout_seconds,
                phase="worker.benchmark",
                **(sampling or {}),
            ),
            timeout=timeout_seconds + 10,
        )
        for field in usage:
            usage[field] += getattr(response, field, 0)
        call_finish_reasons.append(getattr(response, "finish_reason", None))
        content = response.content or ""
        if not response.tool_calls:
            try:
                submission = json.loads(content)
            except ValueError:
                submission = None
            if submission is not None:
                environment.step("submit", submission)
            break
        # The shared client returns parsed arguments; gateways require JSON strings.
        wire_calls = []
        for index, call in enumerate(response.tool_calls):
            function = call.get("function", {})
            raw = function.get("arguments", {})
            wire_calls.append(
                {
                    "id": call.get("id") or f"call_{len(environment.events)}_{index}",
                    "type": "function",
                    "function": {
                        "name": function.get("name", ""),
                        "arguments": raw
                        if isinstance(raw, str)
                        else json.dumps(raw, ensure_ascii=False, sort_keys=True),
                    },
                }
            )
            if call.get("signature"):
                wire_calls[-1]["signature"] = call["signature"]
        messages.append({"role": "assistant", "content": content or None, "tool_calls": wire_calls})
        for call in wire_calls:
            function = call.get("function", {})
            raw = function.get("arguments", {})
            try:
                arguments = json.loads(raw) if isinstance(raw, str) else raw
            except ValueError:
                arguments = None
            observation = environment.step(function.get("name", ""), arguments)
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call["id"],
                    "content": json.dumps(observation, ensure_ascii=False, sort_keys=True),
                }
            )
            if environment.terminal:
                break
        if environment.terminal:
            content = json.dumps(environment.submission, ensure_ascii=False, sort_keys=True)
            break
    return {
        "case_id": case["case_id"],
        "role": "worker",
        "input_sha256": case["input_sha256"],
        "messages_sha256": frozen_hash,
        "environment_sha256": hash_record(fixture),
        "tools_sha256": hash_record(tools),
        "model": response.model if response is not None else model,
        "content": content,
        "tool_calls": [],
        "actions": environment.events,
        "finish_reason": "submitted"
        if environment.terminal
        else "step_limit"
        if max_steps
        else "not_started",
        "usage": usage,
        "call_finish_reasons": call_finish_reasons,
        "status": "ok",
    }


async def run_manifest(
    manifest_path: Path,
    output_dir: Path,
    *,
    mode: str = "smoke",
    model: str | None = None,
    timeout_seconds: int = 90,
    max_steps: int = 16,
    root: Path = BENCH_ROOT,
    concurrency: int = 1,
    max_tokens: int = 16384,
    profile: str | None = None,
    answer_mode: str | None = None,
) -> dict:
    policy = answer_policy(profile, answer_mode)
    sampling = dict(SAMPLING.get(profile, {}))
    if mode not in {"smoke", "model"} or mode == "model" and not model:
        raise ValueError("model runs require an explicit model")
    if concurrency < 1 or max_tokens < 1:
        raise ValueError("concurrency and max_tokens must be positive")
    identity = configure_profile(profile) if profile else None
    if identity and model != identity["default_model"]:
        raise ValueError("requested model differs from explicit profile")
    client = None
    if mode == "model":
        from ouroboros.core.llm import LLMClient

        client = LLMClient(max_retries=2)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    index = (root / manifest["source_index_ref"]).resolve()
    if (
        not index.is_relative_to(root.resolve())
        or hash_file(index) != manifest["source_index_sha256"]
    ):
        raise ValueError("source index hash changed")
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "manifest_id": manifest["manifest_id"],
        "cases": len(manifest["cases"]),
        "mode": mode,
        "completed": 0,
        "cached": 0,
        "failed": 0,
        "model": model,
        "profile": profile,
        "max_tokens": max_tokens,
        "max_steps": max_steps,
        "timeout_seconds": timeout_seconds,
        "concurrency": concurrency,
        "runner_version": MODEL_RUNNER_VERSION if mode == "model" else SMOKE_MODEL,
        "message_renderer_version": MESSAGE_RENDERER_VERSION,
    }
    if policy != DEFAULT_ANSWER_POLICY:
        summary["answer_policy"] = policy
    if sampling:
        summary["sampling"] = sampling
    semaphore = asyncio.Semaphore(concurrency)

    async def execute(entry: dict) -> None:
        if not re.fullmatch(r"case:[0-9a-f]{64}", entry["case_id"]):
            raise ValueError("invalid case ID")
        result_path = output_dir / f"{entry['case_id']}.json"
        case_path = (root / entry["case_ref"]).resolve()
        try:
            if (
                not case_path.is_relative_to(root.resolve())
                or hash_file(case_path) != entry["case_sha256"]
            ):
                raise ValueError("case byte hash mismatch")
            if root == BENCH_ROOT:
                case = load_public_case(case_path)
            else:
                case = json.loads(case_path.read_text(encoding="utf-8"))
                if hash_record(case["public_input"]) != case["input_sha256"]:
                    raise ValueError("case input hash mismatch")
            if (case.get("case_id"), case.get("role")) != (entry["case_id"], entry["role"]):
                raise ValueError("manifest case identity differs")
            fixture = (
                load_fixture(
                    case["public_input"]["environment_ref"],
                    root=root,
                    expected_sha256=case["public_input"].get("environment_sha256"),
                )
                if case["role"] == "worker"
                else None
            )
            rendered_messages = role_messages(case)
            message_adapter = request_message_adapter(profile) if mode == "model" else None
            outbound_messages = adapt_request_messages(rendered_messages, message_adapter)
            request_identity = {
                "input_sha256": case["input_sha256"],
                "messages_sha256": hash_record(rendered_messages),
                "message_renderer_version": message_renderer_version(case),
                "runner_version": MODEL_RUNNER_VERSION if mode == "model" else SMOKE_MODEL,
                "mode": mode,
                "model": model,
                "timeout_seconds": timeout_seconds,
                "max_steps": max_steps,
                "max_tokens": max_tokens if mode == "model" else None,
                "profile": identity,
                "environment": hash_record(fixture) if fixture is not None else None,
            }
            if message_adapter:
                request_identity["request_messages_sha256"] = hash_record(outbound_messages)
                request_identity["request_message_adapter"] = message_adapter
            if mode == "model" and case["role"] != "worker" and policy != DEFAULT_ANSWER_POLICY:
                request_identity["answer_policy"] = policy
            if mode == "model" and sampling:
                request_identity["sampling"] = sampling
            if mode == "model" and case["role"] == "worker":
                request_identity["worker_protocol_version"] = WORKER_PROTOCOL_VERSION
                tools = _worker_tools(
                    case["public_input"], fixture.get("submission_schema", {"type": "object"})
                )
                wire_tools = _wire_schema(tools)
                if wire_tools != tools:
                    request_identity["wire_tools_sha256"] = hash_record(wire_tools)
            request_hash = hash_record(request_identity)
            if result_path.is_file():
                try:
                    cached = json.loads(result_path.read_text(encoding="utf-8"))
                except (ValueError, UnicodeError):
                    cached = {}
                if cached.get("request_sha256") == request_hash and cached.get("status") == "ok":
                    summary["cached"] += 1
                    return
            started = time.monotonic()
            if mode == "smoke":
                result = smoke_case(case, root=root)
            elif case["role"] == "worker":
                result = await run_worker_case(
                    case,
                    model=model,
                    timeout_seconds=timeout_seconds,
                    max_steps=max_steps,
                    root=root,
                    client=client,
                    max_tokens=max_tokens,
                    request_messages=outbound_messages if message_adapter else None,
                    sampling=sampling,
                )
            else:
                result = await run_case(
                    case,
                    model=model,
                    timeout_seconds=timeout_seconds,
                    max_tokens=max_tokens,
                    client=client,
                    request_messages=outbound_messages if message_adapter else None,
                    sampling=sampling,
                    **policy,
                )
                result["status"] = "ok"
            result["request_sha256"] = request_hash
            result["requested_model"] = model
            result["profile"] = profile
            if message_adapter:
                result["request_messages_sha256"] = hash_record(outbound_messages)
                result["request_message_adapter"] = message_adapter
            result["latency_seconds"] = round(time.monotonic() - started, 3)
            result["run_config"] = {
                "max_tokens": max_tokens,
                "max_steps": max_steps,
                "timeout_seconds": timeout_seconds,
                "runner_version": summary["runner_version"],
                "message_renderer_version": message_renderer_version(case),
            }
            if case["role"] == "worker":
                result["run_config"]["worker_protocol_version"] = WORKER_PROTOCOL_VERSION
            elif policy != DEFAULT_ANSWER_POLICY:
                result["run_config"]["answer_policy"] = policy
            if sampling:
                result["run_config"]["sampling"] = sampling
            summary["completed"] += 1
        except Exception as error:
            result = {
                "case_id": entry["case_id"],
                "role": entry["role"],
                "status": "error",
                "error_type": type(error).__name__,
                "http_status": getattr(error, "status_code", None),
                "model": SMOKE_MODEL if mode == "smoke" else model,
            }
            summary["failed"] += 1
        result_path.write_bytes(canonical_bytes(result) + b"\n")
        finished = summary["completed"] + summary["failed"] + summary["cached"]
        if finished % 10 == 0:
            print(
                json.dumps(
                    {
                        "profile": profile,
                        "finished": finished,
                        "cases": summary["cases"],
                        "failed": summary["failed"],
                    }
                ),
                flush=True,
            )
        (output_dir / "run_summary.json").write_bytes(canonical_bytes(summary) + b"\n")

    async def bounded(entry: dict) -> None:
        async with semaphore:
            await execute(entry)

    await asyncio.gather(*(bounded(entry) for entry in manifest["cases"]))
    (output_dir / "run_summary.json").write_bytes(canonical_bytes(summary) + b"\n")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--mode", choices=("smoke", "model"), default="smoke")
    parser.add_argument("--model")
    parser.add_argument("--profile", choices=tuple(MODEL_PROFILES))
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--max-tokens", type=int, default=16384)
    parser.add_argument("--timeout-seconds", type=int, default=90)
    parser.add_argument("--max-steps", type=int, default=16)
    parser.add_argument(
        "--answer-mode",
        choices=("content", "tool"),
        help="Judge/Manager answer channel; local Qwen profiles default to tool",
    )
    args = parser.parse_args()
    summary = asyncio.run(
        run_manifest(
            args.manifest,
            args.output_dir,
            mode=args.mode,
            model=args.model
            or (MODEL_PROFILES[args.profile]["default_model"] if args.profile else None),
            timeout_seconds=args.timeout_seconds,
            max_steps=args.max_steps,
            concurrency=args.concurrency,
            max_tokens=args.max_tokens,
            profile=args.profile,
            answer_mode=args.answer_mode,
        )
    )
    print(json.dumps(summary, sort_keys=True))
    return int(bool(summary["failed"]))


if __name__ == "__main__":
    raise SystemExit(main())
