"""Run one frozen public benchmark case with the configured Ouroboros LLM."""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import sys
from pathlib import Path
from typing import Any

BENCH_ROOT = Path(__file__).resolve().parents[1]
MESSAGE_RENDERER_VERSION = "public-contract-v4"
LEGACY_MESSAGE_RENDERER_VERSION = "public-contract-v2"
QWEN_PROFILES = frozenset({"qwen3.5-9b", "qwen3.8-27b"})
QWEN_REQUEST_MESSAGE_ADAPTER = "qwen-leading-system-merge-v1"
ANSWER_MODES = ("content", "tool")
ANSWER_FUNCTION = "submit_answer"
ANSWER_RETRY_PROMPT = (
    "Your previous turn ended without an answer. Do not reason further. "
    "Reply now with only the final answer in the required format."
)
SUPPORTED_MESSAGE_RENDERER_VERSIONS = (
    LEGACY_MESSAGE_RENDERER_VERSION,
    "public-contract-v3",
    MESSAGE_RENDERER_VERSION,
)
FRAMEWORK_ROOT = BENCH_ROOT.parent
if str(BENCH_ROOT) not in sys.path:
    sys.path.insert(0, str(BENCH_ROOT))
if str(FRAMEWORK_ROOT) not in sys.path:
    sys.path.insert(0, str(FRAMEWORK_ROOT))

from adapters.common import canonical_bytes, hash_file, hash_record  # noqa: E402


def load_public_case(path: Path) -> dict[str, Any]:
    import jsonschema

    case = json.loads(path.read_text(encoding="utf-8"))
    role = case.get("role")
    if role not in {"judge", "manager", "worker"}:
        raise ValueError("unknown benchmark role")
    schema = json.loads(
        (BENCH_ROOT / "schemas" / f"{role}_case.schema.json").read_text(encoding="utf-8")
    )
    jsonschema.validate(case, schema)
    if hash_record(case["public_input"]) != case["input_sha256"]:
        raise ValueError("public input hash mismatch")
    return case


def verify_manifest_case(manifest_path: Path, case_path: Path) -> None:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    selected = [
        row
        for row in manifest["cases"]
        if (BENCH_ROOT / row["case_ref"]).resolve() == case_path.resolve()
    ]
    if len(selected) != 1 or hash_file(case_path) != selected[0]["case_sha256"]:
        raise ValueError("case is absent from manifest or its byte hash changed")


def _public_media(ref: str) -> tuple[str, str]:
    path = (BENCH_ROOT / ref).resolve()
    public_data = (BENCH_ROOT / "data").resolve()
    forbidden = {"oracle", "oracles", "grader", "graders", "tests", "solution"}
    if (
        not path.is_relative_to(public_data)
        or forbidden.intersection(path.relative_to(public_data).parts)
        or path.suffix.lower() not in {".jpg", ".jpeg", ".png"}
    ):
        raise ValueError("case media reference is outside public media")
    media_type = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
    return media_type, base64.b64encode(path.read_bytes()).decode("ascii")


def _frozen_messages(case: dict[str, Any]) -> list[dict[str, Any]]:
    public = case["public_input"]
    messages = []
    for frozen in public["messages"]:
        content = frozen["content"]
        if isinstance(content, list):
            parts = []
            for part in content:
                if part["type"] == "image_ref":
                    media_type, image = _public_media(part["ref"])
                    parts.append(
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:{media_type};base64,{image}"},
                        }
                    )
                else:
                    parts.append(part)
            content = parts
        messages.append({"role": frozen["role"], "content": content})
    return messages


def _legacy_role_messages(
    case: dict[str, Any], renderer_version: str
) -> list[dict[str, Any]]:
    """Keep historical renderers byte-identical for saved response verification."""
    public = case["public_input"]
    messages = _frozen_messages(case)
    judge_versions = {"trace-exams-v1"}
    if renderer_version == "public-contract-v3":
        judge_versions.update({"scienceworld-jvm-trace-v1", "scienceworld-jvm-trace-v2"})
    if case["role"] == "manager" or (
        case["role"] == "judge"
        and case.get("prompt_version") in judge_versions
        and public.get("output_schema")
        and not public.get("tool_schema")
    ):
        contract = {key: public[key] for key in ("budgets", "output_schema") if key in public}
        if contract:
            messages.insert(
                1,
                {
                    "role": "system",
                    "content": "Return JSON conforming to this public output contract: "
                    + json.dumps(contract, ensure_ascii=False, sort_keys=True),
                },
            )
    return messages


def _answer_shape(schema: dict[str, Any]) -> Any:
    """Use conspicuous placeholders instead of suggesting task decisions."""
    kind = schema.get("type")
    if kind == "object" or "properties" in schema:
        return {
            key: _answer_shape(value)
            for key, value in schema.get("properties", {}).items()
        }
    if kind == "array":
        return []
    if schema.get("enum"):
        return "<choose from: " + ", ".join(map(str, schema["enum"])) + ">"
    if "const" in schema:
        return "<required constant: " + json.dumps(schema["const"]) + ">"
    if kind == "boolean":
        return "<boolean: true or false>"
    if kind in {"number", "integer"}:
        return f"<{kind} based on your assessment>"
    if kind == "null":
        return None
    return "<your answer value>"


def _answer_contract(case: dict[str, Any]) -> str:
    public = case["public_input"]
    schema = public["output_schema"]
    parts = [
        f"Complete the {case['role']} task described in the frozen case.",
        "Answer protocol: return one JSON answer object with the fields and value "
        "types specified below. Fill those fields with your decisions about this "
        "case. The output_schema describes the answer; it is not itself an answer. "
        "Do not wrap your answer in output_schema or budgets, copy the schema, "
        "or return Markdown. Follow the task instructions when making decisions.",
        "Required answer fields: " + ", ".join(schema.get("required", [])),
        "Answer shape only (placeholders and empty arrays are not recommended "
        "decisions; replace them with your assessed values): "
        + json.dumps(_answer_shape(schema), ensure_ascii=False, sort_keys=True),
    ]
    if case["role"] == "manager":
        parts.append(
            "Each selected_*_ids field is an array of asset ID strings, not asset "
            "objects, names, or schema definitions. Use supplied candidate IDs of "
            "the matching kind. Order each selection array from strongest to "
            "weakest relevance. Budgets are maximum counts, not targets; select "
            "only assets justified by the task and use [] when none are justified."
        )
        if "budgets" in public:
            parts.append(
                "Per-kind budgets (maximum selected counts): "
                + json.dumps(public["budgets"], ensure_ascii=False, sort_keys=True)
            )
        candidates = public.get("candidate_assets", [])
        if candidates:
            parts.append(
                "Allowed candidate IDs by kind: "
                + json.dumps(
                    {
                        kind: [row["asset_id"] for row in candidates if row.get("kind") == kind]
                        for kind in ("memory", "skill", "tool")
                    },
                    ensure_ascii=False,
                    sort_keys=True,
                )
            )
    elif case["role"] == "judge" and "subtask_outcome" in schema.get("properties", {}):
        parts.append(
            "Choose outcome values from the schema enums using the supplied "
            "evidence. Confidence is a number, constraints.satisfied is a boolean, "
            "and asset/constraint IDs must come from the case. Evidence fields "
            "describe the supporting observation. Keep diagnosis_claims "
            "consistent with your outcome."
        )
    tool_schema = public.get("tool_schema") or {}
    function = tool_schema.get("function") or {}
    function_name = function.get("name")
    if function_name:
        parts.append(
            f"Submit the answer through the supplied function {function_name}. "
            "Use the answer fields as that function's arguments; do not return "
            "a schema object or put output_schema/budgets in the arguments."
        )
    parts.append(
        "output_schema (format specification only; do not copy this as the answer): "
        + json.dumps(schema, ensure_ascii=False, sort_keys=True)
    )
    return "\n".join(parts)


def message_renderer_version(case: dict[str, Any]) -> str:
    public = case["public_input"]
    if (
        case["role"] in {"manager", "judge"}
        and public.get("output_schema")
    ):
        return MESSAGE_RENDERER_VERSION
    return LEGACY_MESSAGE_RENDERER_VERSION


def role_messages(
    case: dict[str, Any], *, renderer_version: str | None = None
) -> list[dict[str, Any]]:
    version = renderer_version or message_renderer_version(case)
    if version not in SUPPORTED_MESSAGE_RENDERER_VERSIONS:
        raise ValueError("unknown message renderer version")
    if version != MESSAGE_RENDERER_VERSION:
        return _legacy_role_messages(case, version)
    messages = _frozen_messages(case)
    public = case["public_input"]
    if (
        case["role"] in {"manager", "judge"}
        and public.get("output_schema")
    ):
        messages.insert(1, {"role": "system", "content": _answer_contract(case)})
    return messages


def request_message_adapter(profile: str | None) -> str | None:
    return QWEN_REQUEST_MESSAGE_ADAPTER if profile in QWEN_PROFILES else None


def adapt_request_messages(
    messages: list[dict[str, Any]], adapter: str | None
) -> list[dict[str, Any]]:
    """Merge Qwen's consecutive leading system messages for the wire request."""
    if adapter is None:
        return messages
    if adapter != QWEN_REQUEST_MESSAGE_ADAPTER:
        raise ValueError("unknown request message adapter")

    leading_system_count = 0
    while (
        leading_system_count < len(messages)
        and messages[leading_system_count].get("role") == "system"
    ):
        leading_system_count += 1
    if leading_system_count < 2:
        return messages

    leading = messages[:leading_system_count]
    if not all(isinstance(message.get("content"), str) for message in leading):
        raise ValueError("Qwen leading system messages must have string content")
    merged = dict(leading[0])
    merged["content"] = "\n\n".join(message["content"] for message in leading)
    return [merged, *messages[leading_system_count:]]


def response_messages_match(case: dict[str, Any], result: dict[str, Any]) -> bool:
    """Validate the renderer actually recorded, including pre-versioned results."""
    config = result.get("run_config") or {}
    if not isinstance(config, dict):
        return False
    version = result.get("message_renderer_version") or config.get("message_renderer_version")
    versions = (version,) if version else SUPPORTED_MESSAGE_RENDERER_VERSIONS
    return any(
        candidate in SUPPORTED_MESSAGE_RENDERER_VERSIONS
        and result.get("messages_sha256")
        == hash_record(role_messages(case, renderer_version=candidate))
        for candidate in versions
    )


def answer_tool(case: dict[str, Any]) -> dict[str, Any]:
    """The case's answer contract as a function, for constrained tool-call decoding."""
    public = case["public_input"]
    if public.get("tool_schema"):
        return public["tool_schema"]
    return {
        "type": "function",
        "function": {
            "name": ANSWER_FUNCTION,
            "description": f"Submit the {case['role']} answer for this case.",
            "parameters": public["output_schema"],
        },
    }


async def run_case(
    case: dict[str, Any],
    *,
    model: str | None = None,
    timeout_seconds: int = 90,
    max_tokens: int = 1024,
    client: Any = None,
    request_messages: list[dict[str, Any]] | None = None,
    answer_mode: str = "content",
    answer_retry: bool = False,
    retry_kwargs: dict[str, Any] | None = None,
    sampling: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if answer_mode not in ANSWER_MODES:
        raise ValueError("unknown answer mode")
    rendered_messages = role_messages(case)
    messages = request_messages if request_messages is not None else rendered_messages
    public = case["public_input"]
    tools = [public["tool_schema"]] if public.get("tool_schema") else None
    extra: dict[str, Any] = dict(sampling or {})
    if answer_mode == "tool" and public.get("output_schema"):
        tool = answer_tool(case)
        tools = [tool]
        extra["tool_choice"] = {"type": "function", "function": {"name": tool["function"]["name"]}}
    if client is None:
        from ouroboros.core.llm import LLMClient

        client = LLMClient(max_retries=0)

    async def ask(turns: list[dict[str, Any]], **options: Any) -> Any:
        return await asyncio.wait_for(
            client.chat(
                turns,
                model=model,
                temperature=public.get("temperature", 0),
                max_tokens=max_tokens,
                tools=tools,
                timeout=timeout_seconds,
                phase=f"{case['role']}.benchmark",
                **extra,
                **options,
            ),
            timeout=timeout_seconds + 10,
        )

    response = await ask(messages)
    retried = None
    if answer_retry and not response.tool_calls and not (response.content or "").strip():
        retried = {
            "reason": "empty_answer",
            "first_finish_reason": response.finish_reason,
            "first_usage": {
                "prompt_tokens": response.prompt_tokens,
                "completion_tokens": response.completion_tokens,
                "reasoning_tokens": response.reasoning_tokens,
            },
        }
        response = await ask(
            [*messages, {"role": "user", "content": ANSWER_RETRY_PROMPT}], **(retry_kwargs or {})
        )
    result = {
        "case_id": case["case_id"],
        "role": case["role"],
        "input_sha256": case["input_sha256"],
        "messages_sha256": hash_record(rendered_messages),
        "message_renderer_version": message_renderer_version(case),
        "model": response.model,
        "content": response.content,
        "tool_calls": response.tool_calls,
        "finish_reason": response.finish_reason,
        "usage": {
            "prompt_tokens": response.prompt_tokens,
            "completion_tokens": response.completion_tokens,
            "reasoning_tokens": response.reasoning_tokens,
        },
    }
    if request_messages is not None:
        result["request_messages_sha256"] = hash_record(messages)
    if answer_mode != "content":
        result["answer_mode"] = answer_mode
    if retried:
        result["answer_retry"] = retried
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model")
    parser.add_argument("--timeout-seconds", type=int, default=90)
    args = parser.parse_args()
    verify_manifest_case(args.manifest, args.case)
    case = load_public_case(args.case)
    result = asyncio.run(run_case(case, model=args.model, timeout_seconds=args.timeout_seconds))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(canonical_bytes(result) + b"\n")
    print(
        json.dumps(
            {
                "case_id": result["case_id"],
                "model": result["model"],
                "output": str(args.output),
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
