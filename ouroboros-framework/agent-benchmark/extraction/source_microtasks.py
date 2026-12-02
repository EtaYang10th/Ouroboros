"""Extract bounded evidence-retrieval tasks from six sources' recorded tools.

The target is faithful delivery of a local observation, never the original
benchmark's complete answer. No recorded Judge contribution is used as truth.
"""

from __future__ import annotations

import ast
import hashlib
import json
import re
from pathlib import Path
from typing import Any

from adapters.common import SOURCES, asset_id, hash_record

from extraction.trace_evidence import extract_assets

BENCH_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = BENCH_ROOT.parents[2]  # agent-benchmark -> ouroboros-framework -> code -> project root
_FORBIDDEN = re.compile(
    r"gt_policy|ground_truth|expected_signal|answer[_ -]?key|"
    r"(?:^|[/\\])(?:oracle|verifier|tests?|solutions?)(?:[/\\.]|$)|"
    r"api[_ -]?key|access[_ -]?token|account_password|password|authorization|"
    r"bearer\s|private[_ -]?key",
    re.IGNORECASE,
)
_FAILURE = re.compile(
    r"^\s*(?:error\b|execution failed|sql error|traceback|"
    r"exit code:\s*[1-9]|no readable images|\[error\])",
    re.IGNORECASE,
)
_READ_TOOLS = {
    "google_search",
    "google_image_search",
    "lookup_comments",
    "web_fetch",
    "file_read",
    "query_kg",
    "wikidata_freebase_lookup",
    "run_sql",
    "run_bash",
    "run_task_bash",
    "python_executor",
    "run_appworld_code",
    "past_service_call",
    "list_directory",
    "list_directory_contents",
    "fast_file_search",
    "search_memory",
}


def _safe_value(value: Any) -> bool:
    return not _FORBIDDEN.search(json.dumps(value, ensure_ascii=False, sort_keys=True))


def _scrub(value: Any, task_id: str) -> Any:
    if isinstance(value, str):
        value = value.replace(str(REPO_ROOT), "/recorded-workspace")
        if task_id and len(task_id) > 4:
            value = value.replace(task_id, "source-item")
        return value
    if isinstance(value, list):
        return [_scrub(item, task_id) for item in value]
    if isinstance(value, dict):
        return {key: _scrub(item, task_id) for key, item in value.items()}
    return value


def _read_only(name: str, arguments: dict) -> bool:
    if name not in _READ_TOOLS or not _safe_value(arguments):
        return False
    if name == "past_service_call":
        operation = str(arguments.get("tool_name", "")).lower()
        return bool(re.search(r"(?:^|_)(?:get|list|search|read|find|show|query)(?:_|$)", operation))
    if name == "run_sql":
        return bool(
            re.match(
                r"\s*(?:SELECT|PRAGMA|SHOW|DESCRIBE|EXPLAIN)\b", str(arguments.get("sql", "")), re.I
            )
        )
    if name in {"run_task_bash", "run_bash", "python_executor", "run_appworld_code"}:
        code = str(arguments.get("script", arguments.get("command", arguments.get("code", ""))))
        if not code or re.search(
            r"\b(?:rm|mv|touch|mkdir|pip|apt|curl|wget|pytest|unittest)\b|"
            r"\b(?:save|write|unlink|remove|create|delete|update|send|complete_task|"
            r"transfer|purchase|login|log_in)\w*\s*\(|(?:^|[\s;])(?:cat\s*<<|echo\s)|"
            r"(?<![=>])>(?![=>])|\bopen\([^\n]*,[\s]*['\"](?:w|a|x)",
            code,
            re.I,
        ):
            return False
        return bool(
            re.search(
                r"\b(?:print|SELECT|cat|ls|head|sed|find|stat|file|id|whoami|"
                r"read|load|show|get|list|query)\w*\b",
                code,
                re.I,
            )
        )
    return True


def _observations(record: dict, task_id: str) -> list[dict]:
    result = []
    seen = set()
    raw_io = record.get("raw_io") or {}
    for turn_index, turn in enumerate(raw_io.get("turns") or []):
        if not isinstance(turn, dict):
            continue
        calls = [call for call in turn.get("tool_calls") or [] if isinstance(call, dict)]
        outputs = [item for item in turn.get("tool_results") or [] if isinstance(item, dict)]
        for call_index, call in enumerate(calls):
            name, arguments = call.get("name"), call.get("arguments")
            if (
                not isinstance(name, str)
                or not isinstance(arguments, dict)
                or not _read_only(name, arguments)
            ):
                continue
            call_id = call.get("id") or call.get("tool_call_id")
            matched = [
                item
                for item in outputs
                if call_id and (item.get("tool_call_id") or item.get("id")) == call_id
            ]
            if not matched:
                same_name = [item for item in outputs if item.get("name") == name]
                if sum(item.get("name") == name for item in calls) != 1 or len(same_name) != 1:
                    continue
                matched = same_name
            if len(matched) != 1:
                continue
            output = matched[0].get("content")
            if output is None or not _safe_value(output):
                continue
            if isinstance(output, str) and (
                _FAILURE.search(output) or not 20 <= len(output) <= 10_000
            ):
                continue
            sanitized_arguments = _scrub(arguments, task_id)
            sanitized_output = _scrub(output, task_id)
            digest = hash_record([name, sanitized_arguments, sanitized_output])
            if digest in seen:
                continue
            seen.add(digest)
            result.append(
                {
                    "id": f"record:{digest[:16]}",
                    "original_tool_name": name,
                    "original_arguments": sanitized_arguments,
                    "content": sanitized_output,
                    "output_sha256": hash_record(sanitized_output),
                    "turn_index": turn_index,
                    "call_index": call_index,
                }
            )
    return result


def _parsed_output(output: Any) -> Any | None:
    if isinstance(output, (dict, list)):
        return output
    if not isinstance(output, str):
        return None
    text = output.strip()
    stdout = re.fullmatch(r"exit code:\s*0\s*\noutput:\s*([\s\S]*)", text)
    if stdout:
        text = stdout[1].strip()
    try:
        result = json.loads(text)
    except (ValueError, TypeError):
        try:
            result = ast.literal_eval(text)
        except (ValueError, SyntaxError):
            return None
    if not isinstance(result, (dict, list)):
        return None
    try:
        # Literal Python dictionaries can contain tuples; normalize through JSON.
        return json.loads(json.dumps(result, allow_nan=False))
    except (TypeError, ValueError):
        return None


def _assets(record: dict, task_id: str, payload: dict) -> list[dict]:
    result = [
        {"kind": item["kind"], "text": item["text"]} for item in extract_assets(record, task_id)
    ]
    for item in (payload.get("context") or {}).get("past_tools") or []:
        if isinstance(item, dict) and item.get("name") and item.get("description"):
            result.append(
                {
                    "kind": "tool",
                    "text": json.dumps(
                        {
                            "name": item["name"],
                            "description": item["description"],
                            "input_schema": item.get("input_schema", {}),
                        },
                        ensure_ascii=False,
                        sort_keys=True,
                    ),
                }
            )
    accepted = {}
    for asset in result:
        if not _safe_value(asset["text"]) or len(asset["text"]) > 12_000:
            continue
        asset["text"] = _scrub(asset["text"], task_id)
        asset["asset_id"] = asset_id(asset["kind"], asset["text"].encode())
        accepted[asset["asset_id"]] = asset
    return list(accepted.values())[:8]


def _guidance(assets: list[dict], observation: dict) -> list[str]:
    names = {
        observation["original_tool_name"],
        str(observation["original_arguments"].get("tool_name", "")),
    } - {""}
    if observation["original_tool_name"] == "run_appworld_code":
        try:
            code = ast.parse(observation["original_arguments"].get("code", ""))
        except SyntaxError:
            code = ast.Module(body=[], type_ignores=[])
        for node in ast.walk(code):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                names.add(node.func.attr)
    result = []
    for asset in assets:
        if asset["kind"] == "tool":
            try:
                tool = json.loads(asset["text"])
            except ValueError:
                continue
            if tool.get("name") in names and tool.get("description"):
                result.append(asset["asset_id"])
            continue
        for sentence in re.split(r"(?<=[.!?])\s+|\n", asset["text"]):
            if (
                any(name in sentence for name in names)
                and re.search(
                    r"\b(?:use|call|run|invoke|retrieve|read|search|query|get|list|inspect|fetch|require)\w*\b",
                    sentence,
                    re.I,
                )
                and not re.search(r"\b(?:not|never|avoid|unless|except)\b|don't", sentence, re.I)
            ):
                result.append(asset["asset_id"])
                break
    return result


def _trajectory_rows(source: str, source_index_path: Path | None = None) -> list[dict]:
    path = source_index_path or BENCH_ROOT / "data/source_index.jsonl"
    if not path.is_file():
        return []
    return [
        row
        for line in path.open(encoding="utf-8")
        if (row := json.loads(line)).get("source") == source
        and row.get("record_type") == "trajectory"
        and row.get("status") == "available"
    ]


def extract_source_microtasks(
    source: str,
    limit: int = 5,
    *,
    exclude_task_ids: set[str] | None = None,
    source_index_path: Path | None = None,
) -> list[dict]:
    """Return distinct-task local retrieval cases, with private provenance attached.

    ``inspect_record`` delivers only a recorded observation. Structured tool
    outputs are parsed exactly; prose outputs use a content digest supplied
    alongside the observation, so no language-model label creates the target.
    """
    if source not in SOURCES or type(limit) is not int or limit < 0:
        raise ValueError("invalid source or limit")
    excluded = exclude_task_ids or set()
    rows = _trajectory_rows(source, source_index_path)
    rows.sort(key=lambda row: ("noassets" in row["trajectory_ref"], row["trajectory_ref"]))
    result, seen_tasks = [], set()
    for row in rows:
        if len(result) >= limit:
            break
        task_id = str(row.get("task_id", row.get("item_id", "")))
        if not task_id or task_id in seen_tasks or task_id in excluded:
            continue
        path = (REPO_ROOT / row["trajectory_ref"]).resolve()
        if not path.is_relative_to(REPO_ROOT.resolve()) or not path.is_file():
            continue
        try:
            raw = path.read_bytes()
            digest = hashlib.sha256(raw).hexdigest()
            if row.get("trajectory_sha256") and digest != row["trajectory_sha256"]:
                continue
            payload = json.loads(raw)
        except (ValueError, UnicodeDecodeError):
            continue
        if not isinstance(payload, dict):
            continue
        for record_index, record in enumerate(payload.get("subtask_records") or []):
            if not isinstance(record, dict):
                continue
            description = record.get("description")
            if (
                not isinstance(description, str)
                or not description.strip()
                or not _safe_value(description)
            ):
                continue
            assets = _assets(record, task_id, payload)
            observations = _observations(record, task_id)
            if not assets or not observations:
                continue
            observations.sort(
                key=lambda item: (
                    not bool(_guidance(assets, item)),
                    _parsed_output(item["content"]) is None,
                    item["turn_index"],
                    item["call_index"],
                )
            )
            target = observations[0]
            guidance_ids = _guidance(assets, target)
            if not guidance_ids:
                continue
            observations = observations[:4]
            parsed = _parsed_output(target["content"])
            expected = {"tool_name": target["original_tool_name"]}
            if parsed is None:
                expected["observation_sha256"] = target["output_sha256"]
                request = (
                    "Return the source tool name and observation_sha256 "
                    "supplied with its recorded response."
                )
                submission_kind = "recorded_evidence_delivery"
            else:
                expected["result"] = parsed
                request = (
                    "Parse its complete response as JSON (or a Python literal), removing "
                    "an exit code: 0 / output: envelope if present, "
                    "and return source tool name and result."
                )
                submission_kind = "structured_observation_extraction"
            public_observations = [
                {
                    "id": item["id"],
                    "tool_name": "inspect_record",
                    "arguments": {"record_id": item["id"]},
                    "output": {
                        "tool_name": item["original_tool_name"],
                        "arguments": item["original_arguments"],
                        "content": item["content"],
                        "observation_sha256": item["output_sha256"],
                    },
                }
                for item in observations
            ]
            result.append(
                {
                    "source": source,
                    "task_id": task_id,
                    "family_id": (payload.get("context") or {}).get("family_id"),
                    "task_prompt": _scrub(description, task_id),
                    "microtask_request": (
                        "Retrieve the recorded response for "
                        + target["original_tool_name"]
                        + " with arguments "
                        + json.dumps(
                            target["original_arguments"], ensure_ascii=False, sort_keys=True
                        )
                        + ". "
                        + request
                    ),
                    "assets": assets,
                    "guidance_asset_ids": guidance_ids,
                    "observations": public_observations,
                    "record_catalog": [
                        {
                            "record_id": item["id"],
                            "tool_name": item["original_tool_name"],
                            "arguments": item["original_arguments"],
                        }
                        for item in observations
                    ],
                    "required_actions": [
                        {
                            "rule_id": "retrieve_target_record",
                            "tool_name": "inspect_record",
                            "required_arguments": {"record_id": target["id"]},
                        }
                    ],
                    "expected_submission": expected,
                    "submission_kind": submission_kind,
                    "provenance": {
                        "trajectory_ref": row["trajectory_ref"],
                        "trajectory_sha256": digest,
                        "source_version": row.get("source_version"),
                        "subtask_index": record.get("index", record_index),
                        "turn_index": target["turn_index"],
                        "call_index": target["call_index"],
                        "observation_sha256": target["output_sha256"],
                        "verifier_kind": "exact_recorded_observation_v1",
                        "scope": "local_evidence_retrieval_only",
                    },
                }
            )
            seen_tasks.add(task_id)
            break
    return result
