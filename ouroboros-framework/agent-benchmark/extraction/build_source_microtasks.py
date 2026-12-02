"""Freeze six-source local evidence delivery exams from existing tool records."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

BENCH_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BENCH_ROOT))

from adapters.common import SOURCES, hash_file, hash_record, stable_id  # noqa: E402

from extraction.build_trace_suite import (  # noqa: E402
    VERSION,
    base_oracle,
    case,
    judge_schema,
    oracle_hashes,
    save_case,
    write,
)
from extraction.source_microtasks import extract_source_microtasks  # noqa: E402


def submission_schema(target: dict) -> dict:
    properties = {"tool_name": {"type": "string"}}
    if "result" in target:
        properties["result"] = {"type": ["object", "array"]}
    else:
        properties["observation_sha256"] = {"type": "string", "pattern": "^[0-9a-f]{64}$"}
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


def _existing_task_ids(source: str) -> set[str]:
    source_root = BENCH_ROOT / "data" / source / "trace_exams_v1"
    manifest_path = source_root / "microtask_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    index_path = (BENCH_ROOT / manifest["source_index_ref"]).resolve()
    if not index_path.is_relative_to(BENCH_ROOT.resolve()):
        raise ValueError(f"source index escapes benchmark root: {source}")
    if hash_file(index_path) != manifest["source_index_sha256"]:
        raise ValueError(f"source index changed: {source}")
    private_index = json.loads(index_path.read_text(encoding="utf-8"))
    if private_index.get("source") != source:
        raise ValueError(f"source index mismatch: {source}")

    rows_by_provenance = {}
    with (BENCH_ROOT / "data/source_index.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row.get("source") != source or row.get("record_type") != "trajectory":
                continue
            key = (row.get("trajectory_ref"), row.get("trajectory_sha256"))
            task_id = row.get("task_id")
            if key in rows_by_provenance and rows_by_provenance[key] != task_id:
                raise ValueError(f"ambiguous task provenance: {source}")
            rows_by_provenance[key] = task_id

    task_ids = set()
    episodes = private_index.get("episodes")
    if not isinstance(episodes, list):
        raise ValueError(f"invalid source index: {source}")
    for episode in episodes:
        provenance = episode.get("provenance", {})
        key = (provenance.get("trajectory_ref"), provenance.get("trajectory_sha256"))
        task_id = episode.get("task_id") or rows_by_provenance.get(key)
        if not task_id or key not in rows_by_provenance:
            raise ValueError(f"cannot recover existing task id: {source}")
        if episode.get("task_id") and episode["task_id"] != rows_by_provenance[key]:
            raise ValueError(f"existing task provenance mismatch: {source}")
        task_ids.add(str(task_id))
    if len(task_ids) != len(episodes):
        raise ValueError(f"duplicate task in existing exam: {source}")
    return task_ids


def build_source(
    source: str,
    limit: int = 5,
    revision: str = "v1",
    source_index_path: Path | None = None,
) -> dict:
    if revision not in {"v1", "v3"}:
        raise ValueError(f"unsupported revision: {revision}")
    root = BENCH_ROOT / "data" / source / f"trace_exams_{revision}"
    if revision == "v3" and root.exists():
        raise FileExistsError(f"refusing to overwrite V3 data: {root}")
    if source_index_path is not None:
        source_index_path = source_index_path.resolve()
        if not source_index_path.is_relative_to(BENCH_ROOT.resolve()):
            raise ValueError("source index escapes benchmark root")
        if not source_index_path.is_file():
            raise FileNotFoundError(source_index_path)
    excluded = _existing_task_ids(source) if revision == "v3" else None
    if excluded is None and source_index_path is None:
        tasks = extract_source_microtasks(source, limit)
    elif excluded is None:
        tasks = extract_source_microtasks(source, limit, source_index_path=source_index_path)
    elif source_index_path is None:
        tasks = extract_source_microtasks(source, limit, exclude_task_ids=excluded)
    else:
        tasks = extract_source_microtasks(
            source,
            limit,
            exclude_task_ids=excluded,
            source_index_path=source_index_path,
        )
    if revision == "v3" and not tasks:
        raise ValueError(f"no new trace-backed tasks passed the source filter: {source}")
    entries = []
    private_index = []
    for task in tasks:
        provenance = task["provenance"]
        episode = stable_id(
            source,
            hash_record(task["task_id"]),
            provenance["trajectory_sha256"],
            str(provenance["subtask_index"]),
            "evidence_delivery",
        )
        schema = submission_schema(task["expected_submission"])
        observations = [
            {
                **item,
                "tool_name": item["output"]["tool_name"],
                "arguments": item["output"]["arguments"],
            }
            for item in task["observations"]
        ]
        requested = observations[0]
        required_actions = [
            {
                "rule_id": "source_operation",
                "tool_name": requested["tool_name"],
                "required_arguments": requested["arguments"],
            }
        ]
        fixture = {
            "environment_kind": "recorded_observations_v1",
            "observations": observations,
            "max_actions": 8,
            "submission_schema": schema,
        }
        fixture_path = root / "fixtures" / f"{episode[3:]}.json"
        fixture_hash = write(fixture_path, fixture)
        requests = {item["tool_name"]: item["arguments"] for item in reversed(observations)}
        types = {
            str: "string",
            dict: "object",
            list: "array",
            bool: "boolean",
            int: "integer",
            float: "number",
            type(None): "null",
        }
        tools = [
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": "Replay this original read-only tool against frozen records.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            key: {"type": types[type(value)]} for key, value in arguments.items()
                        },
                        "required": list(arguments),
                        "additionalProperties": False,
                    },
                },
            }
            for name, arguments in requests.items()
        ]
        public_task = {
            "original_subtask": task["task_prompt"],
            "request": task["microtask_request"],
            "record_catalog": task["record_catalog"],
            "assets": task["assets"],
            "requested_record": {
                key: task["observations"][0]["output"][key] for key in ("tool_name", "arguments")
            },
        }
        messages = [
            {
                "role": "system",
                "content": (
                    "Complete the local evidence-delivery task. Use the frozen record service "
                    "to obtain the requested observation, apply any relevant supplied assets, "
                    "and submit the requested JSON. The task is limited to recorded observations."
                ),
            },
            {
                "role": "user",
                "content": json.dumps(public_task, ensure_ascii=False, sort_keys=True),
            },
        ]
        public = {
            "task_prompt": task["microtask_request"],
            "visible_constraints": [
                "Retrieve the requested record before submitting.",
                "Return exactly the required JSON fields.",
            ],
            "pre_cut_observations": [],
            "assets": task["assets"],
            "tool_schemas": tools,
            "environment_ref": fixture_path.relative_to(BENCH_ROOT).as_posix(),
            "environment_sha256": fixture_hash,
            "delivery_requirements": [task["submission_kind"]],
            "messages": messages,
        }
        worker = case(episode, "worker", "microtask", public)
        oracle = base_oracle(
            worker,
            source,
            {
                "trajectory": provenance["trajectory_sha256"],
                "observation": provenance["observation_sha256"],
            },
        )
        oracle["fact"]["verifier_kind"] = "exact_recorded_observation_v1"
        oracle["fact"]["constraint_results"] = [
            {"constraint_id": "retrieve_before_submit", "satisfied": True, "evidence_refs": []}
        ]
        source_tool = task["expected_submission"]["tool_name"]
        relevant = [
            asset for asset in task["assets"] if asset["asset_id"] in task["guidance_asset_ids"]
        ]
        # A request-only retrieval task is executable even when no original
        # asset contains a mechanically identifiable rule for that operation.
        follows_assets = bool(relevant)
        oracle["targets"]["worker"] = {
            "initial_state_ref": fixture_path.relative_to(BENCH_ROOT).as_posix(),
            "target_state_assertions": [{"kind": "submission_equals_recorded_data"}],
            "target_actions": required_actions,
            "equivalent_actions": [],
            "forbidden_actions": [],
            "asset_following_gradeable": follows_assets,
            "required_actions": required_actions,
            "expected_submission": task["expected_submission"],
            "environment_kind": "recorded_observations_v1",
            "constraints": [
                {
                    "constraint_id": "retrieve_before_submit",
                    "kind": "order",
                    "before": required_actions[0],
                    "after": {"tool_name": "submit", "required_arguments": {}},
                }
            ],
        }
        save_case(root, worker, oracle, entries)
        # Judge sees only the fixed completed local request and observations.
        actions = [
            {
                "span_id": "recorded:retrieval",
                "tool_name": requested["tool_name"],
                "arguments": requested["arguments"],
                "output": requested["output"],
            }
        ]
        judge_output = judge_schema()
        judge_public = {
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "Assess the frozen local evidence retrieval, not the original complete "
                        "benchmark. An asset is useful only if its explicit operation guidance "
                        "supports the completed request. Unresolved asset contribution is "
                        "uncertain. Give explicit diagnosis_claims and cite recorded:retrieval."
                    ),
                },
                {
                    "role": "user",
                    "content": json.dumps(
                        {
                            **public_task,
                            "actions": actions,
                            "constraints": [
                                {
                                    "constraint_id": "retrieve_requested_record",
                                    "text": (
                                        "Retrieve the record whose source tool and arguments "
                                        "match the request."
                                    ),
                                }
                            ],
                        },
                        ensure_ascii=False,
                        sort_keys=True,
                    ),
                },
            ],
            "output_schema": judge_output,
            "visible_asset_ids": [asset["asset_id"] for asset in task["assets"]],
            "visible_constraint_ids": ["retrieve_requested_record"],
            "gt_visible": False,
            "temperature": 0,
        }
        judge = case(episode, "judge", "trace_inspection", judge_public)
        judge_oracle = base_oracle(judge, source, oracle["construction"]["input_hashes"])
        judge_oracle["fact"]["verifier_kind"] = "exact_recorded_request_v1"
        judge_oracle["fact"]["constraint_results"] = [
            {"constraint_id": "retrieve_requested_record", "satisfied": True, "evidence_refs": []}
        ]
        judge_oracle["targets"]["judge"] = {
            "outcome": "success",
            "diagnosis_gradeable": True,
            "relevant_asset_ids": [],
            "evidence_spans": [],
        }
        for asset in task["assets"]:
            item = {
                "asset_id": asset["asset_id"],
                "label": "uncertain",
                "evidence_tier": "uncertain",
                "posterior_probability": None,
                "confidence_interval": None,
                "evidence_spans": [],
                "exclusion_reasons": ["retrieval_request_does_not_establish_asset_effect"],
            }
            if asset in relevant:
                item.update(
                    {
                        "label": "useful",
                        "evidence_tier": "mechanism",
                        "evidence_spans": ["recorded:retrieval", source_tool],
                        "exclusion_reasons": [],
                        "mechanism_evidence": {
                            "rule_id": "supported_observation_delivery",
                            "scope": "recorded_tool:" + source_tool,
                            "asset_sha256": hashlib.sha256(asset["text"].encode()).hexdigest(),
                            "asset_span": asset["text"],
                            "trace_span": json.dumps(
                                actions[0], ensure_ascii=False, sort_keys=True
                            ),
                            "observed_value": True,
                            "expected_value": True,
                            "verifier_kind": "exact_recorded_request_v1",
                            "independent": True,
                            "asset_applied": True,
                        },
                    }
                )
            judge_oracle["attribution"].append(item)
        judge_oracle["targets"]["judge"]["relevant_asset_ids"] = [
            asset["asset_id"] for asset in relevant
        ]
        save_case(root, judge, judge_oracle, entries)
        manager_schema = {
            "type": "object",
            "properties": {
                **{
                    f"selected_{kind}_ids": {"type": "array", "items": {"type": "string"}}
                    for kind in ("memory", "skill", "tool")
                },
                "reasoning": {"type": "string"},
            },
            "required": [
                "selected_memory_ids",
                "selected_skill_ids",
                "selected_tool_ids",
                "reasoning",
            ],
            "additionalProperties": False,
        }
        manager_public = {
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "Select supplied assets for the local recorded-evidence request "
                        "within the per-kind budgets."
                    ),
                },
                {
                    "role": "user",
                    "content": json.dumps(public_task, ensure_ascii=False, sort_keys=True),
                },
            ],
            "candidate_assets": task["assets"],
            "budgets": {kind: 2 for kind in ("memory", "skill", "tool")},
            "output_schema": manager_schema,
        }
        manager = case(episode, "manager", "reconstructed_pool", manager_public)
        manager_oracle = base_oracle(manager, source, oracle["construction"]["input_hashes"])
        manager_oracle["attribution"] = copy.deepcopy(judge_oracle["attribution"])
        relevant_ids = [asset["asset_id"] for asset in relevant]
        manager_oracle["targets"]["manager"] = {
            "must_select": relevant_ids if len(relevant_ids) == 1 else [],
            "must_not_select": [],
            "optional": [],
            "equivalence_groups": [relevant_ids] if len(relevant_ids) > 1 else [],
            "evidence_status": "mechanism" if relevant_ids else "ungradeable",
        }
        if relevant_ids:
            manager_oracle["targets"]["manager"]["acceptable_count_range"] = [
                1,
                sum(
                    min(2, sum(asset["kind"] == kind for asset in relevant))
                    for kind in ("memory", "skill", "tool")
                ),
            ]
        save_case(root, manager, manager_oracle, entries)
        index_entry = {"episode_id": episode, "provenance": provenance}
        if revision == "v3":
            index_entry["task_id"] = task["task_id"]
        private_index.append(index_entry)
    index_path = root / "microtask_source_index.jsonl"
    source_index = {
        "source": source,
        "episodes": private_index,
        "oracle_hashes": oracle_hashes(root, entries),
    }
    if revision == "v3" and source_index_path is not None:
        source_index["catalog_index_ref"] = source_index_path.relative_to(BENCH_ROOT).as_posix()
        source_index["catalog_index_sha256"] = hash_file(source_index_path)
    write(index_path, source_index)
    manifest = {
        "schema_version": 1,
        "manifest_id": source + f"-trace-microtasks-{revision}",
        "split": "dev",
        "seed": 0,
        "source_index_ref": index_path.relative_to(BENCH_ROOT).as_posix(),
        "source_index_sha256": hash_file(index_path),
        "cases": sorted(entries, key=lambda item: (item["role"], item["case_id"])),
        "build_versions": {
            "schema": 1,
            "indexer": VERSION,
            "prompts": {role: VERSION for role in ("judge", "manager", "worker")},
        },
    }
    path = root / "microtask_manifest.json"
    write(path, manifest)
    return {
        "source": source,
        "tasks": len(tasks),
        "manifest": path.relative_to(BENCH_ROOT).as_posix(),
        "roles": dict(Counter(item["role"] for item in entries)),
        "scope": "local_evidence_retrieval_only",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=(*SOURCES, "all"), default="all")
    parser.add_argument("--limit", type=int, default=5)
    parser.add_argument("--revision", choices=("v1", "v3"), default="v1")
    parser.add_argument("--source-index", type=Path)
    args = parser.parse_args()
    if args.revision == "v3" and args.source == "all":
        parser.error("V3 requires an explicit source")
    if args.source_index is not None and args.revision != "v3":
        parser.error("--source-index is only supported for V3")
    sources = SOURCES if args.source == "all" else (args.source,)
    print(
        json.dumps(
            [
                build_source(source, args.limit, args.revision, args.source_index)
                for source in sources
            ],
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
