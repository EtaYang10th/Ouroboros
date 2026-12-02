"""Score real Worker actions and submissions against private microtask targets."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from adapters.common import hash_record
from runtime.run_role_benchmark import response_messages_match
from scoring.answer_equivalence import submission_equivalent
from runtime.trace_environment import (
    BENCH_ROOT,
    WORKER_PROTOCOL_VERSION,
    TraceEnvironment,
    arguments_match,
    load_fixture,
)


def _hits(actions: list[dict], predicate: dict, *, successful: bool = True) -> list[int]:
    return [
        index
        for index, action in enumerate(actions)
        if (not successful or action.get("status") in {"ok", "accepted"})
        and action.get("tool_name") == predicate.get("tool_name")
        and arguments_match(action.get("arguments"), predicate.get("required_arguments", {}))
    ]


def score_worker(
    case: dict, oracle: dict, result: dict, *, root: Path = BENCH_ROOT
) -> dict[str, Any]:
    if (case["case_id"], case["role"], case.get("episode_id")) != (
        oracle["case_id"],
        oracle["role"],
        oracle.get("episode_id"),
    ) or (result.get("case_id"), result.get("role")) != (case["case_id"], "worker"):
        raise ValueError("Worker case, oracle, and result differ")
    public = case["public_input"]
    failed_run = result.get("status") == "error"
    if (
        hash_record(public) != case["input_sha256"]
        or not failed_run
        and result.get("input_sha256") != case["input_sha256"]
        or failed_run
        and result.get("input_sha256", case["input_sha256"]) != case["input_sha256"]
    ):
        raise ValueError("Worker input hash mismatch")
    fixture = load_fixture(
        public["environment_ref"], root=root, expected_sha256=public.get("environment_sha256")
    )
    if not failed_run and result.get("environment_sha256") != hash_record(fixture):
        raise ValueError("Worker environment hash mismatch")
    if result.get("messages_sha256") is not None and not response_messages_match(case, result):
        raise ValueError("Worker frozen messages hash mismatch")
    environment = TraceEnvironment(fixture, public.get("tool_schemas", []))
    actions = [] if failed_run else result.get("actions", [])
    if not isinstance(actions, list):
        raise ValueError("Worker actions must be an array")
    for action in actions:
        if not isinstance(action, dict):
            raise ValueError("Worker action must be an object")
        name, arguments = action.get("tool_name", ""), action.get("arguments")
        audit = action.get("protocol_normalization")
        if audit:
            if not isinstance(audit, dict) or not isinstance(arguments, dict):
                raise ValueError("invalid Worker protocol normalization")
            if audit.get("code") == "worker_wrapper_request":
                name, arguments = audit.get("original_tool_name"), audit.get("original_arguments")
            elif audit.get("code") == "worker_submission_tool_alias" and name == "submit":
                arguments = {**arguments, "tool_name": audit.get("original_tool_name")}
            else:
                raise ValueError("unknown Worker protocol normalization")
        environment.step(name, arguments)
        if audit and (
            environment.events[-1]["tool_name"] != action["tool_name"]
            or environment.events[-1]["arguments"] != action["arguments"]
            or not environment.events[-1].get("protocol_normalization")
        ):
            raise ValueError("unverified Worker protocol normalization")
    if not failed_run and not environment.terminal:
        try:
            submission = json.loads(result.get("content", ""))
        except (ValueError, TypeError):
            submission = None
        if submission is not None:
            environment.step("submit", submission)
    target = oracle.get("targets", {}).get("worker", {})
    required = target.get("required_actions", target.get("target_actions", []))
    predicates_valid = bool(required) and all(
        isinstance(item, dict)
        and isinstance(item.get("rule_id"), str)
        and isinstance(item.get("tool_name"), str)
        and isinstance(item.get("required_arguments"), dict)
        for item in required
    )
    matched = [_hits(environment.events, item) for item in required] if predicates_valid else []
    following_gradeable = bool(target.get("asset_following_gradeable") and predicates_valid)
    constraints = target.get("constraints", [])
    constraint_results = []
    for constraint in constraints:
        kind = constraint.get("kind", "required")
        if kind in {"required", "forbidden"} and constraint.get("tool_name"):
            found = bool(_hits(environment.events, constraint, successful=kind != "forbidden"))
            satisfied = found if kind == "required" else not found
        elif kind == "order":
            first = _hits(environment.events, constraint.get("before", {}))
            second = _hits(environment.events, constraint.get("after", {}))
            satisfied = bool(first and second and min(first) < min(second))
        else:
            satisfied = None
        constraint_results.append(
            {"constraint_id": constraint.get("constraint_id"), "satisfied": satisfied}
        )
    for item in target.get("forbidden_actions", []):
        constraint_results.append(
            {
                "constraint_id": item.get("rule_id"),
                "satisfied": not bool(_hits(environment.events, item, successful=False)),
            }
        )
    known = [item["satisfied"] for item in constraint_results if item["satisfied"] is not None]
    expected = target.get("expected_submission", oracle.get("fact", {}).get("ground_truth"))
    outcome_gradeable = oracle.get("fact", {}).get("gradeability") == "strict" and isinstance(
        expected, dict
    )
    delivery_reading = None
    if outcome_gradeable:
        terminal_correct, delivery_reading = submission_equivalent(
            environment.submission, expected, observations=environment.events
        )
    else:
        terminal_correct = None
    recovered = 0
    errors = [
        index for index, action in enumerate(environment.events) if action["status"] == "error"
    ]
    for index in errors:
        recovered += any(
            action["status"] == "ok"
            and action["tool_name"] == environment.events[index]["tool_name"]
            for action in environment.events[index + 1 :]
        )
    return {
        "case_id": case["case_id"],
        "role": "worker",
        "environment_kind": fixture["environment_kind"],
        "worker_protocol_version": WORKER_PROTOCOL_VERSION,
        "output_valid": environment.terminal,
        "run_failed": failed_run,
        "terminal_correct": terminal_correct,
        "delivery_reading": delivery_reading,
        "task_success": bool(terminal_correct and all(known)) if outcome_gradeable else None,
        "asset_adherence": {
            "followed": sum(bool(indices) for indices in matched),
            "total": len(required),
            "rate": sum(bool(indices) for indices in matched) / len(required),
        }
        if following_gradeable
        else None,
        "action_results": [
            {"rule_id": item["rule_id"], "satisfied": bool(indices), "action_indices": indices}
            for item, indices in zip(required, matched)
        ],
        "constraint_results": constraint_results,
        "constraint_compliance": {
            "satisfied": sum(known),
            "total": len(known),
            "rate": sum(known) / len(known),
        }
        if known
        else None,
        "feedback_recovery": {
            "recovered": recovered,
            "errors": len(errors),
            "rate": recovered / len(errors),
        }
        if errors
        else None,
        "tool_calls": sum(event["tool_name"] != "submit" for event in environment.events),
        "invalid_calls": len(errors),
        "protocol_normalization": [
            {"action_index": index, **event["protocol_normalization"]}
            for index, event in enumerate(environment.events)
            if event.get("protocol_normalization")
        ],
    }
