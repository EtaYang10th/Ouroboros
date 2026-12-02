"""Recorded PAST deliveries retain payloads inside explicit source envelopes."""

import copy
import json
from pathlib import Path

import pytest

from adapters.common import hash_record
from extraction.source_microtasks import _parsed_output
from scoring.answer_equivalence import submission_equivalent
from scoring.worker_score import score_worker


BENCH_ROOT = Path(__file__).resolve().parents[1]
CASE_ID = "case:03aa0635b05a0fa9f2c14df42a61479b2545b40ff556eb54f75a99cdae3fef6a"


def _recorded_delivery(source_key="tool_name", depth=1):
    base = BENCH_ROOT / "data/past/trace_exams_v3"
    case = json.loads((base / "cases/worker" / f"{CASE_ID}.json").read_text())
    oracle = json.loads((base / "oracles/worker" / f"{CASE_ID}.json").read_text())
    fixture = json.loads((BENCH_ROOT / case["public_input"]["environment_ref"]).read_text())
    record = fixture["observations"][0]
    payload = _parsed_output(record["output"]["content"])
    for _ in range(depth):
        payload = {source_key: record["arguments"]["tool_name"], "result": payload}
    submission = {"tool_name": record["tool_name"], "result": payload}
    observed = {**record, "status": "ok", "observation_id": record["id"]}
    result = {
        "case_id": case["case_id"],
        "role": "worker",
        "status": "ok",
        "input_sha256": case["input_sha256"],
        "environment_sha256": hash_record(fixture),
        "actions": [observed, {"tool_name": "submit", "arguments": submission}],
    }
    return case, oracle, result, submission, observed


@pytest.mark.parametrize("source_key", ["tool_name", "source_tool", "source_tool_name"])
@pytest.mark.parametrize("depth", [1, 3])
def test_recorded_past_source_envelope_delivers_complete_payload(source_key, depth):
    case, oracle, result, _, _ = _recorded_delivery(source_key, depth)
    report = score_worker(case, oracle, result)
    assert report["terminal_correct"] is True
    assert report["delivery_reading"] == "source_result_envelope"


@pytest.mark.parametrize(
    "change", ["wrong_source", "unknown_field", "error", "nested_error", "nested_leaf_error", "wrong_outer"]
)
def test_source_envelope_does_not_discard_conflicting_metadata(change):
    case, oracle, result, submission, _ = _recorded_delivery()
    if change == "wrong_source":
        submission["result"]["tool_name"] = "notes_delete"
    elif change == "wrong_outer":
        submission["tool_name"] = "other_tool"
    elif change == "nested_error":
        submission["result"]["result"] = {"error": oracle["targets"]["worker"]["expected_submission"]["result"]}
    elif change == "nested_leaf_error":
        submission["result"]["result"]["total"] = {"error": 1}
    else:
        submission["result"][change] = "must not be ignored"
    assert score_worker(case, oracle, result)["terminal_correct"] is False


def test_source_envelope_requires_supporting_successful_observation():
    _, oracle, _, submission, observed = _recorded_delivery()
    expected = oracle["targets"]["worker"]["expected_submission"]
    assert submission_equivalent(submission, expected)[0] is False
    assert submission_equivalent(submission, expected, observations=[])[0] is False
    failed = {**observed, "status": "error"}
    assert submission_equivalent(submission, expected, observations=[failed])[0] is False
    unrelated = copy.deepcopy(observed)
    unrelated["arguments"]["tool_name"] = "notes_delete"
    unrelated["output"]["arguments"]["tool_name"] = "notes_delete"
    assert submission_equivalent(submission, expected, observations=[unrelated])[0] is False


def test_source_metadata_must_belong_to_observation_with_same_payload():
    _, oracle, _, submission, observed = _recorded_delivery()
    expected = oracle["targets"]["worker"]["expected_submission"]
    unrelated = copy.deepcopy(observed)
    unrelated["output"]["content"] = '{"notes": [], "total": 0}'
    assert submission_equivalent(submission, expected, observations=[unrelated])[0] is False
