"""Trace scores retain known targets while excluding missing protocol decisions."""

import copy
import json

import pytest

pytest.importorskip("scoring.golden_score", reason="Judge/Manager scoring needs the private answer parser (not shipped)")
from adapters.common import asset_id, canonical_bytes, hash_file, hash_record
from runtime.run_role_benchmark import role_messages
from runtime.run_trace_benchmark import smoke_case
from scoring.attribution_evidence import mechanism_history_summary
from scoring.score_trace_suite import JUDGE_UNITS, _role_counts, score_manifest


@pytest.fixture(autouse=True)
def synthetic_mechanism_verifier(monkeypatch):
    # These fixtures test aggregation over supplied labels; real evidence
    # reconstruction is covered by extraction and builder tests.
    monkeypatch.setattr("scoring.score_trace_suite.mechanism_evidence_issues", lambda *a, **k: [])


def _write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(canonical_bytes(value) + b"\n")
    return hash_file(path)


def _suite(tmp_path):
    suite_root = tmp_path / "data/skillsbench/trace_exams_v1"
    root = suite_root
    assets = [
        {"kind": kind, "text": text, "asset_id": asset_id(kind, text.encode())}
        for kind, text in (
            ("memory", "Use the verified source."),
            ("skill", "Use the wrong source."),
        )
    ]
    public = {
        "messages": [
            {"role": "system", "content": "Report outcome and explicit diagnosis claims."},
            {"role": "user", "content": json.dumps(assets)},
        ],
        "output_schema": {
            "type": "object",
            "properties": {
                "subtask_outcome": {"enum": ["success", "failure"]},
                "diagnosis": {"type": "string"},
                "diagnosis_claims": {"type": "object"},
                "useful_assets": {"type": "array"},
                "harmful_assets": {"type": "array"},
                "neutral_assets": {"type": "array"},
                "constraints": {"type": "array"},
            },
            "required": [
                "subtask_outcome",
                "diagnosis",
                "diagnosis_claims",
                "useful_assets",
                "harmful_assets",
                "neutral_assets",
                "constraints",
            ],
            "additionalProperties": False,
        },
        "visible_asset_ids": [item["asset_id"] for item in assets],
        "visible_constraint_ids": ["constraint:source"],
        "gt_visible": False,
        "temperature": 0,
    }
    case = {
        "schema_version": 1,
        "case_id": "case:" + "a" * 64,
        "episode_id": "ep:" + "b" * 64,
        "role": "judge",
        "split": "dev",
        "case_family": "long_asset_search",
        "prompt_version": "test",
        "public_input": public,
        "input_sha256": hash_record(public),
    }
    attribution = []
    for index, item in enumerate(assets):
        attribution.append(
            {
                "asset_id": item["asset_id"],
                "label": "useful" if index == 0 else "harmful",
                "evidence_tier": "mechanism",
                "posterior_probability": None,
                "confidence_interval": None,
                "evidence_spans": [f"action:{index}"],
                "exclusion_reasons": [],
                "mechanism_evidence": {
                    "independent": True,
                    "asset_applied": True,
                    "rule_id": f"rule:{index}",
                    "scope": "source_verification",
                    "asset_sha256": __import__("hashlib").sha256(item["text"].encode()).hexdigest(),
                    "asset_span": item["text"],
                    "trace_span": f"Read source {index}",
                    "observed_value": index,
                    "expected_value": 0,
                    "verifier_kind": "fixture_source_assertion",
                },
            }
        )
    oracle = {
        "schema_version": 1,
        "case_id": case["case_id"],
        "episode_id": case["episode_id"],
        "role": "judge",
        "fact": {
            "gradeability": "strict",
            "verifier_kind": "fixture",
            "verifier_status": "pass",
            "constraint_results": [
                {"constraint_id": "constraint:source", "satisfied": True, "evidence_refs": []}
            ],
            "evidence_refs": [],
            "exclusion_reasons": [],
        },
        "attribution": attribution,
        "targets": {
            "judge": {
                "outcome": "success",
                "diagnosis_gradeable": True,
                "relevant_asset_ids": [item["asset_id"] for item in assets],
                "evidence_spans": [],
            }
        },
        "construction": {
            "rule_version": "test",
            "seed": 0,
            "sampling_pool_id": None,
            "input_hashes": {},
            "source": "skillsbench",
        },
    }
    answer = {
        "subtask_outcome": "success",
        "diagnosis": "outcome: success",
        "diagnosis_claims": {"outcome": "success"},
        "useful_assets": [
            {"asset_id": assets[0]["asset_id"], "evidence": "action:0 " + assets[0]["text"]}
        ],
        "harmful_assets": [
            {"asset_id": assets[1]["asset_id"], "evidence": "action:1 " + assets[1]["text"]}
        ],
        "neutral_assets": [],
        "constraints": [{"constraint_id": "constraint:source", "satisfied": True}],
    }
    result = {
        "case_id": case["case_id"],
        "role": "judge",
        "input_sha256": case["input_sha256"],
        "messages_sha256": hash_record(role_messages(case)),
        "content": json.dumps(answer),
        "tool_calls": [],
        "model": "public-only-scripted-smoke-v1",
        "status": "ok",
    }
    case_path = root / "cases/judge" / f"{case['case_id']}.json"
    oracle_path = root / "oracles/judge" / f"{case['case_id']}.json"
    case_hash = _write(case_path, case)
    oracle_hash = _write(oracle_path, oracle)
    _write(root / "oracles/integrity.json", {case["case_id"]: oracle_hash})
    index = root / "source_index.jsonl"
    index_hash = _write(index, {"source": "skillsbench"})
    manifest = {
        "schema_version": 1,
        "manifest_id": "test-trace",
        "split": "dev",
        "seed": 0,
        "source_index_ref": index.relative_to(tmp_path).as_posix(),
        "source_index_sha256": index_hash,
        "cases": [
            {
                "case_id": case["case_id"],
                "role": "judge",
                "case_ref": case_path.relative_to(tmp_path).as_posix(),
                "case_sha256": case_hash,
            }
        ],
        "build_versions": {"schema": 1, "indexer": "test", "prompts": {"judge": "test"}},
    }
    manifest_path = root / "manifest.json"
    _write(manifest_path, manifest)
    results = tmp_path / "results"
    _write(results / f"{case['case_id']}.json", result)
    return manifest_path, results, case, oracle_path, result


def test_ten_dimensions_have_explicit_units_and_correct_counts(tmp_path):
    manifest, results, _, _, _ = _suite(tmp_path)
    report = score_manifest(manifest, results, root=tmp_path)
    assert set(JUDGE_UNITS) <= report["judge"].keys()
    for name in (
        "outcome",
        "diagnosis_consistency",
        "long_useful_location",
        "long_harmful_location",
        "useful",
        "harmful",
        "constraints",
    ):
        assert report["judge"][name]["correct"] == report["judge"][name]["total"] == 1
        assert report["judge"][name]["unit"] == JUDGE_UNITS[name]
    assert report["judge"]["evidence_support"]["correct"] == 2
    assert (
        report["judge"]["stable_useful"]["total"] == report["judge"]["stable_harmful"]["total"] == 0
    )
    assert report["judge"]["attribution_methods"] == {"mechanism": 1}
    assert report["per_source"]["skillsbench"]["judge"]["outcome"]["total"] == 1
    assert report["result_kind"] == "plumbing_only"
    assert report["oracle_integrity"] == {"checked": 1, "total": 1}


def test_scienceworld_is_an_allowed_trace_source(tmp_path):
    manifest_path, _, case, oracle_path, _ = _suite(tmp_path)
    oracle = json.loads(oracle_path.read_text())
    oracle["construction"]["source"] = "scienceworld"
    oracle_hash = _write(oracle_path, oracle)
    _write(oracle_path.parents[1] / "integrity.json", {case["case_id"]: oracle_hash})

    manifest = json.loads(manifest_path.read_text())
    index_path = tmp_path / manifest["source_index_ref"]
    index_hash = _write(index_path, {"source": "scienceworld"})
    manifest["source_index_sha256"] = index_hash
    _write(manifest_path, manifest)

    report = score_manifest(manifest_path, tmp_path / "results", root=tmp_path)
    assert report["per_source"]["scienceworld"]["judge"]["outcome"]["total"] == 1


def test_missing_response_keeps_all_supported_denominators(tmp_path):
    manifest, results, case, _, _ = _suite(tmp_path)
    (results / f"{case['case_id']}.json").unlink()
    report = score_manifest(manifest, results, root=tmp_path)
    assert report["judge"]["response_status"] == {"missing_response": 1}
    for name in ("outcome", "diagnosis_consistency", "useful", "harmful", "constraints"):
        assert report["judge"][name]["correct"] == 0
        assert report["judge"][name]["total"] == 1
    assert report["judge"]["evidence_support"]["correct"] == 0
    assert report["judge"]["evidence_support"]["total"] == 2


def test_additive_responses_use_disjoint_directories_without_copying(tmp_path):
    manifest, results, case, _, result = _suite(tmp_path)
    extension = tmp_path / "extension_responses"
    extension.mkdir()
    name = f"{case['case_id']}.json"
    (results / name).rename(extension / name)
    report = score_manifest(manifest, results, additional_result_dirs=[extension], root=tmp_path)
    assert report["judge"]["outcome"]["correct"] == 1
    assert report["repeat_label_consistency"]["harmful"]["available_runs"] == 1
    _write(results / name, result)
    with pytest.raises(ValueError, match="multiple response files"):
        score_manifest(manifest, results, additional_result_dirs=[extension], root=tmp_path)


def test_judge_extra_metadata_does_not_remove_valid_answers(tmp_path):
    manifest, results, case, _, result = _suite(tmp_path)
    answer = json.loads(result["content"])
    answer.update({"type": "report", "output_schema": case["public_input"]["output_schema"]})
    result["content"] = json.dumps(answer)
    result_path = results / f"{case['case_id']}.json"
    _write(result_path, result)
    raw = result_path.read_bytes()
    report = score_manifest(manifest, results, root=tmp_path)
    assert report["judge"]["outcome"]["correct"] == 1
    assert report["judge"]["harmful"]["correct"] == 1
    assert report["judge"]["constraints"]["correct"] == 1
    assert result_path.read_bytes() == raw


def test_text_reply_uses_unique_schema_valid_json_after_schema_echo(tmp_path):
    manifest, results, case, _, result = _suite(tmp_path)
    answer = json.loads(result["content"])
    result["content"] = (
        "```json\n"
        + json.dumps({"output_schema": case["public_input"]["output_schema"]})
        + "\n```\n```json\n"
        + json.dumps(answer)
        + "\n```"
    )
    _write(results / f"{case['case_id']}.json", result)

    report = score_manifest(manifest, results, root=tmp_path)

    assert report["rows"][0]["response_status"] == "ok"
    assert report["rows"][0]["score"]["output_valid"] is True
    assert report["judge"]["outcome"]["correct"] == 1
    assert report["judge"]["useful"]["correct"] == 1


def test_text_reply_recovers_adjacent_json_objects_after_schema_echo(tmp_path):
    manifest, results, case, _, result = _suite(tmp_path)
    answer = json.loads(result["content"])
    result["content"] = (
        json.dumps(
            {"budgets": {"memory": 1}, "output_schema": case["public_input"]["output_schema"]}
        )
        + " "
        + json.dumps(answer)
    )
    _write(results / f"{case['case_id']}.json", result)

    report = score_manifest(manifest, results, root=tmp_path)

    assert report["rows"][0]["response_status"] == "ok"
    assert report["rows"][0]["score"]["output_valid"] is True
    assert report["judge"]["outcome"]["correct"] == 1
    assert report["judge"]["useful"]["correct"] == 1


def test_text_reply_with_identical_schema_valid_objects_is_deduplicated(tmp_path):
    manifest, results, case, _, result = _suite(tmp_path)
    answer = json.loads(result["content"])
    schema_echo = {"output_schema": case["public_input"]["output_schema"]}
    result["content"] = "\n".join(
        f"```json\n{json.dumps(value)}\n```" for value in (schema_echo, answer, answer)
    )
    _write(results / f"{case['case_id']}.json", result)

    report = score_manifest(manifest, results, root=tmp_path)

    assert report["rows"][0]["response_status"] == "ok"
    assert report["rows"][0]["score"]["output_valid"] is True
    assert report["judge"]["outcome"]["correct"] == 1
    assert report["judge"]["outcome"]["total"] == 1


def test_text_reply_with_conflicting_role_answers_is_not_recovered(tmp_path):
    manifest, results, case, _, result = _suite(tmp_path)
    first = json.loads(result["content"])
    second = {**first, "subtask_outcome": "failure"}
    result["content"] = "\n".join(json.dumps(answer) for answer in (first, second))
    _write(results / f"{case['case_id']}.json", result)

    report = score_manifest(manifest, results, root=tmp_path)

    assert report["rows"][0]["response_status"] == "invalid_output"
    assert report["rows"][0]["score"]["output_valid"] is False
    assert report["rows"][0]["score"]["protocol_normalization"]["issues"] == [
        {"code": "ambiguous_answer"}
    ]
    assert report["judge"]["outcome"]["correct"] == 0
    assert report["judge"]["outcome"]["total"] == 0


@pytest.mark.parametrize("problem", ["missing", "type", "unknown_asset", "unknown_constraint"])
def test_judge_protocol_problem_does_not_zero_independent_decisions(tmp_path, problem):
    manifest, results, case, _, result = _suite(tmp_path)
    answer = json.loads(result["content"])
    answer["debug_metadata"] = {"valid": True}
    if problem == "missing":
        del answer["diagnosis"]
    elif problem == "type":
        answer["diagnosis_claims"] = "success"
    elif problem == "unknown_asset":
        answer["harmful_assets"][0]["asset_id"] = "asset:skill:unknown"
    else:
        answer["constraints"][0]["constraint_id"] = "constraint:unknown"
    result["content"] = json.dumps(answer)
    _write(results / f"{case['case_id']}.json", result)
    report = score_manifest(manifest, results, root=tmp_path)
    assert report["rows"][0]["score"]["output_valid"] is True
    for key in ("outcome", "useful", "harmful", "constraints"):
        expected = int(
            not (
                (problem == "unknown_asset" and key == "harmful")
                or (problem == "unknown_constraint" and key == "constraints")
            )
        )
        assert report["judge"][key]["correct"] == expected
        assert report["judge"][key]["total"] == 1
    audit = report["rows"][0]["score"]["protocol_normalization"]
    if problem == "missing":
        assert "diagnosis" in audit["defaulted_fields"]
    elif problem == "type":
        assert "diagnosis_claims" in audit["unresolved_fields"]
        assert report["judge"]["diagnosis_consistency"]["total"] == 0
    else:
        assert any(item["code"] == "unknown_reference" for item in audit["issues"])


def test_judge_missing_outcome_is_excluded_without_losing_asset_decisions(tmp_path):
    manifest, results, case, _, result = _suite(tmp_path)
    answer = json.loads(result["content"])
    del answer["subtask_outcome"]
    answer["diagnosis_claims"] = [{"outcome": "success"}, {"outcome": "failure"}]
    result["content"] = json.dumps(answer)
    _write(results / f"{case['case_id']}.json", result)

    report = score_manifest(manifest, results, root=tmp_path)

    assert report["rows"][0]["score"]["output_valid"]
    assert report["rows"][0]["score"]["outcome_unscored_reason"] == "unresolved_protocol_decision"
    assert report["judge"]["outcome"]["total"] == 0
    assert report["judge"]["useful"]["correct"] == 1
    assert report["judge"]["harmful"]["correct"] == 1


def test_judge_outcome_only_reply_excludes_unanswered_asset_fields(tmp_path):
    manifest, results, case, _, result = _suite(tmp_path)
    result["content"] = json.dumps({"subtask_outcome": "success"})
    _write(results / f"{case['case_id']}.json", result)

    report = score_manifest(manifest, results, root=tmp_path)

    assert report["judge"]["outcome"]["correct"] == 1
    assert report["judge"]["outcome"]["total"] == 1
    for key in (
        "useful",
        "harmful",
        "stable_useful",
        "stable_harmful",
        "constraints",
        "evidence_support",
        "diagnosis_consistency",
    ):
        assert report["judge"][key]["total"] == 0
    for label in ("useful", "harmful"):
        assert report["judge"][label]["false_negative"] == 0


def test_judge_unrecoverable_contract_echo_has_no_ability_denominators(tmp_path):
    manifest, results, case, _, result = _suite(tmp_path)
    result["content"] = json.dumps({"output_schema": case["public_input"]["output_schema"]})
    _write(results / f"{case['case_id']}.json", result)

    report = score_manifest(manifest, results, root=tmp_path)

    assert report["rows"][0]["score"]["protocol_normalization"]["status"] == "unrecoverable"
    assert all(report["judge"][key]["total"] == 0 for key in JUDGE_UNITS)
    for label in ("useful", "harmful"):
        assert report["judge"][label]["false_negative"] == 0


def test_explicit_empty_asset_decisions_still_count_missed_labels(tmp_path):
    manifest, results, case, _, result = _suite(tmp_path)
    result["content"] = json.dumps(
        {
            "subtask_outcome": "success",
            "useful_assets": [],
            "harmful_assets": [],
            "neutral_assets": [],
        }
    )
    _write(results / f"{case['case_id']}.json", result)

    report = score_manifest(manifest, results, root=tmp_path)

    for label in ("useful", "harmful"):
        assert report["judge"][label]["correct"] == 0
        assert report["judge"][label]["total"] == 1
        assert report["judge"][label]["false_negative"] == 1
    assert report["judge"]["evidence_support"]["total"] == 2


def test_missing_one_asset_category_keeps_evidence_only_for_supplied_category(tmp_path):
    manifest, results, case, _, result = _suite(tmp_path)
    answer = json.loads(result["content"])
    del answer["harmful_assets"]
    result["content"] = json.dumps(answer)
    _write(results / f"{case['case_id']}.json", result)

    report = score_manifest(manifest, results, root=tmp_path)

    assert report["judge"]["useful"]["correct"] == 1
    assert report["judge"]["harmful"]["total"] == 0
    assert report["judge"]["evidence_support"]["correct"] == 1
    assert report["judge"]["evidence_support"]["total"] == 1


def test_wrong_response_hash_is_scored_as_failed_output(tmp_path):
    manifest, results, case, _, result = _suite(tmp_path)
    result["input_sha256"] = "0" * 64
    _write(results / f"{case['case_id']}.json", result)
    report = score_manifest(manifest, results, root=tmp_path)
    assert report["judge"]["response_status"] == {"invalid_response": 1}
    assert report["judge"]["outcome"]["correct"] == 0
    assert report["judge"]["outcome"]["total"] == 1


def test_invalid_response_without_protocol_audit_keeps_outcome_denominator():
    case = {"role": "judge", "case_family": "microtask", "public_input": {}}
    oracle = {
        "fact": {"gradeability": "strict", "constraint_results": []},
        "targets": {"judge": {"outcome": "success"}},
        "attribution": [],
    }
    report = _role_counts(case["role"], case, oracle, {"outcome_correct": None})

    assert report["outcome"] == (0, 1)


def test_oracle_byte_change_is_rejected(tmp_path):
    manifest, results, _, oracle_path, _ = _suite(tmp_path)
    oracle = json.loads(oracle_path.read_text())
    oracle["targets"]["judge"]["outcome"] = "failure"
    _write(oracle_path, oracle)
    with pytest.raises(ValueError, match="oracle byte hash"):
        score_manifest(manifest, results, root=tmp_path)


def test_three_run_label_consistency_is_separate_from_history(tmp_path):
    manifest, results, case, _, result = _suite(tmp_path)
    second, third = tmp_path / "second", tmp_path / "third"
    _write(second / f"{case['case_id']}.json", result)
    altered = copy.deepcopy(result)
    answer = json.loads(altered["content"])
    answer["harmful_assets"] = []
    altered["content"] = json.dumps(answer)
    _write(third / f"{case['case_id']}.json", altered)
    report = score_manifest(manifest, results, repeats=[second, third], root=tmp_path)
    assert report["repeat_label_consistency"]["useful"]["correct"] == 1
    assert report["repeat_label_consistency"]["harmful"]["correct"] == 0
    assert report["repeat_label_consistency"]["harmful"]["total"] == 1
    assert report["judge"]["stable_useful"]["total"] == 0
    with pytest.raises(ValueError, match="distinct"):
        score_manifest(manifest, results, repeats=[results], root=tmp_path)


def test_history_files_must_reproduce_summary_and_exclude_future(tmp_path):
    manifest, results, case, oracle_path, _ = _suite(tmp_path)
    oracle = json.loads(oracle_path.read_text())
    item = oracle["attribution"][0]
    records = [
        {
            "item_hash": hash_record(index),
            "label": "useful",
            "family_id": "family",
            "scope": "source_verification",
            "observed_at": "2026-01-01T00:00:00Z",
        }
        for index in range(8)
    ]
    history = {
        "asset_id": item["asset_id"],
        "scope": "source_verification",
        "target_item_hash": "0" * 64,
        "reference_time": "2026-02-01T00:00:00Z",
        "records": records,
    }
    history_path = oracle_path.parents[2] / "history/evidence.json"
    item["historically_validated"] = True
    item["history_evidence"] = {
        **mechanism_history_summary(records),
        "history_ref": history_path.relative_to(tmp_path).as_posix(),
        "history_sha256": _write(history_path, history),
        "as_of": history["reference_time"],
        "same_task_excluded": True,
    }
    _write(
        oracle_path.parents[1] / "integrity.json", {case["case_id"]: _write(oracle_path, oracle)}
    )
    assert score_manifest(manifest, results, root=tmp_path)["judge"]["stable_useful"]["total"] == 1
    history["records"][0]["observed_at"] = "2026-03-01T00:00:00Z"
    item["history_evidence"]["history_sha256"] = _write(history_path, history)
    _write(
        oracle_path.parents[1] / "integrity.json", {case["case_id"]: _write(oracle_path, oracle)}
    )
    with pytest.raises(ValueError, match="future"):
        score_manifest(manifest, results, root=tmp_path)


def test_invalid_manager_selection_has_no_avoidance_credit():
    report = {
        "candidate_ids_valid": False,
        "budget_compliant": True,
        "must_select_recall": {"selected": 0, "total": 1},
        "equivalence_group_recall": {"covered": 0, "total": 0},
        "must_not_select_rate": {"selected": 0, "total": 1},
        "harmful_inclusion_rate": {"selected": 0, "total": 1},
        "count_error": 0,
        "selection_quality": {},
    }
    oracle = {"targets": {"manager": {"acceptable_count_range": [0, 1]}}}
    metrics = _role_counts("manager", {}, oracle, report)
    assert metrics["required"] == (0, 1)
    assert metrics["avoid"] == metrics["harm_avoidance"] == (0, 1)
    assert metrics["count"] == (0, 1)


def test_unrecoverable_manager_output_has_no_role_ability_denominators():
    report = {
        "protocol_normalization": {"status": "unrecoverable"},
        "candidate_ids_valid": False,
        "budget_compliant": False,
    }
    oracle = {
        "targets": {
            "manager": {
                "must_select": ["asset:memory:1"],
                "must_not_select": ["asset:skill:1"],
                "acceptable_count_range": [1, 1],
            }
        }
    }

    metrics = _role_counts("manager", {}, oracle, report)

    assert all(value == (0, 0) for value in metrics.values())


def test_worker_missing_response_preserves_action_and_terminal_denominators(tmp_path):
    manifest_path, results, case, _, _ = _suite(tmp_path)
    suite_root = manifest_path.parent
    fixture_ref = (suite_root / "environments/local.json").relative_to(tmp_path).as_posix()
    fixture = {
        "environment_kind": "recorded_observations_v1",
        "observations": [
            {
                "id": "observation:1",
                "tool_name": "web_search",
                "arguments": {"query": "source"},
                "output": "Recorded evidence.",
            }
        ],
        "submission_schema": {
            "type": "object",
            "properties": {"output": {"type": "string"}},
            "required": ["output"],
            "additionalProperties": False,
        },
    }
    _write(tmp_path / fixture_ref, fixture)
    action = {
        "rule_id": "source-query",
        "tool_name": "web_search",
        "required_arguments": {"query": "source"},
    }
    public = {
        "task_prompt": "Retrieve the source and return its output.",
        "visible_constraints": [],
        "pre_cut_observations": [],
        "assets": [],
        "tool_schemas": [
            {
                "type": "function",
                "function": {
                    "name": "web_search",
                    "parameters": {
                        "type": "object",
                        "properties": {"query": {"type": "string"}},
                        "required": ["query"],
                    },
                },
            }
        ],
        "environment_ref": fixture_ref,
        "delivery_requirements": ['{"output":"..."}'],
        "messages": [
            {"role": "system", "content": "Retrieve the source."},
            {
                "role": "user",
                "content": json.dumps(
                    {
                        "task": "Return output.",
                        "tool_requests": [
                            {"tool_name": "web_search", "arguments": {"query": "source"}}
                        ],
                    }
                ),
            },
        ],
    }
    case.update(
        {
            "role": "worker",
            "case_family": "microtask",
            "public_input": public,
            "input_sha256": hash_record(public),
        }
    )
    oracle = json.loads((suite_root / "oracles/judge" / f"{case['case_id']}.json").read_text())
    oracle.update(
        {
            "role": "worker",
            "attribution": [],
            "targets": {
                "worker": {
                    "initial_state_ref": fixture_ref,
                    "target_state_assertions": [{"output": "Recorded evidence."}],
                    "target_actions": [action],
                    "equivalent_actions": [],
                    "forbidden_actions": [],
                    "asset_following_gradeable": True,
                    "required_actions": [action],
                    "expected_submission": {"output": "Recorded evidence."},
                    "constraints": [{"constraint_id": "source", "kind": "required", **action}],
                }
            },
        }
    )
    case_path = suite_root / "cases/worker" / f"{case['case_id']}.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["cases"] = [
        {
            "case_id": case["case_id"],
            "role": "worker",
            "case_ref": case_path.relative_to(tmp_path).as_posix(),
            "case_sha256": _write(case_path, case),
        }
    ]
    _write(manifest_path, manifest)
    _write(
        suite_root / "oracles/integrity.json",
        {
            case["case_id"]: _write(
                suite_root / "oracles/worker" / f"{case['case_id']}.json", oracle
            )
        },
    )
    (results / f"{case['case_id']}.json").unlink()
    report = score_manifest(manifest_path, results, root=tmp_path)
    for name in ("asset_adherence", "terminal", "constraints"):
        assert report["worker"][name]["correct"] == 0
        assert report["worker"][name]["total"] == 1
    _write(results / f"{case['case_id']}.json", smoke_case(case, root=tmp_path))
    assert (
        score_manifest(manifest_path, results, root=tmp_path)["worker"]["terminal"]["correct"] == 1
    )
