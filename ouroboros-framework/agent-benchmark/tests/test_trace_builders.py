"""Frozen role projections preserve evidence, private answers, and replay behavior."""

import copy
import importlib.util
import json

import pytest
from adapters.common import SOURCES, asset_id, hash_file, hash_record
from extraction import build_source_microtasks, build_trace_suite
from extraction.build_trace_manifest import build_manifest
from extraction.validate_dataset import _case_issues, _volume_requirements, audit_manifest
from runtime.run_trace_benchmark import smoke_case
from scoring.score_trace_suite import score_manifest


def _task(source, suffix="original"):
    content = '{"number": 7}'
    text = "Use file_read to inspect the requested source record."
    asset = {"asset_id": asset_id("memory", text.encode()), "kind": "memory", "text": text}
    output = {
        "tool_name": "file_read",
        "arguments": {"path": "source.txt"},
        "content": content,
        "observation_sha256": hash_record(content),
    }
    observation = {
        "id": "record:one",
        "tool_name": "inspect_record",
        "arguments": {"record_id": "record:one"},
        "output": output,
    }
    return {
        "task_id": source + ":" + suffix,
        "task_prompt": "Inspect the source file for " + source + ".",
        "microtask_request": "Retrieve the recorded response for file_read with arguments "
        '{"path": "source.txt"}. Return source tool name and result.',
        "record_catalog": [
            {"record_id": "record:one", **{key: output[key] for key in ("tool_name", "arguments")}}
        ],
        "assets": [asset],
        "guidance_asset_ids": [asset["asset_id"]],
        "observations": [observation],
        "required_actions": [
            {
                "rule_id": "retrieval",
                "tool_name": "inspect_record",
                "required_arguments": {"record_id": "record:one"},
            }
        ],
        "expected_submission": {"tool_name": "file_read", "result": {"number": 7}},
        "submission_kind": "source_tool_and_parsed_result",
        "provenance": {
            "trajectory_ref": f"code/ouroboros-framework/results/{source}/{suffix}.json",
            "trajectory_sha256": hash_record(source + ":" + suffix),
            "subtask_index": 0,
            "observation_sha256": hash_record(content),
        },
    }


_SUITES = [f"data/{source}/trace_exams_v1/microtask_manifest.json" for source in SOURCES]


def _build(tmp_path, monkeypatch):
    monkeypatch.setattr(build_source_microtasks, "BENCH_ROOT", tmp_path)
    monkeypatch.setattr(build_trace_suite, "BENCH_ROOT", tmp_path)
    source_rows = []
    for source in SOURCES:
        task = _task(source)
        source_rows.append(
            {
                "record_type": "trajectory",
                "source": source,
                "task_id": task["task_id"],
                "trajectory_ref": task["provenance"]["trajectory_ref"],
                "trajectory_sha256": task["provenance"]["trajectory_sha256"],
                "status": "available",
            }
        )
    source_index = tmp_path / "data/source_index.jsonl"
    source_index.parent.mkdir(parents=True, exist_ok=True)
    source_index.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in source_rows),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        build_source_microtasks,
        "extract_source_microtasks",
        lambda source, limit: [copy.deepcopy(_task(source))],
    )
    for source in SOURCES:
        build_source_microtasks.build_source(source, 1)
    report = build_manifest(_SUITES, "data/manifests/test_exam.json", root=tmp_path)
    return tmp_path / report["manifest"]


@pytest.mark.skipif(
    importlib.util.find_spec("scoring.golden_score") is None,
    reason="Judge/Manager scoring needs the private answer parser (not shipped)",
)
def test_six_source_microtasks_are_replayable_and_deterministic(tmp_path, monkeypatch):
    manifest_path = _build(tmp_path, monkeypatch)
    frozen = manifest_path.read_bytes()
    manifest = json.loads(frozen)
    results = tmp_path / "responses"
    results.mkdir()
    for entry in manifest["cases"]:
        case = json.loads((tmp_path / entry["case_ref"]).read_text())
        public = case["public_input"]
        if entry["role"] == "manager":
            assert "actions" not in json.loads(public["messages"][1]["content"])
            assert '"number": 7' not in json.dumps(public)
        result = smoke_case(case, root=tmp_path)
        if entry["role"] == "manager":
            answer = json.loads(result["content"])
            for kind in ("memory", "skill", "tool"):
                answer[f"selected_{kind}_ids"] = [
                    item["asset_id"] for item in public["candidate_assets"] if item["kind"] == kind
                ]
            answer.update(budgets=public["budgets"], output_schema=public["output_schema"])
            result["content"] = json.dumps(answer)
        if entry["role"] == "worker":
            assert result["actions"][0]["tool_name"] == "file_read"
            assert result["actions"][0]["arguments"] == {"path": "source.txt"}
        build_trace_suite.write(results / f"{entry['case_id']}.json", result)
    report = score_manifest(manifest_path, results, root=tmp_path)
    assert report["worker"]["terminal"]["correct"] == 6
    assert report["worker"]["terminal"]["total"] == 6
    assert report["worker"]["asset_adherence"]["correct"] == 6
    assert report["manager"]["required"]["correct"] == 6
    assert report["manager"]["required"]["total"] == 6
    assert report["judge"]["useful"]["total"] == 6
    assert report["oracle_integrity"] == {"checked": 18, "total": 18}
    assert audit_manifest(manifest_path, root=tmp_path)["errors"] == []
    assert _build(tmp_path / "rebuild", monkeypatch).read_bytes() == frozen


def test_frozen_oracle_hash_is_bound_to_combined_index(tmp_path, monkeypatch):
    manifest_path = _build(tmp_path, monkeypatch)
    entry = json.loads(manifest_path.read_text())["cases"][0]
    case_path = tmp_path / entry["case_ref"]
    oracle_path = case_path.parents[2] / "oracles" / entry["role"] / case_path.name
    oracle = json.loads(oracle_path.read_text())
    oracle["construction"]["seed"] = 1
    build_trace_suite.write(oracle_path, oracle)
    with pytest.raises(ValueError, match="private oracle byte hash changed"):
        score_manifest(manifest_path, tmp_path / "no_responses", root=tmp_path)


def test_combined_manifest_rejects_duplicate_cases(tmp_path, monkeypatch):
    _build(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="duplicate or changed case"):
        build_manifest(_SUITES + _SUITES[1:2], "data/manifests/twice.json", root=tmp_path)


def test_source_v3_excludes_existing_tasks_and_preserves_v1(tmp_path, monkeypatch):
    v1_path = _build(tmp_path, monkeypatch)
    v1_before = v1_path.read_bytes()

    def new_task(source, limit, *, exclude_task_ids=None):
        assert source == "lifelong"
        assert exclude_task_ids == {"lifelong:original"}
        return [copy.deepcopy(_task(source, "new"))]

    monkeypatch.setattr(build_source_microtasks, "extract_source_microtasks", new_task)
    report = build_source_microtasks.build_source("lifelong", 1, revision="v3")
    v3_micro = json.loads((tmp_path / report["manifest"]).read_text())
    assert v3_micro["manifest_id"] == "lifelong-trace-microtasks-v3"
    assert v3_micro["cases"]
    assert v1_path.read_bytes() == v1_before
    with pytest.raises(FileExistsError, match="refusing to overwrite V3 data"):
        build_source_microtasks.build_source("lifelong", 1, revision="v3")


def test_source_v3_uses_fresh_catalog_but_old_catalog_for_dedup(tmp_path, monkeypatch):
    _build(tmp_path, monkeypatch)
    baseline_index = tmp_path / "data/source_index.jsonl"
    baseline_bytes = baseline_index.read_bytes()
    fresh_index = tmp_path / "data/source_index_v3/source_index.jsonl"
    fresh_index.parent.mkdir(parents=True)
    fresh_index.write_text(
        json.dumps(
            {
                "record_type": "trajectory",
                "source": "lifelong",
                "task_id": "lifelong:new",
                "trajectory_ref": "code/ouroboros-framework/results/lifelong/new.json",
                "trajectory_sha256": hash_record("new trajectory"),
                "status": "available",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    def new_task(source, limit, *, exclude_task_ids, source_index_path):
        assert source == "lifelong"
        assert exclude_task_ids == {"lifelong:original"}
        assert source_index_path == fresh_index
        return [copy.deepcopy(_task(source, "new"))]

    monkeypatch.setattr(build_source_microtasks, "extract_source_microtasks", new_task)
    report = build_source_microtasks.build_source(
        "lifelong", 1, revision="v3", source_index_path=fresh_index
    )
    manifest_path = tmp_path / report["manifest"]
    manifest = json.loads(manifest_path.read_text())
    private_index = json.loads((tmp_path / manifest["source_index_ref"]).read_text())
    assert private_index["catalog_index_ref"] == "data/source_index_v3/source_index.jsonl"
    assert private_index["catalog_index_sha256"] == hash_file(fresh_index)
    assert baseline_index.read_bytes() == baseline_bytes


@pytest.mark.parametrize("role", ["manager", "worker"])
def test_built_cases_keep_hidden_answers_and_targets_private(tmp_path, monkeypatch, role):
    manifest_path = _build(tmp_path, monkeypatch)
    entry = next(
        item for item in json.loads(manifest_path.read_text())["cases"] if item["role"] == role
    )
    case_path = tmp_path / entry["case_ref"]
    case = json.loads(case_path.read_text())
    oracle = json.loads((case_path.parents[2] / "oracles" / role / case_path.name).read_text())
    assert _case_issues(case, oracle, tmp_path, case_path=case_path) == []
    case["public_input"]["ground_truth"] = {"answer": "hidden"}
    case["input_sha256"] = hash_record(case["public_input"])
    if role == "manager":
        oracle["targets"]["manager"]["must_not_select"] = ["asset:tool:" + "d" * 16]
        expected = "manager_target_outside_pool"
    else:
        oracle["targets"]["worker"]["target_actions"] = []
        expected = "worker_following_without_action_targets"
    issues = _case_issues(case, oracle, tmp_path, case_path=case_path)
    assert "public_key_leak:public_input.ground_truth" in issues
    assert expected in issues


def test_release_volume_requires_five_per_source_and_thirty_per_role():
    coverage = {
        source: {role: {"gradeable": 5} for role in ("judge", "manager", "worker")}
        for source in SOURCES
    }
    # SkillFlow and SkillsBench have no Manager cases, so the other three sources must reach 30.
    for source in SOURCES:
        coverage[source]["judge"]["gradeable"] = 6
        coverage[source]["worker"]["gradeable"] = 6
    for source in ("lifelong", "appworld", "past"):
        coverage[source]["manager"]["gradeable"] = 10
    assert _volume_requirements(coverage) == ({"judge": 30, "manager": 30, "worker": 30}, [])
    coverage["lifelong"]["worker"]["gradeable"] = 3
    totals, missing = _volume_requirements(coverage)
    assert totals["worker"] == 27
    assert "lifelong:worker:3/5" in missing
    assert "worker:total:27/30" in missing
