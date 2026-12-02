"""ScienceWorld Judge cases expose trace evidence and preserve native GT privately."""

import json

from adapters.common import hash_file
from extraction import build_scienceworld_exams
from extraction.scienceworld_trace import native_score_outcome, scienceworld_public_input
from extraction.validate_dataset import _scienceworld_evidence_issues, _volume_requirements


def _trajectory(item_id="Boil water/13", score=100):
    return {
        "item_id": item_id,
        "query": "Boil water in the simulator.",
        "trajectory": [
            {
                "step_type": "action",
                "tool_name": "scienceworld_action",
                "tool_input": {"mode": "step", "action": "heat water"},
                "tool_result": {
                    "output": json.dumps(
                        {
                            "backend": "scienceworld-jvm",
                            "native_score": score,
                            "native_done": score == 100,
                            "raw_jvm_score": score,
                            "raw_jvm_success": score == 100,
                            "terminal": score == 100,
                            "stop_reason": "task_complete",
                            "success": score == 100,
                            "observation": "Water is boiling.",
                        }
                    )
                },
            }
        ],
        "verifier_score": {
            "verifier_id": "scienceworld-jvm",
            "status": "scored",
            "score": score,
            "max_score": 100,
        },
    }


def test_public_trace_hides_native_completion_metadata_but_keeps_observation():
    public = scienceworld_public_input(_trajectory())
    content = public["messages"][1]["content"]
    assert "Water is boiling." in content
    assert "heat water" in content
    assert "Boil water/13" not in content
    serialized = json.dumps(public)
    for key in (
        "native_score",
        "native_done",
        "raw_jvm_score",
        "raw_jvm_success",
        "terminal",
        "stop_reason",
    ):
        assert key not in serialized
    assert "Water is boiling." in serialized


def test_scienceworld_v2_prompt_renders_output_contract():
    from runtime.run_role_benchmark import MESSAGE_RENDERER_VERSION, message_renderer_version, role_messages

    case = {
        "role": "judge",
        "prompt_version": "scienceworld-jvm-trace-v2",
        "public_input": {
            "messages": [{"role": "user", "content": "Judge this trace."}],
            "output_schema": {"type": "object"},
        },
    }
    messages = role_messages(case)
    assert "output_schema" in messages[1]["content"]
    assert message_renderer_version(case) == MESSAGE_RENDERER_VERSION


def test_validator_rejects_raw_jvm_keys_in_public_input():
    from extraction.validate_dataset import _public_key_leaks

    leaks = _public_key_leaks({"trace": [{"raw_jvm_score": 100}]})
    assert leaks == ["public_input.trace[0].raw_jvm_score"]


def test_native_score_maps_to_judge_outcomes():
    assert native_score_outcome(100) == "success"
    assert native_score_outcome(37) == "partial"
    assert native_score_outcome(0) == "failure"
    assert native_score_outcome(-1) == "failure"


def test_scienceworld_source_requires_judge_coverage_only():
    from adapters.common import SOURCES

    coverage = {
        source: {role: {"gradeable": 8} for role in ("judge", "manager", "worker")}
        for source in SOURCES
    }
    for source in ("lifelong", "appworld", "past"):
        coverage[source]["manager"]["gradeable"] = 10
    coverage["scienceworld"] = {"judge": {"gradeable": 5}}
    totals, missing = _volume_requirements(coverage)
    # SkillFlow and SkillsBench carry no Manager cases, so their Manager counts are not required.
    assert totals == {"judge": 45, "manager": 30, "worker": 40}
    assert missing == []


def test_scienceworld_oracle_is_bound_to_scored_source_files(tmp_path, monkeypatch):
    from extraction import validate_dataset

    monkeypatch.setattr(validate_dataset, "REPO_ROOT", tmp_path)
    trajectory_ref = "source/results/trajectory.json"
    metrics_ref = "source/results/native_metrics.json"
    trajectory_path = tmp_path / trajectory_ref
    metrics_path = tmp_path / metrics_ref
    trajectory_path.parent.mkdir(parents=True)
    trajectory = _trajectory()
    trajectory_path.write_text(json.dumps(trajectory), encoding="utf-8")
    metrics = {
        "scorer": "scienceworld-jvm",
        "items": [
            {
                "item_id": trajectory["item_id"],
                "status": "scored",
                "native_score": 100,
                "trajectory_file": str(trajectory_path),
            }
        ],
    }
    metrics_path.write_text(json.dumps(metrics), encoding="utf-8")
    record = {
        "item_id": trajectory["item_id"],
        "native_score": 100,
        "trajectory": trajectory,
        "trajectory_ref": trajectory_ref,
        "trajectory_sha256": hash_file(trajectory_path),
        "metrics_ref": metrics_ref,
        "metrics_sha256": hash_file(metrics_path),
        "source_group": "source/results",
    }
    case, oracle = build_scienceworld_exams._case_and_oracle(record)
    assert _scienceworld_evidence_issues(case, oracle) == []

    oracle["targets"]["judge"]["outcome"] = "failure"
    assert "scienceworld_oracle_outcome_mismatch" in _scienceworld_evidence_issues(case, oracle)


def _binary_case_and_oracle(outcome, source="scienceworld"):
    case = {"public_input": {"visible_asset_ids": [], "visible_constraint_ids": []}}
    oracle = {
        "fact": {"gradeability": "strict", "constraint_results": []},
        "targets": {"judge": {"outcome": outcome, "relevant_asset_ids": [], "evidence_spans": []}},
        "attribution": [],
        "construction": {"source": source},
    }
    return case, oracle


def test_scienceworld_task_level_counts_partial_verdict_as_failure():
    from scoring.judge_score import score_judge

    answer = {"subtask_outcome": "partial", "diagnosis": "", "confidence": 0.5}
    case, oracle = _binary_case_and_oracle("failure")
    assert score_judge(case, oracle, answer, True)["outcome_correct"] is True
    case, oracle = _binary_case_and_oracle("success")
    assert score_judge(case, oracle, answer, True)["outcome_correct"] is False
    case, oracle = _binary_case_and_oracle("failure", source="appworld")
    assert score_judge(case, oracle, answer, True)["outcome_correct"] is False


def test_scienceworld_task_judge_pairs_each_failure_with_a_success_of_its_type():
    from extraction.build_scienceworld_task_judge import _select

    rows = [
        {"case_id": "f1", "task_type": "a", "item_id": "a/1", "trajectory": "t1", "native_score": 50.0},
        {"case_id": "f2", "task_type": "b", "item_id": "b/1", "trajectory": "t2", "native_score": 0.0},
        {"case_id": "s1", "task_type": "a", "item_id": "a/2", "trajectory": "t3", "native_score": 100.0},
        {"case_id": "s2", "task_type": "a", "item_id": "a/3", "trajectory": "t4", "native_score": 100.0},
        {"case_id": "s3", "task_type": "b", "item_id": "b/2", "trajectory": "t5", "native_score": 100.0},
    ]
    attempts = {"a/3": [("t4", 100.0), ("other", 20.0)], "a/2": [("t3", 100.0), ("x", 100.0)]}
    failures, successes = _select(rows, attempts)
    assert [row["case_id"] for row in failures] == ["f1", "f2"]
    assert [row["case_id"] for row in successes] == ["s2", "s3"]
    assert successes[0]["other_runs_lost"] == 1
