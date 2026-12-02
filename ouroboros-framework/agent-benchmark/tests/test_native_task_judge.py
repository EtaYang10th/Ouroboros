"""Task-level Judge cases hide grading metadata and keep native labels reproducible."""

import json

from adapters.common import hash_file
from extraction import build_native_task_judge as builder
from extraction.native_task_trace import (
    TRACE_CHARS,
    contaminated,
    native_label,
    native_public_input,
)


def _trajectory(item_id="family__task_01", score=0.0, outputs=None):
    outputs = outputs or ["exit code: 0\noutput:\nwrote /root/out.xlsx"]
    steps = []
    for index, output in enumerate(outputs):
        steps.append(
            {
                "step_type": "action",
                "tool_name": "run_task_bash",
                "tool_input": {"script": f"python3 step_{index}.py"},
                "tool_result": {"success": True, "output": output},
            }
        )
        steps.append({"step_type": "observation", "content_source": "tool_output", "content": output})
    return {
        "item_id": item_id,
        "task_id": "run-uuid",
        "query": f"Build the workbook for {item_id}.",
        "final_answer": "Done. The workbook is complete.",
        "outcome": "success",
        "diagnosis": "The objective verifier scored 0.0.",
        "verifier_score": {
            "status": "scored",
            "score": score,
            "normalized": score,
            "verifier_id": "skillflow",
            "detail": "test.sh-exit=0 tests=0/1",
            "checks_passed": int(score),
            "checks_total": 1,
        },
        "trajectory": steps,
    }


def test_public_input_hides_labels_identifiers_and_grading_lines():
    trajectory = _trajectory(
        outputs=[
            "exit code: 0\noutput:\nok\nDELIVERY CHECK (what grading reads): still absent — /root/out.xlsx",
            "tests=2/6 test_outputs.py::test_total failed",
        ]
    )
    trajectory["trajectory"].append(
        {
            "step_type": "action",
            "tool_name": "search_memory",
            "tool_input": {"query": "workbook"},
            "tool_result": {"output": "memory: verifier gives partial credit"},
        }
    )
    public = native_public_input(trajectory)
    serialized = json.dumps(public)
    for hidden in (
        "family__task_01",
        "run-uuid",
        "still absent",
        "tests=2/6",
        "test_outputs.py::",
        "partial credit",
        "objective verifier",
        "verifier_score",
    ):
        assert hidden not in serialized
    assert "python3 step_0.py" in serialized
    assert "The workbook is complete." in serialized
    assert public["gt_visible"] is False


def test_long_trace_keeps_head_and_tail_within_budget():
    outputs = [f"line {index} " + "x" * 1800 for index in range(200)]
    public = native_public_input(_trajectory(outputs=outputs))
    content = public["messages"][1]["content"]
    assert public["truncation"]["omitted_steps"] > 0
    assert "line 0 " in content and "line 199 " in content
    assert len(content) < TRACE_CHARS * 1.2


def test_native_labels_follow_each_benchmark_verifier():
    assert native_label("skillflow", _trajectory(score=1.0), None)[0] == "success"
    assert native_label("skillflow", _trajectory(score=0.0), None)[0] == "failure"
    assert native_label("skillsbench", _trajectory(score=0.6), None)[0] == "failure"
    assert native_label("past", _trajectory(score=0.7), None) is None
    assert native_label("past", _trajectory(score=0.3), None)[0] == "failure"
    metrics = {"individual": {"a_1": {"success": False, "num_tests": 4, "num_passed": 3, "difficulty": 2}}}
    outcome, score, result = native_label("appworld", {"item_id": "a_1"}, metrics)
    assert (outcome, score, result["difficulty"]) == ("failure", 75.0, 2)
    lifelong = {"offline_individual": {"db_bench:1": True}}
    assert native_label("lifelong", {"item_id": "db_bench:1"}, lifelong)[0] == "success"
    assert native_label("lifelong", {"item_id": "db_bench:2"}, lifelong) is None


def test_reading_benchmark_internals_marks_trace_contaminated():
    trajectory = _trajectory()
    assert not contaminated(trajectory)
    trajectory["trajectory"][0]["tool_input"] = {"script": "cat dataset/repo/expectations.json"}
    assert contaminated(trajectory)


def test_selection_is_balanced_per_stratum_and_one_case_per_task():
    rows = []
    for index in range(6):
        for outcome in ("success", "failure") if index < 2 else ("failure",):
            rows.append(
                {
                    "source": "skillsbench",
                    "item_id": f"task-{index}",
                    "stratum": "all",
                    "outcome": outcome,
                    "trajectory_sha256": f"{index}-{outcome}",
                }
            )
    rows.append({"source": "skillsbench", "item_id": "task-9", "stratum": "all", "outcome": "success", "trajectory_sha256": "9"})
    selected, _ = builder._select(rows)
    outcomes = [row["outcome"] for row in selected]
    assert outcomes.count("success") == outcomes.count("failure") == 3
    assert len({row["item_id"] for row in selected}) == len(selected)


def test_validator_reproduces_label_and_public_input(tmp_path, monkeypatch):
    from extraction import validate_dataset

    monkeypatch.setattr(validate_dataset, "REPO_ROOT", tmp_path)
    ref = "results/skillflow/round1/family/family__task_01.attempt1.json"
    path = tmp_path / ref
    path.parent.mkdir(parents=True)
    trajectory = _trajectory()
    path.write_text(json.dumps(trajectory), encoding="utf-8")
    digest = hash_file(path)
    row = {
        "source": "skillflow",
        "arm": "results/skillflow/round1/family",
        "item_id": trajectory["item_id"],
        "outcome": "failure",
        "native_score": 0.0,
        "verifier_result": {"normalized": 0.0},
        "trajectory_ref": ref,
        "trajectory_sha256": digest,
        "metrics_ref": ref,
        "metrics_sha256": digest,
        "legacy_judge_verdict": "success",
    }
    case, oracle = builder._case_and_oracle(row, trajectory)
    assert validate_dataset._native_task_issues(case, oracle) == []

    oracle["targets"]["judge"]["outcome"] = "success"
    assert "native_task_label_mismatch" in validate_dataset._native_task_issues(case, oracle)


def test_retrieval_only_judge_cases_do_not_enter_outcome_denominator():
    from scoring.score_trace_suite import _judge_counts

    case = {"public_input": {"visible_asset_ids": [], "visible_constraint_ids": []}, "case_family": "trace_inspection"}
    oracle = {
        "fact": {"gradeability": "strict", "verifier_kind": "exact_recorded_request_v1", "constraint_results": []},
        "targets": {"judge": {"outcome": "success"}},
        "attribution": [],
    }
    assert _judge_counts(case, oracle, {"outcome_correct": True})["outcome"] == (0, 0)
    oracle["fact"]["verifier_kind"] = "skillflow-tests"
    assert _judge_counts(case, oracle, {"outcome_correct": True})["outcome"] == (1, 1)
