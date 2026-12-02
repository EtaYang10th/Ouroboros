from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from patch.skills_patch.verify_skills import reconcile_missing_workspace


def _result():
    return {
        "item_id": "demo",
        "reward": None,
        "skip": "no-workspace:run=r1",
    }


def _record(**updates):
    record = {
        "item_id": "demo",
        "context": {"item_id": "demo", "run_id": "r1", "skill_mode": "with-skill"},
        "delivery_check": {"environment_verified": True, "environment_missing": False},
        "verifier_score": {
            "status": "scored",
            "score": 0.82,
            "max_score": 1.0,
            "normalized": 0.82,
            "verifier_id": "skillsbench",
            "detail": "test.sh-exit=0 no-ctrf",
            "recorded_failed_checks": [],
        },
    }
    record.update(updates)
    return record


def test_reuses_only_consistent_score_for_the_matching_run(tmp_path):
    traj_dir = tmp_path / "trajectories"
    traj_dir.mkdir()
    (traj_dir / "demo.json").write_text(json.dumps(_record()))

    result = reconcile_missing_workspace(
        _result(), traj_dir, "demo", "r1", tmp_path / "demo"
    )

    assert result["reward"] == 0.82
    assert result["skip"] is None
    assert result["workspace_status"] == "lost"
    assert result["score_source"] == "trajectory_verifier_score"
    assert "workspace lost" in result["note"]


def test_does_not_reuse_score_from_another_run(tmp_path):
    traj_dir = tmp_path / "trajectories"
    traj_dir.mkdir()
    record = _record(context={"item_id": "demo", "run_id": "other", "skill_mode": "with-skill"})
    (traj_dir / "demo.json").write_text(json.dumps(record))

    result = reconcile_missing_workspace(
        _result(), traj_dir, "demo", "r1", tmp_path / "demo"
    )

    assert result["reward"] is None
    assert result["workspace_status"] == "lost"
    assert result["skip"] == "artifact-lost:trajectory-identity-mismatch"


def test_reports_lost_verifier_error_separately_from_unbuilt_environment(tmp_path):
    traj_dir = tmp_path / "trajectories"
    traj_dir.mkdir()
    record = _record(verifier_score={"status": "error", "reason": "timeout"})
    (traj_dir / "demo.json").write_text(json.dumps(record))
    lost = reconcile_missing_workspace(
        _result(), traj_dir, "demo", "r1", tmp_path / "demo"
    )
    assert lost["workspace_status"] == "lost"
    assert lost["skip"] == "artifact-lost:recorded-verifier-error"

    record = _record(
        delivery_check={"environment_verified": False, "environment_missing": True},
        verifier_score={"status": "unjudgeable", "reason": "container-never-built"},
    )
    (traj_dir / "demo.json").write_text(__import__("json").dumps(record))
    unbuilt = reconcile_missing_workspace(
        _result(), traj_dir, "demo", "r1", tmp_path / "demo"
    )
    assert unbuilt["workspace_status"] == "never_built"
    assert unbuilt["skip"] == "unbuilt-environment:container-never-built"


def test_ignores_malformed_normalized_score(tmp_path):
    traj_dir = tmp_path / "trajectories"
    traj_dir.mkdir()
    record = _record(verifier_score={
        "status": "scored", "score": 0.5, "max_score": 1.0,
        "normalized": 0.8, "verifier_id": "skillsbench",
    })
    (traj_dir / "demo.json").write_text(json.dumps(record))

    result = reconcile_missing_workspace(
        _result(), traj_dir, "demo", "r1", tmp_path / "demo"
    )

    assert result["reward"] is None
    assert result["workspace_status"] == "lost"
    assert result["skip"] == "artifact-lost:recorded-verifier-scored"
