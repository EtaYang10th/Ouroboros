"""Summarize saved ScienceWorld trajectories using native simulator scores."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any


def native_result(trajectory: dict[str, Any]) -> dict[str, Any]:
    """Read the final native observation, never the Judge's prose outcome."""
    item_id = str(trajectory.get("item_id") or (trajectory.get("context") or {}).get("item_id") or trajectory.get("task_id") or "")
    verified = trajectory.get("verifier_score") or {}
    if verified.get("verifier_id") == "scienceworld-jvm":
        if verified.get("status") == "error":
            return {"item_id": item_id, "status": "error", "native_score": None, "success": False, "reason": verified.get("reason") or "native-verifier-error"}
        if verified.get("status") == "scored" and verified.get("max_score") == 100.0:
            try:
                score = float(verified["score"])
            except (ValueError, TypeError, KeyError):
                score = math.nan
            if math.isfinite(score) and -100 <= score <= 100:
                try:
                    diagnostics = json.loads(verified.get("detail") or "{}")
                except (ValueError, TypeError):
                    diagnostics = {}
                if not isinstance(diagnostics, dict):
                    diagnostics = {}
                return {
                    "item_id": item_id, "status": "scored", "native_score": score,
                    "success": score == 100.0, "source": "native-verifier",
                    "native_done": diagnostics.get("native_done"),
                    "terminal": diagnostics.get("terminal"),
                    "stop_reason": diagnostics.get("stop_reason") or "agent_stopped",
                }
    final = None
    error = ""
    for step in trajectory.get("trajectory") or []:
        result = step.get("tool_result") or {}
        if (step.get("tool_name") or result.get("tool_name")) != "scienceworld_action":
            continue
        if not result.get("success", True):
            output = str(result.get("output") or "")
            if output.startswith("Simulator error:"):
                error = str(result.get("error") or output)
            continue
        output = result.get("output")
        if not isinstance(output, str):
            continue
        try:
            observation = json.loads(output)
        except (ValueError, TypeError):
            continue
        if isinstance(observation, dict) and observation.get("backend") == "scienceworld-jvm":
            final = observation
            error = ""
    if error:
        return {"item_id": item_id, "status": "error", "native_score": None, "success": False, "reason": error}
    if final is not None:
        try:
            score = float(final["native_score"])
        except (ValueError, TypeError, KeyError):
            score = math.nan
        if not math.isfinite(score) or not -100 <= score <= 100:
            return {"item_id": item_id, "status": "error", "native_score": None, "success": False, "reason": "invalid-native-score"}
        return {
            "item_id": item_id,
            "status": "scored",
            "native_score": score,
            "success": score == 100.0,
            "native_done": bool(final.get("native_done")),
            "terminal": bool(final.get("terminal")),
            "stop_reason": str(final.get("stop_reason") or "agent_stopped"),
        }
    return {"item_id": item_id, "status": "missing", "native_score": None, "success": False, "reason": "no-native-observation"}


def collect_native_metrics(
    trajectory_dir: Path | str, expected_items: list[str] | None = None,
    *, started_at: float | None = None, run_id: str | None = None,
) -> dict[str, Any]:
    """Score final task files; attempt files remain part of the cost accounting."""
    trajectory_dir = Path(trajectory_dir)
    expected = list(dict.fromkeys(str(item) for item in expected_items)) if expected_items is not None else None
    expected_set = set(expected) if expected is not None else None
    rows = []
    cost = 0
    for path in sorted(trajectory_dir.rglob("*.json")):
        if ".attempt" in path.stem:
            continue
        try:
            if started_at is not None and path.stat().st_mtime < started_at:
                continue
            trajectory = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(trajectory, dict) or not (trajectory.get("task_id") or trajectory.get("item_id")):
                continue
            if run_id is not None and str((trajectory.get("context") or {}).get("run_id") or "") != run_id:
                continue
            row = native_result(trajectory)
            if expected_set is not None and row["item_id"] not in expected_set:
                continue
            row["trajectory_file"] = str(path)
            rows.append(row)
            cost += int(trajectory.get("all_attempt_accounted_tokens") or trajectory.get("accounted_tokens") or trajectory.get("token_usage") or 0)
        except (OSError, ValueError, TypeError) as exc:
            item_id = path.relative_to(trajectory_dir).with_suffix("").as_posix()
            if expected_set is None or item_id in expected_set:
                rows.append({"item_id": item_id, "status": "error", "native_score": None, "success": False, "reason": f"unreadable-trajectory:{type(exc).__name__}"})
    if expected is not None:
        found = {row["item_id"]: row for row in rows}
        rows = [found.get(item_id) or {
            "item_id": item_id, "status": "missing", "native_score": None,
            "success": False, "reason": "stale-or-missing-trajectory" if started_at is not None or run_id is not None else "missing-trajectory",
        } for item_id in expected]
    counts = Counter(row["status"] for row in rows)
    scores = [row["native_score"] for row in rows if row["status"] == "scored"]
    successes = sum(row["success"] for row in rows)
    return {
        "benchmark": "scienceworld",
        "scorer": "scienceworld-jvm",
        "native_score_max": 100.0,
        "total": len(rows),
        "scored": counts["scored"],
        "errors": counts["error"],
        "missing": counts["missing"],
        "successes": successes,
        "success_rate": successes / len(rows) if rows else None,
        "mean_native_score": sum(scores) / len(scores) if scores else None,
        "all_attempt_accounted_tokens": cost,
        "items": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trajectory_dir", type=Path)
    parser.add_argument("--output", type=Path)
    arguments = parser.parse_args()
    payload = json.dumps(collect_native_metrics(arguments.trajectory_dir), indent=2)
    if arguments.output:
        arguments.output.parent.mkdir(parents=True, exist_ok=True)
        arguments.output.write_text(payload + "\n", encoding="utf-8")
    else:
        print(payload)
