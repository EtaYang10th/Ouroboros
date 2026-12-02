"""Fold ScienceWorld into the task-level Judge: binary native labels, balanced per task type.

Every non-success ScienceWorld case is kept and labeled failure (a partial simulator score counts as
failure). Each failure is paired with a success of the same task type from the existing ScienceWorld
cases, preferring items that other recorded runs most often failed to finish. Case files are copied
byte for byte, so recorded answers stay valid.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

BENCH_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = BENCH_ROOT.parents[2]  # agent-benchmark -> ouroboros-framework -> code -> project root
sys.path.insert(0, str(BENCH_ROOT))

from adapters.common import hash_file  # noqa: E402
from extraction.build_trace_suite import write  # noqa: E402

SOURCE_ROOT = Path("data/scienceworld/trace_exams_v5")
OUTPUT_ROOT = Path("data/scienceworld/task_judge_v1")
MANIFEST_ID = "scienceworld-task-judge-v1"
SELECTION_RULE = "scienceworld-task-judge-v1-hard-success-per-type"
SEED = 0
RUN_GLOBS = (
    # results/scienceworld/** before the 2026-11-19 reorganization (see results/MOVED_20261119.tsv)
    "code/ouroboros-framework/results/scienceworld/gemini-3.7-flash/table1_3rep_20261029/**/native_*.json",
    "code/ouroboros-framework/results/scienceworld/gemini-3.7-flash/single_run_post_rebuild_20261011/**/native_*.json",
    "code/ouroboros-framework/results/scienceworld/gemini-3.7-flash/pre_rebuild_202610/**/native_*.json",
    "code/ouroboros-framework/results/scienceworld/gemini-3.5-flash/early_runs/**/native_*.json",
    "code/ouroboros-framework/patch/scienceworld_patch/runs/*/results/scienceworld/native_metrics.json",
    "experience/baseline_compare/scienceworld/runs/*/results/scienceworld/native_metrics.json",
)


def _resolve(ref: str, repo_root: Path) -> Path:
    path = Path(ref)
    return (path if path.is_absolute() else repo_root / path).resolve()


def _recorded_attempts(repo_root: Path) -> tuple[dict[str, list[tuple[Path, float]]], list[dict]]:
    """Every scored ScienceWorld attempt in the repository, once per trajectory file."""
    attempts, files = {}, []
    paths = sorted({path for pattern in RUN_GLOBS for path in repo_root.glob(pattern)})
    for path in paths:
        if "/trajectories/" in path.as_posix():
            continue
        metrics = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(metrics, dict) or metrics.get("scorer") != "scienceworld-jvm":
            continue
        files.append({"metrics_ref": path.relative_to(repo_root).as_posix(), "metrics_sha256": hash_file(path)})
        for row in metrics.get("items", []):
            if row.get("status") == "scored" and row.get("trajectory_file"):
                trajectory = _resolve(row["trajectory_file"], repo_root)
                attempts[trajectory] = (row["item_id"], float(row["native_score"]))
    by_item = defaultdict(list)
    for trajectory, (item_id, score) in attempts.items():
        by_item[item_id].append((trajectory, score))
    return by_item, files


def _rows(root: Path, repo_root: Path) -> list[dict[str, Any]]:
    index = json.loads((root / SOURCE_ROOT / "source_index.json").read_text(encoding="utf-8"))
    rows = []
    for row in index["selection"]["selected_cases"]:
        oracle_path = root / SOURCE_ROOT / "oracles/judge" / f"{row['case_id']}.json"
        evidence = json.loads(oracle_path.read_text(encoding="utf-8"))["construction"]["source_evidence"]
        rows.append({
            "case_id": row["case_id"],
            "task_type": row["task_id"],
            "item_id": evidence["item_id"],
            "trajectory": _resolve(evidence["trajectory_ref"], repo_root),
            "native_score": float(row["native_score"]),
        })
    return rows


def _select(rows: list[dict[str, Any]], attempts: dict) -> tuple[list[dict], list[dict]]:
    failures = [row for row in rows if row["native_score"] != 100]
    need = Counter(row["task_type"] for row in failures)
    successes = []
    for task_type, count in sorted(need.items()):
        candidates = []
        for row in rows:
            if row["task_type"] != task_type or row["native_score"] != 100:
                continue
            others = [score for path, score in attempts.get(row["item_id"], []) if path != row["trajectory"]]
            lost = sum(score != 100 for score in others)
            candidates.append({**row, "other_runs": len(others), "other_runs_lost": lost,
                               "loss_rate": lost / len(others) if others else 0.0})
        if len(candidates) < count:
            raise ValueError(f"not enough ScienceWorld successes for {task_type}")
        candidates.sort(key=lambda row: (
            -row["loss_rate"], -row["other_runs_lost"],
            hashlib.sha256(f"{SELECTION_RULE}|{SEED}|{row['case_id']}".encode()).hexdigest(),
        ))
        successes.extend(candidates[:count])
    return failures, successes


def _oracle(source: dict[str, Any], success: bool) -> dict[str, Any]:
    oracle = copy.deepcopy(source)
    oracle["targets"]["judge"]["outcome"] = "success" if success else "failure"
    oracle["fact"]["verifier_status"] = "pass" if success else "fail"
    oracle["construction"]["rule_version"] = SELECTION_RULE
    return oracle


def build(*, root: Path = BENCH_ROOT, repo_root: Path = REPO_ROOT, dry_run: bool = False) -> dict[str, Any]:
    output = root / OUTPUT_ROOT
    if output.exists() and not dry_run:
        raise FileExistsError(f"refusing to overwrite ScienceWorld task Judge data: {output}")
    attempts, files = _recorded_attempts(repo_root)
    failures, successes = _select(_rows(root, repo_root), attempts)
    summary = {
        "failures": len(failures),
        "failures_with_partial_score": sum(row["native_score"] > 0 for row in failures),
        "successes": len(successes),
        "per_task_type": dict(sorted(Counter(row["task_type"] for row in failures).items())),
        "successes_lost_by_another_run": sum(row["other_runs_lost"] > 0 for row in successes),
    }
    if dry_run:
        return summary
    entries, oracle_hashes, selected = [], {}, []
    for row in sorted(failures + successes, key=lambda row: row["case_id"]):
        cid, success = row["case_id"], row["native_score"] == 100
        source_case = root / SOURCE_ROOT / "cases/judge" / f"{cid}.json"
        source_oracle = json.loads((root / SOURCE_ROOT / "oracles/judge" / f"{cid}.json").read_text())
        case_path = output / "cases/judge" / f"{cid}.json"
        case_path.parent.mkdir(parents=True, exist_ok=True)
        case_path.write_bytes(source_case.read_bytes())
        entries.append({"case_id": cid, "role": "judge", "case_ref": case_path.relative_to(root).as_posix(),
                        "case_sha256": hash_file(case_path)})
        oracle_hashes[cid] = write(output / "oracles/judge" / f"{cid}.json", _oracle(source_oracle, success))
        selected.append({
            "case_id": cid, "item_id": row["item_id"], "task_type": row["task_type"],
            "native_score": row["native_score"], "outcome": "success" if success else "failure",
            **({"other_runs": row["other_runs"], "other_runs_lost": row["other_runs_lost"]} if success else {}),
        })
    index_path = output / "source_index.json"
    selection = {"rule_version": SELECTION_RULE, "seed": SEED, "source_cases": SOURCE_ROOT.as_posix(),
                 "recorded_runs": files, "selected_cases": selected, **summary}
    manifest = {
        "schema_version": 1,
        "manifest_id": MANIFEST_ID,
        "split": "dev",
        "seed": SEED,
        "source_index_ref": index_path.relative_to(root).as_posix(),
        "source_index_sha256": write(index_path, {"schema_version": 1, "source": "scienceworld",
                                                  "oracle_hashes": oracle_hashes, "selection": selection}),
        "cases": entries,
        "build_versions": {"schema": 1, "indexer": SELECTION_RULE,
                           "prompts": {"judge": "scienceworld-jvm-trace-v2"}},
    }
    write(output / "manifest.json", manifest)
    return {"manifest": (OUTPUT_ROOT / "manifest.json").as_posix(), "cases": len(entries), **summary}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    print(json.dumps(build(dry_run=parser.parse_args().dry_run), indent=2))


if __name__ == "__main__":
    main()
