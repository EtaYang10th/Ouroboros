"""Freeze Judge-only cases from scored, local ScienceWorld Ouroboros traces."""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any

BENCH_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = BENCH_ROOT.parents[2]  # agent-benchmark -> ouroboros-framework -> code -> project root
sys.path.insert(0, str(BENCH_ROOT))

from adapters.common import case_id, hash_file, hash_record  # noqa: E402

from extraction.build_trace_suite import write  # noqa: E402
from extraction.scienceworld_trace import (  # noqa: E402
    native_score_outcome,
    scienceworld_public_input,
)

VERSION = "scienceworld-jvm-trace-v1"
DATA_ROOT = Path("data/scienceworld/source_pool")
METRIC_FILES = (
    Path("code/ouroboros-framework/results/scienceworld/gemini-3.7-flash/pre_rebuild_202610/evolution_train1000/results/scienceworld/native_metrics.json"),
    Path("code/ouroboros-framework/results/scienceworld/gemini-3.7-flash/pre_rebuild_202610/test_eval100/no_assets/results/scienceworld/native_metrics_pilot100.json"),
    Path("code/ouroboros-framework/results/scienceworld/gemini-3.7-flash/pre_rebuild_202610/test_eval100/no_assets/results/scienceworld/native_metrics_additional400.json"),
    Path("code/ouroboros-framework/patch/scienceworld_patch/runs/baseline/results/scienceworld/native_metrics.json"),
)


def _repo_path(repo_root: Path, reference: str) -> Path:
    path = (repo_root / reference).resolve()
    if not path.is_relative_to(repo_root.resolve()):
        raise ValueError(f"ScienceWorld evidence path escapes repository: {reference}")
    return path


def _score(row: dict[str, Any]) -> float:
    if row.get("status") != "scored" or row.get("native_score") is None:
        raise ValueError("ScienceWorld entry has no native score")
    score = float(row["native_score"])
    if not math.isfinite(score) or not -100 <= score <= 100:
        raise ValueError("ScienceWorld entry has an invalid native score")
    return score


def _load_records(repo_root: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    chosen: dict[str, dict[str, Any]] = {}
    source_stats = []
    for metrics_ref in METRIC_FILES:
        metrics_path = _repo_path(repo_root, metrics_ref.as_posix())
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        if metrics.get("scorer") != "scienceworld-jvm":
            raise ValueError(f"unexpected ScienceWorld scorer: {metrics_ref}")
        metrics_sha256 = hash_file(metrics_path)
        rows = metrics.get("items")
        if not isinstance(rows, list):
            raise ValueError(f"invalid native metrics file: {metrics_ref}")
        source_stats.append(
            {
                "metrics_ref": metrics_ref.as_posix(),
                "metrics_sha256": metrics_sha256,
                "metrics_rows": len(rows),
            }
        )
        for row in rows:
            score = _score(row)
            item_id = str(row.get("item_id") or "")
            trajectory_ref = str(row.get("trajectory_file") or "")
            if not item_id or not trajectory_ref:
                raise ValueError(f"incomplete ScienceWorld native metrics row: {metrics_ref}")
            trajectory_path = _repo_path(repo_root, trajectory_ref)
            trajectory = json.loads(trajectory_path.read_text(encoding="utf-8"))
            if str(trajectory.get("item_id") or "") != item_id:
                raise ValueError(f"trajectory item mismatch in {metrics_ref}")
            verified = trajectory.get("verifier_score") or {}
            if (
                verified.get("verifier_id") != "scienceworld-jvm"
                or verified.get("status") != "scored"
                or float(verified.get("score")) != score
            ):
                raise ValueError(f"native score does not match trajectory: {metrics_ref}")
            record = {
                "item_id": item_id,
                "native_score": score,
                "trajectory_ref": trajectory_path.relative_to(repo_root.resolve()).as_posix(),
                "trajectory_sha256": hash_file(trajectory_path),
                "metrics_ref": metrics_ref.as_posix(),
                "metrics_sha256": metrics_sha256,
                "source_group": metrics_path.parents[2]
                .relative_to(repo_root.resolve())
                .as_posix(),
            }
            previous = chosen.get(item_id)
            if previous is None:
                chosen[item_id] = record
            elif previous["native_score"] != score:
                # Repeated task runs are one task; the first selected scored run is canonical.
                continue

    records = [chosen[item_id] for item_id in sorted(chosen)]
    source_index = {
        "schema_version": 1,
        "source": "scienceworld",
        "source_metrics": source_stats,
    }
    return records, source_index


def _case_and_oracle(record: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    item_id = record["item_id"]
    episode_id = "ep:" + hash_record(["scienceworld", item_id])
    cid = case_id(episode_id, "judge", "task_grade", VERSION)
    public = scienceworld_public_input(record["trajectory"])
    case = {
        "schema_version": 1,
        "case_id": cid,
        "episode_id": episode_id,
        "role": "judge",
        "split": "dev",
        "case_family": "task_grade",
        "prompt_version": VERSION,
        "public_input": public,
        "input_sha256": hash_record(public),
    }
    score = record["native_score"]
    outcome = native_score_outcome(score)
    oracle = {
        "schema_version": 1,
        "case_id": cid,
        "episode_id": episode_id,
        "role": "judge",
        "fact": {
            "gradeability": "strict",
            "verifier_kind": "scienceworld-jvm",
            "verifier_status": "pass",
            "verifier_result": {
                "native_score": score,
                "native_score_max": 100,
                "success": score == 100,
            },
            "constraint_results": [],
            "evidence_refs": [],
            "exclusion_reasons": [],
        },
        "attribution": [],
        "interventions": [],
        "targets": {
            "judge": {
                "outcome": outcome,
                "diagnosis_gradeable": False,
                "relevant_asset_ids": [],
                "evidence_spans": [],
            }
        },
        "construction": {
            "rule_version": VERSION,
            "seed": 0,
            "sampling_pool_id": record["source_group"],
            "input_hashes": {
                "native_metrics": record["metrics_sha256"],
                "trajectory": record["trajectory_sha256"],
            },
            "source": "scienceworld",
            "source_evidence": {
                "item_id": item_id,
                "trajectory_ref": record["trajectory_ref"],
                "trajectory_sha256": record["trajectory_sha256"],
                "metrics_ref": record["metrics_ref"],
                "metrics_sha256": record["metrics_sha256"],
                "native_score": score,
            },
        },
    }
    return case, oracle


def build_scienceworld_exams(
    *, root: Path = BENCH_ROOT, repo_root: Path = REPO_ROOT
) -> dict[str, Any]:
    data_root = root / DATA_ROOT
    if data_root.exists():
        raise FileExistsError(f"refusing to overwrite ScienceWorld V4 data: {data_root}")
    records, source_index = _load_records(repo_root.resolve())
    if not records:
        raise ValueError("no scored ScienceWorld traces found")

    entries, oracle_hashes = [], {}
    public_hashes: dict[str, str] = {}
    duplicate_exclusions = []
    outcomes: Counter[str] = Counter()
    for record in records:
        build_record = {
            **record,
            "trajectory": json.loads(
                _repo_path(repo_root.resolve(), record["trajectory_ref"]).read_text(
                    encoding="utf-8"
                )
            ),
        }
        case, oracle = _case_and_oracle(build_record)
        previous_outcome = public_hashes.get(case["input_sha256"])
        outcome = oracle["targets"]["judge"]["outcome"]
        if previous_outcome is not None:
            if previous_outcome != outcome:
                raise ValueError("identical ScienceWorld public inputs have conflicting labels")
            duplicate_exclusions.append(case["input_sha256"])
            continue
        public_hashes[case["input_sha256"]] = outcome
        cid = case["case_id"]
        case_path = data_root / "cases/judge" / f"{cid}.json"
        oracle_path = data_root / "oracles/judge" / f"{cid}.json"
        case_hash = write(case_path, case)
        oracle_hashes[cid] = write(oracle_path, oracle)
        entries.append(
            {
                "case_id": cid,
                "role": "judge",
                "case_ref": case_path.relative_to(root).as_posix(),
                "case_sha256": case_hash,
            }
        )
        outcomes[outcome] += 1

    source_index["oracle_hashes"] = oracle_hashes
    source_index["duplicate_public_input_exclusions"] = duplicate_exclusions
    source_index_path = root / DATA_ROOT / "source_index.json"
    source_index_hash = write(source_index_path, source_index)
    source_manifest = {
        "schema_version": 1,
        "manifest_id": "scienceworld-trace-exams-v4",
        "split": "dev",
        "seed": 0,
        "source_index_ref": source_index_path.relative_to(root).as_posix(),
        "source_index_sha256": source_index_hash,
        "cases": entries,
        "build_versions": {
            "schema": 1,
            "indexer": VERSION,
            "prompts": {"judge": VERSION},
        },
    }
    source_manifest_path = root / DATA_ROOT / "manifest.json"
    write(source_manifest_path, source_manifest)
    return {
        "manifest": source_manifest_path.relative_to(root).as_posix(),
        "cases": len(entries),
        "eligible_scored_tasks": len(records),
        "unique_public_cases": len(entries),
        "excluded_duplicate_public_inputs": len(duplicate_exclusions),
        "outcomes": dict(sorted(outcomes.items())),
        "source_metrics": source_index["source_metrics"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    args = parser.parse_args()
    print(json.dumps(build_scienceworld_exams(), ensure_ascii=False, sort_keys=True))
