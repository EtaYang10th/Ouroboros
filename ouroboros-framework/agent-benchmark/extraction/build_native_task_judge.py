"""Build task-level Judge cases on the asset sources with native-verifier labels."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

BENCH_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = BENCH_ROOT.parents[2]  # agent-benchmark -> ouroboros-framework -> code -> project root
sys.path.insert(0, str(BENCH_ROOT))

from adapters.common import case_id, hash_file, hash_record, relative_ref  # noqa: E402
from extraction.build_trace_suite import write  # noqa: E402
from extraction.native_task_trace import (  # noqa: E402
    RENDER_VERSION,
    VERIFIER_KINDS,
    contaminated,
    metrics_trajectory_dir,
    native_label,
    native_public_input,
)

OUTPUT_ROOT = Path("data/native_task_judge_v1")
MANIFEST_ID = "native-task-judge-v1"
SELECTION_RULE = "native-task-judge-v1-balanced-per-stratum"
SEED = 0
RESULTS = "code/ouroboros-framework/results"
# Arm locations after the 2026-11-19 results/ reorganization (old names: results/MOVED_20261119.tsv).
APPWORLD_ARM = {
    "challenge_noassets": "appworld/gemini-3.7-flash/table1_wo_evo_rep1_paper",
    "test_noassets": "appworld/gemini-3.7-flash/table1_wo_evo_rep1_paper",
    "challenge_with": "appworld/gemini-3.7-flash/table1_w_evo_rep1_paper",
    "test_with": "appworld/gemini-3.7-flash/table1_w_evo_rep1_paper",
}
LIFELONG = f"{RESULTS}/lifelong/gemini-3.5-flash"
PAST_DIRS = (
    "past/gemini-3.7-flash/table1_w_evo_rep2_sept/trajectories",
    "past/gemini-3.7-flash/table1_wo_evo_rep1_paper/trajectories_noassets",
    "past/gemini-3.7-flash/table1_w_evo_rep1_paper/trajectories",
)
SKILLFLOW_GLOBS = (
    "gemini-3.7-flash/sept_rounds_202609/round1/*",
    "gemini-3.7-flash/sept_rounds_202609/round2/*",
    "gemini-3.7-flash/sept_rounds_202609/round3/*",
    "gemini-3.7-flash/post_rebuild_20261011/with_assets/*",
)
SKILLSBENCH = f"{RESULTS}/skillsbench/gemini-3.5-flash"
PER_CLASS_CAP = {"appworld": 60, "skillflow": 90, "skillsbench": 45, "lifelong": 50, "past": 25}
PER_ATTEMPT_VERIFIER = {"skillflow", "skillsbench"}
EXCLUDED_FAMILIES = {"skillflow": {"Sales-Pivot-Analysis"}}
EXCLUDED_DETAIL = {"skillsbench": ("load-sensitive",), "past": ("learn_write_blind_spot=1",)}


def _arms() -> list[dict[str, Any]]:
    arms = []
    for run in ("challenge_noassets", "challenge_with", "test_noassets", "test_with"):
        arms.append(
            {
                "source": "appworld",
                "dirs": [f"{RESULTS}/{APPWORLD_ARM[run]}/trajectories_{run}"],
                "metrics": f"{RESULTS}/{APPWORLD_ARM[run]}/metrics_ouroboros_{run}.json",
            }
        )
    lifelong = [
        ("trajectories_noassets_db", "noassets_scores/no_db.json"),
        ("trajectories_noassets_os", "noassets_scores/no_os.json"),
        ("trajectories_noassets_kg", "noassets_scores/no_kg.json"),
        *[(f"trajectories_kg_noassets_r{i}", f"kg_repeat_scores/noassets_r{i}.json") for i in (2, 3, 4)],
        *[(f"trajectories_kg_with_r{i}", f"kg_repeat_scores/with_r{i}.json") for i in (1, 2, 3, 4)],
    ]
    for directory, metrics in lifelong:
        arms.append(
            {
                "source": "lifelong",
                "dirs": [f"{LIFELONG}/{directory}"],
                "metrics": f"{LIFELONG}/{metrics}",
            }
        )
    for directory in PAST_DIRS:
        arms.append({"source": "past", "dirs": [f"{RESULTS}/{directory}"], "metrics": None})
    for pattern in SKILLFLOW_GLOBS:
        dirs = sorted(
            relative_ref(path, REPO_ROOT)
            for path in (REPO_ROOT / RESULTS / "skillflow").glob(pattern)
            if path.is_dir()
        )
        arms.append({"source": "skillflow", "dirs": dirs, "metrics": None})
    for directory in (
        "no_assets/baseline/trajectories",
        "with_assets/r2/trajectories",
        "trajectories_skills_post_rebuild",
    ):
        arms.append({"source": "skillsbench", "dirs": [f"{SKILLSBENCH}/{directory}"], "metrics": None})
    return arms


def _stratum(source: str, item_id: str, result: dict[str, Any]) -> str:
    if source == "appworld":
        return f"difficulty-{result.get('difficulty')}"
    if source == "lifelong":
        return item_id.split(":", 1)[0]
    if source == "past":
        return item_id[:2]
    if source == "skillflow":
        return item_id.split("__", 1)[0]
    return "all"


def _step_hash(trajectory: dict[str, Any]) -> str:
    return hash_record(trajectory.get("trajectory") or [])


def _used_trajectories(root: Path) -> tuple[set[str], set[str]]:
    """Trajectories that already back a published case are not reused."""
    file_hashes, refs = set(), set()
    for oracle_path in root.glob("data/*/trace_exams_v*/oracles/*/*.json"):
        if oracle_path.parts[-5] in {"scienceworld"}:
            continue
        oracle = json.loads(oracle_path.read_text(encoding="utf-8"))
        digest = oracle.get("construction", {}).get("input_hashes", {}).get("trajectory")
        if digest:
            file_hashes.add(digest)
    for index in root.glob("data/*/trace_exams_v*/microtask_source_index.jsonl"):
        for line in index.read_text(encoding="utf-8").splitlines():
            for episode in json.loads(line).get("episodes", []) if line.strip() else []:
                provenance = episode.get("provenance", {})
                if provenance.get("trajectory_sha256"):
                    file_hashes.add(provenance["trajectory_sha256"])
                if provenance.get("trajectory_ref"):
                    refs.add(provenance["trajectory_ref"])
    step_hashes = set()
    for ref in refs:
        path = REPO_ROOT / ref
        if path.is_file():
            step_hashes.add(_step_hash(json.loads(path.read_text(encoding="utf-8"))))
    return file_hashes, step_hashes


def _candidate_files(source: str, directory: Path) -> list[Path]:
    files = []
    for path in sorted(directory.glob("*.json")):
        if ".attempt" in path.name:
            continue
        attempt1 = path.with_name(path.stem + ".attempt1.json")
        if source in PER_ATTEMPT_VERIFIER and attempt1.is_file():
            files.append(attempt1)
        else:
            files.append(path)
    return files


def _collect(root: Path) -> tuple[list[dict[str, Any]], Counter]:
    used_files, used_steps = _used_trajectories(root)
    rows, dropped, seen_steps = [], Counter(), set()
    for arm in _arms():
        source = arm["source"]
        metrics, metrics_ref, metrics_sha = None, None, None
        if arm["metrics"]:
            metrics_path = REPO_ROOT / arm["metrics"]
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            metrics_ref, metrics_sha = arm["metrics"], hash_file(metrics_path)
            expected_dir = metrics_trajectory_dir(source, metrics)
            if expected_dir and expected_dir != Path(arm["dirs"][0]).name:
                raise ValueError(f"score file was computed on another directory: {metrics_ref}")
        for directory in arm["dirs"]:
            for path in _candidate_files(source, REPO_ROOT / directory):
                trajectory = json.loads(path.read_text(encoding="utf-8"))
                item_id = str(trajectory.get("item_id") or "")
                if not item_id:
                    dropped[f"{source}:no_item_id"] += 1
                    continue
                if ".attempt" not in path.name and int(trajectory.get("attempts") or 1) != 1:
                    dropped[f"{source}:multi_attempt"] += 1
                    continue
                if item_id.split("__", 1)[0] in EXCLUDED_FAMILIES.get(source, set()):
                    dropped[f"{source}:excluded_family"] += 1
                    continue
                detail = str((trajectory.get("verifier_score") or {}).get("detail") or "")
                if any(marker in detail for marker in EXCLUDED_DETAIL.get(source, ())):
                    dropped[f"{source}:excluded_verifier_detail"] += 1
                    continue
                label = native_label(source, trajectory, metrics)
                if label is None:
                    dropped[f"{source}:unlabeled_or_middle_band"] += 1
                    continue
                file_sha = hash_file(path)
                steps = _step_hash(trajectory)
                if file_sha in used_files or steps in used_steps:
                    dropped[f"{source}:used_by_published_case"] += 1
                    continue
                if steps in seen_steps:
                    dropped[f"{source}:duplicate_trace"] += 1
                    continue
                if contaminated(trajectory):
                    dropped[f"{source}:reads_benchmark_internals"] += 1
                    continue
                try:
                    native_public_input(trajectory)
                except ValueError:
                    dropped[f"{source}:no_actions"] += 1
                    continue
                seen_steps.add(steps)
                outcome, score, result = label
                trajectory_ref = relative_ref(path, REPO_ROOT)
                rows.append(
                    {
                        "source": source,
                        "arm": directory,
                        "item_id": item_id,
                        "stratum": _stratum(source, item_id, result),
                        "outcome": outcome,
                        "native_score": score,
                        "verifier_result": result,
                        "trajectory_ref": trajectory_ref,
                        "trajectory_sha256": file_sha,
                        "metrics_ref": metrics_ref or trajectory_ref,
                        "metrics_sha256": metrics_sha or file_sha,
                        "legacy_judge_verdict": trajectory.get("outcome"),
                    }
                )
    return rows, dropped


def _order(*parts: str) -> str:
    return hash_record([SELECTION_RULE, SEED, *parts])


def _quota(counts: dict[str, int], total: int) -> dict[str, int]:
    pool = sum(counts.values())
    if total >= pool:
        return dict(counts)
    quotas = {key: total * count // pool for key, count in counts.items()}
    ordered = sorted(counts, key=lambda key: (-(total * counts[key] % pool), key))
    for key in ordered[: total - sum(quotas.values())]:
        quotas[key] += 1
    return quotas


def _select(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """One case per task; each stratum contributes equal success and failure tasks."""
    selected, report = [], {}
    for source in sorted({row["source"] for row in rows}):
        by_task: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
        strata: dict[str, str] = {}
        for row in rows:
            if row["source"] == source:
                by_task[row["item_id"]][row["outcome"]].append(row)
                strata[row["item_id"]] = row["stratum"]
        tasks: dict[str, dict[str, list[str]]] = defaultdict(lambda: {"success": [], "failure": []})
        mixed: dict[str, list[str]] = defaultdict(list)
        for task, outcomes in by_task.items():
            if len(outcomes) == 2:
                mixed[strata[task]].append(task)
            else:
                tasks[strata[task]][next(iter(outcomes))].append(task)
        for stratum, items in mixed.items():
            for task in sorted(items, key=lambda task: _order(source, "mixed", task)):
                pools = tasks[stratum]
                pools["failure" if len(pools["failure"]) <= len(pools["success"]) else "success"].append(task)
        balanced = {stratum: min(len(pools["success"]), len(pools["failure"])) for stratum, pools in tasks.items()}
        balanced = {stratum: count for stratum, count in balanced.items() if count}
        quotas = _quota(balanced, PER_CLASS_CAP[source])
        for stratum, quota in sorted(quotas.items()):
            for outcome in ("success", "failure"):
                chosen = sorted(tasks[stratum][outcome], key=lambda task: _order(source, outcome, task))
                for task in chosen[:quota]:
                    candidates = sorted(
                        by_task[task][outcome],
                        key=lambda row: _order(source, task, row["trajectory_sha256"]),
                    )
                    selected.append(candidates[0])
        report[source] = {
            "pool_trajectories": Counter(row["outcome"] for row in rows if row["source"] == source),
            "pool_tasks": {
                outcome: sum(len(pools[outcome]) for pools in tasks.values())
                for outcome in ("success", "failure")
            },
            "stratum_quotas_per_class": dict(sorted(quotas.items())),
            "selected_per_class": sum(quotas.values()),
        }
    return selected, report


def _case_and_oracle(row: dict[str, Any], trajectory: dict[str, Any]) -> tuple[dict, dict]:
    episode_id = "ep:" + hash_record([row["source"], "native_task", row["trajectory_sha256"]])
    cid = case_id(episode_id, "judge", "task_grade", RENDER_VERSION)
    public = native_public_input(trajectory)
    case = {
        "schema_version": 1,
        "case_id": cid,
        "episode_id": episode_id,
        "role": "judge",
        "split": "dev",
        "case_family": "task_grade",
        "prompt_version": RENDER_VERSION,
        "public_input": public,
        "input_sha256": hash_record(public),
    }
    success = row["outcome"] == "success"
    oracle = {
        "schema_version": 1,
        "case_id": cid,
        "episode_id": episode_id,
        "role": "judge",
        "fact": {
            "gradeability": "strict",
            "verifier_kind": VERIFIER_KINDS[row["source"]],
            "verifier_status": "pass" if success else "fail",
            "verifier_result": {
                **row["verifier_result"],
                "native_score": row["native_score"],
                "native_score_max": 100,
                "success": success,
            },
            "constraint_results": [],
            "evidence_refs": [],
            "exclusion_reasons": [],
        },
        "attribution": [],
        "interventions": [],
        "targets": {
            "judge": {
                "outcome": row["outcome"],
                "diagnosis_gradeable": False,
                "relevant_asset_ids": [],
                "evidence_spans": [],
            }
        },
        "construction": {
            "rule_version": SELECTION_RULE,
            "seed": SEED,
            "sampling_pool_id": row["arm"],
            "input_hashes": {
                "trajectory": row["trajectory_sha256"],
                "native_metrics": row["metrics_sha256"],
                "public_input": case["input_sha256"],
            },
            "source": row["source"],
            "source_evidence": {
                "item_id": row["item_id"],
                "trajectory_ref": row["trajectory_ref"],
                "trajectory_sha256": row["trajectory_sha256"],
                "metrics_ref": row["metrics_ref"],
                "metrics_sha256": row["metrics_sha256"],
                "native_score": row["native_score"],
            },
            "legacy_judge_verdict": row["legacy_judge_verdict"],
        },
    }
    return case, oracle


def build(*, root: Path = BENCH_ROOT, dry_run: bool = False) -> dict[str, Any]:
    output = root / OUTPUT_ROOT
    if output.exists() and not dry_run:
        raise FileExistsError(f"refusing to overwrite native task Judge data: {output}")
    rows, dropped = _collect(root)
    selected, report = _select(rows)
    summary = {
        "selected": dict(Counter((row["source"], row["outcome"]) for row in selected).most_common()),
        "dropped": dict(sorted(dropped.items())),
        "by_source": report,
        "legacy_judge_verdict_on_failures": dict(
            Counter(
                (row["source"], row["legacy_judge_verdict"])
                for row in selected
                if row["outcome"] == "failure"
            )
        ),
    }
    summary["selected"] = {f"{source}:{outcome}": n for (source, outcome), n in summary["selected"].items()}
    summary["legacy_judge_verdict_on_failures"] = {
        f"{source}:{verdict}": n for (source, verdict), n in summary["legacy_judge_verdict_on_failures"].items()
    }
    if dry_run:
        return summary
    entries, oracle_hashes, inputs, selected_map = [], {}, set(), []
    for row in sorted(selected, key=lambda row: (row["source"], row["item_id"])):
        trajectory = json.loads((REPO_ROOT / row["trajectory_ref"]).read_text(encoding="utf-8"))
        case, oracle = _case_and_oracle(row, trajectory)
        if case["input_sha256"] in inputs or case["case_id"] in oracle_hashes:
            raise ValueError("duplicate native task Judge case")
        inputs.add(case["input_sha256"])
        case_path = output / "cases/judge" / f"{case['case_id']}.json"
        oracle_path = output / "oracles/judge" / f"{case['case_id']}.json"
        entries.append(
            {
                "case_id": case["case_id"],
                "role": "judge",
                "case_ref": case_path.relative_to(root).as_posix(),
                "case_sha256": write(case_path, case),
            }
        )
        oracle_hashes[case["case_id"]] = write(oracle_path, oracle)
        selected_map.append(
            {
                "case_id": case["case_id"],
                "source": row["source"],
                "item_id": row["item_id"],
                "stratum": row["stratum"],
                "outcome": row["outcome"],
                "trajectory_ref": row["trajectory_ref"],
            }
        )
    case_ids = sorted(oracle_hashes)
    private_index = {
        "schema_version": 1,
        "source": "native_task_judge",
        "oracle_hashes": oracle_hashes,
        "selection": {
            "rule_version": SELECTION_RULE,
            "seed": SEED,
            "per_class_cap": PER_CLASS_CAP,
            "case_ids_sha256": hashlib.sha256(("\n".join(case_ids) + "\n").encode()).hexdigest(),
            "selected_cases": selected_map,
            **summary,
        },
    }
    index_path = output / "source_index.json"
    manifest = {
        "schema_version": 1,
        "manifest_id": MANIFEST_ID,
        "split": "dev",
        "seed": SEED,
        "source_index_ref": index_path.relative_to(root).as_posix(),
        "source_index_sha256": write(index_path, private_index),
        "cases": entries,
        "build_versions": {"schema": 1, "indexer": SELECTION_RULE, "prompts": {"judge": RENDER_VERSION}},
    }
    write(output / "manifest.json", manifest)
    return {"manifest": (OUTPUT_ROOT / "manifest.json").as_posix(), "cases": len(entries), **summary}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    print(json.dumps(build(dry_run=args.dry_run), indent=2, default=dict))


if __name__ == "__main__":
    main()
