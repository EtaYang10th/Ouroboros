"""Build deterministic, read-only indexes of the benchmark sources."""

from __future__ import annotations

import argparse
import glob
import hashlib
import importlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

BENCH_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = BENCH_ROOT.parents[2]  # agent-benchmark -> ouroboros-framework -> code -> project root
CONFIG_PATH = BENCH_ROOT / "source_config.json"
if str(BENCH_ROOT) not in sys.path:
    sys.path.insert(0, str(BENCH_ROOT))

from adapters.common import (  # noqa: E402
    SCHEMA_VERSION,
    SOURCES,
    TaskRef,
    hash_file,
    hash_record,
    relative_ref,
)

_ATTEMPT_RE = re.compile(r"\.attempt(\d+)$")
_VERIFIERS = {
    "lifelong": "lifelong_acceptance",
    "skillsbench": "skillsbench_tests",
    "appworld": "appworld_db_state",
    "past": "past_service_audit",
    "skillflow": "skillflow_tests",
}


def _base(record_type: str, source: str, reasons: list[str] | tuple[str, ...]) -> dict:
    reasons = sorted(set(reasons))
    return {
        "schema_version": SCHEMA_VERSION,
        "record_type": record_type,
        "source": source,
        "status": "missing" if reasons else "available",
        "missing_reasons": reasons,
    }


def _task_record(
    source: str, task: TaskRef, trajectory_count: int, eligible_trajectory_count: int
) -> dict:
    reasons = list(task.missing_reasons)
    if trajectory_count == 0:
        reasons.append("trajectory_missing")
    elif eligible_trajectory_count == 0:
        reasons.append("eligible_trajectory_missing")
    return {
        **_base("task", source, reasons),
        "task_id": task.task_id,
        "family_id": task.family_id,
        "task_ref": task.task_path,
        "task_sha256": task.task_sha256,
        "locator": task.locator,
        "environment_refs": sorted(set(task.environment_refs)),
        "verifier_kind": task.verifier_kind,
        "trajectory_count": trajectory_count,
        "eligible_trajectory_count": eligible_trajectory_count,
    }


def _trajectory_roots(repo_root: Path, patterns: list[str]) -> list[Path]:
    roots: dict[str, Path] = {}
    for pattern in patterns:
        for name in glob.glob(str(repo_root / pattern)):
            path = Path(name)
            if path.is_dir():
                roots[relative_ref(path, repo_root)] = path
    return [roots[key] for key in sorted(roots)]


def _read_trajectory(
    path: Path, root: Path, repo_root: Path, task_ids: set[str],
    ambiguous_task_ids: set[str], source: str, source_config: dict,
) -> dict:
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    reasons: list[str] = []
    try:
        payload = json.loads(raw)
        if not isinstance(payload, dict):
            raise ValueError("trajectory is not an object")
    except (ValueError, UnicodeDecodeError):
        payload = {}
        reasons.append("trajectory_invalid_json")
    match = _ATTEMPT_RE.search(path.stem)
    attempt = int(match.group(1)) if match else 0
    filename_id = path.stem[: match.start()] if match else path.stem
    task_id = str(payload.get("item_id") or filename_id)
    if not payload.get("item_id"):
        reasons.append("trajectory_missing_item_id")
    if task_id not in task_ids:
        reasons.append("task_not_in_source_catalog")
    if task_id in ambiguous_task_ids:
        reasons.append("task_catalog_ambiguous")
    meta = payload.get("run_meta")
    if not isinstance(meta, dict):
        meta = {}
        reasons.append("run_meta_missing")
    meta_keys = ("dataset", "traj_dirname", "run_id", "frozen", "verifier_id")
    run_meta = {key: meta.get(key) for key in meta_keys}
    return {
        **_base("trajectory", "", reasons),
        "task_id": task_id,
        "trajectory_ref": relative_ref(path, repo_root),
        "trajectory_sha256": digest,
        "arm": relative_ref(root, repo_root),
        "attempt": attempt,
        "run_meta": run_meta,
        "task_exists": task_id in task_ids,
    }


def _asset_files(root: Path) -> list[Path]:
    # Environment mirrors, rootfs caches, and Qdrant snapshots are not asset pools.
    files = [p for p in root.iterdir() if p.is_file()]
    for folder in ("skills", "tools"):
        asset_dir = root / folder
        if asset_dir.is_dir():
            files.extend(path for path in asset_dir.rglob("*") if path.is_file())
    return sorted(files, key=lambda path: path.relative_to(root).as_posix())


def _snapshot_record(source: str, repo_root: Path, name: str) -> dict:
    root = repo_root / name
    reasons = [] if root.is_dir() else ["asset_snapshot_missing"]
    files = _asset_files(root) if root.is_dir() else []
    digest = hash_record(
        [(path.relative_to(root).as_posix(), hash_file(path)) for path in files]
    ) if root.is_dir() else None
    return {
        **_base("asset_snapshot", source, reasons),
        "snapshot_ref": relative_ref(root, repo_root) if root.is_dir() else name,
        "snapshot_sha256": digest,
        "arm": root.name,
        "file_count": len(files),
    }


def index_source(
    source: str, config: dict, repo_root: Path, config_ref: str | None = None
) -> tuple[dict, list[dict]]:
    task_root = repo_root / config["task_root"]
    reasons = [] if task_root.exists() else ["task_root_missing"]
    tasks: list[TaskRef] = []
    if not reasons:
        adapter = importlib.import_module(f"adapters.{source}")
        tasks = adapter.discover_tasks(repo_root, task_root)
        if not tasks:
            reasons.append("no_tasks_discovered")
    task_ids = {task.task_id for task in tasks}
    ambiguous_task_ids = {
        task.task_id for task in tasks if "csv_item_id_duplicate" in task.missing_reasons
    }

    trajectory_rows: list[dict] = []
    roots = _trajectory_roots(repo_root, config["trajectory_roots"])
    if not roots:
        reasons.append("trajectory_roots_missing")
    for root in roots:
        for path in sorted(root.glob("*.json")):
            if path.is_file():
                row = _read_trajectory(
                    path, root, repo_root, task_ids, ambiguous_task_ids, source, config
                )
                row["source"] = source
                trajectory_rows.append(row)
    counts = Counter(row["task_id"] for row in trajectory_rows)
    eligible_counts = Counter(
        row["task_id"] for row in trajectory_rows if row["status"] == "available"
    )
    task_rows = [
        _task_record(source, task, counts[task.task_id], eligible_counts[task.task_id])
        for task in tasks
    ]

    snapshots = [_snapshot_record(source, repo_root, name) for name in config["asset_roots"]]
    if not any(row["status"] == "available" for row in snapshots):
        reasons.append("asset_snapshots_missing")
    issue_rows: list[dict] = []  # no current source reports catalog issues
    source_rows = task_rows + trajectory_rows + snapshots + issue_rows
    missing_count = sum(row["status"] != "available" for row in source_rows)
    source_rows.sort(key=lambda row: (
        row["record_type"], row.get("task_id") or "", row.get("arm") or "",
        row.get("attempt", 0), row.get("row_number", 0),
        row.get("trajectory_ref") or row.get("snapshot_ref") or "",
    ))
    source_version = hash_record({"config": config, "rows": source_rows})
    for row in source_rows:
        row["source_version"] = source_version
    summary = {
        **_base("source_summary", source, reasons),
        "source_version": source_version,
        "config_ref": config_ref,
        "task_count": len(task_rows),
        "trajectory_count": len(trajectory_rows),
        "eligible_trajectory_count": sum(row["status"] == "available" for row in trajectory_rows),
        "asset_snapshot_count": sum(row["status"] == "available" for row in snapshots),
        "missing_count": missing_count,
        "catalog_issue_count": len(issue_rows),
        "verifier_kind": _VERIFIERS[source],
    }
    return summary, source_rows


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = "".join(
        json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
        for row in rows
    )
    path.write_text(payload, encoding="utf-8")


def build_indexes(
    repo_root: Path, output_root: Path, config_path: Path = CONFIG_PATH
) -> list[dict]:
    config_data = json.loads(config_path.read_text(encoding="utf-8"))
    if config_data.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("unsupported source config schema_version")
    if set(config_data.get("sources", {})) != set(SOURCES):
        raise ValueError("source config must declare exactly the registered benchmark sources (adapters.common.SOURCES)")
    summaries: list[dict] = []
    shared: list[dict] = []
    config_ref = (
        relative_ref(config_path, repo_root)
        if config_path.resolve().is_relative_to(repo_root.resolve())
        else None
    )
    for source in SOURCES:
        summary, rows = index_source(
            source, config_data["sources"][source], repo_root, config_ref
        )
        summaries.append(summary)
        shared.extend([summary, *rows])
    _write_jsonl(output_root / "source_index.jsonl", shared)
    return summaries


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    parser.add_argument("--output-root", type=Path, default=BENCH_ROOT / "data")
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    args = parser.parse_args()
    for row in build_indexes(args.repo_root.resolve(), args.output_root.resolve(), args.config):
        print(json.dumps(row, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
