"""Discover AppWorld task specs and split membership, leaving ground truth closed."""

from __future__ import annotations

from pathlib import Path

from .common import TaskRef, make_task, relative_ref

SPLITS = ("train", "dev", "test_normal", "test_challenge")


def discover_tasks(repo_root: Path, task_root: Path) -> list[TaskRef]:
    tasks_dir = task_root / "data" / "tasks"
    datasets_dir = task_root / "data" / "datasets"
    split_by_id: dict[str, list[str]] = {}
    split_files: dict[str, Path] = {}
    for split in SPLITS:
        path = datasets_dir / f"{split}.txt"
        if not path.is_file():
            continue
        split_files[split] = path
        for line in path.read_text(encoding="utf-8").splitlines():
            task_id = line.strip()
            if task_id and not task_id.startswith("#"):
                split_by_id.setdefault(task_id, []).append(split)

    ids = set(split_by_id)
    if tasks_dir.is_dir():
        ids.update(
            path.name
            for path in tasks_dir.iterdir()
            if path.is_dir() and path.name != "_base_"
        )
    tasks: list[TaskRef] = []
    for task_id in sorted(ids):
        task_dir = tasks_dir / task_id
        specs = task_dir / "specs.json"
        splits = sorted(set(split_by_id.get(task_id, ())))
        # Split membership is authoritative if this task's package is missing.
        fallback = split_files[splits[0]] if splits else None
        source_file = specs if specs.is_file() else fallback
        if source_file is None:
            continue
        dbs = task_dir / "dbs"
        missing = tuple(
            reason
            for reason, present in (
                ("specs.json_missing", specs.is_file()),
                ("dbs_missing", dbs.is_dir()),
                ("split_membership_missing", bool(splits)),
            )
            if not present
        )
        tasks.append(
            make_task(
                repo_root,
                task_id,
                source_file,
                family_id=task_id.rpartition("_")[0] or task_id,
                locator="splits:" + ",".join(splits) if splits else "splits:unknown",
                environment_refs=(relative_ref(dbs, repo_root),) if dbs.is_dir() else (),
                verifier_kind="appworld_db_state",
                missing_reasons=missing,
            )
        )
    return tasks
