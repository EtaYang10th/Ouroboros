"""Discover SkillFlow tasks through the family's difficulty ranking."""

from __future__ import annotations

import json
from pathlib import Path

from .common import TaskRef, make_task, relative_ref

RANKING_NAME = "ALL_TASK_DIFFICULTY_RANKING.json"


def discover_tasks(repo_root: Path, task_root: Path) -> list[TaskRef]:
    tasks: list[TaskRef] = []
    if not task_root.is_dir():
        return tasks
    for family_dir in sorted(path for path in task_root.iterdir() if path.is_dir()):
        ranking_file = family_dir / RANKING_NAME
        if ranking_file.is_file():
            ranking = json.loads(ranking_file.read_text(encoding="utf-8"))
            if not isinstance(ranking, list) or not all(
                isinstance(name, str) and name for name in ranking
            ):
                raise ValueError(f"invalid SkillFlow ranking: {ranking_file}")
        else:
            ranking = []
        names = [*ranking]
        names.extend(
            path.name
            for path in sorted(family_dir.iterdir())
            if path.is_dir() and path.name != "jobs" and path.name not in ranking
        )
        for position, name in enumerate(names, start=1):
            task_dir = family_dir / name
            instruction = task_dir / "instruction.md"
            task_toml = task_dir / "task.toml"
            source_file = next(
                (path for path in (instruction, task_toml, ranking_file) if path.is_file()),
                None,
            )
            if source_file is None:
                continue
            environment = task_dir / "environment"
            missing = tuple(
                reason
                for reason, present in (
                    ("ranking_missing", ranking_file.is_file()),
                    ("task_not_ranked", name in ranking),
                    ("instruction.md_missing", instruction.is_file()),
                    ("task.toml_missing", task_toml.is_file()),
                    ("environment_missing", environment.is_dir()),
                    ("tests_missing", (task_dir / "tests").is_dir()),
                )
                if not present
            )
            tasks.append(
                make_task(
                    repo_root,
                    f"{family_dir.name}__{name}",
                    source_file,
                    family_id=family_dir.name,
                    locator=f"difficulty_rank:{position}"
                    if name in ranking
                    else "difficulty_rank:unranked",
                    environment_refs=(relative_ref(environment, repo_root),)
                    if environment.is_dir()
                    else (),
                    verifier_kind="skillflow_tests",
                    missing_reasons=missing,
                )
            )
    return tasks
