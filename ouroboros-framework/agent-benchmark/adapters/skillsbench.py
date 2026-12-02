"""Discover SkillsBench task packages without reading verifier or oracle data."""

from __future__ import annotations

from pathlib import Path

from .common import TaskRef, make_task, relative_ref


def discover_tasks(repo_root: Path, task_root: Path) -> list[TaskRef]:
    tasks: list[TaskRef] = []
    if not task_root.is_dir():
        return tasks
    for task_dir in sorted(path for path in task_root.iterdir() if path.is_dir()):
        instruction = task_dir / "task.md"
        # A damaged package can still be indexed from a file in its environment.
        fallback = None
        if not instruction.is_file():
            fallback = next(
                (
                    path
                    for path in sorted((task_dir / "environment").rglob("*"))
                    if path.is_file()
                ),
                None,
            )
        source_file = instruction if instruction.is_file() else fallback
        if source_file is None:
            continue
        environment = task_dir / "environment"
        missing = tuple(
            reason
            for reason, present in (
                ("task.md_missing", instruction.is_file()),
                ("environment_missing", environment.is_dir()),
                ("verifier_missing", (task_dir / "verifier").is_dir()),
            )
            if not present
        )
        tasks.append(
            make_task(
                repo_root,
                task_dir.name,
                source_file,
                environment_refs=(relative_ref(environment, repo_root),)
                if environment.is_dir()
                else (),
                verifier_kind="skillsbench_tests",
                missing_reasons=missing,
            )
        )
    return tasks
