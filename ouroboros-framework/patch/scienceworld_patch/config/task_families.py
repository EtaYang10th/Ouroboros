"""Official ScienceWorld task names, normalized by the upstream utility."""

from __future__ import annotations


def canonical_task_name(task_name: str) -> str:
    from scienceworld.constants import ID2TASK
    from scienceworld.utils import infer_task

    name = infer_task(str(task_name))
    if name not in ID2TASK.values():
        raise ValueError(f"Unknown official ScienceWorld task: {task_name!r}")
    return name


def get_task_config(task_name: str) -> dict:
    from scienceworld.constants import TASKS

    name = canonical_task_name(task_name)
    task = next(task for task in TASKS if task["task_name"] == name)
    return dict(task, requires_native_scoring=True)


def requires_native_scoring(task_name: str) -> bool:
    canonical_task_name(task_name)
    return True
