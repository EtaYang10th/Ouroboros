"""Discover PAST-Bench episodes in each family's declared order."""

from __future__ import annotations

from pathlib import Path

from .common import TaskRef, make_task, relative_ref


def discover_tasks(repo_root: Path, task_root: Path) -> list[TaskRef]:
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError("PAST source indexing requires PyYAML") from exc

    source_root = task_root / "self-evolve-tasks-v2"
    tasks: list[TaskRef] = []
    for family_file in sorted(source_root.glob("*/**/family.yaml")):
        family_dir = family_file.parent
        family = yaml.safe_load(family_file.read_text(encoding="utf-8"))
        if not isinstance(family, dict):
            raise ValueError(f"invalid PAST family manifest: {family_file}")
        family_id = str(family.get("family_id") or family_dir.name)
        order = family.get("episode_order") or []
        if not isinstance(order, list):
            raise ValueError(f"invalid PAST episode_order: {family_file}")
        ordered_names = [str(name) for name in order]
        # Orphans have no replay position. Preserve their presence as incomplete.
        orphan_names = sorted(
            path.name
            for path in family_dir.iterdir()
            if path.is_dir() and (path / "task.yaml").is_file()
            and path.name not in ordered_names
        )
        for position, episode in enumerate([*ordered_names, *orphan_names], start=1):
            episode_dir = family_dir / episode
            task_file = episode_dir / "task.yaml"
            source_file = task_file if task_file.is_file() else family_file
            missing = tuple(
                reason
                for reason, present in (
                    ("task.yaml_missing", task_file.is_file()),
                    ("episode_not_in_order", episode in ordered_names),
                    ("expectations_missing", (episode_dir / "expectations.json").is_file()),
                    ("grader_missing", (episode_dir / "grader.py").is_file()),
                )
                if not present
            )
            tasks.append(
                make_task(
                    repo_root,
                    f"{family_id}__{episode}",
                    source_file,
                    family_id=family_id,
                    locator=f"episode_order:{position}"
                    if episode in ordered_names
                    else "episode_order:unranked",
                    environment_refs=(relative_ref(family_file, repo_root),),
                    verifier_kind="past_service_audit",
                    missing_reasons=missing,
                )
            )
    return tasks
