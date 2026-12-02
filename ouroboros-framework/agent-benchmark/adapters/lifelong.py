"""Discover LifelongAgentBench rows without loading answer-bearing columns."""

from __future__ import annotations

from pathlib import Path

from .common import TaskRef, make_task

SUBSETS = ("db_bench", "os_interaction", "knowledge_graph")
PARQUET_NAME = "train-00000-of-00001.parquet"


def discover_tasks(repo_root: Path, task_root: Path) -> list[TaskRef]:
    """Use the loader's ``<subset>:<sample_index>`` IDs and parquet row locators."""
    try:
        import pyarrow.parquet as parquet
    except ImportError as exc:
        raise RuntimeError("Lifelong source indexing requires pyarrow") from exc

    tasks: list[TaskRef] = []
    for subset in SUBSETS:
        path = task_root / subset / PARQUET_NAME
        if not path.is_file():
            continue  # No row IDs are recoverable from a missing parquet file.
        sample_indices = parquet.read_table(path, columns=["sample_index"])[
            "sample_index"
        ].to_pylist()
        for row_number, sample_index in enumerate(sample_indices):
            tasks.append(
                make_task(
                    repo_root,
                    f"{subset}:{sample_index}",
                    path,
                    family_id=subset,
                    locator=f"row:{row_number}",
                    verifier_kind="lifelong_acceptance",
                )
            )
    return tasks
