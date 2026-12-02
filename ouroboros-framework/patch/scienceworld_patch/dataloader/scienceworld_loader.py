"""Load individual ScienceWorld variations from the official gold-path corpus."""

from __future__ import annotations

import json
import logging
import os
import random as rand
from pathlib import Path
from typing import Any

from ouroboros.core.schemas import Task
from ouroboros.dataloader.base import BaseDataLoader

from ..config.task_families import canonical_task_name

logger = logging.getLogger(__name__)
_FRAMEWORK_ROOT = Path(__file__).resolve().parents[3]


class ScienceWorldDataset(BaseDataLoader):
    """Use the corpus's per-variation folds, without exposing reference actions."""

    required_tools = ["scienceworld_action"]

    def __init__(self, config: dict):
        super().__init__(config)
        self.data_path = Path(config.get("data_path") or Path(__file__).parents[1] / "dataset")
        if not self.data_path.is_absolute():
            self.data_path = _FRAMEWORK_ROOT / self.data_path
        self.split = str(config.get("split", "test"))
        if self.split not in {"train", "dev", "test", "all"}:
            raise ValueError(f"Unknown ScienceWorld split: {self.split!r}")

        goldpaths_file = self.data_path if self.data_path.is_file() else self.data_path / "goldpaths-all.json"
        with goldpaths_file.open(encoding="utf-8") as handle:
            self.goldpaths = json.load(handle)
        if not isinstance(self.goldpaths, dict):
            raise ValueError("ScienceWorld gold-path corpus must be a family-indexed mapping")

        families = config.get("families") or config.get("task_names") or []
        if isinstance(families, str):
            families = [families]
        selected_families = {canonical_task_name(name) for name in families}
        self.simplification = str(config.get("simplification", ""))
        self.action_limit = int(config.get("action_limit", 200))
        if self.action_limit < 1:
            raise ValueError("ScienceWorld action_limit must be positive")

        self.records: list[tuple[str, dict[str, Any]]] = []
        seen: set[str] = set()
        for family_id in sorted(self.goldpaths, key=int):
            family = self.goldpaths[family_id]
            task_name = family["taskName"]
            canonical_name = canonical_task_name(task_name)
            if selected_families and canonical_name not in selected_families:
                continue
            for sequence in sorted(family["goldActionSequences"], key=lambda value: int(value["variationIdx"])):
                fold = sequence.get("fold")
                if fold not in {"train", "dev", "test"}:
                    raise ValueError(f"Missing or invalid official fold for {task_name}/{sequence.get('variationIdx')}")
                if self.split != "all" and fold != self.split:
                    continue
                item_id = f"{task_name}/{int(sequence['variationIdx'])}"
                if item_id in seen:
                    raise ValueError(f"Duplicate ScienceWorld variation: {item_id}")
                seen.add(item_id)
                self.records.append((task_name, sequence))
        if not self.records:
            raise ValueError(f"No ScienceWorld variations found for split {self.split!r} and families {families!r}")
        self.task_ids = [f"{name}/{int(sequence['variationIdx'])}" for name, sequence in self.records]
        logger.info("Loaded %d ScienceWorld variations for split %s", len(self.records), self.split)

    def load(self, limit: int | None = None, random: bool = False) -> list[Task]:
        records = list(self.records)
        if random:
            rand.Random(self._sample_seed).shuffle(records)
        if limit is not None:
            if limit < 0:
                raise ValueError("ScienceWorld task limit cannot be negative")
            records = records[:limit]

        tasks = []
        for task_name, sequence in records:
            variation = int(sequence["variationIdx"])
            item_id = f"{task_name}/{variation}"
            tasks.append(Task(
                id=item_id,
                query=self._build_instruction(sequence),
                context={
                    "item_id": item_id,
                    "run_id": os.environ.get("OURO_SCIENCEWORLD_RUN_ID", ""),
                    "task_name": task_name,
                    "variation": variation,
                    "split": sequence["fold"],
                    "required_tools": ["scienceworld_action"],
                    "scienceworld": {
                        "task_name": canonical_task_name(task_name),
                        "variation_id": variation,
                        "simplification": self.simplification,
                        "action_limit": self.action_limit,
                        "split": sequence["fold"],
                    },
                },
            ))
        return tasks

    @staticmethod
    def _build_instruction(sequence: dict[str, Any]) -> str:
        return (
            f"{sequence['taskDescription']}\n\n"
            "Complete the task by acting in the ScienceWorld simulator with "
            "scienceworld_action. Inspect the current world before choosing actions. "
            "Use mode=look, inventory, help, or valid for observations and available "
            "action templates; use mode=step with an action to change the world. "
            "A prose answer alone does not change the simulator state."
        )
