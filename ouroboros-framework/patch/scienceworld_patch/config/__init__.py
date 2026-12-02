"""Patch-local ScienceWorld dataset defaults."""

from pathlib import Path
from typing import Any


def get_scienceworld_config() -> dict[str, Any]:
    return {
        "name": "ScienceWorld",
        "data_path": str(Path(__file__).resolve().parents[1] / "dataset"),
        "dataloader": "patch.scienceworld_patch.dataloader.scienceworld_loader",
        "patch": "scienceworld",
        "id_field": "item_id",
        "split": "test",
        "simplification": "",
        "action_limit": 200,
    }
