"""Export the official per-variation folds as an optional manifest."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def generate_splits_manifest(data_path: Path | str, output_path: Path | str | None = None) -> dict:
    data_path = Path(data_path)
    goldpaths_file = data_path if data_path.is_file() else data_path / "goldpaths-all.json"
    with goldpaths_file.open(encoding="utf-8") as handle:
        goldpaths = json.load(handle)
    splits = {"train": [], "dev": [], "test": []}
    seen = set()
    for family_id in sorted(goldpaths, key=int):
        family = goldpaths[family_id]
        for sequence in sorted(family["goldActionSequences"], key=lambda value: int(value["variationIdx"])):
            fold = sequence.get("fold")
            if fold not in splits:
                raise ValueError(f"Invalid official fold: {fold!r}")
            item_id = f"{family['taskName']}/{int(sequence['variationIdx'])}"
            if item_id in seen:
                raise ValueError(f"Duplicate ScienceWorld variation: {item_id}")
            seen.add(item_id)
            splits[fold].append(item_id)
    if output_path is not None:
        destination = Path(output_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(splits, indent=2) + "\n", encoding="utf-8")
    return splits


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_path", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    arguments = parser.parse_args()
    result = generate_splits_manifest(arguments.data_path, arguments.output)
    print({split: len(items) for split, items in result.items()})
