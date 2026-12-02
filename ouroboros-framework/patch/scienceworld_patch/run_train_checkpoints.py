#!/usr/bin/env python3
"""Continue seeded ScienceWorld train evolution and snapshot each milestone."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
FRAMEWORK = HERE.parent.parent
sys.path.insert(0, str(FRAMEWORK))


def checkpoint_path(milestone: int) -> Path:
    return FRAMEWORK / "results" / "scienceworld" / "gemini-3.7-flash" / "pre_rebuild_202610" / "checkpoints" / f"train_{milestone}"


def write_checkpoint(
    milestone: int,
    all_ids: list[str],
    batch_ids: list[str],
    data_root: Path,
    seed: int,
    concurrency: int,
) -> dict:
    from patch.scienceworld_patch.evaluation.calc_metrics import collect_native_metrics

    result_root = data_root / "results" / "scienceworld"
    metrics = collect_native_metrics(
        result_root / "trajectories", expected_items=all_ids[:milestone],
    )
    if metrics["missing"]:
        raise RuntimeError(
            f"Cannot checkpoint {milestone}: {metrics['missing']} selected train trajectories are missing."
        )

    metrics_path = result_root / "native_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")

    target = checkpoint_path(milestone)
    if target.exists():
        raise FileExistsError(f"Checkpoint already exists; refusing to overwrite: {target}")
    target.mkdir(parents=True)
    shutil.copytree(data_root / ".sea", target / ".sea")
    shutil.copy2(metrics_path, target / "native_metrics.json")
    eval_csv = result_root / "eval.csv"
    if eval_csv.exists():
        shutil.copy2(eval_csv, target / "eval_batch.csv")
    (target / "selected_items.txt").write_text("\n".join(all_ids[:milestone]) + "\n", encoding="utf-8")
    (target / "batch_items.txt").write_text("\n".join(batch_ids) + "\n", encoding="utf-8")

    sweep_path = target / ".sea" / "scienceworld" / "sweep_state.json"
    sweep_state = json.loads(sweep_path.read_text(encoding="utf-8")) if sweep_path.exists() else {}
    manifest = {
        "milestone_unique_train_tasks": milestone,
        "split": "train",
        "sample_seed": seed,
        "selection": f"first {milestone} items from the deterministically shuffled train split",
        "model": "gemini-3.7-flash",
        "max_parallel_tasks": concurrency,
        "source_data_root": str(data_root),
        "sweep_completed_count_including_retries": sweep_state.get("completed_count"),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "native_metrics": {
            key: metrics[key] for key in (
                "total", "scored", "errors", "missing", "successes",
                "success_rate", "mean_native_score", "all_attempt_accounted_tokens",
            )
        },
    }
    (target / "checkpoint.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=int, default=1000, help="Already completed unique train tasks")
    parser.add_argument("--end", type=int, default=3000, help="Final cumulative train-task milestone")
    parser.add_argument("--batch-size", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20261004)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument(
        "--data-root", type=Path,
        default=FRAMEWORK / "results" / "scienceworld" / "gemini-3.7-flash" / "pre_rebuild_202610" / "evolution_train1000",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.start < 1 or args.end <= args.start or args.batch_size < 1:
        parser.error("Require 0 < --start < --end and --batch-size > 0.")
    if args.start % args.batch_size or args.end % args.batch_size:
        parser.error("--start and --end must be multiples of --batch-size.")
    if args.concurrency < 1:
        parser.error("--concurrency must be positive.")

    from patch.scienceworld_patch.run_evaluation import configure_arm
    from patch.scienceworld_patch.dataloader.scienceworld_loader import ScienceWorldDataset

    settings, _ = configure_arm("evolution", args.data_root, "train", args.concurrency)
    if not os.environ.get(settings.llm.api_key_env):
        raise RuntimeError(f"Missing API key environment variable: {settings.llm.api_key_env}")
    loader = ScienceWorldDataset(settings.datasets["scienceworld"].model_dump())
    loader.set_sample_seed(args.seed)
    tasks = loader.load(limit=args.end, random=True)
    all_ids = [task.context["item_id"] for task in tasks]
    if len(all_ids) != args.end or len(set(all_ids)) != args.end:
        raise RuntimeError(f"Expected {args.end} unique train tasks; found {len(all_ids)}.")
    if any(task.context["split"] != "train" for task in tasks):
        raise RuntimeError("The selected task sequence contains a non-train item.")

    initial_items = checkpoint_path(args.start) / "selected_items.txt"
    if not initial_items.is_file() or initial_items.read_text(encoding="utf-8").splitlines() != all_ids[:args.start]:
        raise RuntimeError(f"The existing train_{args.start} checkpoint does not match this seed's task sequence.")
    if not (args.data_root / ".sea" / "qdrant" / "collection" / "sea_memories_scienceworld" / "storage.sqlite").is_file():
        raise RuntimeError(f"The current embedded memory store is missing under {args.data_root / '.sea'}")

    milestones = list(range(args.start + args.batch_size, args.end + 1, args.batch_size))
    if args.dry_run:
        for milestone in milestones:
            batch = all_ids[milestone - args.batch_size:milestone]
            print(json.dumps({
                "milestone": milestone,
                "batch_size": len(batch),
                "first_item": batch[0],
                "last_item": batch[-1],
                "checkpoint": str(checkpoint_path(milestone)),
            }))
        return 0

    env = os.environ.copy()
    env["OURO_DATA_ROOT"] = str(args.data_root.resolve())
    env["SEA_VECTOR_STORE__PATH"] = str((args.data_root / ".sea" / "qdrant").resolve())
    env["SEA_DATASETS__SCIENCEWORLD__SPLIT"] = "train"
    env["SEA_RUNTIME__MAX_PARALLEL_TASKS"] = str(args.concurrency)
    runner = FRAMEWORK / "scripts" / "run_eval.py"
    overlay = HERE / "config" / "evolution.yaml"

    for milestone in milestones:
        target = checkpoint_path(milestone)
        if target.exists():
            manifest_path = target / "checkpoint.json"
            if not manifest_path.is_file() or not (target / ".sea").is_dir():
                raise RuntimeError(f"Existing checkpoint is incomplete: {target}")
            print(f"Checkpoint {milestone} already exists; leaving it unchanged.", flush=True)
            continue

        batch_ids = all_ids[milestone - args.batch_size:milestone]
        env["OURO_SCIENCEWORLD_RUN_ID"] = f"scienceworld-train-{milestone}-{uuid.uuid4().hex[:12]}"
        command = [
            sys.executable, "-u", str(runner), "--dataset", "scienceworld",
            "--item", ",".join(batch_ids), "--resume", "--config-overlay", str(overlay),
        ]
        print(f"Starting train items {milestone - args.batch_size + 1}-{milestone} at concurrency {args.concurrency}.", flush=True)
        completed = subprocess.run(command, cwd=FRAMEWORK, env=env, check=False)
        if completed.returncode:
            raise RuntimeError(f"ScienceWorld batch ending at {milestone} exited with {completed.returncode}.")

        manifest = write_checkpoint(
            milestone, all_ids, batch_ids, args.data_root.resolve(), args.seed, args.concurrency,
        )
        print(json.dumps({"checkpoint_created": str(target), **manifest["native_metrics"]}), flush=True)

    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, RuntimeError, ValueError, OSError) as exc:
        print(f"ScienceWorld checkpoint run failed: {exc}", file=sys.stderr)
        raise SystemExit(1)
