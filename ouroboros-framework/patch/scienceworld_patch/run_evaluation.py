#!/usr/bin/env python3
"""Run ScienceWorld through the native Ouroboros runtime."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import tempfile
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
FRAMEWORK = HERE.parent.parent
sys.path.insert(0, str(FRAMEWORK))


def configure_arm(arm: str, data_root: Path, split: str, concurrency: int):
    from ouroboros.core.config import (
        apply_config_overrides, apply_environment_overrides, configure_dataset_settings,
    )
    import yaml

    # Each arm owns file assets. The vector store is embedded by default; a
    # private server can be selected for restoring a Qdrant collection snapshot.
    os.environ["OURO_DATA_ROOT"] = str(data_root.resolve())
    vector_server = os.environ.get("OURO_SCIENCEWORLD_VECTOR_SERVER", "").strip()
    if vector_server:
        host, _, raw_port = vector_server.partition(":")
        os.environ["SEA_VECTOR_STORE__PATH"] = ""
        os.environ["SEA_VECTOR_STORE__HOST"] = host or "localhost"
        os.environ["SEA_VECTOR_STORE__PORT"] = str(int(raw_port or "6333"))
    else:
        os.environ["SEA_VECTOR_STORE__PATH"] = str(data_root.resolve() / ".sea" / "qdrant")
    os.environ["SEA_DATASETS__SCIENCEWORLD__SPLIT"] = split
    os.environ["SEA_RUNTIME__MAX_PARALLEL_TASKS"] = str(concurrency)
    settings, _ = configure_dataset_settings("scienceworld")
    overlay = HERE / "config" / f"{arm}.yaml"
    apply_config_overrides(yaml.safe_load(overlay.read_text(encoding="utf-8")), settings)
    apply_environment_overrides(settings)
    if settings.runtime.max_parallel_subtasks != 1:
        raise ValueError("ScienceWorld subtasks share one simulation and must run serially.")
    if arm == "baseline":
        retrieval = settings.manager.retrieval
        budgets = (
            retrieval.candidate_budget_default, retrieval.candidate_budget_strategic,
            retrieval.candidate_budget_procedural, retrieval.candidate_budget_tool,
            retrieval.candidate_budget_base, retrieval.skill_top_k, retrieval.max_inject_memory,
        )
        if any(value != 0 for value in budgets):
            raise ValueError("Environment overrides enabled asset retrieval in the no-assets baseline.")
        freeze = settings.manager.evolution.freeze_assets
        if not all((freeze.memory, freeze.skills, freeze.tools)):
            raise ValueError("Environment overrides disabled a baseline asset freeze.")
    return settings, overlay


def select_tasks(settings, args):
    from patch.scienceworld_patch.dataloader.scienceworld_loader import ScienceWorldDataset

    loader = ScienceWorldDataset(settings.datasets["scienceworld"].model_dump())
    loader.set_sample_seed(args.seed)
    if args.item:
        identifiers = args.item.replace(",", " ").split()
        tasks, missing = loader.filter_by_items(loader.load(), identifiers)
        if missing:
            raise ValueError(f"Unknown ScienceWorld items: {missing}")
    else:
        tasks = loader.load(limit=args.limit, random=args.random)
    if not tasks:
        raise ValueError("No ScienceWorld tasks selected.")
    return loader, tasks


def select_environment_probe(loader, args):
    """Choose a same-fold task; the installed engine supplies its reference path."""
    for task_name, sequence in loader.records:
        probe = argparse.Namespace(**vars(args))
        probe.item = f"{task_name}/{int(sequence['variationIdx'])}"
        probe.limit = 1
        probe.random = False
        return probe
    raise ValueError("No reference task in the selected fold.")


def validate_baseline_root(root: Path) -> None:
    from ouroboros.evolution.tool_registry import ToolRegistry

    registry_path = root / ".sea" / "scienceworld" / "tools" / "registry.json"
    if not registry_path.exists():
        return
    tools = json.loads(registry_path.read_text(encoding="utf-8")).get("tools", [])
    if any(tool.get("provenance") != "base" for tool in tools):
        raise ValueError("The baseline data root contains evolved tools; select an empty root.")
    with tempfile.TemporaryDirectory(prefix="scienceworld-baseline-check-") as temporary:
        registry = ToolRegistry(data_dir=temporary)
        registry.register_builtins()
        allowed = {tool.name for tool in registry.list_all()} | {"scienceworld_action"}
    if any(tool.get("name") not in allowed or tool.get("source") != "builtin" for tool in tools):
        raise ValueError("The baseline data root contains foreign tools; select an empty root.")


async def preflight(settings, args) -> list[dict]:
    from ouroboros.core import patch
    from ouroboros.evolution.seed_registrar import SeedRegistrar
    from ouroboros.evolution.tool_registry import ToolRegistry
    from patch.scienceworld_patch.executor import ScienceWorldExecutor

    loader, tasks = select_tasks(settings, args)
    reports = []
    with tempfile.TemporaryDirectory(prefix="scienceworld-preflight-") as temporary:
        root = Path(temporary)
        registry = ToolRegistry(data_dir=str(root / "tools"))
        SeedRegistrar.reset_suppression_scope()
        registrar = SeedRegistrar(
            tool_registry=registry, base_dir=patch.active_patch().seed_dir,
            state_dir=str(root / "seed-state"),
        )
        await registrar.register_all()
        if registry.get("scienceworld_action") is None:
            raise RuntimeError("ScienceWorld's native tool was not registered by its seed directory.")
        for index, task in enumerate(tasks):
            executor = ScienceWorldExecutor(registry=registry, llm_client=object())
            executor.set_work_dir(root / str(index))
            executor.set_task_context(task.context)
            try:
                await executor.initialize()
                actions = await executor.reference_action_sequence()
                if not actions:
                    raise RuntimeError(f"{task.id}: the installed simulator generated no reference path")
                executed = 0
                for action in actions:
                    result = await executor.execute_tool(
                        "scienceworld_action", {"mode": "step", "action": action},
                    )
                    if not result.success:
                        raise RuntimeError(f"{task.id}: {result.output}")
                    executed += 1
                    if executor.get_native_success():
                        break
                if not executor.get_native_success():
                    raise RuntimeError(
                        f"{task.id}: reference replay failed, native score={executor.get_native_score()}"
                    )
                reports.append({
                    "item_id": task.context["item_id"], "split": args.split,
                    "actions": executed, "native_score": executor.get_native_score(),
                    "reference_source": "installed-scienceworld-jvm",
                    "success": True,
                })
                print(json.dumps(reports[-1]), flush=True)
            finally:
                await executor.aclose()
    return reports


async def run(args) -> None:
    root = args.data_root or HERE / "runs" / args.arm
    settings, overlay = configure_arm(args.arm, root, args.split, args.concurrency)
    run_id = uuid.uuid4().hex
    os.environ["OURO_SCIENCEWORLD_RUN_ID"] = run_id
    if args.command == "preflight":
        await preflight(settings, args)
        return

    if args.arm == "baseline":
        validate_baseline_root(root)

    loader, tasks = select_tasks(settings, args)
    # Always prove the environment can run before constructing any LLM clients.
    await preflight(settings, select_environment_probe(loader, args))
    from scripts.run_eval import run_eval
    from patch.scienceworld_patch.evaluation.calc_metrics import collect_native_metrics

    completed = False
    result_dir = root / "results" / "scienceworld"
    try:
        await run_eval(
            dataset_name="scienceworld", limit=args.limit, random=args.random, seed=args.seed,
            items=args.item.replace(",", " ").split() if args.item else None,
            frozen=(args.arm == "baseline" or args.frozen), config_overlay=overlay,
        )
        completed = True
    finally:
        metrics = collect_native_metrics(
            result_dir / "trajectories", expected_items=[task.context["item_id"] for task in tasks],
            run_id=run_id,
        )
        metrics["run"] = {
            "arm": args.arm, "split": args.split, "seed": args.seed,
            "random": args.random, "limit": args.limit, "completed": completed,
            "run_id": run_id,
        }
        result_dir.mkdir(parents=True, exist_ok=True)
        output = result_dir / "native_metrics.json"
        output.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({key: value for key, value in metrics.items() if key != "items"}), flush=True)
    if metrics["errors"] or metrics["missing"]:
        raise RuntimeError(f"Incomplete native evaluation; inspect {output}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("preflight", "run"))
    parser.add_argument("--arm", choices=("evolution", "baseline"), default="evolution")
    parser.add_argument("--split", choices=("train", "dev", "test"), default="test")
    parser.add_argument("--limit", type=int, default=3)
    parser.add_argument("--item", help="Comma- or whitespace-separated task-name/variation identifiers")
    parser.add_argument("--random", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument(
        "--frozen", action="store_true",
        help="freeze the selected arm during evaluation (used for a read-only test of a restored evolved pool)",
    )
    args = parser.parse_args()
    if args.limit < 1 or args.concurrency < 1:
        parser.error("--limit and --concurrency must be positive.")
    try:
        asyncio.run(run(args))
    except (ValueError, RuntimeError, OSError, ImportError) as exc:
        print(f"ScienceWorld failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
