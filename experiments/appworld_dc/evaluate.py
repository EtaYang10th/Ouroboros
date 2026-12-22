#!/usr/bin/env python3
"""Evaluate one frozen Dynamic Cheatsheet with the shared AppWorld worker.

Run ``evaluate.py --help`` for evaluation and environment-server commands.
No model calls are made by ``preflight``, ``start``, ``status``, or ``stop``.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import logging
import os
import signal
import subprocess
import sys
import time
import urllib.request
import uuid
from pathlib import Path


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
FRAMEWORK = REPO / "ouroboros-framework"
DEFAULT_WORLD_ROOT = HERE / "appworld_root"
DEFAULT_PORTS = "8950,8951,8952,8953,8954,8955,8956,8957"
LOGGER = logging.getLogger("appworld_dc")


def experiment_path(path: str | Path) -> Path:
    destination = Path(path).expanduser().resolve()
    if not destination.is_relative_to(HERE):
        raise ValueError(f"Persistent experiment output must be under {HERE}")
    return destination


def parse_ports(raw: str) -> tuple[int, ...]:
    ports = tuple(int(chunk) for chunk in raw.replace(",", " ").split())
    if not ports or len(set(ports)) != len(ports):
        raise ValueError("Provide at least one unique environment port")
    if any(port < 1024 or port > 65535 or port in range(8910, 8918) for port in ports):
        raise ValueError("Use private environment ports outside the production 8910-8917 pool")
    return ports


def prepare_world_root(root: Path) -> None:
    root = experiment_path(root)
    root.mkdir(parents=True, exist_ok=True)
    source = REPO / "dataset" / "appworld" / "data"
    if not (source / "tasks").is_dir():
        raise FileNotFoundError(f"Public AppWorld data is missing: {source}")
    data = root / "data"
    if data.exists() and data.resolve() != source.resolve():
        raise ValueError(f"Unexpected AppWorld data destination: {data}")
    if not data.exists():
        data.symlink_to(source, target_is_directory=True)
    (root / "experiments" / "outputs").mkdir(parents=True, exist_ok=True)
    (root / ".tmp").mkdir(exist_ok=True)


def server_alive(port: int) -> bool:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=2.0) as reply:
            response = json.loads(reply.read().decode())
            return reply.status == 200 and "AppWorld" in str(response.get("message", ""))
    except Exception:
        return False


def configure_environment(args) -> tuple[Path, tuple[int, ...], str]:
    output = experiment_path(args.output)
    world_root = experiment_path(args.appworld_root)
    ports = parse_ports(args.ports)
    run_id = args.run_id or uuid.uuid4().hex[:12]
    if args.resume and (output / "run_meta.json").exists():
        run_id = json.loads((output / "run_meta.json").read_text())["run_id"]
    output.mkdir(parents=True, exist_ok=True)
    os.environ["OURO_DATA_ROOT"] = str(output / "runtime")
    os.environ["OURO_SANDBOX_CACHE_DIR"] = str(output / "runtime" / "cache")
    os.environ["OURO_APPWORLD_PORTS"] = " ".join(map(str, ports))
    os.environ["OURO_APPWORLD_HOST"] = "127.0.0.1"
    os.environ["OURO_APPWORLD_SLOT_DIR"] = args.slot_dir
    os.environ["OURO_APPWORLD_RUN_ID"] = run_id
    os.environ["APPWORLD_ROOT"] = str(world_root)
    os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    sys.dont_write_bytecode = True
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    sys.path.insert(0, str(FRAMEWORK))
    return output, ports, run_id


def server_command(args) -> int:
    output, ports, _ = configure_environment(args)
    from experiment_common import write_json

    pid_path = output / "server_pids.json"
    records = json.loads(pid_path.read_text()) if pid_path.is_file() else {}
    if args.command == "status":
        print(json.dumps({str(port): {"reachable": server_alive(port), "owned": str(port) in records} for port in ports}, indent=2))
        return 0
    def owns(port, record):
        pid = int(record["pid"])
        if pid < 2 or port != str(int(port)):
            return False
        cmdline = Path(f"/proc/{pid}/cmdline")
        try:
            argv = cmdline.read_bytes().decode().split("\0")
            return (os.getpgid(pid) == pid and "appworld.serve.environment:app" in argv
                    and "--port" in argv and argv[argv.index("--port") + 1] == port
                    and Path(f"/proc/{pid}/cwd").resolve() == Path(record["root"]).resolve())
        except (OSError, IndexError, ValueError):
            return False

    if args.command == "stop":
        for port, record in list(records.items()):
            if int(port) not in ports:
                continue
            try:
                if owns(port, record):
                    os.killpg(int(record["pid"]), signal.SIGTERM)
            except ProcessLookupError:
                pass
            records.pop(port, None)
        write_json(pid_path, records)
        return 0

    prepare_world_root(Path(args.appworld_root))
    logs = output / "server_logs"
    logs.mkdir(exist_ok=True)
    for port in ports:
        if server_alive(port):
            if str(port) not in records or not owns(str(port), records[str(port)]):
                raise RuntimeError(f"Port {port} is already serving but is not owned by this output directory")
            continue
        with (logs / f"env_{port}.log").open("a") as handle:
            process = subprocess.Popen(
                [sys.executable, "-m", "uvicorn", "appworld.serve.environment:app", "--host", "127.0.0.1", "--port", str(port)],
                cwd=str(Path(args.appworld_root).resolve()),
                env={k: v for k, v in os.environ.items()
                     if not any(word in k.upper() for word in ("KEY", "TOKEN", "PASSWORD", "SECRET", "CREDENTIAL"))},
                stdout=handle, stderr=subprocess.STDOUT, start_new_session=True,
            )
        records[str(port)] = {"pid": process.pid, "root": str(Path(args.appworld_root).resolve())}
        write_json(pid_path, records)
    deadline = time.monotonic() + args.wait_seconds
    while time.monotonic() < deadline:
        ready = [port for port in ports if server_alive(port)]
        if len(ready) == len(ports):
            print(json.dumps({"ready": ready, "world_root": str(args.appworld_root)}))
            return 0
        time.sleep(1.0)
    raise RuntimeError(f"Environment servers did not become ready; inspect {logs}")


def selected_tasks(args, world_root: Path):
    from patch.appworld_patch.dataloader.appworld_loader import AppWorldLoader

    loader = AppWorldLoader({"data_path": str(world_root), "appworld_splits": args.split})
    tasks = loader.load()
    if args.tasks_file:
        selected = [line.strip() for line in Path(args.tasks_file).read_text().splitlines() if line.strip() and not line.lstrip().startswith("#")]
        if len(selected) != len(set(selected)):
            raise ValueError("Task ID file contains duplicate items")
        by_id = {task.context["item_id"]: task for task in tasks}
        missing = [item for item in selected if item not in by_id]
        if missing:
            raise ValueError(f"Tasks missing from configured splits: {missing}")
        tasks = [by_id[item] for item in selected]
    if args.limit:
        tasks = tasks[:args.limit]
    if not tasks:
        raise ValueError("No public AppWorld tasks selected")
    return tasks


def official_score(task) -> dict:
    from patch.appworld_patch import env_pool
    from patch.appworld_patch.base_SOP.tools import _appworld_env as client

    item_id = task.context["item_id"]
    run_id = task.context["run_id"]
    lease = env_pool.find_lease(item_id, run_id)
    if not lease:
        return {"status": "error", "error": "no-environment-lease"}
    saved = client.save(lease["url"], item_id)
    if not saved.ok:
        return {"status": "error", "error": f"save-failed:{saved.error}"}
    reply = client.evaluate(lease["url"], item_id, run_id, from_disk=False)
    if not reply.ok:
        reply = client.evaluate(lease["url"], item_id, run_id, from_disk=True)
    if not reply.ok:
        return {"status": "error", "error": f"evaluate-failed:{reply.error}"}
    summary = client.summarize_evaluation(reply.output)
    if not summary or not summary["num_tests"]:
        return {"status": "error", "error": "invalid-official-evaluation"}
    return {"status": "scored", **summary, "experiment_name": client.experiment_name(run_id)}


def source_hashes() -> dict[str, str]:
    roots = [FRAMEWORK / "base_SOP", FRAMEWORK / "patch" / "appworld_patch"]
    files = {
        path for root in roots for path in root.rglob("*")
        if path.is_file() and "__pycache__" not in path.parts
    }
    files.update({
        FRAMEWORK / "ouroboros" / "runtime" / "worker.py",
        FRAMEWORK / "ouroboros" / "runtime" / "manager.py",
        FRAMEWORK / "ouroboros" / "evolution" / "memory_vault.py",
        FRAMEWORK / "ouroboros" / "core" / "prompts.py",
        FRAMEWORK / "ouroboros" / "core" / "embeddings.py",
        HERE / "experiment_common.py", HERE / "build_sheet.py", Path(__file__).resolve(),
    })
    return {str(path.relative_to(REPO)): hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(files)}


async def run_evaluation(args) -> int:
    output, ports, run_id = configure_environment(args)
    prepare_world_root(Path(args.appworld_root))
    from ouroboros.core.config import configure_dataset_settings, apply_config_overrides, apply_environment_overrides
    from ouroboros.core.embeddings import EmbeddingClient
    from ouroboros.core.llm import LLMClient
    from ouroboros.core import patch
    from ouroboros.core.verifier import VerifierPolicy
    from ouroboros.evolution.tool_registry import ToolRegistry
    from ouroboros.evolution.seed_registrar import SeedRegistrar
    from ouroboros.evolution.skill_packer import SkillPacker
    from ouroboros.observe.state_snapshot import StateSnapshot
    from ouroboros.runtime.manager import Manager
    from ouroboros.runtime.worker import Worker
    from build_sheet import DC_CURATOR_MAX_TOKENS, MODEL
    from ouroboros.core.schemas import Memory
    from experiment_common import (
        configure_retrieval, create_memory_vault, drop_memory_vault,
        export_memory_vault, file_sha256, load_pool, task_seed, write_json,
    )

    settings, patch_info = configure_dataset_settings("appworld")
    executor_cls = patch.executor_class()
    if not executor_cls or not getattr(patch.answer_reviewer(), "_numeric_only", False):
        raise RuntimeError("AppWorld executor and scalar normalization must be active")
    if args.config_overlay:
        import yaml
        apply_config_overrides(yaml.safe_load(Path(args.config_overlay).read_text()) or {}, settings)
    apply_environment_overrides(settings)
    settings.vector_store.path = ""
    settings.llm.default_model = MODEL
    settings.role_llm.clear()
    settings.verifier.allow_on_frozen = False
    settings.runtime.max_task_replans = args.max_task_replans
    settings.runtime.max_parallel_tasks = args.concurrency
    settings.manager.evolution.freeze_assets.memory = True
    settings.manager.evolution.freeze_assets.tools = True
    settings.manager.evolution.freeze_assets.skills = True
    settings.manager.retrieval.max_inject_memory = 14
    configure_retrieval(settings, "full")
    entries = load_pool(args.pool)

    info = json.loads(args.pool.with_name("pool_meta.json").read_text())
    if (len(entries) != 1 or info["method"] != "dynamic_cheatsheet"
            or info["curator_max_tokens"] != DC_CURATOR_MAX_TOKENS or info["model"] != MODEL
            or info["source_task_count"] != 147 or info["pool_sha256"] != file_sha256(args.pool)):
        raise ValueError("Expected a matching 147-task Dynamic Cheatsheet pool and manifest")
    sheet = Memory.model_validate(entries[0]["memory"])

    class SheetManager(Manager):
        async def _curate_delivery(self, *args, **kwargs):
            selection = await super()._curate_delivery(*args, **kwargs)
            rest = [m for m in selection.get("memories", []) if m.id != sheet.id]
            selection["memories"] = [sheet, *rest][:14]
            return selection

    tasks = selected_tasks(args, Path(args.appworld_root).resolve())
    if args.concurrency < 1 or args.concurrency > len(ports):
        raise ValueError("Concurrency must be positive and no greater than the private server pool")
    embedding = EmbeddingClient()
    await embedding.health_check()
    metadata = {
        "benchmark": "AppWorld", "arm": "dynamic_cheatsheet", "curator_max_tokens": DC_CURATOR_MAX_TOKENS, "run_id": run_id,
        "model": settings.llm.default_model, "seed": args.seed,
        "task_ids": [task.context["item_id"] for task in tasks],
        "pool_size": len(entries), "pool_sha256": file_sha256(args.pool) if args.pool else None,
        "tasks_sha256": file_sha256(args.tasks_file) if args.tasks_file else None,
        "ports": list(ports), "concurrency": args.concurrency,
        "max_task_replans": args.max_task_replans,
        "retrieval": settings.manager.retrieval.model_dump(),
        "embedding": settings.embedding.model_dump(),
        "grading": "official-after-execution-before-cleanup", "verifier_reward_in_loop": False,
        "source_stream_sha256": info["source_sha256"],
        "answer_format": "appworld_scalar_v1",
        "keyword_backend": "Qdrant MatchText word tokenizer",
        "asset_policy": "fixed-human-seed-tools-and-skills",
        "world_root": str(Path(args.appworld_root).resolve()),
        "environment_server": "upstream appworld.serve.environment:app via uvicorn",
        "source_sha256": source_hashes(),
    }
    metadata = json.loads(json.dumps(metadata, default=str))
    if args.command == "preflight":
        metadata["server_reachability"] = {str(port): server_alive(port) for port in ports}
        print(json.dumps(metadata, indent=2))
        write_json(output / "preflight.json", metadata)
        return 0
    if not all(server_alive(port) for port in ports):
        raise RuntimeError("All selected private AppWorld servers must be ready before model evaluation")
    if not settings.llm.base_url or not settings.llm.api_key:
        raise ValueError("Set the AppWorld model endpoint and credentials.")
    previous_path = output / "run_meta.json"
    if not previous_path.exists() and any((output / "trajectories").glob("*.json")):
        raise ValueError("Missing manifest for existing trajectories. Use a new output directory.")
    if previous_path.exists():
        previous = json.loads(previous_path.read_text())
        if not args.resume or any(previous.get(k) != v for k, v in metadata.items() if k not in ("run_id", "ports")):
            raise ValueError("Existing run or changed protocol. Use a new output or --resume with matching settings.")
    write_json(previous_path, metadata)
    semaphore = asyncio.Semaphore(args.concurrency)
    results = []

    async def run_one(task):
        item_id = task.context["item_id"]
        task_output = output / "runtime" / "tasks" / item_id
        trajectory_path = output / "trajectories" / f"{item_id}.json"
        if args.resume and trajectory_path.is_file():
            recorded = json.loads(trajectory_path.read_text())
            if recorded.get("official_score", {}).get("status") == "scored":
                previous = recorded.get("run_meta", {})
                for key in ("arm", "model", "seed", "pool_sha256", "max_task_replans", "retrieval", "asset_policy", "source_sha256"):
                    if previous.get(key) != metadata.get(key):
                        raise ValueError(f"Resume input mismatch for {item_id}: {key}")
                results.append(recorded)
                return
        async with semaphore:
            task_llm = LLMClient()
            collection = "compression_public_appworld_" + hashlib.sha256(f"{run_id}:{item_id}:{uuid.uuid4().hex}".encode()).hexdigest()[:24]
            vault = None
            executor = None
            try:
                vault = create_memory_vault(
                    entries, llm=task_llm, embedding=embedding,
                    collection_name=collection, qdrant_host=args.qdrant_host,
                    qdrant_port=args.qdrant_port, sampling_seed=task_seed(args.seed, item_id),
                )
                registry = ToolRegistry(data_dir=str(task_output / "tools"))
                registry.register_builtins()
                skills = SkillPacker(data_dir=str(task_output / "skills"), llm_client=task_llm, embedding_client=embedding)
                SeedRegistrar.reset_suppression_scope()
                registrars = [SeedRegistrar(registry, skills, None, state_dir=str(task_output))]
                if patch_info and patch_info.seed_dir:
                    registrars.append(SeedRegistrar(registry, skills, None, base_dir=patch_info.seed_dir, state_dir=str(task_output)))
                for registrar in registrars:
                    await registrar.register_all(force=True)
                registry.set_usage_readonly(True)
                registry.flush()
                manager = SheetManager(
                    llm_client=task_llm, memory_vault=vault, skill_packer=skills,
                    tool_registry=registry, embedding_client=embedding, readonly=True,
                )
                executor = executor_cls(registry=registry, llm_client=task_llm)
                snapshot = StateSnapshot(output_dir=str(output / "snapshots"), task_file=f"{item_id}.json")
                snapshot.set_dataset("appworld")
                verifier = patch.verifier()
                worker = Worker(
                    llm_client=task_llm, memory_vault=vault, manager=manager,
                    executor=executor, skill_packer=skills, snapshot=snapshot,
                    max_task_replans=args.max_task_replans,
                    verifier=verifier,
                    verifier_policy=VerifierPolicy.resolve(settings.verifier, frozen=True, verifier=verifier),
                )
                experience = await worker.run(task)
                score = await asyncio.to_thread(official_score, task)
                record = {
                    **experience.model_dump(mode="json"), "item_id": item_id,
                    "query": task.query, "context": task.context,
                    "run_meta": metadata, "official_score": score,
                }
                write_json(task_output / "memory_feedback.json", export_memory_vault(vault))
                LOGGER.info("item=%s official=%s checks=%s/%s tokens=%s", item_id, score.get("success"), score.get("num_passed"), score.get("num_tests"), experience.all_attempt_accounted_tokens or experience.accounted_tokens)
            except Exception as exc:
                LOGGER.exception("Task infrastructure failure: %s", item_id)
                record = {"item_id": item_id, "run_meta": metadata, "error": f"{type(exc).__name__}: {exc}", "official_score": {"status": "error", "error": str(exc)}}
            finally:
                if executor is not None:
                    try:
                        await executor.aclose()
                    except Exception as exc:
                        record["executor_cleanup_error"] = f"{type(exc).__name__}: {exc}"
                        LOGGER.exception("Executor cleanup failed: %s", item_id)
                if vault is not None:
                    try:
                        await asyncio.to_thread(drop_memory_vault, vault)
                    except Exception as exc:
                        record["collection_cleanup_error"] = f"{type(exc).__name__}: {exc}"
                        LOGGER.exception("Collection cleanup failed: %s", collection)
            write_json(trajectory_path, record)
            results.append(record)

    await asyncio.gather(*(run_one(task) for task in tasks))
    graded = [row for row in results if row.get("official_score", {}).get("status") == "scored"]
    failures = [row["item_id"] for row in results if row.get("official_score", {}).get("status") != "scored"]
    score_by_id = {row["item_id"]: bool(row["official_score"]["success"]) for row in graded}
    scenario_ids = {item.rpartition("_")[0] for item in metadata["task_ids"]}
    complete_scenarios = {
        scenario: [score_by_id[f"{scenario}_{index}"] for index in (1, 2, 3)]
        for scenario in scenario_ids
        if all(f"{scenario}_{index}" in score_by_id for index in (1, 2, 3))
    }
    metrics = {
        "selected_tasks": len(tasks), "graded_tasks": len(graded), "ungradeable": failures,
        "successes": sum(score_by_id.values()),
        "task_goal_completion": 100 * sum(score_by_id.values()) / len(graded) if graded else None,
        "complete_scenarios": len(complete_scenarios),
        "scenario_goal_completion": 100 * sum(all(scores) for scores in complete_scenarios.values()) / len(complete_scenarios) if complete_scenarios else None,
        "tokens": sum(row.get("all_attempt_accounted_tokens") or row.get("accounted_tokens", 0) for row in results),
        "run_meta": metadata,
    }
    write_json(output / "metrics.json", metrics)
    print(json.dumps({key: value for key, value in metrics.items() if key != "run_meta"}, indent=2))
    return 1 if failures else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", nargs="?", choices=["run", "preflight", "start", "status", "stop"], default="run")
    parser.add_argument("--pool", type=Path, default=HERE / "runs" / "build" / "pool.json")
    parser.add_argument("--tasks-file", type=Path)
    parser.add_argument("--split", nargs="+", choices=("test_normal", "test_challenge"), default=["test_normal", "test_challenge"])
    parser.add_argument("--limit", type=int)
    parser.add_argument("--output", type=Path, default=HERE / "runs" / "appworld")
    parser.add_argument("--appworld-root", type=Path, default=DEFAULT_WORLD_ROOT)
    parser.add_argument("--ports", default=DEFAULT_PORTS)
    parser.add_argument("--slot-dir", default="/tmp/ouroboros-appworld-dc/slots")
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20261002)
    parser.add_argument("--run-id")
    parser.add_argument("--max-task-replans", type=int, default=2)
    parser.add_argument("--qdrant-host", default="127.0.0.1")
    parser.add_argument("--qdrant-port", type=int, default=16333)
    parser.add_argument("--config-overlay", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--wait-seconds", type=float, default=180.0)
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if len(set(args.split)) != len(args.split):
        parser.error("Duplicate split")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    if args.command in {"start", "status", "stop"}:
        return server_command(args)
    return asyncio.run(run_evaluation(args))


if __name__ == "__main__":
    raise SystemExit(main())
