#!/usr/bin/env python3
"""ChatRunner — drive a Ouroboros task from a chat message, in-process.

This is the bridge that lets the dashboard server START tasks (not just observe
them). It builds the SAME shared Ouroboros runtime that scripts/run_eval.py builds
(one LLM client, one embedding model, one shared Manager + asset pools, seed
registration), then runs user-submitted tasks through the UNCHANGED Worker.run()
pipeline.

Design invariants (mirror run_eval.py so chat tasks and dataset tasks are
indistinguishable to the framework):
  * One process-wide singleton runtime, built lazily on first chat (heavy: loads
    the embedding model, registers seeds). All chat tasks share it, exactly like
    concurrent eval tasks share one Manager/MemoryVault.
  * Each task gets its OWN Executor (isolated work_dir) + its OWN StateSnapshot
    writing tasks/<slug>.json and upserting results/log/ouroboros_index.json — the
    very files index.html already polls. So a chat task shows up in the existing
    dashboard task grid and is replayable with ZERO dashboard changes.
  * Chat tasks carry ground_truth=None. The Judge already grades independently
    when there's no GT (technical_report 2.2). NO task-specific branch is added
    anywhere — this is just a new task SOURCE, honoring the task-agnostic
    principle.

Concurrency: tasks run on the server's asyncio loop, bounded by the same
runtime.max_parallel_tasks semaphore the eval harness uses.
"""

from __future__ import annotations

import asyncio
import json
import logging
import threading
import uuid
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger("dashboard.chat_runner")

# Framework root = parent of the dashboard dir (……/ouroboros-framework).
_FRAMEWORK_DIR = Path(__file__).resolve().parent.parent


class ChatRunner:
    """Process-wide singleton that builds the shared Ouroboros runtime once and runs
    chat-submitted tasks through Worker.run().

    THREADING MODEL (why this exists): the dashboard's uvicorn server runs ONE
    asyncio event loop to serve HTTP. A chat task, however, drives the full Ouroboros
    pipeline which contains heavy SYNCHRONOUS, CPU-bound steps that block the
    thread they run on — sentence-transformers `model.encode()`, synchronous
    Qdrant search/scroll/upsert, and (worst) in-process faster-whisper audio
    transcription that runs for minutes. If those ran on the server's loop they
    would freeze EVERY other request (the dashboard stops polling, /api/* hangs,
    the page appears to "crash"/"卡死"). So ChatRunner owns its OWN dedicated
    background thread running its OWN event loop; all runtime building and task
    execution happen there. The server loop only hands work over via
    run_coroutine_threadsafe and returns immediately.
    """

    _instance: Optional["ChatRunner"] = None
    _instance_lock = threading.Lock()

    def __init__(self) -> None:
        # Shared, long-lived components (built once in ensure_ready()).
        self._ready = False
        self._llm = None
        self._embedding = None
        self._registry = None
        self._tool_forge = None
        self._skill_packer = None
        self._memory_vault = None
        self._shared_manager = None
        self._executor_class = None
        self._sem: Optional[asyncio.Semaphore] = None
        self._dataset = "chat"
        # Track running/finished chat tasks: task_id -> {item_id, slug, status,
        # query, final_answer, outcome}. Lightweight; the authoritative trajectory
        # lives in the snapshot files the dashboard already reads.
        self._tasks: dict[str, dict[str, Any]] = {}
        # Dedicated worker thread + its event loop (see class docstring). Built
        # lazily on first use and reused for the process lifetime. _build_lock is
        # created ON that loop so it binds to the right loop.
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._thread: Optional[threading.Thread] = None
        self._build_lock: Optional[asyncio.Lock] = None

    # ------------------------------------------------------------------
    # Singleton access
    # ------------------------------------------------------------------
    @classmethod
    def instance(cls) -> "ChatRunner":
        # Thread-safe: instance() may be called from the server loop thread while
        # the worker loop is mid-build. A plain check-then-set could race.
        with cls._instance_lock:
            if cls._instance is None:
                cls._instance = ChatRunner()
            return cls._instance

    # ------------------------------------------------------------------
    # Dedicated worker thread + event loop
    # ------------------------------------------------------------------
    def _ensure_loop(self) -> asyncio.AbstractEventLoop:
        """Start the background worker loop on first use (idempotent).

        All Ouroboros work (runtime build + task execution) runs on this loop in its
        own thread, so synchronous/CPU-bound steps never block the server loop.
        """
        with self._instance_lock:
            if self._loop is not None and self._thread is not None and self._thread.is_alive():
                return self._loop
            loop = asyncio.new_event_loop()
            ready = threading.Event()

            def _run_loop() -> None:
                asyncio.set_event_loop(loop)
                self._build_lock = asyncio.Lock()
                ready.set()
                loop.run_forever()

            thread = threading.Thread(
                target=_run_loop, name="ouroboros-chat-runner", daemon=True
            )
            thread.start()
            ready.wait()  # block until the loop is live and _build_lock exists
            self._loop = loop
            self._thread = thread
            logger.info("ChatRunner: background worker loop started.")
            return loop

    # ------------------------------------------------------------------
    # Background warmup (pay the cold-start BEFORE the first chat)
    # ------------------------------------------------------------------
    def warmup(self) -> None:
        """Eagerly build the shared runtime in the background (non-blocking).

        Called once at server startup so the FIRST chat does not pay the
        cold-start cost (embedding-model load + seed registration), which is
        the only part of "time to first work" that is a one-off fixed latency.

        Safe + idempotent: the build runs on the dedicated worker loop and
        ensure_ready() double-checks _ready under its lock, so a chat that
        arrives mid-warmup simply awaits the SAME build instead of starting a
        second one. Pure infrastructure — no control-flow or task behavior
        changes. A warmup failure is logged but never fatal: the first chat
        retries the build and surfaces the real error to the client.
        """
        loop = self._ensure_loop()
        fut = asyncio.run_coroutine_threadsafe(self.ensure_ready(), loop)

        def _log(f) -> None:
            try:
                f.result()
                logger.info("ChatRunner: background warmup complete (first chat is warm).")
            except Exception as e:  # noqa: BLE001
                logger.warning(
                    f"ChatRunner warmup failed (will retry on first chat): {e}"
                )

        fut.add_done_callback(_log)

    # ------------------------------------------------------------------
    # One-time heavy initialization (mirrors run_eval.run_eval setup)
    # ------------------------------------------------------------------
    async def ensure_ready(self) -> None:
        """Build the shared runtime once. Safe to call on every request.

        Runs ON the worker loop (callers dispatch via run_coroutine_threadsafe),
        so the heavy embedding-model load never touches the server loop.
        """
        if self._ready:
            return
        assert self._build_lock is not None
        async with self._build_lock:
            if self._ready:  # double-checked after acquiring the lock
                return
            await self._build()
            self._ready = True

    async def _build(self) -> None:
        import sys
        sys.path.insert(0, str(_FRAMEWORK_DIR))

        import os
        from ouroboros.core.config import (
            get_sea_dir, get_qdrant_collection, get_data_root,
            configure_dataset_settings,
        )
        from ouroboros.core import patch as _patch
        from ouroboros.core.embeddings import EmbeddingClient
        from ouroboros.core.llm import LLMClient
        from ouroboros.evolution.memory_vault import MemoryVault
        from ouroboros.evolution.seed_registrar import SeedRegistrar
        from ouroboros.evolution.skill_packer import SkillPacker
        from ouroboros.evolution.tool_forge import ToolForge
        from ouroboros.evolution.tool_registry import ToolRegistry
        from ouroboros.runtime.manager import Manager
        from ouroboros.runtime.worker import Executor

        logger.info("ChatRunner: building shared Ouroboros runtime (first chat)…")

        # Operate on the SAME per-dataset asset pool the dashboard displays so
        # chat reads/writes the isolated .sea/<dataset>/ tree and its Qdrant
        # collections. Resolution: OURO_DASHBOARD_DATASET env override, else the
        # most recently run/checked dataset recorded in results/log/ouroboros_state.json.
        #
        # FAIL-FAST: if neither resolves a dataset we refuse to build the runtime.
        # Silently falling back to the un-namespaced global .sea/ would write
        # stray seed markers/tools/skills to the wrong (global) location and
        # break per-dataset isolation. The operator must set OURO_DASHBOARD_DATASET
        # or run an eval/--check first so ouroboros_state.json names a dataset.
        dataset = os.environ.get("OURO_DASHBOARD_DATASET", "").strip() or None
        if dataset is None:
            try:
                _sp = get_data_root() / "results" / "log" / "ouroboros_state.json"
                if _sp.is_file():
                    dataset = str(json.loads(_sp.read_text()).get("dataset", "") or "").strip() or None
            except Exception:  # noqa: BLE001
                dataset = None
        if dataset is None:
            raise RuntimeError(
                "ChatRunner: could not resolve a dataset for the asset pool. "
                "Set the OURO_DASHBOARD_DATASET env var (e.g. 'lifelong'), or run an "
                "eval / `run_eval.py --check --dataset <name>` first so "
                "results/log/ouroboros_state.json records the active dataset. Refusing "
                "to fall back to the global .sea/ (would break per-dataset isolation)."
            )
        settings, patch_info = configure_dataset_settings(dataset)
        self._dataset = dataset
        self._executor_class = _patch.executor_class() or Executor
        logger.info(f"ChatRunner: using dataset asset pool: {dataset}")

        self._llm = LLMClient()
        self._embedding = EmbeddingClient()
        await self._embedding.health_check()

        sea_dir = get_sea_dir(dataset)
        sea_dir.mkdir(parents=True, exist_ok=True)
        memories_collection = get_qdrant_collection(
            settings.vector_store.collection_memories, dataset
        )

        self._registry = ToolRegistry(data_dir=str(sea_dir / "tools"))
        self._registry.register_builtins()
        self._tool_forge = ToolForge(registry=self._registry, llm_client=self._llm)
        self._skill_packer = SkillPacker(
            data_dir=str(sea_dir / "skills"),
            llm_client=self._llm,
            embedding_client=self._embedding,
        )
        self._memory_vault = MemoryVault(
            llm_client=self._llm, embedding_client=self._embedding,
            collection_name=memories_collection,
        )

        SeedRegistrar.reset_suppression_scope()
        seed_registrars = [SeedRegistrar(
            tool_registry=self._registry,
            skill_packer=self._skill_packer,
            memory_vault=self._memory_vault,
            state_dir=str(sea_dir),
        )]
        # Load every suppression manifest before the core registrar restores seeds.
        if patch_info is not None and patch_info.seed_dir:
            seed_registrars.append(SeedRegistrar(
                tool_registry=self._registry,
                skill_packer=self._skill_packer,
                memory_vault=self._memory_vault,
                base_dir=patch_info.seed_dir,
                state_dir=str(sea_dir),
            ))
        for registrar in seed_registrars:
            try:
                report = await registrar.register_all()
                logger.info(f"ChatRunner seed registration: {report}")
            except Exception as e:  # noqa: BLE001
                logger.warning(f"ChatRunner seed registration failed (continuing): {e}")

        # Single shared asset-lifecycle hub (its locks serialize concurrent
        # writes across tasks — same contract as run_eval).
        manager_class = _patch.manager_class() or Manager
        self._shared_manager = manager_class(
            llm_client=self._llm,
            memory_vault=self._memory_vault,
            skill_packer=self._skill_packer,
            tool_registry=self._registry,
            tool_forge=self._tool_forge,
        )

        max_parallel = max(1, settings.runtime.max_parallel_tasks)
        self._sem = asyncio.Semaphore(max_parallel)
        logger.info(f"ChatRunner ready (max_parallel_tasks={max_parallel}).")

    # ------------------------------------------------------------------
    # Task submission
    # ------------------------------------------------------------------
    @staticmethod
    def _slug(item_id: str) -> str:
        """Filesystem-safe slug, mirroring Worker._setup_work_dir / run_eval."""
        return "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in item_id) or "task"

    def _build_task(self, message: str, media: Optional[list[dict]]):
        """Construct a Task from a chat message + optional uploaded media.

        Context mirrors the dataloaders' standardized shape (item_id + media
        descriptor) so the Worker renders it and the dashboard displays it with
        NO per-source special-casing. ground_truth stays None (no GT in chat).
        """
        from ouroboros.core.schemas import Task

        item_id = "chat_" + uuid.uuid4().hex[:12]
        context: dict[str, Any] = {"item_id": item_id, "source": "chat"}
        media = media or []
        if media:
            first = media[0]
            # Standardized single-media descriptor consumed by the dashboard.
            context["media"] = {"type": first.get("type", "file"), "path": first.get("path", "")}
            if first.get("type") == "video":
                context["video_path"] = first.get("path", "")
                context["video_exists"] = bool(first.get("path") and Path(first["path"]).exists())
            # Full list (so a task with several files still sees them all).
            context["media_files"] = media
        task = Task(query=message, context=context, ground_truth=None)
        return task, item_id

    async def submit(self, message: str, media: Optional[list[dict]] = None) -> dict:
        """Start a task for a chat message. Returns immediately with identifiers.

        Called from the SERVER loop. The heavy build + task execution are pushed
        onto the dedicated worker loop via run_coroutine_threadsafe, and we only
        await the (fast) launch handshake through wrap_future — so the server
        loop is never blocked by embedding/whisper/qdrant work. Build/health
        errors still propagate to the caller (surfaced as an HTTP 500)."""
        loop = self._ensure_loop()
        concurrent_fut = asyncio.run_coroutine_threadsafe(
            self._submit_on_worker(message, media), loop
        )
        # Await on the server loop without blocking it; the coroutine itself runs
        # on the worker thread/loop.
        return await asyncio.wrap_future(concurrent_fut)

    async def _submit_on_worker(
        self, message: str, media: Optional[list[dict]]
    ) -> dict:
        """Runs ON the worker loop: build runtime (once), register the task, and
        fire-and-forget its execution on this same loop."""
        await self.ensure_ready()
        task, item_id = self._build_task(message, media)
        slug = self._slug(item_id)
        self._tasks[task.id] = {
            "task_id": task.id,
            "item_id": item_id,
            "slug": slug,
            "query": message,
            "status": "running",
            "final_answer": None,
            "outcome": None,
            "error": None,
        }
        # Fire-and-forget on the WORKER loop. The snapshot files are the progress
        # channel (polled by index.html); we just track terminal state.
        asyncio.create_task(self._run(task))
        return {"task_id": task.id, "item_id": item_id, "slug": slug}

    async def _run(self, task) -> None:
        from ouroboros.core.schemas import TaskOutcome
        from ouroboros.observe.state_snapshot import StateSnapshot
        from ouroboros.runtime.worker import Executor, Worker

        rec = self._tasks[task.id]
        slug = rec["slug"]
        # Per-dataset log dir so chat tasks land in the SAME dataset grid the
        # dashboard shows (results/log/<dataset>/), not a shared global one.
        from ouroboros.core.config import get_dataset_log_dir
        log_dir = get_dataset_log_dir(self._dataset)
        index_path = log_dir / "ouroboros_index.json"
        async with self._sem:  # bound concurrency like the eval harness
            snapshot = StateSnapshot(
                output_dir=str(log_dir),
                task_file=f"tasks/{slug}.json",
                index_path=str(index_path),
            )
            snapshot.set_dataset(self._dataset)
            snapshot.bind_components(
                memory_vault=self._memory_vault,
                tool_registry=self._registry,
                skill_packer=self._skill_packer,
            )
            # A domain may supply an Executor subclass through the patch seam
            # (its terminal answer's delivery form is not the core's business).
            # Same signature either way; no patch => the core Executor.
            executor_cls = self._executor_class or Executor
            executor = executor_cls(registry=self._registry, llm_client=self._llm)
            worker = Worker(
                llm_client=self._llm,
                memory_vault=self._memory_vault,
                manager=self._shared_manager,
                executor=executor,
                tool_forge=self._tool_forge,
                skill_packer=self._skill_packer,
                snapshot=snapshot,
            )
            # Persist trajectory to results/<dataset>/trajectories/ so `check`
            # can rebuild + replay it later, identical to eval tasks.
            try:
                experience = await worker.run(task)
                self._save_trajectory(task, experience)
                rec["status"] = "done"
                rec["outcome"] = experience.outcome.value
                rec["final_answer"] = experience.final_answer or ""
                logger.info(
                    f"ChatRunner task {task.id[:8]} done: outcome={rec['outcome']}"
                )
            except Exception as e:  # noqa: BLE001
                logger.error(f"ChatRunner task {task.id[:8]} failed: {e}", exc_info=True)
                rec["status"] = "error"
                rec["outcome"] = "error"
                rec["error"] = str(e)
                try:
                    snapshot.record_step(
                        {"step_type": "error", "content": str(e), "tool_name": None}
                    )
                    snapshot.end_task(outcome="failure", duration=0.0)
                except Exception:
                    pass
            finally:
                cleanup = asyncio.create_task(executor.aclose())
                try:
                    await asyncio.shield(cleanup)
                except asyncio.CancelledError:
                    await cleanup
                    raise

    def _save_trajectory(self, task, experience) -> None:
        """Mirror run_eval._save_trajectory so chat runs are replayable via
        `check` (results/<dataset>/trajectories/<item_id>.json)."""
        import json
        from ouroboros.core.config import get_data_root, get_results_dir

        traj_dir = get_results_dir(self._dataset, data_root=get_data_root()) / "trajectories"
        traj_dir.mkdir(parents=True, exist_ok=True)
        item_id = task.context.get("item_id", task.id[:8])
        traj = {
            "task_id": task.id,
            "item_id": item_id,
            "query": task.query,
            "context": task.context,
            "outcome": experience.outcome.value,
            "duration_seconds": experience.duration_seconds,
            "token_usage": experience.token_usage,
            "llm_phase_stats": experience.llm_phase_stats,
            "llm_calls": experience.llm_calls,
            "final_answer": experience.final_answer,
            "diagnosis": experience.diagnosis,
            "scene": experience.scene,
            "keywords": experience.keywords,
            "grade_memory": experience.grade_memory,
            "distilled_principles": experience.distilled_principles,
            "executed_retirements": experience.executed_retirements,
            "governance_events": experience.governance_events,
            "planner_records": experience.planner_records,
            "subtask_records": experience.subtask_records,
            "trajectory": experience.trajectory,
        }
        (traj_dir / f"{item_id}.json").write_text(
            json.dumps(traj, indent=2, ensure_ascii=False, default=str)
        )

    def status(self, task_id: str) -> Optional[dict]:
        return self._tasks.get(task_id)
