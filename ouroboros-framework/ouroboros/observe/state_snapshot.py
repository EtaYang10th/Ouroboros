"""StateSnapshot - generates ouroboros_state.json for observability.

Collects state from all four layers and produces a unified JSON snapshot
that can be consumed by CLI, HTML dashboard, or external tools.

Supports real-time step-level updates for live dashboard visualization.
"""

from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path
from typing import Any, Optional

from ouroboros.core.clock import now_iso
from ouroboros.core.store_file import merge_write_json

logger = logging.getLogger(__name__)


_DEFAULT_MIN_SAVE_INTERVAL = 2.0


def _min_save_interval_setting() -> float:
    """Seconds to coalesce auto-saves over (``OURO_SNAPSHOT_MIN_INTERVAL``).

    Set to 0 to write on every record_* call (the pre-throttle behaviour, and
    what the snapshot tests rely on). Unparsable values fall back to the default
    rather than failing a run over an observability knob.
    """
    raw = os.environ.get("OURO_SNAPSHOT_MIN_INTERVAL")
    if raw is None or not str(raw).strip():
        return _DEFAULT_MIN_SAVE_INTERVAL
    try:
        return max(0.0, float(raw))
    except (TypeError, ValueError):
        logger.warning(
            f"Ignoring invalid OURO_SNAPSHOT_MIN_INTERVAL={raw!r}; "
            f"using {_DEFAULT_MIN_SAVE_INTERVAL}s."
        )
        return _DEFAULT_MIN_SAVE_INTERVAL


class _IndexUnreadable(RuntimeError):
    """The shared task index exists but cannot be merged into safely.

    Raised from inside the merge callback to abort the write. Overwriting an
    unreadable index would silently drop every other task's row, which is a
    strictly worse outcome than skipping one navigation update.
    """


class StateSnapshot:
    """Generates and manages state snapshots of the Ouroboros system.

    Supports both full snapshots and incremental live updates
    for real-time dashboard visualization.
    """

    def __init__(
        self,
        output_dir: Optional[str] = None,
        task_file: Optional[str] = None,
        index_path: Optional[str] = None,
    ):
        self._output_dir = Path(output_dir or "results/log")
        self._output_dir.mkdir(parents=True, exist_ok=True)
        # Under task-level concurrency each task gets its OWN snapshot writing to
        # its OWN file (tasks/<slug>.json). None => legacy single-file
        # (ouroboros_state.json) behavior.
        self._task_file: Optional[str] = task_file
        # A shared lightweight navigation index listing every task with its
        # status/outcome for the dashboard's left rail. None => no index.
        self._index_path: Optional[Path] = Path(index_path) if index_path else None
        self._task_history: list[dict[str, Any]] = []
        # Dataset name this run belongs to (locates each task's trajectory file).
        self._dataset: str = ""

        # Live state: current task execution
        self._current_task: Optional[dict[str, Any]] = None
        self._live_trajectory: list[dict[str, Any]] = []
        self._status: str = "idle"  # idle, planning, executing, reflecting, memorizing
        self._current_subtask: Optional[str] = None
        self._subtask_index: int = 0
        self._subtask_total: int = 0

        # Per-subtask metadata (injected memory/skill/tools, toolforge events)
        self._subtasks_meta: list[dict[str, Any]] = []
        # Planner-retrieved SOPs (hidden memory usage point)
        self._plan_sops: list[str] = []
        self._planning_assets: dict = {}
        # Plan-stage scene + hybrid-recall keywords + task-level tags.
        self._scene: str = ""
        self._keywords: list[str] = []
        self._task_tags: dict[str, list[str]] = {}
        # Reflection output (outcome/diagnosis/memory tip/has_ground_truth)
        self._reflection: Optional[dict[str, Any]] = None
        # Aggregated final answer
        self._final_answer: Optional[str] = None
        # Deterministic delivery-contract findings on that answer (see
        # ouroboros/core/delivery.py). None when the dataset declares no contract.
        self._delivery_check: Optional[dict[str, Any]] = None
        self._asset_review: dict[str, Any] = {}
        self._feedback_score: Optional[dict] = None
        self._verifier_score: Optional[dict] = None
        # What this run newly produced (distilled memories / packed skills / synthesized tools)
        self._distilled: dict[str, Any] = {"memories": [], "skills": [], "tools": []}
        # What the Manager actually retired this run (Judge-driven deletions).
        self._retirements: list[dict[str, Any]] = []
        # Periodic cross-task evolution events (pairwise merge / governance),
        # recorded onto whichever task snapshot is current when they fire.
        self._governance_events: list[dict[str, Any]] = []
        # Run-level metrics
        self._token_usage: int = 0
        self._replan_triggered: bool = False

        # Component references for auto-save
        self._memory_vault = None
        self._tool_registry = None
        self._skill_packer = None

        # Auto-save coalescing (see _auto_save). The snapshot exists to feed a
        # timer-polled dashboard, so sub-second writes are invisible to a human
        # yet cost a full synchronous serialize+fsync each. 0 disables the
        # throttle (every call writes), which is what the tests assert against.
        self._min_save_interval: float = _min_save_interval_setting()
        self._last_save_at: float = 0.0
        self._pending_save: bool = False
        # Handle for the timer that lands a coalesced write when no further
        # record_* call arrives (see _schedule_flush). Without it a status update
        # followed by a 60s LLM call would leave the dashboard stale for 60s.
        self._flush_handle: Any = None

    def bind_components(
        self,
        memory_vault=None,
        tool_registry=None,
        skill_packer=None,
    ) -> None:
        """Bind component references for automatic snapshot generation."""
        if memory_vault is not None:
            self._memory_vault = memory_vault
        if tool_registry is not None:
            self._tool_registry = tool_registry
        if skill_packer is not None:
            self._skill_packer = skill_packer

    # ------------------------------------------------------------------
    # Live state updates
    # ------------------------------------------------------------------

    def set_status(self, status: str) -> None:
        """Update the current agent status and auto-save."""
        self._status = status
        self._auto_save()

    def set_dataset(self, dataset: str) -> None:
        """Record which dataset this run belongs to."""
        self._dataset = dataset or ""

    def start_task(self, task_id: str, query: str, context: dict[str, Any] = None) -> None:
        """Record that a new task has started."""
        # A replan retry re-enters run() → start_task() with the SAME task_id on
        # the SHARED snapshot. Preserve the replan flag across that re-entry so a
        # task that only succeeds on retry still records replanned=True (a fresh
        # task with a new id starts clean at False).
        is_replan_reentry = bool(
            self._current_task
            and self._current_task.get("task_id") == task_id
            and self._replan_triggered
        )
        self._current_task = {
            "task_id": task_id,
            "query": query,
            "context": context or {},
            "started_at": now_iso(),
        }
        self._live_trajectory = []
        self._status = "planning"
        self._subtask_index = 0
        self._subtask_total = 0
        # Reset per-run accumulators
        self._subtasks_meta = []
        self._plan_sops = []
        self._planning_assets = {}
        self._scene = ""
        self._keywords = []
        self._task_tags = {}
        self._reflection = None
        self._final_answer = None
        self._delivery_check = None
        self._asset_review = {}
        self._feedback_score = None
        self._verifier_score = None
        self._distilled = {"memories": [], "skills": [], "tools": []}
        self._retirements = []
        self._governance_events = []
        self._token_usage = 0
        self._replan_triggered = is_replan_reentry
        # Unthrottled: this is what publishes the task's row to the dashboard's
        # left rail. Dropping it would hide the task until its next write.
        self._auto_save(force=True)

    def record_planning_assets(self, assets: dict) -> None:
        self._planning_assets = assets
        self._auto_save()

    def record_plan(
        self,
        subtasks: list[dict[str, Any]],
        sops: list[str] = None,
        scene: str = "",
        keywords: list[str] = None,
        task_tags: dict[str, list[str]] = None,
        append: bool = False,
    ) -> None:
        """Record the plan (list of subtasks) and any SOPs the Planner retrieved.

        `scene` is the Manager's one-sentence judgement framing, `keywords` the
        hybrid-recall keywords enumerated at plan stage, and `task_tags` the
        task-level classification tags (empty when tagging is disabled). Each
        subtask dict may carry its own `keywords`/`tags`/`layer` for display.

        Under ROLLING / incremental planning the plan is produced one layer per
        round. `append=False` (round 1) initializes the plan; `append=True`
        (later rounds) APPENDS that round's layer to the existing plan so the
        dashboard sees the whole plan with contiguous index/layer numbering. The
        global subtask total grows accordingly.
        """
        if append and self._current_task and self._current_task.get("plan"):
            self._current_task["plan"].extend(subtasks)
            self._subtask_total = len(self._current_task["plan"])
        else:
            self._subtask_total = len(subtasks)
            if self._current_task:
                self._current_task["plan"] = list(subtasks)
        if sops:
            self._plan_sops = sops
        if scene:
            self._scene = scene
        if keywords:
            self._keywords = list(keywords)
        if task_tags:
            self._task_tags = dict(task_tags)
        self._status = "executing"
        self._auto_save()

    def start_subtask(
        self,
        index: int,
        description: str,
        dependencies: list[int] = None,
        injected_memories: list[dict[str, Any]] = None,
        injected_skills: list[dict[str, Any]] = None,
        injected_tools: list[str] = None,
        curation_reasoning: str = "",
        curation_fallback: bool = False,
        layer: int = 0,
        keywords: list[str] = None,
        tags: dict[str, list[str]] = None,
        assets_observed_at: Optional[str] = None,
    ) -> None:
        """Record that a subtask has started executing, with the resources fed into it.

        `index` is the subtask's GLOBAL 1-based number; `layer` is the parallel
        topological layer it belongs to. `keywords`/`tags` are the MERGED
        (task-level + this subtask's own) recall signals actually used for this
        subtask's delivery, surfaced for the dashboard. Meta is addressed by
        `index` (a repeat call for the same index updates it in place, idempotent
        under replan).
        """
        self._subtask_index = index
        self._current_subtask = description
        existing = self._meta_by_index(index)
        meta = existing if existing is not None else {}
        meta.update({
            "index": index,
            **({"assets_observed_at": assets_observed_at} if assets_observed_at is not None else {}),
            "layer": layer,
            "description": description,
            "dependencies": dependencies or [],
            "injected_memories": injected_memories or [],
            "injected_skills": injected_skills or [],
            "injected_tools": injected_tools,
            "curation_reasoning": curation_reasoning or "",
            "curation_fallback": bool(curation_fallback),
            "keywords": keywords or [],
            "tags": tags or {},
        })
        meta.setdefault("toolforge_events", [])
        meta.setdefault("steps", 0)
        meta.setdefault("result", None)
        if existing is None:
            self._subtasks_meta.append(meta)
        self._auto_save()

    def _meta_by_index(self, index: Optional[int]) -> Optional[dict[str, Any]]:
        """Locate a subtask meta by its global index.

        Falls back to the last meta when no index is given (legacy callers).
        """
        if index is None:
            return self._subtasks_meta[-1] if self._subtasks_meta else None
        for m in self._subtasks_meta:
            if m.get("index") == index:
                return m
        return None

    def record_toolforge_event(
        self, event: dict[str, Any], subtask_index: Optional[int] = None
    ) -> None:
        """Attach a ToolForge synthesis event to the given (or current) subtask."""
        meta = self._meta_by_index(subtask_index)
        if meta is not None:
            meta["toolforge_events"].append(event)
            self._auto_save()

    def end_subtask(
        self,
        result: Optional[str] = None,
        step_count: int = 0,
        subtask_index: Optional[int] = None,
    ) -> None:
        """Record the result of the given (or current) subtask."""
        meta = self._meta_by_index(subtask_index)
        if meta is not None:
            meta["result"] = (result or "")[:1000]
            meta["steps"] = step_count
            self._auto_save()

    def record_subtask_judgement(
        self,
        subtask_outcome: str = "",
        diagnosis: str = "",
        executed_retirements: list[dict[str, Any]] = None,
        asset_verdicts: list[dict[str, Any]] = None,
        handoff: str = "",
        subtask_index: Optional[int] = None,
    ) -> None:
        """Attach the per-subtask Judge inspection + Manager retirements to the
        given (or current) subtask meta.

        `asset_verdicts` is the Judge's full per-asset ruling list (keep/amend
        + per-memory contribution; subtask level never retires). `handoff` is
        the Judge-refined substantive output passed downstream.
        """
        meta = self._meta_by_index(subtask_index)
        if meta is not None:
            meta["subtask_outcome"] = subtask_outcome
            meta["judge_diagnosis"] = diagnosis
            meta["asset_verdicts"] = asset_verdicts or []
            meta["executed_retirements"] = executed_retirements or []
            meta["handoff"] = handoff or ""
            self._auto_save()

    def record_subtask_production(
        self,
        packed_skills: list[dict[str, Any]] = None,
        distilled_lessons: list[dict[str, Any]] = None,
        subtask_index: Optional[int] = None,
    ) -> None:
        """Attach what the Manager PRODUCED for this subtask.

        - `packed_skills`: skills packed from this subtask's clean tool combo.
        - `distilled_lessons`: lessons distilled from this subtask's trajectory
          (the subtask-level memory write).
        """
        meta = self._meta_by_index(subtask_index)
        if meta is not None:
            if packed_skills:
                meta["packed_skills"] = packed_skills
            if distilled_lessons:
                meta["distilled_lessons"] = distilled_lessons
            self._auto_save()

    def record_search_memory(
        self,
        query: str,
        keywords: list[str] = None,
        result: str = "",
        subtask_index: Optional[int] = None,
        memories: Optional[list[dict]] = None,
        timestamp: Optional[str] = None,
    ) -> None:
        """Record a Worker-initiated search_memory call.

        Captures the query/keywords the Worker asked with and the gated lessons
        returned, so the pull is visible per subtask.
        """
        meta = self._meta_by_index(subtask_index)
        if meta is not None:
            meta.setdefault("search_memory_events", []).append({
                "query": query or "",
                "keywords": list(keywords or []),
                "result": (result or "")[:1500],
                "timestamp": timestamp or now_iso(),
                **({"memories": memories} if memories is not None else {}),
            })
            self._auto_save()

    def record_reflection(self, reflection: dict[str, Any]) -> None:
        """Record the Judge's output for this run."""
        self._reflection = reflection
        self._auto_save(force=True)

    def record_final_answer(self, answer: str) -> None:
        """Record the aggregated final answer."""
        self._final_answer = answer
        if self._current_task:
            self._current_task["final_answer"] = (answer or "")[:2000]
        self._auto_save(force=True)

    def record_delivery_check(self, report: dict[str, Any]) -> None:
        """Record the deterministic delivery-contract findings for this run.

        Kept separate from the Judge's reflection because it is MECHANICAL: a
        missing required fence or a required path never touched in the real
        sandbox. Surfacing it makes the "internally success but scored zero"
        divergence visible on the dashboard instead of only in the offline scorer.
        """
        if not report:
            return
        self._delivery_check = report
        if self._current_task:
            self._current_task["delivery_check"] = report
        self._auto_save()

    def record_asset_review(self, review: dict, feedback_score=None, verifier_score=None) -> None:
        self._asset_review = review
        self._feedback_score = feedback_score
        self._verifier_score = verifier_score
        self._auto_save()

    def record_distilled(
        self,
        memories: list[dict[str, Any]] = None,
        skills: list[dict[str, Any]] = None,
        tools: list[dict[str, Any]] = None,
    ) -> None:
        """Record what this run newly produced (distinct from the accumulated pools)."""
        if memories:
            self._distilled["memories"].extend(memories)
        if skills:
            self._distilled["skills"].extend(skills)
        if tools:
            self._distilled["tools"].extend(tools)
        self._auto_save()

    def set_token_usage(self, tokens: int) -> None:
        """Record run-level token usage."""
        self._token_usage = tokens
        self._auto_save()

    def record_retirements(self, retirements: list[dict[str, Any]]) -> None:
        """Record what the Manager actually retired this run (Judge-driven).

        Each entry: {kind, ref, action, evidence}, where action is one of
        retired / cascade_retired / refused_builtin / not_found / failed.
        """
        if retirements:
            self._retirements = list(retirements)
        self._auto_save()

    def set_replan_triggered(self, triggered: bool) -> None:
        """Mark whether a replan/retry was triggered this run."""
        self._replan_triggered = triggered
        self._auto_save()

    def record_governance_event(self, event: dict[str, Any]) -> None:
        """Record one periodic cross-task evolution event.

        Pairwise merge sweeps and memory governance run on a cadence in run_eval
        (not inside any task's control flow); they are attached to whichever task
        snapshot is current when they fire. Each event: {kind, ts, ...fields}.
        """
        if not event:
            return
        event.setdefault("ts", now_iso())
        self._governance_events.append(event)
        self._auto_save()

    def record_step(self, step: dict[str, Any]) -> None:
        """Record a single execution step in the live trajectory.

        The step carries its own global 1-based `subtask_index`, so the
        per-subtask step counter increments on THAT subtask's meta.
        """
        step["timestamp"] = now_iso()
        self._live_trajectory.append(step)
        meta = self._meta_by_index(step.get("subtask_index"))
        if meta is not None:
            meta["steps"] = meta.get("steps", 0) + 1
        self._auto_save()

    def end_task(
        self,
        outcome: str,
        duration: float = 0.0,
        tools_used: list[str] = None,
        memories_retrieved: list[str] = None,
        principles: list[str] = None,
        skills_used: list[str] = None,
    ) -> None:
        """Record that the current task has completed.

        Keeps live_trajectory and current_task visible until next start_task().
        """
        # Mirror run_eval._save_trajectory's filename rule: item_id from context,
        # else first 8 chars of the task_id.
        task_id = self._current_task["task_id"] if self._current_task else ""
        ctx = (self._current_task.get("context") or {}) if self._current_task else {}
        traj_ref = str(ctx.get("item_id", "") or "") or (task_id[:8] if task_id else "")
        self._task_history.append({
            "timestamp": now_iso(),
            "query": self._current_task["query"] if self._current_task else "",
            "task_id": task_id,
            # item_id + dataset locate this task's persisted full trajectory.
            "item_id": traj_ref,
            "dataset": self._dataset,
            "outcome": outcome,
            "tools_used": tools_used or [],
            "memories_retrieved": memories_retrieved or [],
            "skills_used": skills_used or [],
            "principles": principles or [],
            "duration": duration,
            "steps": len(self._live_trajectory),
            "final_answer": (self._final_answer or "")[:1000],
            "diagnosis": (self._reflection or {}).get("diagnosis", ""),
            "token_usage": self._token_usage,
            "distilled_counts": {
                "memories": len(self._distilled["memories"]),
                "skills": len(self._distilled["skills"]),
                "tools": len(self._distilled["tools"]),
            },
        })
        # Keep current_task and live_trajectory visible for dashboard
        # They will be cleared on next start_task()
        self._status = f"done ({outcome})"
        self._current_subtask = None
        self._auto_save(force=True)

    # ------------------------------------------------------------------
    # Snapshot generation
    # ------------------------------------------------------------------

    def generate(
        self,
        memory_vault=None,
        tool_registry=None,
        skill_packer=None,
    ) -> dict[str, Any]:
        """Generate a full state snapshot.

        Args:
            memory_vault: MemoryVault instance (or uses bound reference)
            tool_registry: ToolRegistry instance (or uses bound reference)
            skill_packer: SkillPacker instance (or uses bound reference)

        Returns:
            Complete state dict.
        """
        mv = memory_vault or self._memory_vault
        tr = tool_registry or self._tool_registry
        sp = skill_packer or self._skill_packer

        snapshot = {
            "timestamp": now_iso(),
            "status": self._status,
            "role": self._role_for_status(self._status),
            "dataset": self._dataset,
            "current_task": self._current_task,
            "current_subtask": self._current_subtask,
            "subtask_progress": f"{self._subtask_index}/{self._subtask_total}",
            "live_trajectory": self._live_trajectory,  # full trajectory, no truncation
            "subtasks_meta": self._subtasks_meta,
            "plan_sops": self._plan_sops,
            "planning_assets": self._planning_assets,
            "scene": self._scene,
            "keywords": self._keywords,
            "task_tags": self._task_tags,
            "reflection": self._reflection,
            "final_answer": self._final_answer,
            "delivery_check": self._delivery_check,
            "asset_review": self._asset_review,
            "feedback_score": self._feedback_score,
            "verifier_score": self._verifier_score,
            "distilled": self._distilled,
            "retirements": self._retirements,
            "governance_events": self._governance_events,
            "freeze_assets": self._freeze_state(),
            "run_metrics": {
                "token_usage": self._token_usage,
                "replan_triggered": self._replan_triggered,
            },
            "memories": [],
            "tools": [],
            "skills": [],
            "task_history": self._task_history[-100:],
            "stats": {},
        }

        # Layer 3: Memory — COUNT ONLY, never the payloads. Exporting the payloads
        # means a full-collection Qdrant scroll, and Qdrant's client is synchronous,
        # so it would block the event loop for seconds and stall every concurrent
        # task's LLM stream. count() is a metadata lookup instead. The dashboard
        # overlays the live pool from /api/memories, so payloads are not needed
        # here.
        if mv:
            try:
                snapshot["stats"]["memories"] = {"total": mv.count()}
            except Exception as e:
                logger.warning(f"Failed to read memory count for snapshot: {e}")

        # Layer 1: Tools
        if tr:
            try:
                snapshot["tools"] = tr.export_snapshot()
                snapshot["stats"]["tools"] = tr.stats()
            except Exception as e:
                logger.warning(f"Failed to export tool snapshot: {e}")

        # Layer 2: Skills
        if sp:
            try:
                snapshot["skills"] = sp.export_snapshot()
                snapshot["stats"]["skills"] = sp.stats()
            except Exception as e:
                logger.warning(f"Failed to export skill snapshot: {e}")

        return snapshot

    def save(
        self,
        memory_vault=None,
        tool_registry=None,
        skill_packer=None,
        filename: str = "ouroboros_state.json",
    ) -> Path:
        """Generate and save snapshot to disk.

        When this snapshot was created with a per-task `task_file` (task-level
        concurrency), it writes to that file instead of the shared
        ouroboros_state.json, and also updates its row in the shared navigation index.
        Returns path to the saved file.
        """
        self._last_save_at = time.monotonic()
        self._pending_save = False
        # This write supersedes any coalesced one still armed.
        if self._flush_handle is not None:
            try:
                self._flush_handle.cancel()
            except Exception:  # noqa: BLE001 - a stale handle must not fail a save
                pass
            self._flush_handle = None
        snapshot = self.generate(memory_vault, tool_registry, skill_packer)
        target = self._task_file or filename
        output_path = self._output_dir / target
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(snapshot, indent=2, ensure_ascii=False))
        # Keep the shared task index in sync (navigation only; best-effort).
        if self._index_path is not None:
            try:
                self._update_index(snapshot)
            except Exception as e:
                # Was debug, i.e. invisible under the default INFO root level —
                # so a task silently vanishing from the dashboard's left rail
                # left no trace at all.
                logger.warning(f"Task index update failed (navigation only): {e}")
        return output_path

    def _update_index(self, snapshot: dict[str, Any]) -> None:
        """Upsert this task's row into the shared navigation index file.

        Every concurrent task writes THIS one file, so the read-modify-write goes
        through ``store_file.merge_write_json``: a cross-process lock around the
        whole cycle plus a tmp+os.replace publish. Two things this replaced:

        * ``write_text`` was not atomic, so a kill mid-write (or an external
          reader such as the dashboard) could see a truncated JSON document.
        * an unparsable existing index was swallowed into ``{}`` and then written
          back, erasing every other task's row with no log above debug. Now a
          corrupt index makes this update ABORT — losing one row beats losing the
          whole file, and the reason is logged at warning.
        """
        task = self._current_task or {}
        ctx = task.get("context") or {}
        item_id = str(ctx.get("item_id", "") or "") or (task.get("task_id", "") or "")[:8]
        if not item_id:
            return
        row = {
            "item_id": item_id,
            "task_id": task.get("task_id", ""),
            "query": task.get("query", ""),
            "dataset": self._dataset,
            "status": self._status,
            "role": snapshot.get("role", ""),
            "outcome": (self._reflection or {}).get("outcome", "")
            or (self._status.replace("done (", "").rstrip(")") if self._status.startswith("done") else ""),
            "task_file": self._task_file or "ouroboros_state.json",
            "subtask_progress": snapshot.get("subtask_progress", ""),
            "token_usage": self._token_usage,
            # Whether this task went through at least one replan/retry. The
            # dashboard colors a SUCCESS-after-replan differently (amber) from a
            # first-try success (green), so a human can see recovered tasks at a
            # glance. The shared snapshot's flag stays True across the retry, so
            # a task that succeeded only on retry carries replanned=True here.
            "replanned": bool(self._replan_triggered),
            "updated_at": snapshot.get("timestamp", now_iso()),
        }
        def _merge(current: Any) -> dict[str, Any]:
            if current is None:
                # read_json returns the default both for a MISSING file and for
                # an unparsable one. Only the first may be treated as a fresh
                # index; the second must not be overwritten. We are inside the
                # lock, so this existence check is not racy.
                if self._index_path.exists():
                    raise _IndexUnreadable(
                        f"existing index at {self._index_path} could not be parsed"
                    )
                tasks: list[dict[str, Any]] = []
            elif isinstance(current, dict) and isinstance(current.get("tasks"), list):
                tasks = [t for t in current["tasks"] if isinstance(t, dict)]
            else:
                # Present but unreadable/unexpected shape. read_json already
                # warned for a parse failure; refuse to publish rather than
                # replace someone else's rows with just ours.
                raise _IndexUnreadable(
                    f"existing index at {self._index_path} is not a "
                    f"{{'tasks': [...]}} document"
                )
            # Upsert by item_id (last write wins for this task's row).
            tasks = [t for t in tasks if t.get("item_id") != item_id]
            tasks.append(row)
            return {"timestamp": now_iso(), "dataset": self._dataset, "tasks": tasks}

        self._index_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            merge_write_json(self._index_path, _merge, default=None)
        except _IndexUnreadable as e:
            logger.warning(
                f"Task index NOT updated for item_id={item_id}: {e}. The existing "
                f"file is left untouched (overwriting it would erase every other "
                f"task's row). Fix or delete the index to restore navigation."
            )

    def _auto_save(self, force: bool = False) -> None:
        """Auto-save snapshot using bound component references.

        Coalesced: 21 record_* methods call this, including record_step, so a
        273-step task performed 273 full serialize+fsync cycles of a file that
        reached 2.5MB — all of it synchronous, on the event loop, blocking every
        concurrent task. The dashboard polls on a timer and cannot display more
        than one snapshot per tick, so writes closer together than
        ``_min_save_interval`` are dropped rather than queued.

        ``force=True`` bypasses the throttle for states that must not be lost to
        a dropped write (task end, reflection, final answer). A dropped write is
        superseded either by the next record_* call (each save serializes CURRENT
        state, so one later write catches every skipped one up) or, if none
        arrives, by the timer _schedule_flush arms — the case that matters,
        because record_* calls cluster and are then followed by a minute-long
        LLM await during which the loop is otherwise idle.
        """
        try:
            if not force and self._min_save_interval > 0:
                now = time.monotonic()
                if now - self._last_save_at < self._min_save_interval:
                    self._pending_save = True
                    self._schedule_flush(self._min_save_interval - (now - self._last_save_at))
                    return
            self.save()
        except Exception as e:
            logger.debug(f"Auto-save failed (non-critical): {e}")

    def _schedule_flush(self, delay: float) -> None:
        """Arm a one-shot timer to land a coalesced write.

        Uses the running event loop's ``call_later``, so the write happens on the
        loop when it is next free rather than on a background thread racing the
        writer. No-op when no loop is running (sync tests, check_state) — there
        the next record_* call or the forced terminal write is the flush.
        """
        if self._flush_handle is not None:
            return  # a flush is already armed; it will write CURRENT state
        try:
            import asyncio

            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        self._flush_handle = loop.call_later(max(0.0, delay) + 0.01, self._flush_now)

    def _flush_now(self) -> None:
        """Timer callback: write if a coalesced update is still outstanding."""
        self._flush_handle = None
        if not self._pending_save:
            return
        try:
            self.save()
        except Exception as e:
            logger.debug(f"Coalesced snapshot flush failed (non-critical): {e}")

    @staticmethod
    def _freeze_state() -> dict[str, Any]:
        """Snapshot the current asset-freeze switches for the dashboard.

        Best-effort: returns an empty dict if settings are unavailable.
        """
        try:
            from ouroboros.core.config import get_settings
            fa = get_settings().manager.evolution.freeze_assets
            return {"tools": bool(fa.tools), "skills": bool(fa.skills), "memory": bool(fa.memory)}
        except Exception:  # noqa: BLE001
            return {}

    @staticmethod
    def _role_for_status(status: str) -> str:
        """Map the fine-grained status to the responsible three-role actor.

        - planning / executing -> Worker; reflecting -> Judge;
          memorizing -> Manager; done / idle -> at rest.
        """
        s = str(status or "idle").lower()
        if s.startswith("planning") or s.startswith("executing"):
            return "Worker"
        if s.startswith("reflecting"):
            return "Judge"
        if s.startswith("memorizing"):
            return "Manager"
        if s.startswith("done"):
            return "Done"
        return "Idle"

