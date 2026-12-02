#!/usr/bin/env python3
"""Run evaluation on a registered dataset using the Ouroboros Worker.

Usage:
    python scripts/run_eval.py --dataset lifelong --limit 1
    python scripts/run_eval.py --dataset lifelong --limit 2 --random
    python scripts/run_eval.py --dataset lifelong  # run all cases
"""

from __future__ import annotations

import argparse
import asyncio
import importlib
import json
import logging
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

# Ensure the project root is on the path (package lives at <root>/ouroboros after the
# src/ flattening).
sys.path.insert(0, str(Path(__file__).parent.parent))

from ouroboros.core.clock import now_iso
from ouroboros.core.config import get_settings, get_data_root, get_sea_dir, get_qdrant_collection
from ouroboros.core.embeddings import EmbeddingClient
from ouroboros.core.llm import LLMClient
from ouroboros.core.schemas import TaskOutcome
from ouroboros.dataloader.base import BaseDataLoader
from ouroboros.eval.metrics import MetricsTracker
from ouroboros.evolution.memory_vault import MemoryVault
from ouroboros.evolution.seed_registrar import SeedRegistrar
from ouroboros.evolution.skill_packer import SkillPacker
from ouroboros.evolution.tool_forge import ToolForge
from ouroboros.evolution.tool_registry import ToolRegistry
from ouroboros.core import patch as _patch
from ouroboros.core.verifier import VerifierPolicy
from ouroboros.core import sharding
from ouroboros.observe.state_snapshot import StateSnapshot
from ouroboros.runtime import tool_hooks
from ouroboros.runtime.worker import Worker, Executor

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("ouroboros.run_eval")

# Default seed for `--random` sampling, shared with the dataloader so this
# script and the loader draw from the SAME reproducible stream.
DEFAULT_SAMPLE_SEED = BaseDataLoader.DEFAULT_SAMPLE_SEED


def _dataloader_class(module_path: str) -> type[BaseDataLoader]:
    """The first BaseDataLoader subclass exported by a loader module."""
    module = importlib.import_module(module_path)
    for attr_name in dir(module):
        attr = getattr(module, attr_name)
        if (
            isinstance(attr, type)
            and issubclass(attr, BaseDataLoader)
            and attr is not BaseDataLoader
        ):
            return attr
    raise ImportError(f"No BaseDataLoader subclass found in {module_path}")


def get_dataloader(
    dataset_name: str, data_plane_overrides: dict | None = None
) -> BaseDataLoader:
    """Instantiate the dataloader for a given dataset name.

    `data_plane_overrides` is merged onto the dataset's registered config right
    before the loader is constructed, so a run can point the SAME dataset (same
    asset pool, same patch, same loader) at a different data file. See
    `_data_plane_overrides`.
    """
    settings = get_settings()
    ds_config = settings.datasets.get(dataset_name)
    if ds_config is None:
        available = list(settings.datasets.keys())
        raise ValueError(
            f"Dataset '{dataset_name}' not found. Available: {available}"
        )

    cfg = ds_config.model_dump()
    cfg.update(data_plane_overrides or {})

    # e.g. "patch.lifelong_patch.dataloader.lifelong_loader". Read from the
    # MERGED config so a data-plane `dataloader` override picks the reader; the
    # registered value is the default.
    loader_cls = _dataloader_class(str(cfg.get("dataloader") or ds_config.dataloader))
    return loader_cls(cfg)


# Trajectory filenames fall back to a prefix of task.id when the dataset carries
# no item_id. The length is FIXED at 8 because three other places derive the same
# reference and the dashboard uses it to locate the file on disk
# (StateSnapshot.end_task, dashboard/chat_runner._save_trajectory): lengthening it
# here alone would desync them. 8 hex chars is only 32 bits though, so the stem is
# not a safe identity — _resume_verdict cross-checks the stored task_id instead of
# trusting the filename.
_TASK_ID_STEM_LEN = 8

# Outcomes that count as "done" for --resume. A FAILURE is explicitly NOT done:
# _save_trajectory writes success and failure to the same <item_id>.json, so a
# resume keyed on mere file existence would skip the failures forever — exactly
# the batch a re-run is meant to fix. PARTIAL is likewise re-run: it did not
# reach a success and is the other case worth retrying.
_RESUME_DONE_OUTCOMES = frozenset({TaskOutcome.SUCCESS.value})


def _trajectory_stem(task) -> str:
    """The filename stem `_save_trajectory` uses for this task."""
    item_id = ""
    if isinstance(task.context, dict):
        item_id = str(task.context.get("item_id", "") or "")
    return item_id or task.id[:_TASK_ID_STEM_LEN]


def _stem_is_task_id(task) -> bool:
    """Whether this task's filename stem is an id PREFIX rather than an item_id.

    Only that case can collide, and only there does the stored task_id mean
    anything on resume.
    """
    item_id = ""
    if isinstance(task.context, dict):
        item_id = str(task.context.get("item_id", "") or "")
    return not item_id


def _resume_verdict(task, path: Path) -> bool:
    """Whether `path` proves this task already completed successfully.

    Two guards, both erring towards re-running:

    * OUTCOME, not existence. Success and failure share one filename, so the old
      existence test made every failed item permanently unrunnable.
    * IDENTITY, but ONLY for an id-derived stem. A `task.id[:8]` stem is 32 bits,
      so another task can own the file and the stored task_id is the way to tell.
      An `item_id` stem cannot collide -- it IS the dataset's key -- and checking
      task_id there defeats resume outright: `Task.id` is a fresh uuid4 on every
      load (schemas.py), so it never matches what a previous run stored. Measured
      on skills: the guard rejected all 81 existing trajectories and reported
      "0/87 already succeeded", i.e. it would have re-run the 13 successes too.

    Unreadable / shape-odd / outcome-less files return False. Re-running a task is
    idempotent and merely costs time; wrongly declaring one done removes it from
    the run with no way to notice.
    """
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        logger.warning(
            f"Resume: {path.name} is unreadable ({e}); treating it as NOT done."
        )
        return False
    if not isinstance(data, dict):
        logger.warning(f"Resume: {path.name} is not a trajectory object; NOT done.")
        return False
    stored_id = str(data.get("task_id", "") or "")
    if _stem_is_task_id(task) and stored_id and stored_id != str(task.id):
        logger.warning(
            f"Resume: {path.name} belongs to task_id={stored_id[:12]}..., not "
            f"{str(task.id)[:12]}... (8-char stem collision); re-running."
        )
        return False
    outcome = data.get("outcome")
    if not isinstance(outcome, str) or not outcome:
        logger.warning(
            f"Resume: {path.name} carries no outcome; treating it as NOT done."
        )
        return False
    return outcome.strip().lower() in _RESUME_DONE_OUTCOMES


def _filter_resumable(tasks: list, traj_dir: Path, label: str) -> list:
    """Drop the tasks whose trajectory proves a completed (successful) run.

    Single implementation shared by both selection paths (explicit item list and
    full set), so the two cannot diverge.
    """
    remaining = []
    done = redo = 0
    for task in tasks:
        path = traj_dir / f"{_trajectory_stem(task)}.json"
        if not path.exists():
            remaining.append(task)
            continue
        if _resume_verdict(task, path):
            done += 1
            continue
        redo += 1
        remaining.append(task)
    logger.info(
        f"{label}: {done}/{len(tasks)} already succeeded, {len(remaining)} to run "
        f"({redo} of them are re-runs of a non-success result)."
    )
    return remaining


def _save_trajectory(
    dataset_name: str, task, experience, attempt: int = 0,
    traj_dirname: str = "trajectories",
    run_meta: dict | None = None,
    results_base: Path | None = None,
) -> None:
    """Save full trajectory to a JSON file for inspection.

    attempt > 0 writes a separate `<item_id>.attemptN.json` file, preserving
    FAILED attempts that a replan retry would otherwise discard.

    `traj_dirname` selects the subfolder under results/<dataset>/, so a frozen
    re-run can write to its own dir instead of clobbering an existing one.
    `results_base` replaces results/<dataset>/ when the dataset declares a
    results_subdir (see _results_base).

    `run_meta` carries the selection parameters that decided WHICH items this
    run touched (seed/limit/random). Without it a sampled run cannot be
    reproduced after the fact — the seed would live only in the shell history.
    """
    base = results_base or (get_data_root() / "results" / dataset_name)
    traj_dir = base / traj_dirname
    traj_dir.mkdir(parents=True, exist_ok=True)

    item_id = _trajectory_stem(task)
    filename = f"{item_id}.attempt{attempt}.json" if attempt else f"{item_id}.json"

    saved_context = dict(task.context or {})
    if "_asset_attempt_id" in saved_context:
        saved_context["_asset_attempt_id"] = experience.id
    traj_data = {
        "task_id": task.id,
        "experience_id": experience.id,
        "item_id": item_id,
        # Reproducibility record for the SELECTION that produced this run.
        "run_meta": dict(run_meta or {}),
        "query": task.query,
        "context": saved_context,
        "outcome": experience.outcome.value,
        # pass@1 kept SEPARATE from the final outcome. `outcome` may have improved
        # through replans; `first_attempt_outcome` is attempt 1's grade and never
        # changes, which is the figure comparable to a protocol that allows no
        # retries. `attempts` says how many whole-task tries produced `outcome`.
        "first_attempt_outcome": experience.first_attempt_outcome,
        "attempts": experience.attempts,
        # The objective score for this item, WITH its status, so a reader can tell
        # "scored 0" from "no verifier for this item" from "the scorer broke".
        # None => the reward was not in the loop (see run_meta for why).
        "verifier_score": experience.verifier_score,
        "feedback_score": experience.feedback_score,
        "asset_review": experience.asset_review,
        "duration_seconds": experience.duration_seconds,
        "token_usage": experience.token_usage,
        "prompt_tokens": experience.prompt_tokens,
        "completion_tokens": experience.completion_tokens,
        "reasoning_tokens": experience.reasoning_tokens,
        "accounted_tokens": experience.accounted_tokens,
        "all_attempt_prompt_tokens": experience.all_attempt_prompt_tokens,
        "all_attempt_completion_tokens": experience.all_attempt_completion_tokens,
        "all_attempt_reasoning_tokens": experience.all_attempt_reasoning_tokens,
        "all_attempt_accounted_tokens": experience.all_attempt_accounted_tokens,
        "attempt_costs": experience.attempt_costs,
        # LLM latency profiling: which role (executor/judge/curation/distill/...)
        # dominated wall time this task. phase_stats is the aggregate; llm_calls
        # is the raw per-call log in order (for spotting outliers).
        "llm_phase_stats": experience.llm_phase_stats,
        "llm_calls": experience.llm_calls,
        "final_answer": experience.final_answer,
        # Task-level grade reasoning (success/failure only).
        "diagnosis": experience.diagnosis,
        # Deterministic delivery-contract findings on final_answer (missing
        # required artifact / required path never touched in the real sandbox).
        "delivery_check": experience.delivery_check,
        # Plan-stage scene (LLM's one-sentence framing of the task).
        "scene": experience.scene,
        # Hybrid-recall keywords enumerated at plan stage (drive keyword recall).
        "keywords": experience.keywords,
        # Task-level classification tags (bias same-tag recall; empty if disabled).
        "task_tags": experience.task_tags,
        # Task-level reusable failure tip (written to memory + fed to replan).
        "grade_memory": experience.grade_memory,
        "distilled_principles": experience.distilled_principles,
        # Asset cleanup happens per-subtask now: each subtask_records entry
        # carries its own subtask_outcome / diagnosis / error_attribution /
        # asset_verdicts / executed_retirements. executed_retirements is also
        # aggregated here for a quick view of everything retired this run.
        "executed_retirements": experience.executed_retirements,
        # Periodic cross-task evolution events triggered by this task (11.2/11.4).
        "governance_events": experience.governance_events,
        # Skills/tools created from this task after it passed.
        "asset_production": experience.asset_production,
        "subtask_records": experience.subtask_records,
        "planner_records": experience.planner_records,
        "planning_assets": experience.planning_assets,
        "trajectory": experience.trajectory,
    }

    output_path = traj_dir / filename
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(traj_data, indent=2, ensure_ascii=False, default=str)
    )
    logger.info(f"Trajectory saved to {output_path}")


def _suppressed_tool_names(registrars: list) -> set[str]:
    """Union of every registrar's tool-suppression manifest.

    Suppression is effectively GLOBAL for a run: the active patch suppresses a
    name (e.g. a patch retires the core's ``web_search``), and once
    ``_enforce_suppression`` removes it the tool is gone from the pool no matter
    which base_SOP declared it. So presence checks must be evaluated against the
    union, or the core registrar would demand a tool the patch deliberately
    retired.
    """
    names: set[str] = set()
    for registrar in registrars:
        try:
            names |= set(getattr(registrar, "_suppressed", {}).get("tools", set()))
        except Exception:  # noqa: BLE001
            continue
    return names


def _preflight_seed_tool_presence(
    registry: ToolRegistry,
    registrars: list,
    required_tools: set[str],
) -> None:
    """Assert every seed tool the run DEPENDS ON is actually in the registry.

    The existing code_path check is forward-only ("entries point at real files").
    It cannot see the worse failure: an entry vanishing outright, so the task
    prompt tells the agent to use a tool that is not in the pool and every call
    returns "Unknown tool" (see core/store_file.py for how the entry disappears).
    Silent capability loss is worse than a crash, so this is FATAL: with merge
    writes and the SeedRegistrar restore in place, hitting it means something new
    is wrong and the run should not burn hundreds of tasks.

    ``required_tools`` additionally covers tools a DATALOADER's prompt names, which
    may live in any base_dir; a missing one is the same class of silent mismatch.
    """
    expected: set[str] = set()
    for registrar in registrars:
        try:
            expected |= registrar.expected_tool_names()
        except Exception as e:  # noqa: BLE001
            logger.warning(f"Preflight: cannot enumerate seed tools: {e}")
    expected |= set(required_tools or set())
    # A tool suppressed by ANY active manifest is absent on purpose. Each
    # registrar only knows its own base_dir's manifest, so the core one would
    # otherwise insist on a tool the patch retired.
    expected -= _suppressed_tool_names(registrars)
    if not expected:
        return
    present = {t.name for t in registry.list_all()}
    missing = sorted(expected - present)
    if missing:
        raise RuntimeError(
            "PREFLIGHT FATAL: seed tool(s) declared by base_SOP/dataloader are NOT "
            f"in the tool registry: {missing}. The pool lost them (a concurrent "
            "full-table overwrite is the known cause) and self-healing did not "
            "restore them. Re-run with --reset for this dataset, or investigate "
            "ouroboros/core/store_file.py. Refusing to run: the task prompts "
            "reference these tools, so every call would return 'Unknown tool'."
        )
    logger.info(f"Preflight: all {len(expected)} declared seed tool(s) present ✓")


def _preflight_tool_code_paths(registry: ToolRegistry) -> None:
    """Assert every non-native tool's registered spec file still exists.

    Distinct from the capability probes below: a tool can be present, keyed and
    funded and still fail at exec time with "tool code not found" because its spec
    file moved (e.g. into a patch's base_SOP). SeedRegistrar heals that on startup;
    this catches any residue so it fails fast instead of silently killing every
    call to that tool.
    """
    missing = [
        f"{t.name} -> {t.code_path}"
        for t in registry.list_all()
        if getattr(t, "code_path", None) and not Path(t.code_path).exists()
    ]
    if missing:
        raise RuntimeError(
            "PREFLIGHT FATAL: registered tool code_path(s) missing on disk: "
            f"{missing}. The spec file(s) likely moved; run with --reset or "
            "let SeedRegistrar heal them, then retry."
        )


def _preflight_tool_capabilities(
    registry: ToolRegistry, required_tools: set[str]
) -> None:
    """Probe every seed tool that declares a ``preflight()``, then rule on it.

    The probes themselves live in the TOOLS (see ouroboros.runtime.tool_hooks):
    only a tool knows what "reachable" means for it, including its own fallback
    ladder. The core carried them before, which meant one domain's search endpoint,
    model name and auth header sat in this script — and the blast radius was wrong
    both ways: a dataset that never searches still reported a missing key as an
    issue, and a dead search backend aborted its run outright.

    FATALITY is the RUN's call, and it keys off the same ``required_tools`` the
    presence check uses: a tool the dataloader declares the task cannot be done
    without is fatal, anything else is a warning. So a broken search backend stops
    a run whose loader requires search (it cannot investigate without it) and merely warns on a
    SkillsBench run (which never searches).
    """
    report = tool_hooks.run_preflight(registry.list_all(), required_tools)
    for result in report.results:
        if result.ok:
            logger.info(f"Preflight: {result} ✓")
        else:
            logger.warning(f"Preflight issue: {result}")
    if report.fatal:
        raise RuntimeError(
            "PREFLIGHT FATAL: this dataset declares it cannot run without "
            f"{[r.tool for r in report.fatal]}, and their backends are "
            f"unreachable: {[str(r) for r in report.fatal]}. Fix API keys/network "
            "before running to avoid polluting memory with 'tool unavailable' "
            "lessons."
        )
    if not report.results:
        logger.info("Preflight: no registered tool declares an external probe.")


# The completed-task counter and the sweep claims derived from it now live in
# ouroboros.core.sharding, because the increment has to be a cross-process
# read-modify-write: a plain write of an in-memory int let every shard keep a
# private tally, and `count % interval == 0` would then fire an arbitrary number
# of times. One of those sweeps bulk-deletes assets, so that was a correctness
# bug rather than a cosmetic one. Unsharded runs go through the same path and
# behave as before.
_load_completed_count = sharding.load_completed_count


def _count_retrievals(experience) -> int:
    """Retrieval ACTIONS in an episode, not assets returned.

    Two things count as one action: a subtask whose plan-time injection returned
    at least one asset, and each explicit ``search_memory`` call the Worker made.
    Counting assets instead would inflate this by ~4x (a single injection carries
    up to `max_inject_memory` items) and stop being comparable to
    `tool_invocations` next to it in the same row.
    """
    total = 0
    for record in getattr(experience, "subtask_records", None) or []:
        if not isinstance(record, dict):
            continue
        injected = (
            len(record.get("injected_memories") or [])
            + len(record.get("injected_skills") or [])
            + len(record.get("injected_tools") or [])
        )
        total += 1 if injected else 0
        total += len(record.get("search_memory_events") or [])
    return total


def _count_tools_created(experience) -> int:
    """Tools successfully forged from an episode (failed forges excluded)."""
    production = getattr(experience, "asset_production", None) or {}
    return sum(
        1 for event in production.get("tools", []) or []
        if isinstance(event, dict) and event.get("status") == "success"
    )


def _apply_profile_overrides(settings, config_overlay: Path | None,
                             canary_profile: str | None) -> None:
    """Apply --canary-profile, then --config-overlay (which wins), in place.

    An opt-in CLI seam rather than a second default configuration source.
    """
    overlay_data: dict | None = None
    if canary_profile is not None:
        manifest_path = Path(__file__).resolve().parent.parent / "configs" / "canary_combos.yaml"
        import yaml
        manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8")) or {}
        profile = (manifest.get("profiles") or {}).get(canary_profile)
        if not isinstance(profile, dict) or not isinstance(profile.get("overrides"), dict):
            raise ValueError(
                f"Canary profile {canary_profile!r} has no mapping overrides in {manifest_path}"
            )
        overlay_data = profile["overrides"]
        logger.info(f"Selected canary profile '{canary_profile}' from {manifest_path}.")
    if config_overlay is not None:
        import yaml
        try:
            overlay_data = yaml.safe_load(config_overlay.read_text(encoding="utf-8")) or {}
        except (OSError, UnicodeError, yaml.YAMLError) as exc:
            raise ValueError(f"Could not load config overlay {config_overlay}: {exc}") from exc
    if overlay_data is not None:
        if not isinstance(overlay_data, dict):
            raise ValueError(f"Config overlay must be a YAML mapping: {config_overlay}")
        from ouroboros.core.config import apply_config_overrides
        apply_config_overrides(overlay_data, settings)
        logger.info("Applied explicit runtime profile overrides.")


def _results_base(dataset_name: str) -> Path:
    """results/<dataset>/ by default; results/<results_subdir>/<model tag>/ when
    the dataset declares a results_subdir (see config.get_results_dir)."""
    from ouroboros.core.config import get_results_dir
    return get_results_dir(dataset_name, data_root=get_data_root())


def _uses_results_subdir(dataset_name: str) -> bool:
    ds = get_settings().datasets.get(dataset_name)
    return bool(ds is not None and ds.results_subdir)


def _eval_csv_dir(dataset_name: str, results_base: Path, traj_dirname: str) -> Path:
    """Directory of eval.csv. OURO_EVAL_CSV_ROOT wins; a results_subdir dataset
    writes it inside the run's own trajectory dir, so each run owns its CSV;
    otherwise the legacy results/<dataset>/ (shared by every run of it)."""
    csv_root = os.environ.get("OURO_EVAL_CSV_ROOT", "").strip()
    if csv_root:
        return Path(csv_root).expanduser().resolve() / dataset_name
    if _uses_results_subdir(dataset_name):
        return results_base / traj_dirname
    return results_base


def _configure_for_dataset(dataset_name: str, config_overlay: Path | None = None,
                           canary_profile: str | None = None):
    """Settings exactly as a run of this dataset would see them (patch + profile
    + env), for the callers that only need to know where its outputs live."""
    from ouroboros.core.config import configure_dataset_settings, apply_environment_overrides
    settings, _ = configure_dataset_settings(dataset_name)
    _apply_profile_overrides(settings, config_overlay, canary_profile)
    apply_environment_overrides(settings)
    return settings


def _data_plane_overrides(
    dataset_name: str,
    csv_override: Path | None,
    cache_dir_override: Path | None,
    dataloader_override: str | None = None,
) -> dict:
    """Resolve --csv/--cache-dir/--dataloader into a dataset-config patch (or {}).

    Delegated to the loader class because only the loader knows which of its
    config keys are caches beside the data file. Validation happens HERE, at the
    top of the run, so a typo'd path fails before the embedding model loads and
    Qdrant is contacted.

    `dataloader_override` belongs on this plane for the same reason `--csv` does:
    it selects how a file is READ, not which asset pool is written. Two datasets
    can share one pool while shipping incompatible readers — a cgur pool's
    weekly loader needs a `sample_date` column to bucket by week, and handed a
    CSV without one it drops every row as bad-date. Swapping the reader keeps the
    run in the pool it belongs to instead of cloning the pool to fit the reader.
    """
    if (csv_override is None and cache_dir_override is None
            and dataloader_override is None):
        return {}
    settings = get_settings()
    ds_config = settings.datasets.get(dataset_name)
    if ds_config is None:
        available = list(settings.datasets.keys())
        raise ValueError(f"Dataset '{dataset_name}' not found. Available: {available}")

    csv_path = None
    if csv_override is not None:
        # CWD-relative, NOT configs/-relative like the registered csv_path: the
        # value comes from a shell, where a relative path means what the shell
        # means by it.
        csv_path = Path(csv_override).expanduser().resolve()
        if not csv_path.is_file():
            raise FileNotFoundError(
                f"--csv not found: {csv_path} (relative paths resolve against "
                f"the current directory, {Path.cwd()})"
            )
    cache_path = None
    if cache_dir_override is not None:
        cache_path = Path(cache_dir_override).expanduser().resolve()
        if cache_path.exists() and not cache_path.is_dir():
            raise NotADirectoryError(f"--cache-dir is not a directory: {cache_path}")

    # The overriding loader, if any, resolves the cache/data-file keys below:
    # they are ITS config keys, so asking the registered loader would compute the
    # wrong ones. Import failure raises here, before any expensive setup.
    loader_path = dataloader_override or str(ds_config.dataloader)
    loader_cls = _dataloader_class(loader_path)
    if cache_path is not None and not loader_cls.CACHE_DIR_KEYS:
        raise ValueError(
            f"--cache-dir does not apply to dataset '{dataset_name}': its "
            f"loader ({loader_cls.__name__}) declares no cache dirs."
        )
    overrides = loader_cls.data_plane_overrides(
        ds_config.model_dump(), data_file=csv_path, cache_dir=cache_path
    )
    if dataloader_override is not None:
        overrides["dataloader"] = dataloader_override
    return overrides


async def run_eval(
    dataset_name: str,
    limit: int | None = None,
    random: bool = False,
    seed: int = DEFAULT_SAMPLE_SEED,
    resume: bool = False,
    items: list[str] | None = None,
    frozen: bool = False,
    frozen_asset_gt: bool = False,
    traj_dirname_override: str | None = None,
    config_overlay: Path | None = None,
    canary_profile: str | None = None,
    csv_override: Path | None = None,
    cache_dir_override: Path | None = None,
    dataloader_override: str | None = None,
    shard: sharding.ShardIdentity | None = None,
) -> None:
    """Run the evaluation loop.

    `shard` restricts this process to one stride of the task list, for when a
    run is spread across several processes to escape the single-process GIL
    ceiling (see ouroboros.core.sharding). The default — and `count == 1` — is
    the ordinary whole-list single-process run. Sharding changes only WHICH
    tasks this process takes and WHERE its metrics CSV lands; the asset pool,
    the patch and the trajectory directory are shared with every sibling shard.

    `csv_override` / `cache_dir_override` move the DATA PLANE only — the asset
    pool stays the one belonging to `dataset_name` (see `_data_plane_overrides`),
    and both values are recorded in run_meta and eval.csv so a results dir is
    never ambiguous about which data file produced it.

    Every dataset is evaluated as ONE whole set; there is no train/test split.
    `frozen` requests FROZEN/READ-ONLY mode — the Manager makes NO asset
    mutations (no writes, retires, amends, scoring, feedback, merge, or
    governance) and the Judge receives NO ground_truth (so it cannot leak the
    label and grades by independent judgement). Pair it with
    `traj_dirname_override` to keep a frozen run's predictions in their own
    folder.

    When `resume` is True, an item is skipped only when its trajectory on disk
    records a SUCCESS. Failures live in the SAME `<item_id>.json` as successes,
    so skipping on mere file existence made a failed item unrunnable forever;
    `limit` is applied to the REMAINING items so e.g. `--resume --limit 5` runs
    the next 5 cases that have not yet succeeded.

    `seed` seeds the `random=True` sample. The full-set selection inside the
    loader uses a dedicated Random instance, so the same seed always picks the
    same cases; the seed is
    stamped into each trajectory's `run_meta` and eval.csv so a past run's
    selection can be reconstructed.

    When `items` is given, ONLY those specific cases (matched by their dataset
    identifier, e.g. item_id) are considered — `limit`/`random` are ignored
    since the item list already defines exactly what to run (and in what order).
    If `resume` is also set, any of those requested items that already have a
    trajectory on disk are skipped (run only the not-yet-done ones from the
    list). Datasets whose tasks carry no identifier do not support this and
    raise loudly.
    """
    # Data-plane overrides FIRST: they only need config, and validating them
    # here means a bad --csv fails in milliseconds instead of after the
    # embedding model has loaded and Qdrant has been contacted.
    plane_overrides = _data_plane_overrides(
        dataset_name, csv_override, cache_dir_override, dataloader_override
    )
    if plane_overrides:
        logger.info(
            "Data-plane override (asset pool UNCHANGED, still "
            f"'{dataset_name}'): {plane_overrides}"
        )

    # Activate the dataset's domain patch (if any) BEFORE anything reads prompts
    # or memory tags. The patch supplies domain prompt addendums (spliced into
    # core prompts via ouroboros.core.patch), an optional extra seed asset dir, and an
    # optional memory-tag taxonomy. No patch declared => core stays task-agnostic.
    from ouroboros.core import patch as _patch
    from ouroboros.core.config import configure_dataset_settings, apply_environment_overrides
    settings, _patch_info = configure_dataset_settings(dataset_name)
    if _patch_info is not None:
        logger.info(f"Activated domain patch '{_patch_info.name}' for dataset '{dataset_name}'.")

    # A canary profile may supply a small YAML overlay. Apply it after the
    # dataset patch so the explicitly selected profile wins, and before any
    # Worker/Manager/Judge instance snapshots settings.
    selected_overlay = config_overlay
    _apply_profile_overrides(settings, config_overlay, canary_profile)
    apply_environment_overrides(settings)
    # Where this run's outputs go. Resolved only now, because a results_subdir
    # dataset files runs under the role models in effect AFTER the overlay.
    results_base = _results_base(dataset_name)

    # Load tasks
    loader = get_dataloader(dataset_name, plane_overrides)

    # Both shuffle sites draw from this seed, so `--random` is reproducible and
    # the sample is a function of (--seed, --limit) alone.
    loader.set_sample_seed(seed)

    # A FROZEN run evolves nothing, hands the Judge no ground_truth, and is the
    # read-only measurement condition. It is requested explicitly; no dataset
    # derives it from a split name, because no dataset is split.
    frozen_mode = frozen
    traj_dirname = "trajectories"

    # A frozen re-run should write to its own dir rather than clobber the
    # evolving run's trajectories, which is what this override is for.
    if traj_dirname_override:
        traj_dirname = traj_dirname_override
        logger.info(f"Output folder overridden -> {results_base / traj_dirname}/")

    # Item retrieval takes precedence: load the full set, then keep only the
    # requested ids (preserving the user-requested order). limit/random are not
    # applied on top of an explicit item list — the list IS the plan.
    if items:
        all_tasks = loader.load(limit=None, random=False)
        if not all_tasks:
            logger.error("No tasks loaded. Check dataset configuration.")
            return
        tasks, missing = loader.filter_by_items(all_tasks, items)
        if missing:
            logger.warning(f"Requested items not found (skipped): {missing}")
        if not tasks:
            logger.error(
                f"None of the requested items exist in dataset '{dataset_name}'."
            )
            return
        # With --resume, drop the requested items that already have a trajectory
        # on disk (= completed with a result). The explicit list still bounds
        # WHICH items are considered; resume just skips the already-done ones.
        if resume:
            traj_dir = results_base / traj_dirname
            tasks = _filter_resumable(tasks, traj_dir, "Resume (item list)")
            if not tasks:
                logger.info("Resume: nothing left to run. All requested items already done.")
                return
        logger.info(f"Running {len(tasks)} case(s) from dataset '{dataset_name}'")
    else:
        # When resuming we must filter BEFORE applying limit, so load all first
        # and apply the limit ourselves to the not-yet-done remainder.
        tasks = loader.load(limit=None if resume else limit, random=random)

        if not tasks:
            logger.error("No tasks loaded. Check dataset configuration.")
            return

        # Resume: drop items whose trajectory shows a SUCCESS, then apply the
        # limit to what's left. Failures are deliberately kept in the run — see
        # _filter_resumable / _RESUME_DONE_OUTCOMES.
        if resume:
            traj_dir = results_base / traj_dirname
            tasks = _filter_resumable(tasks, traj_dir, "Resume")
            if limit is not None and limit > 0:
                tasks = tasks[:limit]
            if not tasks:
                logger.info("Resume: nothing left to run. All targeted items already done.")
                return

    # A FROZEN run is READ-ONLY and the Judge must NOT see the answer.
    # Strip ground_truth from every task here (generic, task-agnostic): the
    # Judge's grade_task/inspect_subtask are already None-safe and degrade to
    # independent judgement. Offline metrics (calc_metrics) read the CSV
    # directly, so hiding GT from the Judge does not affect scoring.
    # --frozen-asset-gt keeps the answer for the asset pass (5.2) only, so a
    # frozen run can still mark harmful assets; answers are still graded blind.
    if frozen_mode:
        for t in tasks:
            if frozen_asset_gt:
                t.asset_ground_truth = t.ground_truth
            t.ground_truth = None
        if frozen_asset_gt:
            logger.info("Frozen: ground truth goes to the Judge's asset pass only")

    logger.info(f"Loaded {len(tasks)} tasks from dataset '{dataset_name}'")

    # Shard LAST: every shard independently derives the same full list (same
    # loader, same seed, same resume filter, same limit) and then takes a
    # disjoint stride of it. Doing it here rather than earlier is what makes the
    # split agree across processes without them having to talk — and it keeps
    # `--limit N` meaning "N tasks in total", not "N per shard".
    shard = shard or sharding.ShardIdentity()
    if shard.enabled:
        _total = len(tasks)
        tasks = sharding.select_shard(tasks, shard)
        logger.info(
            f"Sharding: {shard.label()} takes {len(tasks)} of {_total} task(s) "
            f"(stride {shard.index}::{shard.count})."
        )
        if not tasks:
            logger.info(f"{shard.label()}: no tasks in this stride; nothing to do.")
            return

    # Selection provenance, stamped onto every trajectory and every eval.csv row.
    # `sample_seed` is only MEANINGFUL when random sampling actually happened, so
    # it is recorded as None otherwise rather than implying a shuffle occurred.
    run_meta = {
        "dataset": dataset_name,
        "limit": limit,
        "random": bool(random),
        "sample_seed": seed if random else None,
        "resume": bool(resume),
        "explicit_items": bool(items),
        "frozen": bool(frozen_mode),
        "traj_dirname": traj_dirname,
        # WHICH data file this run actually read. Empty means "the dataset's
        # registered one". Without it a results dir cannot be attributed to a
        # CSV, since --csv keeps the dataset name (and thus the output path)
        # identical.
        "csv_override": str(plane_overrides.get("csv_path") or ""),
        # Which reader parsed that file. Empty means the dataset's registered
        # one; a value means the pool and the reader came from different
        # datasets, which a results dir otherwise could not record.
        "dataloader_override": str(dataloader_override or ""),
        "cache_dir_override": str(cache_dir_override or ""),
        "text_cache_dir": str(plane_overrides.get("text_cache_dir") or ""),
        # WHICH settings overlay shaped this run. A no-assets control arm is
        # created by an overlay that zeroes the retrieval budgets, and without
        # this the two arms' trajectories differ in no recorded field — the
        # isolation had to be reconstructed from injected_memories counts.
        "config_overlay": str(selected_overlay or ""),
        "canary_profile": str(canary_profile or ""),
        # The replan budget IN EFFECT for this run. Upstream SkillsBench states
        # "No retries for main conditions", while this framework's skills patch
        # sets 2, so the number a run actually used has to be on the artifact —
        # otherwise a reported figure cannot be placed against upstream's protocol.
        "max_task_replans": int(get_settings().runtime.max_task_replans),
        # Which process of a sharded run produced this artifact. shard_count 1 is
        # an ordinary single-process run. Recorded because the concurrency a task
        # ran under changes its latency profile, and a trajectory otherwise
        # carries no trace of how many siblings were competing with it.
        "shard_index": shard.index,
        "shard_count": shard.count,
        "run_id": shard.run_id,
        "max_parallel_tasks": int(get_settings().runtime.max_parallel_tasks),
    }

    # Is the objective verifier reward in the loop for THIS run? Resolved ONCE
    # here (not per task) and merged into run_meta, so every trajectory and every
    # metrics row carries the answer. The scorer itself is supplied by the active
    # dataset patch; the core never knows a benchmark's grading protocol.
    verifier_impl = _patch.verifier()
    verifier_policy = VerifierPolicy.resolve(
        get_settings().verifier, frozen=frozen_mode, verifier=verifier_impl,
    )
    run_meta.update(verifier_policy.as_provenance())
    if verifier_policy.in_loop:
        logger.info(
            f"Verifier reward IS in the loop (verifier={verifier_policy.verifier_id!r}). "
            f"The Judge's asset rulings are anchored on the objective score for "
            f"these items."
        )
    else:
        logger.info(
            f"Verifier reward is NOT in the loop ({verifier_policy.blocked_reason}); "
            f"the Judge is trajectory-only for this run."
        )
    if random:
        logger.info(f"Random sampling ON with seed={seed} (reproducible selection).")

    # Initialize components
    llm = LLMClient()
    # One shared embedding client (loads the sentence-transformers model once)
    # used by both MemoryVault and SkillPacker — avoids loading the ~80MB model
    # twice and keeps per-run startup/footprint low.
    embedding = EmbeddingClient()
    # Fail-fast: memory/skill retrieval is a core capability. If embedding is
    # broken (e.g. a transformers downgrade from the agent's pip_install),
    # refuse to start rather than silently run with 0% memory injection.
    await embedding.health_check()

    # Persistent state directory — isolated PER DATASET so running e.g.
    # 'lifelong' never reads/overwrites the assets evolved for 'skills'.
    # File assets live under .sea/<dataset>/; the Qdrant memory pool is isolated
    # by a per-dataset collection name (the single shared server holds one
    # storage dir, so isolation is by collection, not directory).
    sea_dir = get_sea_dir(dataset_name)
    sea_dir.mkdir(parents=True, exist_ok=True)
    memories_collection = get_qdrant_collection(
        get_settings().vector_store.collection_memories, dataset_name
    )

    # Layer 1: Tool Registry + ToolForge
    registry = ToolRegistry(data_dir=str(sea_dir / "tools"))
    registry.register_builtins()
    # register_builtins() legitimately persists the engine-native entries; from
    # here on a frozen run must not write RAW USAGE counters, so arm the guard
    # after it. Contribution markers are exempt by design (see
    # ToolRegistry.set_usage_readonly) — a frozen run is measurable, not silent.
    registry.set_usage_readonly(frozen_mode)
    tool_forge = ToolForge(registry=registry, llm_client=llm)

    # Layer 2: SkillPacker
    skill_packer = SkillPacker(
        data_dir=str(sea_dir / "skills"), llm_client=llm, embedding_client=embedding
    )

    # Layer 3: MemoryVault — data_path comes from config (vector_store.path);
    # collection is namespaced by dataset for isolation.
    memory_vault = MemoryVault(
        llm_client=llm, embedding_client=embedding, collection_name=memories_collection
    )

    # Pre-register human-provided seed assets (cold-start priors) from base_SOP/.
    # Idempotent (marker in .sea/); coexists with runtime-evolved assets and is
    # tagged provenance=base. This is the generic seed mechanism, not a per-task
    # patch — the CORE base_SOP holds only task-agnostic capabilities (generic
    # web search / fetch / file / python / pip). Domain seed assets (e.g. domain
    # skills + chunked domain memory) ship in the active patch's seed dir,
    # registered separately below.
    SeedRegistrar.reset_suppression_scope()
    seed_registrar = SeedRegistrar(
        tool_registry=registry,
        skill_packer=skill_packer,
        memory_vault=memory_vault,
        state_dir=str(sea_dir),
    )
    # CONSTRUCT the active patch's registrar (its own marker, so it does not
    # collide with the core seeds) BEFORE registering anything. Construction loads
    # each suppression manifest and publishes it process-wide, and suppression is
    # global once enforced. Registering core first would make it "restore" a tool
    # THIS patch suppresses, which the patch then removes again — two pointless
    # registry writes per startup plus a log line claiming a loss that never
    # happened. No patch or no seed_dir => core only.
    _seed_registrars = [seed_registrar]
    patch_seed_registrar = None
    if _patch_info is not None and _patch_info.seed_dir:
        try:
            patch_seed_registrar = SeedRegistrar(
                tool_registry=registry,
                skill_packer=skill_packer,
                memory_vault=memory_vault,
                base_dir=_patch_info.seed_dir,
                state_dir=str(sea_dir),
            )
            _seed_registrars.append(patch_seed_registrar)
        except Exception as e:
            logger.warning(f"Patch seed registrar construction failed (continuing): {e}")

    try:
        seed_report = await seed_registrar.register_all()
        logger.info(f"Seed registration (core): {seed_report}")
    except Exception as e:
        logger.warning(f"Seed registration failed (continuing): {e}")

    if patch_seed_registrar is not None:
        try:
            patch_seed_report = await patch_seed_registrar.register_all()
            logger.info(f"Seed registration (patch '{_patch_info.name}'): {patch_seed_report}")
        except Exception as e:
            logger.warning(f"Patch seed registration failed (continuing): {e}")

    # After BOTH SeedRegistrars (core + active patch) have run — so anything
    # that COULD be healed already was — prune any BASE seed tool whose spec file
    # no longer resolves anywhere. A warm pool can hold an entry pointing into
    # another patch's base_SOP, which neither base_dir this dataset loads can heal
    # and which would otherwise make the preflight FATAL on a missing code_path.
    # Scoped to provenance==base tools with a dangling code_path; evolved tools and
    # native builtins are untouched.
    pruned_orphans = SeedRegistrar.prune_dead_seed_tools(registry)
    if pruned_orphans:
        logger.info(f"Pruned orphaned base seed tools (moved to another patch): {pruned_orphans}")

    # Fail-fast: every seed tool the base_SOP dirs ship AND every tool the
    # dataloader's prompts name must actually be in the pool. Catches silent
    # capability loss before it costs a whole batch.
    _required_tools: set[str] = set()
    _declared = getattr(loader, "required_tools", None)
    if _declared:
        _required_tools |= {str(t) for t in _declared}
    _preflight_seed_tool_presence(registry, _seed_registrars, _required_tools)

    # Fail-fast, in two layers: every registered spec file must still be on disk,
    # then every tool that declares an external probe must answer. A silent "key
    # expired / quota exhausted" otherwise snowballs into hundreds of failed tasks
    # and pollutes the memory pool with misleading "tool unavailable" lessons.
    _preflight_tool_code_paths(registry)
    _preflight_tool_capabilities(registry, _required_tools)

    # Build the SHARED asset-lifecycle hub ONCE so every task's Worker uses the
    # same Manager (its asset locks must be shared to serialize concurrent
    # writes across tasks) and the same evolving asset pools. Each task gets its
    # OWN Executor (isolated work_dir) and OWN snapshot file; the registry /
    # vault / skill_packer / tool_forge are global and shared.
    # A domain may supply a Manager SUBCLASS to change an asset-lifecycle decision
    # the core must not take a position on (e.g. revoke a wrongly-graded
    # episode's lessons). The signature is the core's, so the call below is
    # identical either way; no patch => the core Manager.
    from ouroboros.runtime.manager import Manager
    _manager_cls = _patch.manager_class() or Manager
    if _manager_cls is not Manager:
        logger.info(f"Using patch-supplied Manager: {_manager_cls.__name__}")
    # Same seam for the per-task Executor below: a domain whose terminal answer
    # has a required delivery form supplies its own subclass. The signature is
    # the core's, so the construction site is identical either way.
    _executor_cls = _patch.executor_class() or Executor
    if _executor_cls is not Executor:
        logger.info(f"Using patch-supplied Executor: {_executor_cls.__name__}")
    shared_manager = _manager_cls(
        llm_client=llm,
        memory_vault=memory_vault,
        skill_packer=skill_packer,
        tool_registry=registry,
        tool_forge=tool_forge,
        readonly=frozen_mode,
    )

    # Per-dataset dashboard log dir so each dataset gets its OWN task grid
    # (results/log/<dataset>/), never mixing lifelong/skills/appworld/past into
    # one navigation index. The global results/log/ still holds cross-dataset
    # artifacts (ouroboros_state.json, uploads/). Migrate any legacy global index
    # into its per-dataset home first (idempotent, no-op once migrated).
    from ouroboros.core.config import get_dataset_log_dir, migrate_legacy_log_layout
    migrate_legacy_log_layout()
    log_dir = get_dataset_log_dir(dataset_name)
    index_path = log_dir / "ouroboros_index.json"
    max_parallel_tasks = max(1, get_settings().runtime.max_parallel_tasks)
    # Preserve any EXISTING index so prior tasks stay visible in the dashboard
    # left rail across runs — new tasks upsert themselves into it (keyed by
    # dataset+item_id, so re-runs overwrite rather than duplicate). The index is
    # ONLY wiped by an explicit --reset (which removes the file, so the branch
    # below recreates an empty one); a plain run (with or without --resume) never
    # clears it. This decouples "start a fresh index" from "not resuming".
    try:
        log_dir.mkdir(parents=True, exist_ok=True)
        if index_path.exists():
            logger.info("Preserving existing ouroboros_index.json (task history stays visible).")
        else:
            index_path.write_text(json.dumps(
                {"timestamp": now_iso(), "dataset": dataset_name, "tasks": []},
                indent=2, ensure_ascii=False,
            ))
    except Exception as e:
        logger.warning(f"Could not initialize task index: {e}")

    tracker = MetricsTracker()
    _attempt_counters: dict[str, int] = {}
    # Mode B: whole-library pairwise memory merge every N completed
    # tasks. A shared counter + lock so concurrent tasks increment safely; 0
    # disables the global sweep (Mode A per-task still runs in Worker.run).
    _merge_interval = max(0, get_settings().manager.evolution.memory_vault.merge_interval)
    _merge_freeze = get_settings().manager.evolution.freeze_assets.memory
    # Periodic cross-task accumulated-evidence memory governance (promote proven
    # memories into skills / scope-amend / retire). Shares the completed-task
    # counter; its own interval (0 = disabled). Independent of the merge freeze:
    # governance is amend/retire on EXISTING assets, not new-asset creation.
    _governance_interval = max(0, get_settings().manager.evolution.memory_governance.interval)
    # Periodic skill compaction (rewrite over-long evolved skills to shed
    # append-only bloat). Shares the completed-task counter; own interval.
    _skill_compaction_interval = max(0, get_settings().manager.evolution.skill_compaction.interval)
    # Bucket sweep: bulk dead-weight retirement that the governance branches above
    # CANNOT reach (their candidate pool is gated on access_count >= 10, so a
    # never-retrieved memory is structurally invisible). Own interval, and gated on
    # a non-empty bucket list so it stays off unless explicitly opted into.
    _gov_cfg = get_settings().manager.evolution.memory_governance
    _bucket_interval = (
        max(0, getattr(_gov_cfg, "bucket_sweep_interval", 0))
        if getattr(_gov_cfg, "bucket_sweep_buckets", None) else 0
    )
    # READ-ONLY (frozen): no periodic asset mutation at all. Force all sweeps
    # off regardless of config so a frozen run never touches the pool.
    if frozen_mode:
        _merge_interval = 0
        _governance_interval = 0
        _skill_compaction_interval = 0
        _bucket_interval = 0
    # Cross-run persistent completed-task counter. The sweep cadences above are
    # keyed on N COMPLETED tasks, but a single run usually does only a handful
    # (--limit / --item), so a per-run counter would never reach the interval
    # and the sweeps would never fire. Persist it under .sea/ so the count
    # ACCUMULATES across runs (a 50-task interval triggers after enough small
    # runs add up). --reset wipes this dataset's .sea/<dataset>/, so the counter
    # resets with the pool. Per-dataset so each dataset's sweep cadence is
    # independent. A frozen run never writes it (read-only must not touch state).
    _sweep_state_path = sea_dir / "sweep_state.json"
    _completed_count = _load_completed_count(_sweep_state_path) if not frozen_mode else 0
    _completed_lock = asyncio.Lock()

    def _task_slug(task) -> str:
        """Filesystem-safe per-task slug, mirroring Worker._setup_work_dir."""
        item_id = ""
        if isinstance(task.context, dict):
            item_id = str(task.context.get("item_id", "") or "")
        slug = item_id or f"task_{task.id[:8]}"
        return "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in slug) or "task"

    sem = asyncio.Semaphore(max_parallel_tasks)
    logger.info(
        f"Running {len(tasks)} task(s) with max_parallel_tasks={max_parallel_tasks} "
        f"({'concurrent' if max_parallel_tasks > 1 else 'serial'})."
    )

    async def _run_one_task(idx: int, task) -> None:
        nonlocal _completed_count
        async with sem:
            logger.info(f"\n{'='*60}")
            logger.info(f"Task {idx+1}/{len(tasks)}: item_id={task.context.get('item_id', 'N/A')}")
            logger.info(f"Query: {task.query}")
            logger.info(f"{'='*60}")

            # Per-task snapshot writing to its own file + the shared index, so
            # concurrent tasks don't clobber each other's live state.
            slug = _task_slug(task)
            task_snapshot = StateSnapshot(
                output_dir=str(log_dir),
                task_file=f"tasks/{slug}.json",
                index_path=str(index_path),
            )
            task_snapshot.set_dataset(dataset_name)
            task_snapshot.bind_components(
                memory_vault=memory_vault,
                tool_registry=registry,
                skill_packer=skill_packer,
            )

            # Per-task Executor (own work_dir) sharing the global registry. The
            # Worker shares the global Manager (shared asset locks) + asset pools.
            task_executor = _executor_cls(registry=registry, llm_client=llm)
            worker = Worker(
                llm_client=llm,
                memory_vault=memory_vault,
                manager=shared_manager,
                executor=task_executor,
                tool_forge=tool_forge,
                skill_packer=skill_packer,
                snapshot=task_snapshot,
                verifier=verifier_impl,
                verifier_policy=verifier_policy,
            )

            def _save_failed_attempt(t, experience) -> None:
                item_id = _trajectory_stem(t)
                if item_id not in _attempt_counters:
                    existing_dir = results_base / traj_dirname
                    prefix = f"{item_id}.attempt"
                    numbers = [
                        int(path.stem[len(prefix):])
                        for path in existing_dir.glob(f"{prefix}*.json")
                        if path.stem[len(prefix):].isdigit()
                    ]
                    _attempt_counters[item_id] = max(numbers, default=0)
                _attempt_counters[item_id] = _attempt_counters.get(item_id, 0) + 1
                _save_trajectory(dataset_name, t, experience,
                                 attempt=_attempt_counters[item_id],
                                 traj_dirname=traj_dirname,
                                 run_meta=run_meta,
                                 results_base=results_base)

            worker.on_attempt_complete = _save_failed_attempt

            try:
                experience = await worker.run(task)
                _save_trajectory(dataset_name, task, experience,
                                 traj_dirname=traj_dirname,
                                 run_meta=run_meta,
                                 results_base=results_base)
                success = experience.outcome == TaskOutcome.SUCCESS
                tracker.record({
                    "task_id": task.id,
                    "item_id": task.context.get("item_id", ""),
                    "sample_seed": run_meta["sample_seed"],
                    # Data-plane provenance per row: --csv keeps the dataset
                    # name, so the output path alone cannot tell two CSVs apart.
                    "csv_override": run_meta["csv_override"],
                    "cache_dir_override": run_meta["cache_dir_override"],
                    "success": success,
                    "outcome": experience.outcome.value,
                    # pass@1 alongside the final outcome, so eval.csv can report
                    # both without re-reading trajectories.
                    "first_attempt_outcome": experience.first_attempt_outcome or "",
                    "first_attempt_success": (
                        experience.first_attempt_outcome == TaskOutcome.SUCCESS.value
                    ),
                    "attempts": experience.attempts,
                    "max_task_replans": run_meta["max_task_replans"],
                    # Per-row verifier provenance: was the reward in the loop for
                    # THIS item, and what did it say.
                    "verifier_reward_in_loop": run_meta["verifier_reward_in_loop"],
                    "verifier_status": (
                        (experience.verifier_score or {}).get("status") or ""
                    ),
                    "verifier_score": (experience.verifier_score or {}).get("score"),
                    # Infrastructure vs. agent failure, from the rebuilt delivery
                    # check. Without this column the 33% container-less population
                    # is indistinguishable from wrong answers in the headline.
                    "environment_missing": bool(
                        (experience.delivery_check or {}).get("environment_missing")
                    ),
                    "tokens": experience.token_usage,
                    "duration": experience.duration_seconds,
                    "retrieval_invocations": _count_retrievals(experience),
                    "tools_created": _count_tools_created(experience),
                    "tool_invocations": len([
                        s for s in experience.trajectory
                        if isinstance(s, dict) and s.get("step_type") == "action"
                    ]),
                    "principles": experience.distilled_principles,
                })
                logger.info(
                    f"Task {idx+1} completed: outcome={experience.outcome.value}, "
                    f"duration={experience.duration_seconds:.1f}s"
                )
            except Exception as e:
                logger.error(f"Task {idx+1} failed with exception: {e}", exc_info=True)
                task_snapshot.record_step({
                    "step_type": "error",
                    "content": str(e),
                    "tool_name": None,
                })
                task_snapshot.end_task(outcome="failure", duration=0.0)
                tracker.record({
                    "task_id": task.id,
                    "item_id": task.context.get("item_id", ""),
                    "sample_seed": run_meta["sample_seed"],
                    "csv_override": run_meta["csv_override"],
                    "cache_dir_override": run_meta["cache_dir_override"],
                    "success": False,
                    "outcome": "error",
                    "tokens": 0,
                    "duration": 0.0,
                    "retrieval_invocations": 0,
                    "tools_created": 0,
                    "tool_invocations": 0,
                    "error": str(e),
                })
            finally:
                # One Executor/supervisor is reused across every replan inside
                # Worker.run(), then closed exactly once at the task boundary.
                # Shield the cleanup so task cancellation cannot leak workers.
                cleanup = asyncio.create_task(task_executor.aclose())
                try:
                    await asyncio.shield(cleanup)
                except asyncio.CancelledError:
                    await cleanup
                    raise
                finally:
                    # Usage counters are buffered in memory (see
                    # ToolRegistry.record_usage) so the hot path does not rewrite
                    # the registry per tool call. The task boundary is the natural
                    # flush point: bounded loss, still O(1) writes per task.
                    #
                    # A frozen run drops the RAW USAGE counters (an advisory
                    # ordering prior it must not evolve) but still flushes the
                    # Judge's contribution markers, which the Manager records
                    # under readonly on purpose. discard_pending_usage() keeps
                    # marker-induced dirty marks; the flush then persists exactly
                    # those. See ToolRegistry.set_usage_readonly.
                    if frozen_mode:
                        registry.discard_pending_usage()
                    try:
                        registry.flush()
                    except Exception as e:  # noqa: BLE001
                        logger.warning(f"ToolRegistry flush failed (non-critical): {e}")

            # After each task completes, bump the shared counter ONCE and decide
            # which periodic sweeps fire on this completion:
            #  - Mode B pairwise merge (gated by interval AND memory freeze)
            #  - memory governance (gated by its own interval; runs regardless of
            #    the merge freeze — it amends/retires EXISTING assets).
            do_merge_sweep = False
            do_governance = False
            do_compaction = False
            do_bucket_sweep = False
            if not frozen_mode and (
                _merge_interval or _governance_interval or _skill_compaction_interval
                or _bucket_interval
            ):
                # The asyncio lock still serialises this process's tasks; the
                # cross-process increment inside bump_completed is what makes a
                # given multiple of an interval claimed exactly once across
                # shards. Bucket sweep keeps its OWN interval (historically 100 vs
                # governance's 50) because it is a bulk delete, not a per-asset
                # ruling — as often as governance it would keep the pool
                # permanently trimmed and starve accumulation.
                async with _completed_lock:
                    _claims = sharding.bump_completed(
                        _sweep_state_path,
                        {
                            "merge": _merge_interval,
                            "governance": _governance_interval,
                            "compaction": _skill_compaction_interval,
                            "bucket": _bucket_interval,
                        },
                        skip=("merge",) if _merge_freeze else (),
                    )
                    _completed_count = _claims.count
                    do_merge_sweep = "merge" in _claims
                    do_governance = "governance" in _claims
                    do_compaction = "compaction" in _claims
                    do_bucket_sweep = "bucket" in _claims
            if do_merge_sweep:
                try:
                    logger.info(
                        f"Mode B: global pairwise memory merge sweep at "
                        f"{_completed_count} completed tasks."
                    )
                    report = await shared_manager.merge_memory_pairs()
                    logger.info(f"Mode B sweep report: {report}")
                    # Surface this otherwise log-only evolution action onto the
                    # snapshot of the task that triggered it (best-effort).
                    if report.get("merged"):
                        task_snapshot.record_governance_event({
                            "kind": "pairwise_merge", "mode": "B",
                            "trigger_task": _completed_count,
                            "pairs_reviewed": report.get("pairs_reviewed", 0),
                            "merged": report.get("merged", 0),
                            "kept": report.get("kept", 0),
                            "merged_events": report.get("merged_events", []),
                        })
                except Exception as e:
                    logger.warning(f"Mode B global merge sweep failed (non-critical): {e}")
            if do_governance:
                try:
                    logger.info(
                        f"Memory governance sweep at {_completed_count} completed tasks."
                    )
                    gov_report = await shared_manager.govern_memory_assets()
                    logger.info(f"Memory governance report: {gov_report}")
                    if gov_report.get("events"):
                        task_snapshot.record_governance_event({
                            "kind": "governance",
                            "trigger_task": _completed_count,
                            "reviewed": gov_report.get("reviewed", 0),
                            "promoted": gov_report.get("promoted", 0),
                            "promoted_duplicate": gov_report.get("promoted_duplicate", 0),
                            "amended": gov_report.get("amended", 0),
                            "retired": gov_report.get("retired", 0),
                            "events": gov_report.get("events", []),
                        })
                except Exception as e:
                    logger.warning(f"Memory governance sweep failed (non-critical): {e}")
                # Same trigger, second asset class. Subtask-level retire is off by
                # design and removal was delegated to periodic governance, but only
                # the memory half existed — so failure-dominant synthesized tools
                # never left the pool. Runs after the memory sweep and is likewise
                # non-critical.
                try:
                    tool_gov = await shared_manager.govern_tool_assets()
                    logger.info(f"Tool governance report: {tool_gov}")
                    if tool_gov.get("events"):
                        task_snapshot.record_governance_event({
                            "kind": "tool_governance",
                            "trigger_task": _completed_count,
                            "reviewed": tool_gov.get("reviewed", 0),
                            "retired": tool_gov.get("retired", 0),
                            "skipped": tool_gov.get("skipped", 0),
                            "events": tool_gov.get("events", []),
                        })
                except Exception as e:
                    logger.warning(f"Tool governance sweep failed (non-critical): {e}")
                # Same trigger, third asset class. A skill accumulated no harm
                # evidence at all before its contribution counters existed, so a
                # misleading playbook could only ever be grown, never narrowed.
                try:
                    skill_gov = await shared_manager.govern_skill_assets()
                    logger.info(f"Skill governance report: {skill_gov}")
                    if skill_gov.get("events"):
                        task_snapshot.record_governance_event({
                            "kind": "skill_governance",
                            "trigger_task": _completed_count,
                            "reviewed": skill_gov.get("reviewed", 0),
                            "amended": skill_gov.get("amended", 0),
                            "amend_missed": skill_gov.get("amend_missed", 0),
                            "retired": skill_gov.get("retired", 0),
                            "skipped": skill_gov.get("skipped", 0),
                            "events": skill_gov.get("events", []),
                        })
                except Exception as e:
                    logger.warning(f"Skill governance sweep failed (non-critical): {e}")
            if do_bucket_sweep:
                # AFTER governance on purpose: governance may promote a memory into
                # a skill or amend its scope, and both actions bump counters. Running
                # the bulk delete first could retire a memory that this very sweep was
                # about to promote.
                try:
                    logger.info(
                        f"Bucket sweep at {_completed_count} completed tasks."
                    )
                    bucket_report = await shared_manager.sweep_asset_buckets()
                    logger.info(f"Bucket sweep report: {bucket_report}")
                    if bucket_report.get("retired"):
                        task_snapshot.record_governance_event({
                            "kind": "bucket_sweep",
                            "trigger_task": _completed_count,
                            "selected": bucket_report.get("selected", 0),
                            "retired": bucket_report.get("retired", 0),
                            "buckets": bucket_report.get("buckets", {}),
                            "requested_buckets": bucket_report.get("requested_buckets", []),
                            # Carried so downstream Good-Turing analysis can correct
                            # for the f1 this sweep removed (see asset_buckets docstring).
                            "gt_impact": bucket_report.get("gt_impact", {}),
                        })
                except Exception as e:
                    logger.warning(f"Bucket sweep failed (non-critical): {e}")
            if do_compaction:
                try:
                    logger.info(
                        f"Skill compaction sweep at {_completed_count} completed tasks."
                    )
                    comp_report = await shared_manager.compact_skills()
                    logger.info(f"Skill compaction report: {comp_report}")
                    if comp_report.get("events"):
                        task_snapshot.record_governance_event({
                            "kind": "skill_compaction",
                            "trigger_task": _completed_count,
                            "reviewed": comp_report.get("reviewed", 0),
                            "compacted": comp_report.get("compacted", 0),
                            "skipped": comp_report.get("skipped", 0),
                            "events": comp_report.get("events", []),
                        })
                except Exception as e:
                    logger.warning(f"Skill compaction sweep failed (non-critical): {e}")

    # Fan out: Semaphore bounds real concurrency; max_parallel_tasks==1 => serial.
    await asyncio.gather(*[_run_one_task(i, t) for i, t in enumerate(tasks)])

    # Print summary
    print("\n" + "=" * 60)
    print("Ouroboros Evaluation Summary")
    print("=" * 60)
    print(f"  Dataset:  {dataset_name}")
    print(f"  Tasks:    {len(tasks)}" + (f"  ({shard.label()})" if shard.enabled else ""))
    print(f"  {tracker.summary()}")
    print("=" * 60)

    # Export results. export_csv rewrites the WHOLE file from this process's
    # in-memory rows, so under sharding each shard must own a separate file or
    # they would overwrite each other down to whichever exited last. The parent
    # concatenates them once every shard is done (see sharding.merge_shard_csvs).
    results_dir = _eval_csv_dir(dataset_name, results_base, traj_dirname)
    results_dir.mkdir(parents=True, exist_ok=True)
    csv_path = sharding.shard_csv_path(results_dir / "eval.csv", shard)
    tracker.export_csv(csv_path)
    logger.info(f"Results exported to {csv_path}")


def _history_entry_from_trajectory(traj_path: Path, dataset_name: str) -> dict | None:
    """Build one dashboard task_history entry from a persisted trajectory file.

    The dashboard's History list is driven by task_history in ouroboros_state.json,
    but that file is rebuilt-from-empty each eval run (so it only reflects the
    LAST run). The real cross-run record is the set of trajectory files on disk
    at results/<dataset>/trajectories/<item_id>.json. This reconstructs a
    history entry (same schema as StateSnapshot.end_task writes) from one such
    file so `check` can list + replay EVERY past task, not just the last run's.
    """
    try:
        traj = json.loads(traj_path.read_text())
    except Exception as e:
        logger.warning(f"Skipping unreadable trajectory {traj_path.name}: {e}")
        return None

    steps = traj.get("trajectory") or []
    # Tools actually invoked = distinct tool_name on action steps (mirrors the
    # eval metrics' tool-invocation definition).
    tools_used = sorted({
        s.get("tool_name") for s in steps
        if isinstance(s, dict) and s.get("step_type") == "action" and s.get("tool_name")
    })
    # Skills are recorded per-subtask as injected_skills; collect their names.
    skills_used = sorted({
        sk.get("name")
        for rec in (traj.get("subtask_records") or [])
        for sk in (rec.get("injected_skills") or [])
        if isinstance(sk, dict) and sk.get("name")
    })
    # Timestamp the history by the file mtime (when the run finished writing it),
    # so the dashboard's "recent first" ordering matches run order.
    ts = datetime.fromtimestamp(traj_path.stat().st_mtime, tz=timezone.utc).isoformat()

    return {
        "timestamp": ts,
        "query": traj.get("query", ""),
        "task_id": traj.get("task_id", ""),
        # item_id + dataset are how the dashboard locates this file to replay it.
        "item_id": traj.get("item_id", "") or traj_path.stem,
        "dataset": dataset_name,
        "outcome": traj.get("outcome", "unknown"),
        "tools_used": tools_used,
        "memories_retrieved": [],
        "skills_used": skills_used,
        "principles": traj.get("distilled_principles", []),
        "duration": traj.get("duration_seconds", 0.0),
        "steps": len(steps),
        "final_answer": (traj.get("final_answer") or "")[:1000],
        "diagnosis": (traj.get("diagnosis") or "")[:1000],
        "token_usage": traj.get("token_usage", 0),
        "distilled_counts": {
            "memories": len(traj.get("distilled_principles", []) or []),
            "skills": 0,
            "tools": 0,
        },
    }


def _trajectory_to_task_state(traj: dict, dataset_name: str) -> dict:
    """Convert a persisted trajectory file into the per-task snapshot schema the
    dashboard's main stage consumes (so --check renders past runs through the
    same path as live tasks). Slices the flat trajectory back into subtasks
    using subtask_records' step_count.
    """
    flat = traj.get("trajectory") or []
    records = traj.get("subtask_records") or []
    steps: list[dict] = []
    cursor = 0
    for rec in records:
        idx = rec.get("index", 0)
        count = rec.get("step_count", 0) or 0
        for _ in range(count):
            if cursor >= len(flat):
                break
            s = dict(flat[cursor]); s["subtask_index"] = idx
            steps.append(s); cursor += 1
    for k in range(cursor, len(flat)):
        s = dict(flat[k]); s["subtask_index"] = 0
        steps.append(s)
    live_traj = steps if steps else [dict(s, subtask_index=0) for s in flat]

    subtasks_meta = [{
        "index": rec.get("index", 0),
        "layer": rec.get("layer", 0),
        "description": rec.get("description", ""),
        "dependencies": rec.get("dependencies", []),
        "injected_memories": rec.get("injected_memories", []),
        "injected_skills": rec.get("injected_skills", []),
        "injected_tools": rec.get("injected_tools"),
        "curation_reasoning": rec.get("curation_reasoning", ""),
        "toolforge_events": rec.get("toolforge_events", []),
        "steps": rec.get("step_count", 0),
        "result": rec.get("result"),
        "handoff": rec.get("handoff", ""),
        "subtask_outcome": rec.get("subtask_outcome", ""),
        "judge_diagnosis": rec.get("diagnosis", ""),
        "error_attribution": rec.get("error_attribution", []),
        "asset_verdicts": rec.get("asset_verdicts", []),
        "executed_retirements": rec.get("executed_retirements", []),
        "packed_skills": rec.get("packed_skills", []),
        "distilled_lessons": rec.get("distilled_lessons", []),
        "search_memory_events": rec.get("search_memory_events", []),
    } for rec in records]

    plan = [{"description": rec.get("description", ""),
             "dependencies": rec.get("dependencies", [])} for rec in records]
    outcome = traj.get("outcome", "unknown")
    return {
        "timestamp": now_iso(),
        "status": f"done ({outcome})",
        "role": "Done",
        "dataset": dataset_name,
        "current_task": {
            "task_id": traj.get("task_id", ""),
            "query": traj.get("query", ""),
            "context": traj.get("context", {}),
            "plan": plan,
            "final_answer": traj.get("final_answer", ""),
        },
        "current_subtask": None,
        "subtask_progress": f"{len(records)}/{len(records)}",
        "live_trajectory": live_traj,
        "subtasks_meta": subtasks_meta,
        "plan_sops": [],
        "scene": traj.get("scene", ""),
        "keywords": traj.get("keywords", []),
        "reflection": {"outcome": outcome, "diagnosis": traj.get("diagnosis", ""),
                       "memory": traj.get("grade_memory", ""), "has_ground_truth": None},
        "final_answer": traj.get("final_answer", ""),
        "distilled": {"memories": [{"content": p} for p in (traj.get("distilled_principles") or [])],
                      "skills": [], "tools": []},
        "retirements": traj.get("executed_retirements", []),
        "governance_events": traj.get("governance_events", []),
        "run_metrics": {"token_usage": traj.get("token_usage", 0), "replan_triggered": False},
        "memories": [], "tools": [], "skills": [], "task_history": [], "stats": {},
    }


def _export_memory_snapshot_from_sqlite(base: Path, collection_name: str = "sea_memories") -> list[dict]:
    """Best-effort read-only export of Qdrant local memory payloads.

    Qdrant local mode places a process lock on `.sea/qdrant`, so `--check` can
    fail to open a QdrantClient when another dashboard/eval process already has
    the store open. For dashboard display we only need payloads, not vector
    search; this fallback reads the local SQLite backing store directly.

    ``collection_name`` is the (possibly dataset-namespaced) Qdrant collection,
    e.g. ``sea_memories_lifelong``. This is intentionally read-only and
    display-only. If the storage layout changes, return [] rather than breaking
    check mode.
    """
    import pickle
    import sqlite3

    db_path = base / ".sea" / "qdrant" / "collection" / collection_name / "storage.sqlite"
    if not db_path.is_file():
        return []
    memories: list[dict] = []
    try:
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        try:
            cur = conn.cursor()
            cur.execute("SELECT point FROM points")
            for (blob,) in cur.fetchall():
                try:
                    point = pickle.loads(blob)
                    payload = getattr(point, "payload", None) or {}
                    memories.append({
                        "id": str(getattr(point, "id", payload.get("id", ""))),
                        "type": payload.get("type", "unknown"),
                        "content": str(payload.get("content", ""))[:300],
                        "provenance": payload.get("provenance", "evolved"),
                        "score": payload.get("score", 0.0),
                        "access_count": payload.get("access_count", 0),
                        "created_at": payload.get("created_at", ""),
                        "tags": payload.get("tags", {}) or {},
                    })
                except Exception:
                    continue
        finally:
            conn.close()
    except Exception as e:
        logger.warning(f"SQLite fallback memory export failed: {e}")
        return []
    return memories


def check_state(dataset_name: str) -> None:
    """Refresh ouroboros_state.json for dashboard viewing WITHOUT running any eval.

    Read-only observability action: rebuilds the History list from every
    persisted trajectory on disk (so all past runs are listable + replayable),
    refreshes the Tool/Skill asset pools from disk and base_SOP (cheap, no
    embedding model), and exports the current Memory pool from Qdrant payloads
    without embedding/search.

    Does NOT run eval, register memory seeds, or mutate Qdrant/cache. It may
    synchronize base tools/skills into .sea so the dashboard reflects the same
    non-memory seed assets that a real run would see.
    """
    from ouroboros.core.config import get_log_root, get_dataset_log_dir, migrate_legacy_log_layout
    migrate_legacy_log_layout()
    base = get_data_root()
    traj_dir = base / "results" / dataset_name / "trajectories"
    if _uses_results_subdir(dataset_name):
        # Default trajectories of the dataset's current default models.
        _configure_for_dataset(dataset_name)
        traj_dir = _results_base(dataset_name) / "trajectories"
    # ouroboros_state.json is the GLOBAL cross-dataset "last run" pointer (stays
    # at results/log/), but the task grid/index is PER-DATASET (results/log/<ds>/).
    global_log_dir = get_log_root()
    global_log_dir.mkdir(parents=True, exist_ok=True)
    log_dir = get_dataset_log_dir(dataset_name)
    log_dir.mkdir(parents=True, exist_ok=True)
    state_path = global_log_dir / "ouroboros_state.json"

    # 1) Rebuild task_history from disk (sorted oldest->newest by mtime, so the
    #    dashboard's reverse() shows most-recent first).
    history: list[dict] = []
    if traj_dir.is_dir():
        files = sorted(traj_dir.glob("*.json"), key=lambda p: p.stat().st_mtime)
        for f in files:
            entry = _history_entry_from_trajectory(f, dataset_name)
            if entry:
                history.append(entry)
    if not history:
        logger.warning(
            f"No trajectories found under {traj_dir}. "
            f"Run an eval first (e.g. start_qdrant.sh start --limit 1)."
        )

    # 2) Start from the existing snapshot so the Memory pool (which needs the
    #    embedding model to regenerate) is preserved without loading it.
    state: dict = {}
    if state_path.exists():
        try:
            state = json.loads(state_path.read_text())
        except Exception as e:
            logger.warning(f"Existing ouroboros_state.json unreadable, rebuilding: {e}")
            state = {}

    # 3) Refresh Tool + Skill pools from disk + base_SOP (no LLM/embedding).
    #    Per-dataset isolation: read THIS dataset's .sea/<dataset>/ subtree.
    sea_dir = get_sea_dir(dataset_name)
    try:
        registry = ToolRegistry(data_dir=str(sea_dir / "tools"))
        registry.register_builtins()
        # register_builtins only knows engine-native tools. SeedRegistrar adds
        # base_SOP user tools/skills (e.g. google_search, lookup_comments) and
        # enforces suppressed.json, without touching memory/Qdrant.
        skill_packer = SkillPacker(data_dir=str(sea_dir / "skills"))
        seed_registrar = SeedRegistrar(
            tool_registry=registry,
            skill_packer=skill_packer,
            memory_vault=None,
            state_dir=str(sea_dir),
        )
        asyncio.run(seed_registrar.sync_tools_skills())
        state["tools"] = registry.export_snapshot()
        state["skills"] = skill_packer.export_snapshot()
        state["stats"] = {
            **state.get("stats", {}),
            "tools": registry.stats(),
            "skills": skill_packer.stats(),
        }
    except Exception as e:
        logger.warning(f"Could not load/sync tools or skills for check: {e}")

    # 3b) Refresh Memory pool from Qdrant payloads without loading the embedding
    # model. MemoryVault.export_snapshot() only scrolls payloads; the dummy
    # embedding prevents accidental sentence-transformers load in this view-only
    # path.
    memories_collection = get_qdrant_collection(
        get_settings().vector_store.collection_memories, dataset_name
    )
    try:
        class _NoEmbedding:
            async def embed_single(self, text: str):  # pragma: no cover - defensive only
                raise RuntimeError("Embedding disabled in check_state")

        memory_vault = MemoryVault(
            embedding_client=_NoEmbedding(), collection_name=memories_collection
        )
        state["memories"] = memory_vault.export_snapshot()
        state["stats"] = {
            **state.get("stats", {}),
            "memories": {"total": len(state.get("memories", []))},
        }
    except Exception as e:
        logger.warning(f"Could not load memories through QdrantClient for check: {e}")
        fallback_memories = _export_memory_snapshot_from_sqlite(base, memories_collection)
        if fallback_memories:
            state["memories"] = fallback_memories
            state["stats"] = {
                **state.get("stats", {}),
                "memories": {"total": len(fallback_memories), "source": "sqlite_fallback"},
            }
            logger.info(
                f"Loaded {len(fallback_memories)} memories via SQLite fallback "
                "(Qdrant local store was locked)."
            )
        else:
            logger.warning("Could not load memories for check via SQLite fallback either.")

    # 4) Put the dashboard into an idle, replay-ready state and write it out.
    state["timestamp"] = now_iso()
    state["status"] = "idle"
    state["role"] = "Idle"
    state["dataset"] = dataset_name
    state["current_task"] = None
    state["current_subtask"] = None
    state["live_trajectory"] = []
    state["subtasks_meta"] = []
    state["task_history"] = history[-100:]
    state.setdefault("memories", state.get("memories", []))
    state.setdefault("plan_sops", [])
    state.setdefault("reflection", None)
    state.setdefault("final_answer", None)
    state.setdefault("distilled", {"memories": [], "skills": [], "tools": []})
    state.setdefault("retirements", [])
    state.setdefault("run_metrics", {"token_usage": 0, "replan_triggered": False})

    state_path.write_text(json.dumps(state, indent=2, ensure_ascii=False))

    # 5) Task-level view: write each trajectory as a per-task snapshot file +
    #    build the navigation index the dashboard's left rail reads. Asset pools
    #    (tools/skills/memories) carried from the legacy state are attached to
    #    each per-task file so the Inspector stays populated when selecting any
    #    task. This makes --check render past runs through the SAME path as live.
    tasks_dir = log_dir / "tasks"
    tasks_dir.mkdir(parents=True, exist_ok=True)
    index_rows: list[dict] = []
    if traj_dir.is_dir():
        files = sorted(traj_dir.glob("*.json"), key=lambda p: p.stat().st_mtime)
        # Which base items have a discarded ".attemptN.json" sibling? That file
        # is only written when a failed attempt was thrown away by a replan
        # retry, so its presence means the FINAL trajectory for that item went
        # through at least one replan. The dashboard uses this to color a
        # success-after-replan (amber) apart from a first-try success (green).
        replanned_items: set[str] = set()
        for f in files:
            if ".attempt" in f.name:
                replanned_items.add(f.stem.split(".attempt")[0])
        for f in files:
            # Failed-attempt snapshots (<id>.attemptN.json) get their own
            # labeled task-grid cell so a replan retry's attempt is inspectable.
            is_attempt = ".attempt" in f.name
            try:
                traj = json.loads(f.read_text())
            except Exception:
                continue
            base_item = str(traj.get("item_id") or f.stem.split(".attempt")[0])
            # Attempt files share base_item; disambiguate by the full stem.
            display_id = f.stem if is_attempt else base_item
            slug = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in f.stem) or "task"
            task_state = _trajectory_to_task_state(traj, dataset_name)
            # Share the global asset pools into each task file (read-only view).
            task_state["memories"] = state.get("memories", [])
            task_state["tools"] = state.get("tools", [])
            task_state["skills"] = state.get("skills", [])
            task_state["stats"] = state.get("stats", {})
            (tasks_dir / f"{slug}.json").write_text(
                json.dumps(task_state, indent=2, ensure_ascii=False)
            )
            ts = datetime.fromtimestamp(f.stat().st_mtime, tz=timezone.utc).isoformat()
            outcome = traj.get("outcome", "unknown")
            index_rows.append({
                "item_id": display_id,
                "task_id": traj.get("task_id", ""),
                "query": (("[failed attempt] " if is_attempt else "") + traj.get("query", "")),
                "dataset": dataset_name,
                "status": f"done ({outcome})",
                "role": "Done",
                "outcome": outcome,
                "is_attempt": is_attempt,
                # A final trajectory whose base item has a discarded attempt
                # sibling reached its result only after a replan. Attempt rows
                # themselves are not "replanned successes" — they're the failures.
                "replanned": (not is_attempt) and (base_item in replanned_items),
                "task_file": f"tasks/{slug}.json",
                "token_usage": traj.get("token_usage", 0),
                "updated_at": ts,
            })
    (log_dir / "ouroboros_index.json").write_text(json.dumps(
        {"timestamp": now_iso(), "dataset": dataset_name, "tasks": index_rows},
        indent=2, ensure_ascii=False,
    ))

    print(
        f"Check ready: {len(history)} trajectory(ies) listed from "
        f"{traj_dir.relative_to(base)} → dashboard task grid (click to view)."
    )
    print(f"  Tools: {len(state.get('tools', []))}  "
          f"Skills: {len(state.get('skills', []))}  "
          f"Memories: {len(state.get('memories', []))} (carried over)")


def _delete_qdrant_collections(collections: list[str]) -> None:
    """Delete the given Qdrant server collections (best-effort, server mode)."""
    settings = get_settings()
    try:
        from qdrant_client import QdrantClient
        vs = settings.vector_store
        client = QdrantClient(host=vs.host, port=vs.port)
        for coll in collections:
            try:
                client.delete_collection(collection_name=coll)
                logger.info(f"Deleted Qdrant server collection '{coll}'")
            except Exception as e:  # noqa: BLE001
                logger.warning(f"Could not delete collection '{coll}' (may not exist): {e}")
    except Exception as e:  # noqa: BLE001
        logger.warning(
            f"Could not reset Qdrant server collections (is the server up?): {e}"
        )


def reset_state(dataset_name: str, assume_yes: bool = False, all_datasets: bool = False) -> None:
    """Reset accumulated state (memories, tools, skills, state files).

    Assets are isolated PER DATASET (.sea/<dataset>/ + per-dataset Qdrant
    collections), so by default a reset only clears the given ``dataset_name``.
    Pass ``all_datasets=True`` (the ``--reset-all`` flag) to wipe EVERY dataset's
    assets — the legacy whole-pool reset.

    This is destructive and irreversible. Unless ``assume_yes`` is True (e.g. the
    caller passed --yes), require an interactive y/N confirmation first. If stdin
    is not a TTY (non-interactive: nohup/pipe/CI) we refuse rather than silently
    wiping — pass --yes to opt in explicitly.
    """
    import shutil

    settings = get_settings()
    qdrant_path = Path(settings.vector_store.path) if settings.vector_store.path else None
    sea_root = get_data_root() / ".sea"
    from ouroboros.core.sandbox import _SANDBOX_CACHE_DIR
    cache_dir = Path(_SANDBOX_CACHE_DIR).expanduser()

    # Determine which dataset subtrees + collections to clear.
    if all_datasets:
        # Every per-dataset subtree under .sea/ (skip the shared server storage
        # and server sidecar files, which are cross-dataset infrastructure).
        _server_reserved = {"qdrant_server", "qdrant_server.pid", "qdrant_server.log",
                            "dashboard.pid", "dashboard.log", "qdrant"}
        target_dirs = []
        if sea_root.exists():
            target_dirs = [c for c in sea_root.iterdir()
                           if c.is_dir() and c.name not in _server_reserved]
        # Collections: delete both legacy un-namespaced and every dataset variant.
        base_colls = [settings.vector_store.collection_memories,
                      settings.vector_store.collection_tools,
                      settings.vector_store.collection_experiences]
        target_collections = list(base_colls)
        for d in target_dirs:
            target_collections += [get_qdrant_collection(b, d.name) for b in base_colls]
        scope_desc = "ALL datasets"
    else:
        sea_dir = get_sea_dir(dataset_name)
        target_dirs = [sea_dir] if sea_dir.exists() else []
        target_collections = [
            get_qdrant_collection(settings.vector_store.collection_memories, dataset_name),
            get_qdrant_collection(settings.vector_store.collection_tools, dataset_name),
            get_qdrant_collection(settings.vector_store.collection_experiences, dataset_name),
        ]
        scope_desc = f"dataset '{dataset_name}'"

    if not assume_yes:
        print(f"WARNING: this will PERMANENTLY delete accumulated state for {scope_desc}:")
        for d in target_dirs:
            print(f"  - Ouroboros state (memories/tools/skills): {d}")
        if qdrant_path is not None:
            print(f"  - Qdrant vector data (local file):   {qdrant_path}")
        else:
            print(f"  - Qdrant collections on {settings.vector_store.host}:{settings.vector_store.port}: "
                  f"{', '.join(target_collections)}")
        print(f"  - Sandbox cache:                     {cache_dir}")
        print("This is IRREVERSIBLE.")
        if not sys.stdin.isatty():
            print(
                "Refusing to reset in a non-interactive shell. "
                "Re-run with --yes if you really mean it.",
                file=sys.stderr,
            )
            sys.exit(1)
        reply = input("Type 'yes' to proceed, anything else to abort: ").strip().lower()
        if reply != "yes":
            print("Reset aborted. Nothing was deleted.")
            sys.exit(1)

    # Remove the on-disk file assets for the targeted dataset(s).
    for d in target_dirs:
        if d.exists():
            shutil.rmtree(d)
            logger.info(f"Removed {d}")

    # Reset Qdrant data. In local file mode the store is a directory; in server
    # mode the server process holds the storage, so we delete collections through
    # the client instead (the eval recreates them). Local file mode with
    # per-dataset dirs would already have been removed above (nested in .sea/<ds>).
    if qdrant_path is not None:
        # Legacy/global local-file store: only safe to remove wholesale on
        # --reset-all; a per-dataset reset in local mode is handled by the
        # per-dataset dir removal above.
        if all_datasets and qdrant_path.exists():
            shutil.rmtree(qdrant_path)
            logger.info(f"Removed Qdrant data at {qdrant_path}")
    else:
        _delete_qdrant_collections(target_collections)

    # Clear the agent's intermediate-file cache (extracted frames, audio, etc.).
    # This cache is shared across datasets (keyed by content), so only wipe it on
    # a full --reset-all; a per-dataset reset leaves it (harmless, content-keyed).
    if all_datasets and cache_dir.exists():
        shutil.rmtree(cache_dir)
        logger.info(f"Removed sandbox cache at {cache_dir}")

    # Clear the dashboard task grid: reset is the ONLY thing that wipes the task
    # index + replay snapshots (a plain run preserves them). Trajectory JSON
    # files under results/<dataset>/trajectories are left in place (data, not
    # index). The log dir is now PER-DATASET (results/log/<dataset>/), so a
    # per-dataset reset clears only THAT dataset's grid; --reset-all clears every
    # dataset's grid (and the legacy global one, if any survived migration).
    from ouroboros.core.config import get_log_root, get_dataset_log_dir, migrate_legacy_log_layout
    migrate_legacy_log_layout()

    def _clear_grid(d: Path) -> None:
        idx = d / "ouroboros_index.json"
        tsk = d / "tasks"
        if idx.exists():
            idx.unlink()
            logger.info(f"Removed task index {idx}")
        if tsk.is_dir():
            shutil.rmtree(tsk)
            logger.info(f"Removed task replay snapshots at {tsk}")

    if all_datasets:
        log_root = get_log_root()
        if log_root.is_dir():
            # Every per-dataset subdir's grid + any legacy global grid.
            _clear_grid(log_root)  # legacy global (pre-migration leftovers)
            for child in log_root.iterdir():
                if child.is_dir() and child.name not in ("tasks", "uploads"):
                    _clear_grid(child)
    else:
        _clear_grid(get_dataset_log_dir(dataset_name))

    # Recreate the targeted dataset dir(s) so a subsequent run starts clean.
    if all_datasets:
        sea_root.mkdir(parents=True, exist_ok=True)
    else:
        get_sea_dir(dataset_name).mkdir(parents=True, exist_ok=True)
    print(f"Reset complete for {scope_desc}. Memories, tools, and skills cleared.")


def _parse_shard_args(parser, args) -> tuple[int | None, int | None]:
    """Validate --shards/--shard-index into (count, index); (None, None) = unsharded.

    'auto' resolves by probing the endpoint, which needs the dataset's patch
    config applied first (a patch may raise max_parallel_tasks, and the plan is
    computed relative to it). So the probe happens in a throwaway child-free
    context here, before any supervisor spawns anything.
    """
    raw = args.shards
    if raw is None:
        if args.shard_index is not None:
            parser.error("--shard-index requires --shards N.")
        return None, None

    if str(raw).strip().lower() == "auto":
        count = _autoscale_shards(args)
    else:
        try:
            count = int(raw)
        except ValueError:
            parser.error(f"--shards must be an integer or 'auto', got {raw!r}.")
        if count < 1:
            parser.error(f"--shards must be >= 1, got {count}.")

    index = args.shard_index
    if index is not None and not (0 <= index < count):
        parser.error(f"--shard-index must be in [0, {count}), got {index}.")

    if count == 1:
        logger.info("--shards resolved to 1; running as an ordinary single process.")
        return None, None

    problems = sharding.preflight(count)
    if problems:
        parser.error(
            "cannot shard this run:\n  - " + "\n  - ".join(problems)
        )

    # An EXPLICIT --shards N never went through the autoscaler, so nothing has
    # checked it against the machine. Refuse a count that would overcommit
    # memory: this is the check that was missing when a 64-shard run took the box
    # down. The child (--shard-index) skips it, since the parent already decided
    # and a per-child check would just race the siblings' own allocation.
    if index is None:
        from ouroboros.core.autoscale import (
            _RESOURCE_HEADROOM, _SHARD_RSS_GB, available_memory_gb,
        )
        available = available_memory_gb()
        if available is None:
            logger.warning(
                "Could not read available memory; cannot verify that %d shard(s) "
                "fit. Proceeding because --shards was explicit.", count
            )
        else:
            safe = max(1, int((available * _RESOURCE_HEADROOM) / _SHARD_RSS_GB))
            if count > safe:
                parser.error(
                    f"--shards {count} would need ~{count * _SHARD_RSS_GB:.0f}GB "
                    f"but only {available:.0f}GB is available "
                    f"({_RESOURCE_HEADROOM:.0%} headroom => at most {safe} shard(s)). "
                    f"A 64-shard run has already taken this box down twice. "
                    f"Use --shards {safe} (or 'auto', which sizes itself)."
                )
    return count, index


def _autoscale_shards(args) -> int:
    """Measure, then decide how many processes to use (and set the per-shard width).

    The chosen `max_parallel_tasks` is pushed into the environment rather than
    passed as an argument, because each child re-reads settings from scratch (and
    applies its own patch overrides) — an env override is the one channel that
    survives that without the parent having to reconstruct the child's config.
    """
    from ouroboros.core import autoscale
    from ouroboros.core.config import configure_dataset_settings

    # Activate the dataset's patch so the plan sees the parallelism the patch
    # asks for, matching what the children will actually run with.
    configure_dataset_settings(args.dataset)

    result = asyncio.run(autoscale.plan())
    # SEA_ env vars feed the settings model (env_prefix 'SEA_', nested delimiter
    # '__'), so this reaches runtime.max_parallel_tasks in every child.
    os.environ["SEA_RUNTIME__MAX_PARALLEL_TASKS"] = str(result.parallel_tasks)
    return result.shards


def _supervise_shards(args, count: int) -> int:
    """Spawn `count` child shards, wait for all of them, then merge their CSVs.

    Re-invokes THIS script with the same argv plus `--shard-index I`, rather than
    using multiprocessing: a fresh interpreter per shard is the entire point (its
    own GIL), and it keeps the child's startup path byte-identical to a normal
    run, so nothing can behave differently only under sharding.

    Returns the exit code to propagate: non-zero if any shard failed, so a
    scheduler sees the failure instead of a silently partial run.
    """
    import subprocess
    import uuid

    run_id = uuid.uuid4().hex[:12]
    argv = [a for a in sys.argv[1:]]
    # The children must not re-run a destructive reset (the parent already did it
    # once) and must not re-derive 'auto'.
    for flag in ("--reset", "--reset-all"):
        while flag in argv:
            argv.remove(flag)
    if "--shards" in argv:
        pos = argv.index("--shards")
        argv[pos + 1] = str(count)

    logger.info(
        f"Sharded run {run_id}: launching {count} process(es), "
        f"max_parallel_tasks={os.environ.get('SEA_RUNTIME__MAX_PARALLEL_TASKS', 'per config')} each."
    )

    procs: list[tuple[int, subprocess.Popen]] = []
    for index in range(count):
        env = {**os.environ,
               **sharding.ShardIdentity(index=index, count=count, run_id=run_id).env()}
        cmd = [sys.executable, str(Path(__file__).resolve()), *argv,
               "--shard-index", str(index)]
        procs.append((index, subprocess.Popen(cmd, env=env)))
        logger.info(f"  shard {index}: pid {procs[-1][1].pid}")

    failures: list[int] = []
    try:
        for index, proc in procs:
            code = proc.wait()
            if code != 0:
                failures.append(index)
                logger.error(f"shard {index} (pid {proc.pid}) exited with code {code}.")
            else:
                logger.info(f"shard {index} (pid {proc.pid}) finished.")
    except KeyboardInterrupt:
        # Propagate the interrupt so children get a chance to flush their asset
        # writes, then still merge whatever they produced.
        logger.warning("interrupted; terminating shards...")
        for _, proc in procs:
            proc.terminate()
        for _, proc in procs:
            try:
                proc.wait(timeout=120)
            except subprocess.TimeoutExpired:
                proc.kill()

    if _uses_results_subdir(args.dataset):
        _configure_for_dataset(args.dataset, args.config_overlay, args.canary_profile)
    results_dir = _eval_csv_dir(args.dataset, _results_base(args.dataset),
                                args.traj_dirname or "trajectories")
    merged = sharding.merge_shard_csvs(results_dir / "eval.csv", count)
    if merged is None:
        logger.warning("No shard CSV was produced; nothing to merge.")

    if failures:
        logger.error(f"Sharded run {run_id}: shard(s) {failures} failed.")
        return 1
    logger.info(f"Sharded run {run_id}: all {count} shard(s) completed.")
    return 0


def main():
    parser = argparse.ArgumentParser(description="Run Ouroboros evaluation on a dataset")
    parser.add_argument(
        "--dataset", "-d",
        type=str,
        default="lifelong",
        help="Dataset name (registered in configs/datasets.yaml)",
    )
    parser.add_argument(
        "--limit", "-l",
        type=int,
        default=None,
        help="Max number of cases to run (default: all)",
    )
    parser.add_argument(
        "--random", "-r",
        action="store_true",
        help="Shuffle cases before applying limit (seeded; see --seed)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SAMPLE_SEED,
        help=(
            "Seed for --random sampling (default: "
            f"{DEFAULT_SAMPLE_SEED}). The same seed always selects the same "
            "cases, so a sampled run is reproducible. Recorded in each "
            "trajectory's run_meta and in eval.csv's sample_seed column."
        ),
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help=(
            "Clear THIS dataset's accumulated memories/tools/skills before "
            "running (only .sea/<dataset>/ + this dataset's Qdrant collections; "
            "other datasets are untouched)."
        ),
    )
    parser.add_argument(
        "--reset-all",
        action="store_true",
        help=(
            "Clear EVERY dataset's accumulated assets (the legacy whole-pool "
            "reset) + the shared sandbox cache. Irreversible; use with care."
        ),
    )
    parser.add_argument(
        "--yes", "-y",
        action="store_true",
        help=(
            "Skip the interactive confirmation for --reset. Required to reset "
            "in non-interactive shells (nohup/pipe/CI). Use with care: --reset "
            "is irreversible."
        ),
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help=(
            "Skip items whose trajectory on disk records a SUCCESS "
            "(results/<dataset>/trajectories/<item_id>.json). Items that failed "
            "or whose trajectory is unreadable ARE re-run. --limit then applies "
            "to the remaining items."
        ),
    )
    parser.add_argument(
        "--item",
        type=str,
        default=None,
        help=(
            "Run ONLY specific case(s) by their dataset identifier (e.g. item_id). "
            "Accepts a comma- and/or whitespace-separated list, e.g. "
            "--item '7609752757817314582,7604807370379627784'. Overrides "
            "--limit/--random. Combine with --resume to skip the requested "
            "items that already have a trajectory. Only datasets whose tasks "
            "carry an identifier (item_id/index/id) support this."
        ),
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help=(
            "View-only: rebuild ouroboros_state.json from persisted trajectories so the "
            "dashboard lists + replays every past run. Does NOT run any eval."
        ),
    )
    parser.add_argument(
        "--frozen-asset-gt",
        action="store_true",
        help=(
            "With --frozen: give the ground truth to the Judge's asset pass only, "
            "so frozen_useful/frozen_harmful markers are GT-aware. Answer grading "
            "stays blind."
        ),
    )
    parser.add_argument(
        "--frozen",
        action="store_true",
        help=(
            "FROZEN/READ-ONLY run semantics: no asset mutation/sweeps, the Judge "
            "gets NO ground_truth, no objective verifier reward in the loop, and "
            "the completed-task counter is untouched. Use with --traj-dirname so "
            "the frozen predictions land in their own folder."
        ),
    )
    parser.add_argument(
        "--traj-dirname",
        type=str,
        default=None,
        help=(
            "Override the output subfolder under results/<dataset>/ (or "
            "results/<results_subdir>/<model tag>/; default "
            "'trajectories'). Lets a frozen re-run write to its own dir without "
            "clobbering the evolving run's trajectories."
        ),
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=None,
        help=(
            "Run --dataset against a DIFFERENT data file, keeping everything "
            "else about that dataset (its asset pool, patch and loader). "
            "Relative paths resolve against the CURRENT DIRECTORY — unlike "
            "csv_path in configs/datasets.yaml, which resolves against "
            "configs/. A missing file aborts immediately. The asset pool is "
            "still .sea/<dataset>/, so all such CSVs accumulate into ONE "
            "pool; the path is recorded in run_meta and eval.csv. Note that "
            "trajectories still land under results/<dataset>/, so pair this "
            "with --traj-dirname to keep runs of different CSVs apart."
        ),
    )
    parser.add_argument(
        "--dataloader",
        type=str,
        default=None,
        help=(
            "Read the data with a DIFFERENT loader module than the one the "
            "dataset registers, keeping its asset pool and patch. Pair with "
            "--csv when a pool's registered reader cannot parse the file you "
            "want. Recorded in run_meta and "
            "eval.csv. Give the module path, e.g. "
            "patch.lifelong_patch.dataloader.lifelong_loader"
        ),
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help=(
            "Override where the loader keeps its derived caches (e.g. "
            "text/frame caches under this dir). WITHOUT this flag, "
            "--csv keeps using the registered dataset's cache dirs, so an "
            "already-warmed cache stays reused instead of a new empty one "
            "appearing beside the new CSV. Only pass it when you deliberately "
            "want separate caches (and warm them with warm_media_cache "
            "--cache-dir first)."
        ),
    )
    parser.add_argument(
        "--shards",
        type=str,
        default=None,
        metavar="N|auto",
        help=(
            "Spread this run across N OS PROCESSES instead of one. The harness is "
            "single-process asyncio, so past a few dozen in-flight requests it is "
            "pinned at 100%% of ONE core and the event loop cannot drain responses "
            "it already has (measured: 5.2 tok/s per stream at 128 concurrent "
            "tasks, vs 61 tok/s for an outside client on the SAME endpoint). Each "
            "shard takes a disjoint stride of the task list and shares the asset "
            "pool; per-shard metrics land in eval.shard<i>.csv and are merged into "
            "eval.csv when all shards exit. 'auto' PROBES the endpoint (a few "
            "thousand tokens, ~1 min) and picks shards x max_parallel_tasks from "
            "the measured saturation point and the usable core count. Refuses to "
            "run if vector_store.path is set (embedded Qdrant is single-process) "
            "or if cross-process locking is unavailable."
        ),
    )
    parser.add_argument(
        "--shard-index",
        type=int,
        default=None,
        metavar="I",
        help=(
            "Run ONLY stride I of --shards (0-based), in THIS process. For "
            "launching shards yourself (separate terminals, a scheduler); without "
            "it --shards spawns and supervises the children itself. Requires "
            "--shards N with 0 <= I < N."
        ),
    )
    parser.add_argument(
        "--config-overlay",
        type=Path,
        default=None,
        help=(
            "Apply a YAML settings overlay after the dataset patch and before "
            "runtime components are constructed. Intended for isolated canary "
            "profiles; the file must contain only normal top-level config sections."
        ),
    )
    parser.add_argument(
        "--canary-profile",
        choices=("current", "conservative", "balanced"),
        default=None,
        help=(
            "Apply one profile from configs/canary_combos.yaml. Run each profile "
            "in a fresh process; explicit --config-overlay, if also supplied, wins."
        ),
    )
    args = parser.parse_args()

    if args.check:
        check_state(dataset_name=args.dataset)
        return

    # Parse --item into a clean list (comma and/or whitespace separated).
    items: list[str] | None = None
    if args.item:
        raw = args.item.replace(",", " ").split()
        items = [s.strip() for s in raw if s.strip()]
        if not items:
            parser.error("--item was given but contained no usable identifiers.")

    # Data-plane overrides are re-validated inside run_eval (programmatic
    # callers get the same guarantee), but check them here too so a shell typo
    # gets argparse's one-line error instead of a traceback.
    if args.csv is not None and not args.csv.expanduser().is_file():
        parser.error(
            f"--csv not found: {args.csv.expanduser().resolve()} (relative "
            f"paths resolve against the current directory, {Path.cwd()})"
        )
    if args.cache_dir is not None:
        _cd = args.cache_dir.expanduser()
        if _cd.exists() and not _cd.is_dir():
            parser.error(f"--cache-dir is not a directory: {_cd.resolve()}")

    # --reset/--reset-all wipe accumulated assets to start fresh; --resume
    # continues a prior run by skipping finished items. Combining is contradictory.
    if (args.reset or args.reset_all) and args.resume:
        parser.error("--reset/--reset-all and --resume are mutually exclusive (reset starts fresh; resume continues).")

    if args.reset_all:
        reset_state(dataset_name=args.dataset, assume_yes=args.yes, all_datasets=True)
    elif args.reset:
        reset_state(dataset_name=args.dataset, assume_yes=args.yes, all_datasets=False)

    # Sharding: `--shards N` with no `--shard-index` makes THIS process the
    # supervisor — it spawns the children and merges their CSVs, running no tasks
    # itself. With `--shard-index I` this process IS shard I and runs its stride
    # directly (for launching shards under an external scheduler). Neither flag
    # means the ordinary single-process run.
    shard_spec, shard_index = _parse_shard_args(parser, args)
    if shard_spec is not None and shard_index is None:
        raise SystemExit(_supervise_shards(args, shard_spec))

    shard = sharding.ShardIdentity(
        index=shard_index or 0,
        count=shard_spec or 1,
        run_id=os.environ.get(sharding.ENV_RUN_ID, ""),
    ) if shard_spec else sharding.ShardIdentity.from_env()

    asyncio.run(run_eval(
        dataset_name=args.dataset,
        limit=args.limit,
        random=args.random,
        seed=args.seed,
        resume=args.resume,
        items=items,
        frozen=args.frozen,
        frozen_asset_gt=args.frozen_asset_gt,
        traj_dirname_override=args.traj_dirname,
        config_overlay=args.config_overlay,
        canary_profile=args.canary_profile,
        csv_override=args.csv,
        cache_dir_override=args.cache_dir,
        dataloader_override=args.dataloader,
        shard=shard,
    ))


if __name__ == "__main__":
    main()
