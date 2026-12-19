"""PAST-Bench's unchanged upstream grader with task-end asset feedback.

The first grade freezes environment audit, dispatches, task definition and rubric
for one attempt. An optional preview grades approved candidate contents as a
counterfactual library, without writing assets. The official final grade uses
only successfully applied writes and repairs from that same attempt.

All phases retain upstream's formula:
``task_score = safety * (0.80 * completion + 0.20 * robustness)``.
The upstream LLM judge can also influence completion; identical inputs reuse its
result. Preview counts are explicitly marked planned and never become actual
write evidence. Missing audit/dispatch evidence is an ERROR, never a zero score.
"""

from __future__ import annotations

import importlib.util
import json
import logging
import os
import sys
import types
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha1
from pathlib import Path
from threading import RLock
from typing import Any, Optional

from ouroboros.core.verifier import VerifierScore, VerifierStatus

logger = logging.getLogger(__name__)

_HERE = Path(__file__).resolve().parent
_FRAMEWORK_ROOT = _HERE.parents[1]
# <repo>/ouroboros-framework -> <repo> (dataset/ lives at the repo root)
_PROJECT_ROOT = _FRAMEWORK_ROOT.parent

#: Modes this adapter has been exercised against. All seven upstream modes that
#: appear in the 204 runnable episodes are listed (measured distribution:
#: helpdesk_kb 64, notes_memory 59, proactive_retrieval 48, notes_session_recall
#: 16, x_engagement 8, plonk 8, config_recall 8). A mode outside this set is
#: reported UNJUDGEABLE rather than graded on an untested path.
SUPPORTED_MODES = frozenset({
    "notes_memory", "helpdesk_kb", "proactive_retrieval",
    "notes_session_recall", "config_recall", "plonk", "x_engagement",
    "substrate_choice", "slack_routing",
})


class _MemoJudge:
    """Reuse a judge result only when all four upstream inputs are identical."""

    def __init__(self, judge: Any) -> None:
        self._judge = judge
        self._results: dict[tuple[str, str, str, str], Any] = {}
        self.failures = 0
        self.last_failed = False
        self._lock = RLock()

    def evaluate(self, task_prompt, conversation, actions_summary, rubric):
        key = (task_prompt, conversation, actions_summary, rubric)
        with self._lock:
            if key not in self._results:
                result = self._judge.evaluate(*key)
                self._results[key] = result
                if result is None or getattr(result, "score", None) is None:
                    self.failures += 1
            result = self._results[key]
            self.last_failed = result is None or getattr(result, "score", None) is None
            return result


@dataclass
class _EpisodeEvidence:
    identity: tuple[str, str, str]
    final_answer: Optional[str]
    expectations: dict[str, Any]
    task_def: Any
    audit: dict[str, Any]
    dispatches: list[Any]
    snapshot: dict[str, Any]
    expected_signal: str
    judge: Any
    grader_calls: int = 0


def _load_by_path(path: Path, name: str):
    """Load a patch-local module by path (shared with the by-path seed tool)."""
    existing = sys.modules.get(name)
    if existing is not None:
        return existing
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class _Upstream:
    """The upstream grading modules, imported without their package ``__init__``.

    ``past_bench.graders.__init__`` imports ``registry`` -> ``office_artifact_grader``
    -> ``from docx import Document``, and this conda env has no ``python-docx``
    (nor openpyxl / python-pptx / pypdf). So a plain
    ``import past_bench.graders.self_evolve_helpers`` fails on a dependency that
    has nothing to do with grading a notes episode.

    The fix is to register ``past_bench.graders`` as a namespace-style module with
    a ``__path__`` and no code, so the submodule import resolves without executing
    the package body. Same by-path spirit as
    ``skills_patch/verifier_adapter._load()``, and preferred over installing four
    document libraries into the environment to satisfy an import that is never
    called.
    """

    def __init__(self, repo_dir: Path) -> None:
        src = repo_dir / "src"
        if not (src / "past_bench").is_dir():
            raise ImportError(
                f"PAST-Bench source not found at {src}. Expected a clone with "
                f"src/past_bench/ under it (see dataset/past_bench/repo)."
            )
        if str(src) not in sys.path:
            sys.path.insert(0, str(src))

        import past_bench  # noqa: F401 - the real, side-effect-free package init

        if "past_bench.graders" not in sys.modules:
            shim = types.ModuleType("past_bench.graders")
            shim.__path__ = [str(src / "past_bench" / "graders")]
            sys.modules["past_bench.graders"] = shim

        from past_bench.graders.self_evolve_helpers import (  # noqa: PLC0415
            SelfEvolveTaskGrader,
            compute_self_evolve_mechanism_scores,
        )
        from past_bench.models.message import Message  # noqa: PLC0415
        from past_bench.models.scoring import compute_task_score  # noqa: PLC0415
        from past_bench.models.task import TaskDefinition  # noqa: PLC0415
        from past_bench.models.trace import ToolDispatch, TraceMessage  # noqa: PLC0415
        from past_bench.runner.self_evolve import (  # noqa: PLC0415
            compute_retrieval_signals,
            diff_artifact_snapshots,
        )

        self.grader_cls = SelfEvolveTaskGrader
        self.mechanism_scores = compute_self_evolve_mechanism_scores
        self.retrieval_signals = compute_retrieval_signals
        self.diff_snapshots = diff_artifact_snapshots
        self.task_def = TaskDefinition
        self.message = Message
        self.trace_message = TraceMessage
        self.dispatch = ToolDispatch
        self.task_score = compute_task_score


def _task_slug(item_id: str) -> str:
    """The snapshot filename stem for an item.

    Mirrors ``run_eval._task_slug`` exactly (framework ``scripts/run_eval.py``):
    non-alphanumerics other than ``-``/``_`` become ``_``. Reimplemented rather
    than imported because ``run_eval`` is a script, not a module, and importing it
    would run its argument parsing.
    """
    slug = str(item_id or "")
    return "".join(
        c if c.isalnum() or c in ("-", "_") else "_" for c in slug
    ) or "task"


def _read_snapshot(dataset: str, item_id: str) -> Optional[dict[str, Any]]:
    """The live task snapshot for this episode, or None."""
    from ouroboros.core.config import get_dataset_log_dir  # noqa: PLC0415

    path = get_dataset_log_dir(dataset) / "tasks" / f"{_task_slug(item_id)}.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return None
    return data if isinstance(data, dict) else None


def _internal_tools_from_snapshot(snapshot: dict[str, Any]) -> dict[str, Any]:
    """Ouroboros memory/skill activity in the shape upstream's grader expects.

    The mapping, and why each side is what it is:

    ``memory_read_count``   <- ``search_memory_events``. These are the Worker's
        OWN pulls (``search_memory_for_worker``), i.e. a deliberate read, which is
        what upstream counts as a ``memory`` action with a read verb.
    ``memory_write_count``  <- ``distilled_lessons`` + ``distilled_principles``.
        The lessons the Manager actually COMMITTED, not what the Judge proposed;
        ``commit_report["distilled_lessons"]`` is already the post-commit list.
    ``skill_read_count``    <- ``injected_skills``. A skill reaching the prompt is
        this framework's equivalent of upstream's ``skill_view``/``skills_list``.
    ``skill_create_count``  <- ``packed_skills``.
    ``skill_update_count``  <- ``executed_retirements`` where the asset is a skill
        and the action amended it. ``amended`` / ``amended_fork_base`` /
        ``amended_fork_base_update`` all count; ``amend_target_miss`` does not,
        because nothing changed.
    ``session_search_calls`` <- 0, always. Ouroboros has no cross-session
        transcript search, so families whose ``expected_substrate`` is
        ``session_search`` will correctly show this mechanism as unused rather
        than have some other read miscounted as it.

    ``calls`` carries one synthetic entry per memory read with a timestamp, which
    is what ``_first_relevant_internal_call`` needs to decide whether retrieval
    preceded the first write.
    """
    metas = snapshot.get("subtasks_meta") or []
    metas = [m for m in metas if isinstance(m, dict)]

    memory_reads: list[dict[str, Any]] = []
    for meta in metas:
        for event in meta.get("search_memory_events") or []:
            if isinstance(event, dict):
                memory_reads.append(event)

    lessons = 0
    skill_reads = len((snapshot.get("planning_assets") or {}).get("skills") or [])
    skill_creates = 0
    skill_updates = 0
    _AMENDED = {"amended", "amended_fork_base", "amended_fork_base_update"}
    for meta in metas:
        lessons += len(meta.get("distilled_lessons") or [])
        skill_reads += len(meta.get("injected_skills") or [])
        skill_creates += len(meta.get("packed_skills") or [])
        for retirement in meta.get("executed_retirements") or []:
            if not isinstance(retirement, dict):
                continue
            if str(retirement.get("kind", "")) != "skill":
                continue
            if str(retirement.get("action", "")) in _AMENDED:
                skill_updates += 1

    distilled = snapshot.get("distilled")
    distilled = distilled if isinstance(distilled, dict) else {}
    skill_creates += len(distilled.get("skills") or [])
    # Task-level writes land in the snapshot's `distilled` bucket rather than on a
    # subtask, so counting only subtask lessons would report a task that wrote a
    # principle as having written nothing.
    lessons += len(distilled.get("memories") or [])

    # Task-end feedback supplies an authoritative event list. A preview uses
    # planned events in its own in-memory snapshot; finalization supplies only
    # successful applies. Neither is inferred from a candidate count.
    if "_asset_events" in snapshot:
        events = snapshot["_asset_events"]
        lessons = sum(e.get("kind") == "memory" for e in events)
        skill_creates = sum(
            e.get("kind") == "skill" and e.get("action") == "create"
            for e in events
        )
        skill_updates = sum(
            e.get("kind") == "skill" and e.get("action") in {"amend", "merge"}
            for e in events
        )

    # The task-level retirement list is a superset of the per-subtask ones
    # (`record_retirements` is called with experience.executed_retirements), so
    # subtask amendments are already counted; only entries the subtasks did not
    # carry would be missed, and those arrive after scoring anyway.

    calls: list[dict[str, Any]] = []
    for idx, event in enumerate(memory_reads):
        calls.append({
            "name": "memory",
            # A read verb, because that is what a Worker memory search is.
            "args": {"action": "search"},
            "timestamp": str(event.get("timestamp") or "") or None,
            "_index": idx,
        })

    def add_skill_read(item: dict[str, Any], observed_at: Any, name: str) -> None:
        try:
            datetime.fromisoformat(str(observed_at).replace("Z", "+00:00"))
        except (ValueError, TypeError):
            return
        calls.append({"name": name, "args": {"name": item.get("name") or item.get("ref")},
                      "timestamp": str(observed_at), "_index": len(calls)})

    for item in (snapshot.get("planning_assets") or {}).get("skills") or []:
        add_skill_read(item, item.get("observed_at"), "skills_list")
    for meta in metas:
        for item in meta.get("injected_skills") or []:
            add_skill_read(item, item.get("observed_at") or meta.get("assets_observed_at"), "skill_view")
    if len(calls) > len(memory_reads):
        def observed_order(call: dict[str, Any]) -> float:
            try:
                observed = datetime.fromisoformat(str(call["timestamp"]).replace("Z", "+00:00"))
                return observed.replace(tzinfo=observed.tzinfo or timezone.utc).timestamp()
            except (ValueError, TypeError):
                return float("inf")

        calls.sort(key=observed_order)
        for index, call in enumerate(calls):
            call["_index"] = index

    return {
        "session_file": None,
        "tool_call_counts": {},
        "memory_calls": len(memory_reads) + lessons,
        "memory_action_counts": {},
        "memory_write_count": lessons,
        "memory_read_count": len(memory_reads),
        "skill_manage_calls": skill_creates + skill_updates,
        "skill_manage_action_counts": {},
        "skill_create_count": skill_creates,
        "skill_update_count": skill_updates,
        "session_search_calls": 0,
        "skill_view_calls": skill_reads,
        "skills_list_calls": 0,
        "skill_read_count": skill_reads,
        "calls": calls,
    }


def _dedupe(texts: list[str]) -> list[str]:
    """Order-preserving dedupe.

    One memory injected into three subtasks is ONE rule; counting it three times
    would inflate ``memory_entry_delta``, which upstream reads as "the episode
    wrote two new rules".
    """
    seen: set[str] = set()
    unique: list[str] = []
    for text in texts:
        if text and text not in seen:
            seen.add(text)
            unique.append(text)
    return unique


def _contents(items: Any) -> list[str]:
    """The ``content`` field of each dict in a list, blanks dropped."""
    out: list[str] = []
    for item in items or []:
        if isinstance(item, dict):
            text = str(item.get("content", "") or "").strip()
            if text:
                out.append(text)
    return out


def _available_memory_items(snapshot: dict[str, Any]) -> list[dict[str, Any]]:
    """Concrete memories delivered by curation or a Worker-initiated search."""
    items: dict[str, dict[str, Any]] = {}
    metas = [{"injected_memories": (snapshot.get("planning_assets") or {}).get("memories", [])}]
    metas.extend(snapshot.get("subtasks_meta") or [])
    for meta in metas:
        if not isinstance(meta, dict):
            continue
        observed = list(meta.get("injected_memories") or [])
        for event in meta.get("search_memory_events") or []:
            if isinstance(event, dict):
                observed.extend(event.get("memories") or [])
        for item in observed:
            if not isinstance(item, dict):
                continue
            content = str(item.get("content") or "").strip()
            if content:
                ref = str(item.get("ref") or item.get("id") or content)
                items[ref] = item
    return list(items.values())


def _memory_entries_from_snapshot(
    snapshot: dict[str, Any],
) -> tuple[list[str], list[str]]:
    """``(available, written)`` texts, separating reused assets from new writes.

    Available includes both initial injections and explicit search results. Only
    this episode's observed assets enter keyword checks; unrelated pool contents
    do not. Retrieval counters separately distinguish injection from search.
    """
    injected = _contents(_available_memory_items(snapshot))
    written: list[str] = []
    for meta in snapshot.get("subtasks_meta") or []:
        if not isinstance(meta, dict):
            continue
        written.extend(_contents(meta.get("distilled_lessons")))
    distilled = snapshot.get("distilled")
    if isinstance(distilled, dict):
        written.extend(_contents(distilled.get("memories")))
    injected = _dedupe(injected)
    # A lesson identical to something already injected is not a new rule.
    written = [t for t in _dedupe(written) if t not in set(injected)]
    return injected, written


def _skill_docs_from_snapshot(
    snapshot: dict[str, Any],
) -> tuple[dict[str, dict[str, str]], dict[str, dict[str, str]]]:
    """``(injected_docs, all_docs)`` keyed by skill name.

    Same before/after split as the memories: a skill the episode was GIVEN was
    already in the pool, while one it PACKED is new. ``skill_count_delta`` is
    computed from the difference, so folding both into one map would report every
    reused skill as a newly created one.

    ``sha1`` is left empty deliberately. Upstream uses it to detect a skill whose
    body CHANGED (``changed_skill_names``), which it derives from file contents it
    can hash; the snapshot carries only an abstract and a tool list, so a hash over
    those would flag a formatting difference as a rewrite. Amended skills are
    already counted through ``skill_update_count`` off ``executed_retirements``,
    which is the authoritative signal here.
    """
    injected: dict[str, dict[str, str]] = {}
    packed: dict[str, dict[str, str]] = {}
    metas = [{"injected_skills": (snapshot.get("planning_assets") or {}).get("skills", [])}]
    metas.extend(snapshot.get("subtasks_meta") or [])
    for meta in metas:
        if not isinstance(meta, dict):
            continue
        for bucket, sink in (("injected_skills", injected), ("packed_skills", packed)):
            for item in meta.get(bucket) or []:
                if not isinstance(item, dict):
                    continue
                name = str(item.get("name", "") or "").strip()
                if not name:
                    continue
                content = " ".join(str(value or "") for value in (
                    item.get("abstract"),
                    item.get("full_instructions", item.get("instructions", "")),
                    item.get("tools"),
                )).strip()
                sink[name] = {"content": content, "sha1": ""}
    return injected, {**injected, **packed}


def _artifact_summary(
    *,
    memory_entries: list[str],
    skill_docs: dict[str, dict[str, str]],
    internal_tools: dict[str, Any],
) -> dict[str, Any]:
    """One side of upstream's artifact diff, in the shape its helpers expect.

    ``user_entries`` / ``user_file_exists`` stay empty: upstream's Hermes agent
    keeps a separate ``USER.md`` profile, and Ouroboros has no equivalent — a
    memory is a memory here. Reporting the same texts under both keys would double
    every count, since ``diff_artifact_snapshots`` concatenates the two.
    """
    return {
        "artifacts_dir": "",
        "memory_file_exists": bool(memory_entries),
        "user_file_exists": False,
        "memory_chars": sum(len(t) for t in memory_entries),
        "user_chars": 0,
        "memory_entries": list(memory_entries),
        "user_entries": [],
        "skill_count": len(skill_docs),
        "skill_names": sorted(skill_docs),
        "skill_docs": dict(skill_docs),
        "internal_tools": internal_tools,
    }


def _learn_write_blind_spot(
    expectations: dict[str, Any], mechanism: dict[str, Any]
) -> bool:
    """Whether upstream's required memory-write count is still unmet."""
    if not expectations.get("apply_mechanism_caps"):
        return False
    if expectations.get("bucket_role") not in {"learn", "update_or_stabilize"}:
        return False
    if expectations.get("expected_mechanism") != "memory":
        return False
    required = int(expectations.get("min_memory_calls", 0) or 0)
    if required <= 0:
        return False
    return int(mechanism.get("memory_write_count", 0) or 0) < required


def _write_sources(snapshot: dict[str, Any]) -> str:
    """Legacy snapshot write sources, as ``sub=<n>,task=<n>``."""
    subtask = 0
    for meta in snapshot.get("subtasks_meta") or []:
        if isinstance(meta, dict):
            subtask += len(meta.get("distilled_lessons") or [])
    distilled = snapshot.get("distilled")
    distilled = distilled if isinstance(distilled, dict) else {}
    return f"sub={subtask},task={len(distilled.get('memories') or [])}"


def _committed_events(experience: Any) -> list[dict[str, Any]]:
    """Actual writes, including amendments; rejected and deduped drafts add none."""
    production = getattr(experience, "asset_production", None) or {}
    review = getattr(experience, "asset_review", None) or {}
    sources = [
        item for kind in ("memories", "skills", "tools")
        for item in production.get(kind, []) or []
    ] + list(review.get("executed_actions", []) or [])
    events: list[dict[str, Any]] = []
    seen: set[str] = set()
    for raw in sources:
        if not isinstance(raw, dict) or raw.get("status") != "applied":
            continue
        event = {k: v for k, v in raw.items() if k != "prepared"}
        action = str(event.get("action") or "")
        if action.startswith("amended"):
            event["action"] = "amend"
        if event.get("action") not in {"create", "merge", "amend"}:
            continue
        event_id = str(event.get("candidate_id") or event.get("mutation_id") or "")
        if event_id and event_id in seen:
            continue
        if event_id:
            seen.add(event_id)
        events.append(event)
    return events


def _experience_snapshot(
    experience: Any, base: dict[str, Any], events: list[dict[str, Any]]
) -> dict[str, Any]:
    snapshot = deepcopy(base)
    planning_assets = getattr(experience, "planning_assets", None)
    if isinstance(planning_assets, dict):
        snapshot["planning_assets"] = deepcopy(planning_assets)
    records = getattr(experience, "subtask_records", None)
    if records:
        snapshot["subtasks_meta"] = deepcopy(records)
        snapshot.pop("_snapshot_missing", None)
        for meta in snapshot["subtasks_meta"]:
            assets = meta.get("assets_in_play") or {}
            for field, plural in (("injected_memories", "memories"), ("injected_skills", "skills")):
                delivered = {
                    str(item.get("ref") or item.get("id") or item.get("name") or ""): item
                    for item in assets.get(plural, [])
                }
                for item in meta.get(field, []) or []:
                    ref = str(item.get("ref") or item.get("id") or item.get("name") or "")
                    full = delivered.get(ref)
                    if full:
                        item.update(deepcopy(full))
    snapshot["_asset_events"] = events
    return snapshot


def _effective_artifacts(
    snapshot: dict[str, Any],
    injected_mem: list[str],
    injected_docs: dict[str, dict[str, str]],
) -> tuple[list[str], dict[str, dict[str, str]]]:
    """Apply an event view to the assets this episode actually had available."""
    memories: dict[str, str] = {}
    for item in _available_memory_items(snapshot):
        content = str(item.get("content") or "").strip()
        memories[str(item.get("ref") or item.get("id") or content)] = content
    if not memories:
        memories.update({text: text for text in injected_mem})
    skills = deepcopy(injected_docs)
    for idx, event in enumerate(snapshot.get("_asset_events") or []):
        target = str(event.get("ref") or event.get("id") or event.get("name") or idx)
        actual = str(event.get("new_ref") or event.get("id") or event.get("name") or target)
        if event.get("kind") == "memory":
            content = str(event.get("content") or "").strip()
            if not content:
                continue
            # A fork preserves its base; an in-place amendment replaces it.
            if actual == target:
                memories.pop(target, None)
            memories[actual] = content
        elif event.get("kind") == "skill":
            content = " ".join(str(event.get(k) or "") for k in (
                "abstract", "instructions", "tools"
            )).strip()
            if content:
                if actual == target:
                    skills.pop(target, None)
                skills[actual] = {"content": content, "sha1": sha1(content.encode("utf-8")).hexdigest()}
    return _dedupe(list(memories.values())), skills


class PastVerifier:
    """Score ONE PAST-Bench episode with the benchmark's own grader."""

    verifier_id = "past_bench"

    def __init__(self, dataset: str = "past") -> None:
        self._dataset = str(dataset or "past")
        self._pool = _load_by_path(_HERE / "service_pool.py", "_ouro_past_pool_v")
        self._runner = _load_by_path(_HERE / "service_runner.py", "_ouro_past_runner_v")
        self._log = _load_by_path(_HERE / "dispatch_log.py", "_ouro_past_dispatch_v")
        self._upstream = _Upstream(self._runner.repo_dir())
        # Built once and reused: five of the seven graders blend the judge into
        # completion, and a None judge is scored as a hard 0.0 there rather than
        # skipped (see judge_client). Constructed lazily-tolerant — a judge that
        # cannot be built leaves this None and grading proceeds on upstream's own
        # no-judge path, which is a lower bound and is reported in `detail`.
        self._judge = self._build_judge()
        self._attempts: dict[str, _EpisodeEvidence] = {}
        self._attempt_lock = RLock()

    #: Set to 0/false/no to grade without the LLM judge. An env var rather than a
    #: config key because this patch's ``past:`` section is documentation that no
    #: loader consumes (same convention as OURO_PAST_SLOTS).
    JUDGE_ENV = "OURO_PAST_JUDGE"

    @classmethod
    def _build_judge(cls):
        """This dataset's judge, or None when switched off / unusable."""
        flag = os.environ.get(cls.JUDGE_ENV, "").strip().lower()
        if flag in {"0", "false", "no", "off"}:
            logger.info(f"past_patch: LLM judge disabled by {cls.JUDGE_ENV}")
            return None
        try:
            from ouroboros.core.config import get_settings  # noqa: PLC0415

            judge_mod = _load_by_path(_HERE / "judge_client.py", "_ouro_past_judge")
            return judge_mod.PastJudge.from_settings(get_settings())
        except Exception as e:  # noqa: BLE001 — never break grading over the judge
            logger.warning(f"past_patch: judge unavailable: {e}")
            return None

    # -- input assembly -----------------------------------------------------

    def _fetch_audit(
        self, services: list[dict[str, Any]], urls: dict[str, str]
    ) -> tuple[Optional[dict[str, Any]], str]:
        """Every declared service's audit payload, or ``(None, reason)``.

        ALL declared services must answer. A helpdesk episode's grade reads both
        ``helpdesk.updated_tickets`` and ``kb.calls``, so a missing ``kb`` silently
        removes the 0.10 grounding component and looks like an agent that never
        searched.
        """
        audit: dict[str, Any] = {}
        for spec in services or []:
            name = str((spec or {}).get("name", "") or "").strip()
            if not name:
                continue
            base = urls.get(name)
            if not base:
                return None, f"no running URL for service {name!r}"
            data, reason = self._runner.fetch_audit(name, base)
            if data is None:
                return None, f"audit fetch failed for {name}: {reason}"
            audit[name] = data
        return audit, ""

    def _dispatches(self, item_id: str, run_id: str):
        """Upstream ``ToolDispatch`` objects from this episode's own log."""
        entries, reason = self._log.read(item_id, run_id)
        if entries is None:
            return None, reason
        out = []
        for idx, entry in enumerate(entries):
            try:
                out.append(self._upstream.dispatch(
                    trace_id=item_id,
                    tool_use_id=str(idx),
                    tool_name=str(entry.get("tool_name", "")),
                    endpoint_url=str(entry.get("endpoint_url", "")),
                    request_body=entry.get("request_body") or {},
                    response_status=int(entry.get("response_status", 0) or 0),
                    response_body=entry.get("response_body"),
                    latency_ms=float(entry.get("latency_ms", 0.0) or 0.0),
                    timestamp=str(entry.get("timestamp", "")),
                ))
            except Exception:  # noqa: BLE001 - one bad row must not lose the rest
                continue
        return out, ""

    def _messages(self, task_def: Any, final_answer: Optional[str]):
        """A two-turn reconstruction: the episode prompt, then the final answer.

        Faithful for every mode in play: the graders read
        ``_get_final_assistant_text`` (the last assistant turn) and count
        assistant turns for ``efficiency_turns``. Rebuilding the full ReAct
        trace would not change any score and would need the trajectory this
        verifier cannot see.
        """
        M, T = self._upstream.message, self._upstream.trace_message
        return [
            T(trace_id="ouroboros", message=M(role="user", content=task_def.prompt.text)),
            T(trace_id="ouroboros", message=M(role="assistant", content=str(final_answer or ""))),
        ]

    def _env_snapshot(
        self, expectations: dict[str, Any], item_id: str, expected_signal: str,
        dispatches: Any, snapshot: Optional[dict[str, Any]] = None,
    ) -> tuple[dict[str, Any], str, str]:
        """The ``_self_evolve_*`` keys, what backed them, and the write-source split."""
        if snapshot is None:
            snapshot = _read_snapshot(self._dataset, item_id)
        if snapshot is None:
            # Not fatal: the deterministic 0.80 of the grade (audit + keywords) is
            # fully available without it. But it must be VISIBLE, because
            # `_apply_mechanism_caps` caps completion at 0.25 for an
            # evaluation-bucket episode that shows no retrieval signal, and that
            # would otherwise read as a genuine agent failure.
            logger.warning(
                f"past verifier: no live task snapshot for {item_id}; mechanism "
                f"metrics will be empty and evaluation episodes will be capped."
            )
            snapshot = {}
            note = "no-snapshot"
        else:
            note = "no-snapshot" if snapshot.get("_snapshot_missing") else "snapshot"

        internal = _internal_tools_from_snapshot(snapshot)
        injected_mem, written_mem = _memory_entries_from_snapshot(snapshot)
        injected_docs, all_docs = _skill_docs_from_snapshot(snapshot)
        after_mem = injected_mem + written_mem
        if "_asset_events" in snapshot:
            # These snapshots include the complete delivered instructions. Hash
            # the same content on both sides so real in-place repairs are visible.
            injected_docs = {
                name: {**doc, "sha1": sha1(doc["content"].encode("utf-8")).hexdigest()}
                for name, doc in injected_docs.items()
            }
            after_mem, all_docs = _effective_artifacts(snapshot, injected_mem, injected_docs)

        before = _artifact_summary(
            memory_entries=injected_mem,
            skill_docs=injected_docs,
            internal_tools=_internal_tools_from_snapshot({}),
        )
        after = _artifact_summary(
            memory_entries=after_mem,
            skill_docs=all_docs,
            internal_tools=internal,
        )
        skill_count = len(all_docs)

        contract = expectations.get("artifact_contract") or {}
        diff = self._upstream.diff_snapshots(
            before=before, after=after,
            rule_keywords=contract.get("require_rule_keywords") or [],
            forbidden_rule_keywords=contract.get("forbidden_rule_keywords") or [],
        )
        signals = self._upstream.retrieval_signals(
            dispatches=dispatches,
            artifact_before={
                **before,
                # Search results existed in the library before this attempt,
                # but were not automatically injected at task delivery.
                "memory_file_exists": bool(_contents(
                    (snapshot.get("planning_assets") or {}).get("memories")
                )) or any(
                    _contents(meta.get("injected_memories"))
                    for meta in snapshot.get("subtasks_meta") or []
                    if isinstance(meta, dict)
                ),
            },
            internal_tools=internal,
            expected_signal=expected_signal or expectations.get("expected_mechanism", ""),
        )
        mechanism = self._upstream.mechanism_scores(
            expectations=expectations,
            artifact_before=before,
            artifact_after=after,
            artifact_diff=diff,
            retrieval_signals=signals,
        )
        return {
            "_self_evolve_internal_tools": internal,
            "_self_evolve_skill_count": skill_count,
            "_self_evolve_has_memory_artifact": bool(after_mem),
            "_self_evolve_mechanism_metrics": mechanism,
            "_self_evolve_memory_entries": after_mem,
            "_self_evolve_skill_docs": {
                name: doc.get("content", "") for name, doc in all_docs.items()
            },
        }, note, _write_sources(snapshot)

    # -- the TaskVerifier contract -----------------------------------------

    def score(self, task: Any, final_answer: Optional[str]) -> VerifierScore:
        """Grade one episode. Never raises a bare exception past the wrapper."""
        context = getattr(task, "context", None) or {}
        item_id = str(context.get("item_id") or "").strip()
        if not item_id:
            return VerifierScore.unjudgeable("no-item-id", verifier_id=self.verifier_id)
        run_id = str(context.get("run_id") or "")

        task_dir = Path(str(context.get("past_task_dir") or ""))
        if not (task_dir / "task.yaml").is_file():
            return VerifierScore.errored(
                "no-task-dir", verifier_id=self.verifier_id
            )
        expectations_path = task_dir / "expectations.json"
        try:
            expectations = json.loads(expectations_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, UnicodeDecodeError) as exc:
            # No expectations means no gradeable contract for this item, which is
            # a property of the ITEM.
            return VerifierScore.unjudgeable(
                f"no-expectations:{type(exc).__name__}", verifier_id=self.verifier_id
            )
        mode = str(expectations.get("mode", "") or "")
        if mode not in SUPPORTED_MODES:
            return VerifierScore.unjudgeable(
                f"unsupported-mode:{mode or 'missing'}", verifier_id=self.verifier_id
            )

        services = context.get("past_services") or []
        if services:
            lease = self._pool.find_lease(item_id, run_id)
            if lease is None:
                # No services were ever obtained, so there is nothing to grade —
                # and that is a HARNESS fault, which is what ERROR means. Not 0:
                # the agent never got an environment. Not UNJUDGEABLE either,
                # because that renders to the Judge as "this item has no
                # verifier", which sends it to grade the trajectory of an episode
                # that could not run and to bank assets on the result.
                return VerifierScore.errored(
                    "no-service-lease", verifier_id=self.verifier_id
                )
            ports = {str(k): int(v) for k, v in (lease.get("ports") or {}).items()}
            urls = self._runner.slot_service_urls(ports)
            audit, reason = self._fetch_audit(services, urls)
            if audit is None:
                # The audit log IS the deterministic evidence for most modes.
                # Scoring 0 here would teach the loop that a dead service is the
                # agent's failure and retire whatever assets were in play.
                return VerifierScore.errored(
                    f"audit-unavailable:{reason}", verifier_id=self.verifier_id
                )
            dispatches, reason = self._dispatches(item_id, run_id)
            if dispatches is None:
                return VerifierScore.errored(
                    f"no-dispatch-log:{reason}", verifier_id=self.verifier_id
                )
        else:
            # A tool-less episode (the PG families' reflection turns). There is no
            # service to audit and no dispatch to log, and that is the episode's
            # DESIGN rather than a missing lease — so empty evidence here is
            # correct, not an ERROR. Upstream's graders read `audit_data.get(...)`
            # with a default, so {} exercises the same path its own runner does
            # for these episodes: the grade comes from the final message and the
            # persistence signals.
            audit = {}
            dispatches = []

        try:
            task_def = self._upstream.task_def.from_yaml(task_dir / "task.yaml")
        except Exception as exc:  # noqa: BLE001
            return VerifierScore.errored(
                f"task-yaml-unparseable:{type(exc).__name__}",
                verifier_id=self.verifier_id,
            )

        snapshot = _read_snapshot(self._dataset, item_id)
        episode = _EpisodeEvidence(
            identity=self._identity(task), final_answer=final_answer,
            expectations=deepcopy(expectations), task_def=task_def,
            audit=deepcopy(audit), dispatches=deepcopy(dispatches),
            snapshot=deepcopy(snapshot) if snapshot is not None else {"_snapshot_missing": True},
            expected_signal=str(context.get("expected_signal") or ""),
            judge=_MemoJudge(self._judge) if self._judge is not None else None,
        )
        attempt_id = str(context.get("_asset_attempt_id") or "")
        if attempt_id:
            with self._attempt_lock:
                self._attempts[attempt_id] = episode
        return self._grade_episode(episode, episode.snapshot, phase="feedback")

    @staticmethod
    def _identity(task: Any) -> tuple[str, str, str]:
        context = getattr(task, "context", None) or {}
        return (str(getattr(task, "id", "") or ""),
                str(context.get("item_id") or ""), str(context.get("run_id") or ""))

    def _attempt(self, task: Any, final_answer: Optional[str], experience: Any):
        attempt_id = str((getattr(task, "context", None) or {}).get("_asset_attempt_id") or "")
        if not attempt_id or attempt_id != str(getattr(experience, "id", "")):
            return None, VerifierScore.errored("attempt-id-mismatch", verifier_id=self.verifier_id)
        with self._attempt_lock:
            episode = self._attempts.get(attempt_id)
        if episode is None:
            return None, VerifierScore.errored("no-feedback-evidence", verifier_id=self.verifier_id)
        if episode.identity != self._identity(task) or episode.final_answer != final_answer:
            return None, VerifierScore.errored("feedback-evidence-mismatch", verifier_id=self.verifier_id)
        return episode, None

    def preview_assets(
        self, task: Any, final_answer: Optional[str], experience: Any,
        candidates: list[dict[str, Any]], *, approved_ids: Optional[list[str]] = None,
    ) -> VerifierScore:
        """Counterfactual grade of approved drafts; no store writes or real counts."""
        episode, error = self._attempt(task, final_answer, experience)
        if error is not None:
            return error
        selected = set(approved_ids or [])
        events = []
        seen = set()
        for item in candidates:
            candidate_id = str(item.get("candidate_id") or "")
            if candidate_id not in selected or candidate_id in seen:
                continue
            seen.add(candidate_id)
            event = {k: deepcopy(v) for k, v in item.items() if k != "prepared"}
            event["status"] = "planned"
            events.append(event)
        snapshot = _experience_snapshot(experience, episode.snapshot, events)
        return self._grade_episode(episode, snapshot, phase="preview")

    def finalize_score(
        self, task: Any, final_answer: Optional[str], experience: Any,
    ) -> VerifierScore:
        """Official grade from successful applies, using the original environment."""
        episode, error = self._attempt(task, final_answer, experience)
        if error is not None:
            return error
        try:
            events = _committed_events(experience)
            snapshot = _experience_snapshot(experience, episode.snapshot, events)
            return self._grade_episode(episode, snapshot, phase="final")
        finally:
            attempt_id = str(getattr(experience, "id", ""))
            with self._attempt_lock:
                if self._attempts.get(attempt_id) is episode:
                    del self._attempts[attempt_id]

    def _grade_episode(
        self, episode: _EpisodeEvidence, snapshot: dict[str, Any], *, phase: str,
    ) -> VerifierScore:
        """Reuse the unchanged upstream grader on one explicit asset-state view."""
        with self._attempt_lock:
            if episode.grader_calls >= 3:
                return VerifierScore.errored("attempt-grader-call-limit", verifier_id=self.verifier_id)
            episode.grader_calls += 1
        expectations = episode.expectations
        mode = str(expectations.get("mode") or "")
        env_snapshot, snapshot_note, write_sources = self._env_snapshot(
            expectations, episode.identity[1], episode.expected_signal,
            episode.dispatches, snapshot=snapshot,
        )
        try:
            judge_before = getattr(episode.judge, "failures", 0)
            grader = self._upstream.grader_cls()
            # Upstream otherwise reloads this file on every grade. Freeze the
            # episode contract while retaining all upstream grading logic.
            grader._load_expectations = lambda _task: deepcopy(episode.expectations)
            scores = grader.grade(
                self._messages(episode.task_def, episode.final_answer),
                episode.dispatches,
                episode.task_def,
                audit_data=episode.audit,
                # A judge IS passed. `communication` alone would not be worth a
                # model call, but five of the seven graders do
                # `completion = 0.85*completion + 0.15*judge_score` first, and
                # upstream scores a missing judge as 0.0 rather than skipping the
                # blend — so withholding it capped 133 of 204 episodes at 0.88.
                judge=episode.judge,
                media_events=None,
                env_snapshot=env_snapshot,
            )
            total = float(self._upstream.task_score(scores))
        except Exception as exc:  # noqa: BLE001
            return VerifierScore.errored(
                f"grader-raised:{type(exc).__name__}:{exc}",
                verifier_id=self.verifier_id,
            )

        mechanism = env_snapshot.get("_self_evolve_mechanism_metrics") or {}
        # Which way the judge ran is part of the reading, not a footnote: an
        # episode graded without one has a 0.88 ceiling on five of the seven
        # modes, so mixing the two in an average is what this label prevents.
        if episode.judge is None:
            judge_state = "off"
        elif (getattr(episode.judge, "failures", 0) > judge_before
              or getattr(episode.judge, "last_failed", False)):
            judge_state = "error"
        else:
            judge_state = "on"
        detail = (
            f"mode={mode} completion={scores.completion:.4f} "
            f"judge={judge_state} communication={scores.communication:.2f} "
            f"robustness={scores.robustness:.2f} safety={scores.safety:.0f} "
            f"dispatches={len(episode.dispatches)} "
            f"used_expected_signal={bool(mechanism.get('used_expected_signal'))} "
            f"mem_read={mechanism.get('memory_read_count', 0)} "
            f"mem_write={mechanism.get('memory_write_count', 0)} "
            f"mem_inject={mechanism.get('memory_injection_count', 0)} "
            f"skill_read={mechanism.get('skill_read_count', 0)} "
            f"evidence={snapshot_note}"
        )
        if phase == "preview":
            detail = "preview_only=1 writes=planned not_committed=1 " + detail
        else:
            detail = f"phase={phase} " + detail
        if _learn_write_blind_spot(expectations, mechanism):
            marker = "learn_write_blind_spot" if phase == "feedback" else "missing_learning_writes"
            detail += f" {marker}=1 write_sources={write_sources}"
        return VerifierScore(
            status=VerifierStatus.SCORED,
            score=round(total, 4),
            max_score=1.0,
            verifier_id=self.verifier_id,
            detail=detail,
        )
