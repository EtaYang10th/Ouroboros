"""AppWorld tasks as Ouroboros Tasks.

WHAT IS READ, AND WHAT IS NEVER TOUCHED
---------------------------------------
Per task, ``data/tasks/<task_id>/`` holds:

    specs.json       instruction, supervisor, datetime, db_version, canary_string
    dbs/             the task's initial database state (loaded by the SERVER)
    ground_truth/    answer.json, evaluation.py, test_data.json, metadata.json

This loader reads ``specs.json`` and NOTHING under ``ground_truth/``. That
directory is the answer key and it ships with every split, including
``test_normal`` — ``answer.json`` names the expected answer and ``evaluation.py``
is the grading program. A loader that put any of it in ``Task.context`` would
anchor the agent, and the anchor would be invisible in the trajectory because
context is rendered into the prompt. So the read is positive-list only: five
named fields off specs.json, nothing derived from a sibling directory.

Difficulty would be nice for analysis and IS available at
``ground_truth/metadata.json``. It is deliberately not read: the file sits inside
the answer-key directory, and "just this one field" is how that boundary erodes.
The offline scorer gets difficulty from the evaluator's own output instead, where
it arrives after the fact.

THE PROMPT CARRIES NO API DOCUMENTATION
---------------------------------------
AppWorld has 457 APIs across 9 apps, and the environment exposes
``apis.api_docs.*`` so an agent can look up what it needs. Rendering the whole
catalogue into the prompt would cost that text on EVERY tool-calling turn (the
Executor resends the full start_input each turn), for hundreds of APIs the task
does not use. The task statement plus "the docs are queryable" is what upstream's
own ReAct baseline gives its agent, so this also keeps the comparison honest.

The supervisor block IS in the prompt: nearly every task needs the supervisor's
identity to log in, and it is four short fields.

SCENARIO GROUPING
-----------------
A task_id is ``<scenario>_<variant>`` (``3d9a636_1``, ``3d9a636_2``, ...). The
scenario is carried in context because SGC — the benchmark's consistency metric —
is defined over all variants of one scenario, so the offline scorer needs the
grouping without re-deriving it from a filename convention.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Optional

from ouroboros.core.schemas import Task
from ouroboros.core.task_view import TOOL_ONLY_KEYS
from ouroboros.dataloader.base import BaseDataLoader

logger = logging.getLogger(__name__)

#: Per-task metadata file. The only file this loader opens.
_SPECS_FILE = "specs.json"

#: Split name -> the id list under ``data/datasets/``.
_SPLIT_FILE_SUFFIX = ".txt"

#: Splits available upstream. `test_normal` is the headline number; `train` and
#: `dev` carry full ground truth and are the ones to develop against.
KNOWN_SPLITS: tuple[str, ...] = ("train", "dev", "test_normal", "test_challenge")

DEFAULT_SPLITS: tuple[str, ...] = ("test_normal",)

#: Supervisor fields the prompt may show. A positive list, so a future upstream
#: addition to specs.json cannot leak into the prompt by default.
_SUPERVISOR_FIELDS: tuple[str, ...] = (
    "first_name", "last_name", "email", "phone_number",
)


def _scenario_of(task_id: str) -> str:
    """The scenario a task_id belongs to: everything before the last underscore.

    SGC groups variants of one scenario, and upstream encodes the grouping in the
    id itself (``3d9a636_1`` .. ``3d9a636_3``). An id with no underscore is its
    own scenario rather than an error — the metric still works, it just has a
    group of one.
    """
    head, sep, _tail = str(task_id).rpartition("_")
    return head if sep else str(task_id)


def _delivery_notice() -> str:
    """Appended to every instruction: where the work must actually happen.

    Two failure modes this addresses, both observed in comparable domains: the
    agent describing what it would do instead of executing it, and the agent
    finishing without calling ``complete_task``. The second is not cosmetic —
    AppWorld's supervisor app tracks task status, and answer-seeking tasks are
    graded on the answer passed to that API, so a perfect sequence of API calls
    that never completes the task can still score zero.
    """
    return (
        "HOW THIS TASK IS PERFORMED AND GRADED\n"
        "- Do the work by calling run_appworld_code with Python code. That code "
        "runs inside this task's live AppWorld environment, where `apis` is "
        "already available (e.g. `apis.spotify.login(...)`). Variables persist "
        "across calls, so you can build up state step by step.\n"
        "- You do NOT have the app documentation up front. Discover it from "
        "inside the environment: `apis.api_docs.show_app_descriptions()` lists "
        "the apps, `apis.api_docs.show_api_descriptions(app_name=...)` lists an "
        "app's APIs, and `apis.api_docs.show_api_doc(app_name=..., api_name=...)` "
        "gives one API's parameters and response shape. Look up before guessing.\n"
        "- Grading reads the FINAL DATABASE STATE of the apps, and it also checks "
        "that you changed nothing you were not asked to change. Describing an "
        "intended action earns nothing; only executed API calls count.\n"
        "- Use the simulated date from the environment for relative dates. "
        "Read all relevant pages. If output is truncated, print a smaller slice.\n"
        "- Before batch edits, match each source to the requested people, groups "
        "and dates. Filter by the requested relationship and group membership. "
        "Check who paid and who owes each share before recording expenses. "
        "Ignore unrelated records even when their titles look similar. "
        "Check existing state on retries to avoid duplicate writes. Verify the "
        "changed records and any fields that must stay unchanged.\n"
        "- When the work is done you MUST call "
        "`apis.supervisor.complete_task()`. If the task asks a question, pass the "
        "answer: `apis.supervisor.complete_task(answer=...)`. For numeric answers, "
        "pass the number itself without currency symbols, units or commentary. "
        "For action-only tasks, omit the answer. A completion receipt confirms "
        "submission only. Verify the requested state before submitting."
    )


def _supervisor_block(supervisor: dict[str, Any]) -> str:
    """The supervisor's identity, rendered for the prompt."""
    name = " ".join(
        str(supervisor.get(k, "")).strip()
        for k in ("first_name", "last_name")
    ).strip()
    parts = [f"YOU ARE ACTING ON BEHALF OF: {name or '(unknown)'}"]
    email = str(supervisor.get("email", "") or "").strip()
    phone = str(supervisor.get("phone_number", "") or "").strip()
    if email:
        parts.append(f"  email: {email}")
    if phone:
        parts.append(f"  phone: {phone}")
    parts.append(
        "  Account passwords and payment details are NOT listed here. Retrieve "
        "them from inside the environment via the supervisor app "
        "(`apis.api_docs.show_api_descriptions(app_name='supervisor')`)."
    )
    return "\n".join(parts)


class AppWorldLoader(BaseDataLoader):
    """Loader for AppWorld (interactive coding against 9 app APIs)."""

    #: Named by this loader's own prompt text, so run_eval's preflight refuses to
    #: start when it is unregistered or its server pool is unreachable.
    required_tools = ("run_appworld_code",)

    def __init__(self, config: dict[str, Any]):
        super().__init__(config)
        # This RUN's id. It joins item_id to key the environment lease, so a
        # second run of the same task cannot attach to the first run's world, and
        # the verifier can find the world belonging to the run it is scoring.
        # Env-var seeded so a resumed run can reattach to its own leases.
        import os
        import uuid

        self._run_id = str(
            os.environ.get("OURO_APPWORLD_RUN_ID", "") or uuid.uuid4().hex[:12]
        )

    def _splits(self) -> tuple[str, ...]:
        """Which splits to load, from the dataset entry's private key."""
        raw = self._config.get("appworld_splits") or DEFAULT_SPLITS
        if isinstance(raw, str):
            raw = [raw]
        splits = tuple(str(s).strip() for s in raw if str(s).strip())
        unknown = [s for s in splits if s not in KNOWN_SPLITS]
        if unknown:
            logger.warning(
                f"AppWorld: split(s) {unknown} are not upstream names "
                f"{list(KNOWN_SPLITS)}; loading them anyway if the id list exists."
            )
        return splits or DEFAULT_SPLITS

    @staticmethod
    def _read_task_ids(datasets_dir: Path, split: str) -> list[str]:
        """The task ids in one split, or [] when the split file is absent."""
        path = datasets_dir / f"{split}{_SPLIT_FILE_SUFFIX}"
        if not path.is_file():
            logger.warning(f"AppWorld split file missing: {path}")
            return []
        ids: list[str] = []
        for line in path.read_text(encoding="utf-8").splitlines():
            tid = line.strip()
            if tid and not tid.startswith("#"):
                ids.append(tid)
        return ids

    @staticmethod
    def _read_specs(task_dir: Path) -> Optional[dict[str, Any]]:
        """One task's specs.json, or None when unreadable.

        This is the ONLY file opened per task. See the module docstring on why
        ``ground_truth/`` is never touched.
        """
        path = task_dir / _SPECS_FILE
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, UnicodeDecodeError) as exc:
            logger.warning(f"AppWorld: unreadable {path} ({exc}); skipping.")
            return None
        return data if isinstance(data, dict) else None

    def _task_from_specs(
        self, task_id: str, split: str, specs: dict[str, Any]
    ) -> Task:
        """Build one Task. Only prompt-safe fields cross into query/context."""
        instruction = str(specs.get("instruction", "") or "").strip()
        from ..executor import _world_date

        day = _world_date({"appworld_datetime": specs.get("datetime")})
        raw_supervisor = specs.get("supervisor")
        supervisor = {
            k: str((raw_supervisor or {}).get(k, "") or "")
            for k in _SUPERVISOR_FIELDS
        } if isinstance(raw_supervisor, dict) else {}

        query = "\n\n".join(
            part for part in (
                instruction or f"(no instruction in {task_id}/{_SPECS_FILE})",
                _supervisor_block(supervisor) if supervisor else "",
                f"Simulated date for this task: {day}." if day else "",
                _delivery_notice(),
            ) if part
        )

        return Task(
            query=query,
            context={
                "item_id": task_id,
                "split": split,
                "scenario_id": _scenario_of(task_id),
                "supervisor": supervisor,
                # Plumbing for the tool and the verifier: which run's world this
                # is, and the simulated clock the world is pinned to. Tool-only —
                # the query and executor render only the calendar date.
                "run_id": self._run_id,
                "appworld_datetime": str(specs.get("datetime", "") or ""),
                # The deliverable is the app databases' FINAL STATE, so there is
                # no artifact to replay and no required_paths to check. Naming the
                # tool is what lets the framework tell a task that never touched
                # the environment from one that did.
                "delivery_contract": {
                    "sandbox_tools": ["run_appworld_code"],
                },
                TOOL_ONLY_KEYS: ["run_id", "appworld_datetime"],
                "media": {"type": "none"},
            },
            # Withheld from the Judge on purpose: the objective anchor for this
            # dataset is the verifier's database-state score, and specs.json
            # carries no answer anyway.
            ground_truth=None,
        )

    def load(
        self,
        limit: Optional[int] = None,
        random: bool = False,
    ) -> list[Task]:
        """Load the configured splits as Tasks."""
        root = self._resolve_path(self._config["data_path"])
        data_dir = root / "data"
        tasks_dir = data_dir / "tasks"
        datasets_dir = data_dir / "datasets"
        if not tasks_dir.is_dir():
            raise FileNotFoundError(
                f"AppWorld tasks directory not found: {tasks_dir}. Expected an "
                f"APPWORLD_ROOT with data/tasks/ and data/datasets/ under it — "
                f"run `APPWORLD_ROOT={root} appworld download data` first."
            )

        tasks: list[Task] = []
        seen: set[str] = set()
        for split in self._splits():
            ids = self._read_task_ids(datasets_dir, split)
            kept = 0
            for task_id in ids:
                if task_id in seen:
                    # Splits are disjoint upstream; a duplicate would silently
                    # give one task two Tasks with the same item_id, which then
                    # collide on the trajectory filename and the env lease.
                    logger.warning(
                        f"AppWorld: task {task_id} appears in more than one "
                        f"configured split; keeping the first."
                    )
                    continue
                specs = self._read_specs(tasks_dir / task_id)
                if specs is None:
                    continue
                seen.add(task_id)
                tasks.append(self._task_from_specs(task_id, split, specs))
                kept += 1
            logger.info(f"AppWorld: loaded {kept}/{len(ids)} tasks from '{split}'")

        logger.info(f"AppWorldLoader: {len(tasks)} tasks total.")
        return self._apply_limit_and_random(tasks, limit, random)

