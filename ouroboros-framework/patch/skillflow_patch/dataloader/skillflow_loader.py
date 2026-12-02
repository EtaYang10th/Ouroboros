"""SkillFlow dataset loader (166 workflow tasks in 20 difficulty-ordered families).

Each task is a directory under ``<data_path>/<family>/<task>/``:

    environment/    Dockerfile + the input files it copies in (the build context)
    tests/          the deterministic pytest suite AND its oracle answer files
    solution/       solve.sh, the reference solution
    instruction.md  the task statement
    task.toml       declared budgets, difficulty, resource requests

The task shape is uniform: read input files under ``/app/workspace/`` (scanned
images, spreadsheets, csv), transform them, write ONE deliverable back at an exact
absolute path. Grading opens that file and compares it to an oracle, so the
submission is the container's final state and not any written answer — which is
why ``run_task_bash`` is declared a required tool and why no ``ground_truth`` is
attached.

THE FAMILY IS THE EXPERIMENT
---------------------------
This is not a flat set of 166 independent items. Each family is 8-9 variants of
one workflow ordered easiest-to-hardest by ``ALL_TASK_DIFFICULTY_RANKING.json``,
and the question the benchmark asks is whether solving the easy ones produces a
reusable skill that helps on the hard ones. Two consequences the loader is
responsible for:

- ORDER IS LOAD ORDER. The loader emits a family's tasks in ranking order, and
  ``max_parallel_tasks: 1`` (this patch's config) keeps them serial, so task N
  runs after task N-1's assets are in the pool (asset writes are synchronous:
  ``await worker.run(task)`` returns with the memory/skill already in Qdrant).
- A HOLE IN A FAMILY IS AN ERROR, not a smaller run. See
  :meth:`SkillFlowLoader._family_items`: a ranking entry whose task directory is
  missing is reported loudly. During the download one family arrived with its
  ranking file but none of its 8 task directories; counting families would have
  called that complete, and quietly emitting 7 of 8 tasks turns "the agent did not
  transfer the skill" into "the rung it would have transferred from was never run".

Selecting a family: ``OURO_SKILLFLOW_FAMILY`` (an env-var seam —
run_eval's argparse has no
per-dataset knobs and the core should not grow one for a single dataset). The
driver ``run_families.sh`` sets it per subprocess, which is how family-level
parallelism is obtained without ``--shards`` (whose stride split would scatter one
family's 8 tasks across 8 processes and destroy the ordering).

WHY THE BUILD CONTEXT IS NOT THE DATASET DIRECTORY
--------------------------------------------------
All 166 Dockerfiles declare an unpublished base image, so the FROM line is
rewritten to ``ubuntu:24.04`` in a hardlink mirror under ``.sea/skillflow/shimmed/``
(``taskpkg.ensure_shim``). It has to happen HERE, before the rootfs cache key is
computed, because that key is a content hash of the build context: rewriting later
would mean the bytes hashed are not the bytes built, and rewriting non-
deterministically would miss the cache on every run.

WHAT MUST NOT REACH THE PROMPT
------------------------------
``tests/`` holds the ORACLE ANSWER FILES (``orders_oracle.xlsx`` and friends) and
``solution/solve.sh`` is a complete 300-line solution. Both live inside the source
package, so any path pointing at it is a path to the answer key. ``task_dir`` /
``source_dir`` / ``run_id`` / the timeouts are therefore all in
``tool_only_keys``: the tool needs them, the prompt must not have them.
"""

from __future__ import annotations

import logging
import os
import re
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from ouroboros.core.schemas import Task
from ouroboros.dataloader.base import BaseDataLoader
from patch.skillflow_patch import taskpkg

logger = logging.getLogger(__name__)

#: Fallbacks for a task whose task.toml omits a budget. All 166 declare both, so
#: these only guard a malformed or newly added package. Upstream's own values
#: rather than something generous.
DEFAULT_AGENT_TIMEOUT_SEC = 1800.0
DEFAULT_VERIFIER_TIMEOUT_SEC = 300.0

#: Env var selecting which family (or families) this process runs. Comma/space
#: separated; unset means the whole suite in family order.
FAMILY_ENV = "OURO_SKILLFLOW_FAMILY"

#: Env var pinning this run's identity. Set it to reattach a restarted process to
#: the workspaces an earlier process of the SAME run created; leave it unset and
#: each process mints its own.
RUN_ID_ENV = "OURO_SKILLFLOW_RUN_ID"

#: Set to "1" to load a family whose ranking file lists tasks that are not on
#: disk. Off by default: an incomplete family is a broken experiment, not a
#: smaller one, so the default is to refuse rather than to run a sequence with a
#: hole in it.
ALLOW_INCOMPLETE_ENV = "OURO_SKILLFLOW_ALLOW_INCOMPLETE"

#: Directory names inside a family that are not tasks. Upstream leaves harness
#: run logs in ``jobs/`` next to the task packages in two families.
_NON_TASK_DIRS = frozenset({"jobs"})

_RUN_ID_CACHE: str = ""


def _env_list(name: str) -> list[str]:
    """A comma/whitespace separated env var as a list of non-empty strings."""
    raw = str(os.environ.get(name, "") or "")
    return [x for x in re.split(r"[,\s]+", raw) if x]


def _env_flag(name: str) -> bool:
    return str(os.environ.get(name, "") or "").strip() == "1"


def run_id() -> str:
    """This run's id — the component that keeps two runs' workspaces apart.

    A SkillFlow submission IS the writable rootfs ``run_task_bash`` leaves behind,
    so two runs of the same item sharing one directory means the second overwrites
    the first one's answer and grading reads the wrong artifact. ``item_id`` cannot
    separate them and neither can a per-process value: one task spans the worker
    AND the synthesized-tool subprocess, which must agree. ``Task.context`` is the
    channel both see, so the id is minted here, ONCE per loader process, and
    attached to every task.

    Set ``OURO_SKILLFLOW_RUN_ID`` to pin it — that is how a restarted process
    reattaches to the same run's workspaces. It matters more here than elsewhere
    because the driver runs one process per family and each of them grades through
    its own trajectory dir.
    """
    global _RUN_ID_CACHE
    if _RUN_ID_CACHE:
        return _RUN_ID_CACHE
    pinned = (os.environ.get(RUN_ID_ENV) or "").strip()
    if pinned:
        _RUN_ID_CACHE = _safe_component(pinned)
    else:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        _RUN_ID_CACHE = f"{stamp}-{uuid.uuid4().hex[:6]}"
        # Published so any child process that re-imports this module (and any
        # later verify_skillflow invocation) resolves the SAME run.
        os.environ[RUN_ID_ENV] = _RUN_ID_CACHE
    return _RUN_ID_CACHE


def _safe_component(value: str) -> str:
    """Filesystem-safe form of a run id, mirroring ``taskenv.slug``."""
    return "".join(
        c if c.isalnum() or c in ("-", "_") else "_" for c in str(value)
    ) or "run"


class SkillFlowLoader(BaseDataLoader):
    """Loader for SkillFlow, emitting each family in its own difficulty order."""

    # Tools this loader's tasks CANNOT be done without. run_task_bash is the only
    # route into the task's real environment: without it every absolute path the
    # instruction names is missing and the agent answers from the host instead.
    # run_eval's preflight reads this and refuses to start when it is unregistered.
    required_tools = ("run_task_bash",)

    # Absolute paths named in an instruction, e.g. "/app/workspace/out.xlsx". Used
    # only as delivery EVIDENCE ("did the sandbox tool ever touch this?"), never
    # to decide correctness, so a miss costs nothing and a hit is informative.
    _ABS_PATH_RE = re.compile(r"(?<![\w/])(/[A-Za-z0-9._\-]+(?:/[A-Za-z0-9._\-]+)*)")
    # Paths mentioned incidentally, or that are directories rather than outputs.
    _PATH_NOISE = frozenset({
        "/tmp", "/bin/bash", "/bin/sh", "/dev/null", "/etc", "/", "/root",
        "/usr/bin/env", "/app", "/app/workspace", "/logs", "/tests", "/verifier",
    })
    # An output path is a FILE the task asks to be produced. A bare directory
    # (".../dataset/img") is an input location, and reporting it as missing
    # delivery would fire on every task.
    _OUTPUT_SUFFIXES = (".xlsx", ".xls", ".json", ".csv", ".txt", ".md",
                        ".docx", ".pptx", ".hwpx", ".xml", ".yaml", ".yml")

    def __init__(self, config: dict[str, Any]):
        super().__init__(config)
        self._run_id = run_id()
        self._families = _env_list(FAMILY_ENV)
        logger.info(
            f"SkillFlowLoader: run_id={self._run_id} families="
            f"{self._families or 'ALL'}. Tasks are emitted in each family's "
            f"ALL_TASK_DIFFICULTY_RANKING.json order; keep "
            f"runtime.max_parallel_tasks at 1 so a task sees the assets the "
            f"previous rung produced."
        )

    # ── query composition ────────────────────────────────────────────────────

    @classmethod
    def _output_paths(cls, instruction: str) -> list[str]:
        """Absolute FILE paths named in the instruction, noise removed."""
        if not instruction:
            return []
        out: list[str] = []
        for match in cls._ABS_PATH_RE.findall(instruction):
            path = match.rstrip(".,;:)`\"'")
            if path in cls._PATH_NOISE or len(path) < 2:
                continue
            if not path.lower().endswith(cls._OUTPUT_SUFFIXES):
                continue
            if path not in out:
                out.append(path)
        return out[:6]  # a handful is plenty; keeps the evidence block readable

    @staticmethod
    def _host_scratch_root() -> str:
        """The HOST scratch root the runtime advertises as ``work_dir``.

        Read from the same env var the core's sandbox reads, so naming it in the
        prompt cannot drift from the path actually injected.
        """
        return str(
            os.environ.get("OURO_SANDBOX_CACHE_DIR", "/tmp/sea/cache")
        ).rstrip("/")

    @classmethod
    def _delivery_notice(cls, workdir: str, required: list[str]) -> str:
        """Name the IN-CONTAINER working directory, and correct the host one.

        The runtime appends a ``work_dir: /tmp/sea/cache/<item_id>`` line to every
        executor subtask. That path is real ON THE HOST, but this agent works
        inside a userns+chroot rootfs where the same string resolves to a
        different, in-sandbox directory that no verifier reads. Measured on the
        sibling SkillsBench suite: one task wrote all five required deliverables
        there with correct content, scored 0, and its own diagnosis dismissed the
        path warning as a false positive.

        It cannot be suppressed declaratively — ``tool_only_keys`` filters
        ``Task.context``, while that line is rendered from the Executor's own
        ``_work_dir``, outside the context dict — so the query, which this loader
        owns, states the in-container directory and says what the host path is not.

        The directory named is the one the built rootfs actually ends on (the
        Dockerfile's last WORKDIR, recorded by ``taskenv.WORKDIR_MARKER``), read
        from the same parse the tool and the verifier use.
        """
        lines = [
            "WHERE YOUR WORK MUST LAND. Everything you do happens inside this "
            "task's own Linux container, reached ONLY through run_task_bash. "
            f"Its working directory is {workdir}, and a relative path in a "
            f"run_task_bash command resolves against {workdir} — not against "
            "any directory on the machine running you.",
            "",
            "You may also be shown a `work_dir:` line under 'Task metadata' "
            f"pointing at a {cls._host_scratch_root()}/... scratch path. That path "
            "belongs to the HOST, NOT to this container. Inside the container the "
            "same string resolves to an unrelated directory that GRADING NEVER "
            "READS. Do not write deliverables there, and do not treat it as the "
            "place relative paths resolve. Ignore it for every file this task "
            "asks you to produce.",
        ]
        if required:
            lines += [
                "",
                "The task's own text is authoritative about output locations. "
                "Write each required file at the exact absolute path it names; "
                f"the paths detected in this instruction are: {', '.join(required)}. "
                "Grading opens that file and compares its contents cell by cell, "
                "so the sheet names, column order, row order and value formatting "
                "the instruction specifies are part of the answer. Before you "
                "finish, read the file back with run_task_bash and check it "
                "against the instruction's requirements — grading reads this "
                "container's final state and nothing else, not your written "
                "answer.",
            ]
        return "\n".join(lines)

    # ── task construction ────────────────────────────────────────────────────

    def _make_task(self, source: Path, family: str, task_name: str,
                   rank: int, family_size: int) -> Optional[Task]:
        """One SkillFlow task package as a Task, or None if it cannot be built."""
        item = taskpkg.item_id(family, task_name)
        body = taskpkg.read_instruction(source)
        if not body:
            logger.warning(
                f"skillflow: {item} has no readable {taskpkg.SOURCE_INSTRUCTION}; "
                f"skipping it rather than running a task with no statement."
            )
            return None

        # The FROM rewrite happens HERE so the digest that keys the rootfs cache
        # is computed on the bytes that will actually be built. Resolved at load
        # time (not first tool call) so an unbuildable package is reported before
        # the run spends a task's budget on it.
        task_dir, err = taskpkg.task_dir_for(source, item)
        if task_dir is None:
            logger.warning(
                f"skillflow: {item} cannot be prepared for building ({err}); "
                f"skipping. Its family's sequence now has a hole in it."
            )
            return None

        agent_timeout, verifier_timeout = taskpkg.timeouts(
            source, DEFAULT_AGENT_TIMEOUT_SEC, DEFAULT_VERIFIER_TIMEOUT_SEC
        )
        # Read from the shimmed Dockerfile: it is the one that gets built, so its
        # WORKDIR is the directory the agent's shell will actually start in.
        from ouroboros.core import taskenv

        workdir = taskenv.dockerfile_workdir(task_dir)
        required_paths = self._output_paths(body)
        # Appended AFTER the instruction so the task's own text is read first and
        # stays authoritative; this block only corrects where "here" is.
        query = f"{body}\n\n{self._delivery_notice(workdir, required_paths)}"

        return Task(
            query=query,
            context={
                "item_id": item,
                # The family this task belongs to, and its rung within it. Both
                # are prompt-visible on purpose: the agent is not told the
                # difficulty order, only that other variants of this workflow
                # exist, which is what makes reusing an accumulated skill a
                # sensible thing for it to consider. Also the analysis key for
                # "did packed_skills appear in the family's later rungs".
                "group_key": family,
                "family_rank": rank,
                "family_size": family_size,
                # task.toml [metadata]; kept for analysis, harmless in the prompt.
                **taskpkg.metadata(source),
                # This RUN's id. Together with item_id it keys the writable
                # workspace, so a later run of the same task cannot overwrite an
                # earlier run's submission, and it is what lets
                # verify_skillflow.py find the workspace belonging to the run
                # whose trajectories it was pointed at. Tool-only: it is
                # plumbing, and a prompt-visible run label is one more thing for
                # the agent to reason about.
                "run_id": self._run_id,
                # The SHIMMED build context (FROM rewritten). Tool-only, though
                # it holds no answers: pointing the prompt at a host path invites
                # the agent to work there instead of in the container.
                "task_dir": str(task_dir),
                # The upstream package. STRICTLY tool-only: tests/ holds the
                # oracle answer files the suite diffs against and solution/ is a
                # complete reference solution, so this path IS the answer key.
                # Carried at all because the offline verifier needs it and
                # because it lets the tool rebuild the shim if the mirror was
                # swept.
                "source_dir": str(source),
                # The task's OWN declared budgets, used by run_task_bash to size
                # its per-call ceiling and by the verifier to size its deadline.
                # Tool-only: an execution budget in the prompt invites the agent
                # to reason about its own deadline rather than the task.
                "agent_timeout_sec": agent_timeout,
                "verifier_timeout_sec": verifier_timeout,
                # The deliverable is the FILE left in the task environment (the
                # verifier opens it and compares contents). No fence_language:
                # there is no artifact to replay. Declaring the output paths lets
                # the framework check mechanically whether the sandbox tool ever
                # touched them.
                "delivery_contract": {
                    "sandbox_tools": ["run_task_bash"],
                    "required_paths": required_paths,
                },
                "tool_only_keys": ["task_dir", "source_dir", "agent_timeout_sec",
                                   "verifier_timeout_sec", "run_id"],
                "media": {"type": "none"},
            },
            # No ground_truth: authoritative pass/fail is the task's own pytest
            # suite, run by verify_skillflow.py against the final container state.
            ground_truth=None,
        )

    # ── family enumeration ───────────────────────────────────────────────────

    def _family_items(self, family_dir: Path) -> list[str]:
        """A family's task names in difficulty order, integrity-checked.

        The ranking file is the authority on ORDER, but it is not proof of
        PRESENCE: a family whose ranking file downloaded while its task
        directories did not still looks plausible from the outside, and one did
        arrive in exactly that state. So every ranked entry is checked against the
        filesystem and a missing one raises, because a family run with a hole in
        it is measuring a different thing than the protocol describes — the rung
        that would have produced the transferable skill is simply absent, and the
        result reads as "no transfer".

        Set ``OURO_SKILLFLOW_ALLOW_INCOMPLETE=1`` to run the present subset
        anyway (useful while re-downloading), which warns instead.

        A directory present but NOT ranked is the opposite case and only warns:
        upstream ships two families with a ``jobs/`` log dir and two with an extra
        unranked task package, and there is no defensible position for an unranked
        task in a difficulty sequence.
        """
        ranked = taskpkg.read_ranking(family_dir)
        if not ranked:
            raise FileNotFoundError(
                f"skillflow: {family_dir.name} has no readable "
                f"{taskpkg.RANKING_FILE}. That file IS this benchmark's protocol "
                f"(the family's easy-to-hard order), so the family cannot be run "
                f"without it."
            )
        on_disk = {
            p.name for p in family_dir.iterdir()
            if p.is_dir() and p.name not in _NON_TASK_DIRS
        }
        missing = [name for name in ranked if name not in on_disk]
        if missing:
            message = (
                f"skillflow: {family_dir.name} ranks {len(ranked)} tasks but "
                f"{len(missing)} of them have no directory on disk: "
                f"{', '.join(missing)}. The family's difficulty sequence would "
                f"run with a hole in it, so what gets measured is not the "
                f"protocol. Re-download the family, or set "
                f"{ALLOW_INCOMPLETE_ENV}=1 to run the present subset anyway."
            )
            if not _env_flag(ALLOW_INCOMPLETE_ENV):
                raise FileNotFoundError(message)
            logger.warning(message)
        unranked = sorted(on_disk - set(ranked))
        if unranked:
            logger.warning(
                f"skillflow: {family_dir.name} has {len(unranked)} directory(ies) "
                f"the ranking file does not list: {', '.join(unranked)}. They are "
                f"NOT loaded — an unranked task has no defined position in a "
                f"difficulty sequence."
            )
        return [name for name in ranked if name in on_disk]

    def _select_families(self, tasks_root: Path) -> list[Path]:
        """The family directories to load, in a deterministic order."""
        available = sorted(
            p for p in tasks_root.iterdir()
            if p.is_dir() and (p / taskpkg.RANKING_FILE).is_file()
        )
        if not self._families:
            return available
        by_name = {p.name: p for p in available}
        picked: list[Path] = []
        for name in self._families:
            if name in by_name:
                picked.append(by_name[name])
            else:
                raise FileNotFoundError(
                    f"{FAMILY_ENV}={name!r} is not a family under {tasks_root}. "
                    f"Available: {', '.join(sorted(by_name)) or '(none)'}."
                )
        return picked

    def load(
        self,
        limit: Optional[int] = None,
        random: bool = False,
    ) -> list[Task]:
        """Every selected family's tasks, each family in difficulty order.

        ``random=True`` shuffles that order, which turns the family experiment
        into a flat one. It is honoured (a deliberate static control is a valid
        thing to want) but warned about loudly, following the same precedent as
        cgur's week ordering.
        """
        tasks_root = self._resolve_path(self._config["data_path"])
        if not tasks_root.is_dir():
            raise FileNotFoundError(
                f"SkillFlow tasks root not found: {tasks_root}. Expected a "
                f"directory of families, each holding {taskpkg.RANKING_FILE} and "
                f"its task packages."
            )

        tasks: list[Task] = []
        for family_dir in self._select_families(tasks_root):
            names = self._family_items(family_dir)
            made = 0
            for rank, name in enumerate(names):
                task = self._make_task(
                    taskpkg.source_dir(tasks_root, family_dir.name, name),
                    family_dir.name, name, rank, len(names),
                )
                if task is not None:
                    tasks.append(task)
                    made += 1
            logger.info(
                f"skillflow: {family_dir.name}: {made}/{len(names)} tasks, in "
                f"ranking order."
            )

        if random and len({t.context.get("group_key") for t in tasks}) >= 1:
            logger.warning(
                "skillflow: --random shuffles the family difficulty order, which "
                "is what this benchmark measures — a skill learned on an easy "
                "rung helping a harder one. The result is a static control, not "
                "a comparable SkillFlow number. Prefer selecting a family with "
                f"{FAMILY_ENV} and leaving the order alone."
            )

        logger.info(f"SkillFlowLoader: {len(tasks)} task(s) from {tasks_root}.")
        return self._apply_limit_and_random(tasks, limit, random)
