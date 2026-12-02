"""Seed tool: run_task_bash — the agent's shell inside THIS SkillsBench task's env.

Without this tool the agent has no access to the environment its instruction
describes. Every SkillsBench task names absolute paths (``/root/test.bib``,
``/root/answer.json``) that only exist because the task's ``environment/``
Dockerfile created them; an agent running on the host hits ENOENT on all of them.
Measured on the two pre-existing trajectories: the agent hit
``No such file or directory: '/root/scan_data.stl'``, then improvised by reading
the task package on the host and symlinking parts of it into the host's own
``/root`` — so it "solved" a different problem than the one being graded, and
polluted the host while doing it.

This tool closes that gap. It builds the task environment by replaying the
Dockerfile in a rootless userns+chroot sandbox (shared ``_taskenv``), keeps ONE
writable clone per task PER RUN, and executes the agent's bash in it. Filesystem
effects PERSIST across calls, so the agent can act, inspect the result, and
self-correct.

Per RUN, not per item: the clone is the submission, so keying it on item_id alone
let a second run of the same task overwrite the first one's answer, and grading
then read the later run's artifact under the earlier run's label (see
``run_scope``).

Grading contract: ``patch/skills_patch/verify_skills.py`` clones THIS SAME workspace
and runs the task's ``verifier/`` against it. The files the agent leaves here ARE
the submission — there is no separate answer channel. The task's ``verifier/``
and ``oracle/`` are never in the build context, so they are absent from the
agent's environment by construction (30 of the 87 verifiers hardcode their
expected values, and ``oracle/solve.sh`` is the reference solution).

Task-agnostic seam: the Executor injects ``Task.context`` into any synthesized
tool whose ``run()`` declares a ``task_context`` parameter. This tool reads
``item_id`` and ``run_id`` (together the workspace key), ``task_dir`` (the task
package) and ``agent_timeout_sec`` (the task's declared time budget, see
``call_timeout``). It never reads anything under ``verifier/`` or ``oracle/``, so
it cannot leak an answer.

NOTE on deadlines: this tool's own ceiling is only effective while it is SMALLER
than the framework's ``worker.executor.synthesized_tool_timeout``, which wraps
every synthesized-tool call in an outer asyncio deadline. This patch raises that
outer value in ``patch/skills_patch/config.yaml`` for exactly that reason.

The workspace LIFECYCLE (provision once, attach afterwards, remember a failed
build, serialize concurrent callers) is the framework's, via
:class:`ouroboros.core.task_workspace.TaskWorkspace`. What stays here is what is
true only of SkillsBench: replaying the task's Dockerfile, keying the workspace by
item AND run (the workspace is the submission, so a later run must not overwrite
an earlier one's answer), the per-run manifest the offline verifier looks up, and
NOT tearing the workspace down at task end.
"""

from __future__ import annotations

import importlib.util
import logging
import os
import re
import shutil
import tarfile
import uuid
from pathlib import Path

__TOOL_META__ = {
    "name": "run_task_bash",
    "description": (
        "Execute bash command(s) inside THIS task's real Linux environment and "
        "return the combined stdout/stderr plus the exit code. This environment is "
        "the one the task description refers to: the absolute paths it mentions "
        "(e.g. /root/input.csv) exist HERE, not on the machine running you, so all "
        "of the task's work must happen through this tool. Filesystem changes "
        "PERSIST across your calls, like a real shell session, so you can build up "
        "state and inspect it. Use it to TEST and DEBUG: run a command, read the "
        "output, fix it, repeat.\n"
        "YOUR DELIVERABLE IS THE FILES YOU LEAVE IN THIS ENVIRONMENT. Grading "
        "inspects this environment's final state, not your written answer, so make "
        "sure the output files the task asks for are actually written HERE, at the "
        "exact paths requested.\n"
        "WHERE 'HERE' IS. Commands run with this environment's own working "
        "directory as cwd (the task's Dockerfile WORKDIR, usually /root or /app), "
        "and relative paths resolve against it. Any /tmp/sea/... scratch path you "
        "may see in your task metadata is a path on the HOST, not in this "
        "container: writing a deliverable to it produces a file no grader can "
        "read. Use the absolute paths the task names.\n"
        "Notes: a bare `cd` does not carry over between calls (each call is a fresh "
        "shell) — chain such steps with '&&' in one call. Python and the packages "
        "the task's environment installed are available. Network access works, so "
        "you can pip install and call APIs.\n"
        "Each call has a generous wall-clock budget sized from THIS task's own "
        "declared time budget, so a genuinely long step (installing packages, "
        "training, a solver run) is expected to fit — you do not need to "
        "artificially chop work into tiny pieces. If a call does time out, the "
        "message states the limit and returns partial output.\n"
        "ENVIRONMENT LIMIT — /proc is NOT available, so `ps`, `pgrep`, `pidof`, "
        "`top` and kill-by-search report nothing no matter how you invoke them. Do "
        "not spend turns trying to make them work. Use filesystem evidence instead "
        "(e.g. a log file that keeps growing, or a PID/heartbeat file). Everything "
        "else — files, permissions, packages — behaves normally."
    ),
    "source": "user",
    "provenance": "base",
    "native": False,
    "input_schema": {
        "script": "str - the bash command(s) to execute in this task's environment",
    },
    "dependencies": [],
    # ONE writable clone per task per run, so concurrent calls must be
    # serialized (see workspace_resource_key). Deliberately NO
    # cleanup_workspace: this workspace IS the submission and must outlive the
    # task for the offline verifier to grade it, so nothing is torn down here.
    "workspace_scoped": True,
    "tags": ["base", "skills", "skillsbench", "bash", "sandbox"],
}

_MAX_OUTPUT_CHARS = 4000
logger = logging.getLogger(__name__)

# ── The per-CALL ceiling, derived from the task's per-TASK budget ─────────────
#
# `agent.timeout_sec` in a task.md is a budget for the WHOLE agent run (upstream
# gives the agent one container and one deadline; median 1800 s, max 7200 s).
# This tool is one bash call inside a many-call, many-subtask run, so spending
# the entire task budget on a single call is not a defensible reading: one
# runaway command would consume the budget every later call needs, and unlike
# upstream we have no task-level clock to stop at, so there would be nothing
# left to enforce.
#
# So: interpret the declared number as the per-TASK budget it is, and give one
# call a FRACTION of it. _CALL_BUDGET_FRACTION = 1/4 means the slowest single
# command a task can afford is a quarter of that task's whole budget — enough
# for the long build/solve steps these tasks need (450 s at the median, 1800 s
# on the 7200 s tasks, against the flat 300 s before), while still leaving room
# for at least three more calls. A task cannot exceed its declared budget in a
# single call, which is the property the anti-gaming rule cares about.
#
# _MIN/_MAX bracket it: the floor keeps the two 300 s tasks usable at all, and
# the ceiling caps the worst case one stuck command can cost us on a shared box.
_CALL_BUDGET_FRACTION = 0.25
_MIN_CALL_TIMEOUT = 180
_MAX_CALL_TIMEOUT = 1800
_DEFAULT_TASK_BUDGET = 300  # matches the loader's fallback (upstream's minimum)


def call_timeout(task_context: dict) -> int:
    """The wall-clock ceiling for ONE bash call in this task, in seconds.

    Reads ``agent_timeout_sec`` (the task's declared per-task budget, attached by
    the loader) and returns the per-call share of it, bracketed. A context with
    no declared budget falls back to upstream's minimum rather than to something
    generous.
    """
    ctx = task_context or {}
    try:
        budget = float(ctx.get("agent_timeout_sec") or _DEFAULT_TASK_BUDGET)
    except (TypeError, ValueError):
        budget = float(_DEFAULT_TASK_BUDGET)
    if budget <= 0:
        budget = float(_DEFAULT_TASK_BUDGET)
    share = int(budget * _CALL_BUDGET_FRACTION)
    return max(_MIN_CALL_TIMEOUT, min(_MAX_CALL_TIMEOUT, share))


# --- Search-engine lookups are refused in this sandbox ----------------------
# The sandbox shares the host's network on purpose (pip/apt/git are what the
# tasks' own Dockerfiles need), so the block has to be by DESTINATION, not by
# turning networking off.
#
# Why block it: measured over the 47-item run, 21 items sent the agent to a
# search engine and it was never the way through. financial-modeling-qa is the
# clearest case — the task is "read /root/data.xlsx and write one number to
# /root/answer.txt", and it spent turns querying DuckDuckGo for
# "ModelOff 2016 Roll the Dice", i.e. hunting the published answer to the
# question it was asked to compute. It never wrote the file. The same pull shows
# up on crystallographic-wyckoff-position-analysis (10 subtasks doing web
# lookups, deliverable never written).
#
# Scope is deliberately narrow: search engines and the two scrape helpers, so
# `pip install`, `apt-get`, `git clone` and any task-declared data fetch keep
# working. web_search is left registered too — a real lookup that belongs in an
# episode should go through the audited tool, not an unlogged curl.
_SEARCH_HOST_RE = re.compile(
    r"(?:duckduckgo\.com|google\.[a-z.]{2,6}/search|bing\.com/search"
    r"|search\.yahoo\.com|baidu\.com/s\?|serpapi|scholar\.google)",
    re.IGNORECASE,
)

_SEARCH_BLOCKED_MESSAGE = (
    "Error: search-engine requests are not available from this task's "
    "environment. The answer is not on the web: it has to be computed from the "
    "files this task gives you. Read the task's own inputs and write the "
    "required output file. (Package installs and task-declared downloads are "
    "unaffected.)"
)


def _blocks_search_engine(cmd: str) -> bool:
    """Whether this command reaches out to a web search engine."""
    return bool(_SEARCH_HOST_RE.search(cmd or ""))


#: Names this workspace kind on disk and in the runner's serialization key.
_WORKSPACE_SUBDIR = "skills-sandbox"

# Context key holding the RUN's identity (see ``run_scope``). Attached by the
# loader once per process; absent for a direct call, which then lands in the
# legacy unscoped directory so old workspaces stay reachable.
RUN_ID_KEY = "run_id"

# Per-run index of "which directory holds this item's submission", published
# beside the sandbox cache. The verifier runs hours later, as a separate process
# with only a trajectory dir to go on; a LOOKUP is what lets it find the right
# workspace instead of re-deriving a path from the same inputs the runtime used
# (that re-derivation is what silently pointed grading at another run's bytes).
_RUNS_INDEX_DIR = "skills-runs"


def _load_taskenv():
    """Import the sibling _taskenv.py helper (shared with the offline verifier)."""
    path = Path(__file__).resolve().parent / "_taskenv.py"
    spec = importlib.util.spec_from_file_location("_ouro_skills_taskenv", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _core():
    """The framework's task-workspace + delivery modules.

    Reached through ``_taskenv``, which already puts the framework root on
    sys.path so this file works when loaded BY PATH (how the Executor runs a seed
    tool, and how the offline verifier loads it).
    """
    _load_taskenv().load_sandbox()
    from ouroboros.core import delivery, task_workspace

    return task_workspace, delivery


def _clip(text: str) -> str:
    if len(text) <= _MAX_OUTPUT_CHARS:
        return text
    return text[:_MAX_OUTPUT_CHARS] + f"\n... [output truncated at {_MAX_OUTPUT_CHARS} chars]"


def run_scope(task_context: dict) -> str:
    """This RUN's directory-name component, or "" when the context has none.

    Two runs of the same item_id must never share a writable rootfs: the
    workspace IS the submission, so a second run silently overwrites the first
    one's answer and grading then reads the later run's artifact under the
    earlier run's label. Measured on the 71-task baseline: 25 of the 71
    directories had been written by a different arm than the one being graded,
    and 7 of the 8 apparent passes were another arm's work.

    ``item_id`` alone cannot separate them, and neither can anything
    process-local: one task spans the worker AND the synthesized-tool
    subprocess, both of which must land on the SAME directory. The run's own id,
    carried in ``Task.context`` and therefore present in every process that gets
    the context, is the one key with both properties.
    """
    return te_slug_safe(str((task_context or {}).get(RUN_ID_KEY, "") or "").strip())


def te_slug_safe(value: str) -> str:
    """Filesystem-safe form of a run id, without needing _taskenv loaded."""
    return "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in value)


def workspace_dir(te, item_id: str, task_context: dict) -> Path:
    """The per-RUN workspace path, shared by every process of THAT run.

    Keyed off the run's ``work_dir`` when the runtime supplied one, so a task's
    sandbox lives beside its other scratch and is cleared by the same --reset,
    then scoped by ``run_scope`` so a later run of the same item cannot overwrite
    an earlier run's submission.

    A context with no ``run_id`` resolves to the historical unscoped path, so the
    workspaces already on disk stay gradable.
    """
    explicit = str((task_context or {}).get("work_dir", "") or "").strip()
    sb = te.load_sandbox()
    root = Path(explicit).expanduser() if explicit else sb.cache_root() / te.slug(item_id)
    scope = run_scope(task_context)
    return root / (f"{_WORKSPACE_SUBDIR}-{scope}" if scope else _WORKSPACE_SUBDIR)


def manifest_path(te, run_id: str, item_id: str) -> Path:
    """Where the (run_id, item_id) -> workspace record lives.

    Under the sandbox cache root rather than inside the workspace, so it survives
    a workspace being pruned and is findable without already knowing the path it
    contains — which is the whole point.
    """
    sb = te.load_sandbox()
    scope = te_slug_safe(str(run_id or "").strip()) or "legacy-unscoped"
    return sb.cache_root() / _RUNS_INDEX_DIR / scope / f"{te.slug(item_id)}.json"


def publish_manifest(te, item_id: str, task_context: dict, ws_dir: Path,
                     workdir: str) -> None:
    """Record which workspace this run built for this item. Never fatal.

    A failure here costs the verifier its lookup, which then falls back to
    re-deriving the path — degraded, but not a reason to fail the agent's call.

    A call with NO run_id publishes nothing. Its workspace is the single legacy
    unscoped path, which is already derivable, and indexing it would give every
    unscoped caller — a test, a direct debugging call — the power to redirect
    grading of the real pre-scoping trajectories at its own scratch directory.
    Measured while building this: the test suite's tmp_path workspaces did exactly
    that to citation-check.
    """
    run_id = str((task_context or {}).get(RUN_ID_KEY, "") or "")
    if not run_id:
        return
    tw, _ = _core()
    try:
        tw.write_state(manifest_path(te, run_id, item_id), {
            "version": 1, "item_id": item_id, "run_id": run_id,
            "workspace_dir": str(ws_dir),
            "rootfs": str(Path(ws_dir) / tw.ROOTFS_DIR),
            "workdir": workdir,
            "skill_mode": str((task_context or {}).get("skill_mode") or ""),
        })
    except OSError:
        pass


def archive_root(te, item_id: str, run_id: str) -> Path:
    """Durable archive directory for one task in one SkillsBench run."""
    base = os.environ.get("OURO_SKILLS_ARCHIVE_DIR", "/tmp/sea/skills_workspace_archive")
    return Path(base) / te_slug_safe(run_id) / te.slug(item_id)


def archive_workspace(task_context: dict, workspace_root: Path | None = None) -> Path | None:
    """Snapshot the final task workspace under the /tmp archive root.

    Called once from ``SkillsExecutor.aclose`` after the final attempt. The live
    cache remains untouched; the verifier can recover the submission if its
    temporary cache or manifest is later removed.
    """
    ctx = dict(task_context or {})
    item_id = str(ctx.get("item_id") or "").strip()
    run_id = str(ctx.get(RUN_ID_KEY) or "").strip()
    if not item_id or not run_id:
        return None

    te = _load_taskenv()
    tw, _ = _core()
    ws_root = (
        Path(workspace_root) if workspace_root is not None
        else workspace_dir(te, item_id, ctx)
    )
    rootfs = ws_root / "rootfs"
    state_path = ws_root / tw.STATE_FILE
    if not (rootfs / "bin").exists() or not state_path.is_file():
        return None

    state = tw.read_state(state_path)
    if (state.get("status") != tw.STATUS_READY
            or str(state.get("item_id") or "") != item_id
            or str(state.get("run_id") or "") != run_id):
        raise ValueError(f"workspace identity/status mismatch for {item_id} run {run_id}")

    sb = te.load_sandbox()
    lock = tw.TaskWorkspace(
        sb, ws_root, item_id=item_id, label=_WORKSPACE_SUBDIR
    ).run_lock_path()
    target = archive_root(te, item_id, run_id)
    snapshots = target / "snapshots"
    snapshots.mkdir(parents=True, exist_ok=True)
    snapshot_id = uuid.uuid4().hex
    staging = snapshots / f".partial-{snapshot_id}"
    published = snapshots / snapshot_id
    with sb.file_lock(lock):
        state = tw.read_state(state_path)
        if (state.get("status") != tw.STATUS_READY
                or str(state.get("item_id") or "") != item_id
                or str(state.get("run_id") or "") != run_id):
            raise ValueError(f"workspace changed while archiving {item_id} run {run_id}")
        try:
            staging.mkdir()
            with tarfile.open(staging / "rootfs.tar", mode="w") as archive:
                archive.add(
                    rootfs,
                    arcname="rootfs",
                    filter=lambda entry: entry if (
                        entry.isdir() or entry.isreg() or entry.issym() or entry.islnk()
                    ) else None,
                )
            shutil.copy2(state_path, staging / tw.STATE_FILE)
            archive_meta = {
                "version": 1,
                "item_id": item_id,
                "run_id": run_id,
                "skill_mode": str(state.get("skill_mode") or ""),
                "workdir": str(state.get("workdir") or te.DEFAULT_WORKDIR),
                "snapshot": snapshot_id,
            }
            tw.write_state(staging / "archive.json", archive_meta)
            if not (staging / "rootfs.tar").is_file():
                raise OSError("copied rootfs is incomplete")
            staging.rename(published)
            tw.write_state(target / "current.json", archive_meta)
            for old in snapshots.iterdir():
                if old != published and old.is_dir() and not old.name.startswith(".partial-"):
                    shutil.rmtree(old, ignore_errors=True)
        except Exception:
            shutil.rmtree(staging, ignore_errors=True)
            raise
    logger.info(
        "Archived SkillsBench workspace item=%s run=%s snapshot=%s",
        item_id, run_id, snapshot_id,
    )
    return published / "rootfs.tar"


def _workspace(te, item_id: str, task_context: dict):
    """This task's :class:`TaskWorkspace` (item + run scoped, see ``run_scope``)."""
    tw, _ = _core()
    return tw.TaskWorkspace(
        te.load_sandbox(),
        workspace_dir(te, item_id, task_context or {}),
        item_id=item_id,
        label=_WORKSPACE_SUBDIR,
    )


def workspace_resource_key(task_context: dict) -> str:
    """Runner contract: calls returning the same key are serialized (FIFO).

    One writable rootfs per task cannot take concurrent writers, and the
    Executor's parallel subtasks would otherwise interleave inside it.
    """
    te = _load_taskenv()
    item_id = str((task_context or {}).get("item_id", "") or "").strip()
    return _workspace(te, item_id, task_context or {}).resource_key()


def _run_lock_path(ws_dir: Path) -> Path:
    """The call-serialization lock for a workspace directory.

    Kept as a thin wrapper over the core's rule (outside the dir, named after it)
    because the offline verifier and the tests reason in terms of a ws_dir.
    """
    tw, _ = _core()
    return tw.TaskWorkspace(
        None, ws_dir, item_id="", label=_WORKSPACE_SUBDIR
    ).run_lock_path()


_ENV_MISSING_GUIDANCE = (
    "Proceed with your best reasoning but note that nothing could be executed "
    "or verified."
)


def _provision_task_rootfs(te, item_id: str, task_dir: str, task_context: dict):
    """SkillsBench's own provisioner: replay the Dockerfile, clone, add skills.

    Everything here is this benchmark's knowledge — that a task ships an
    ``environment/Dockerfile``, that the built image is shared and must be CLONED
    per run, and that candidate skills belong in the clone rather than the cache
    (baking them into the shared image would leak them into the no-skill arm and
    destroy the contrast being measured).
    """
    tw, _ = _core()
    sb = te.load_sandbox()

    def provision(rootfs_dir: Path, publish) -> "object":
        base, workdir, err = te.ensure_task_rootfs(task_dir, item_id)
        if base is None:
            return tw.Provisioned(error=err, state={"workdir": workdir})
        publish("creating", workdir=workdir)
        try:
            sb.clone_tree(base, rootfs_dir)
        except OSError as e:
            return tw.Provisioned(
                error=f"clone failed: {e}", state={"workdir": workdir}
            )
        ws = sb.Workspace.attach(rootfs_dir)
        # This path clones with copytree + attach rather than through
        # Workspace.__enter__, so it needs its own purge: a rootfs cached before
        # sudo.real was removed would otherwise hand the agent a setuid sudo that
        # escapes fakeroot's ownership view.
        sb.purge_real_sudo(rootfs_dir)
        n_skills = 0
        if task_context.get("inject_skills"):
            n_skills = te.install_skills(ws, task_dir)
        return tw.Provisioned(
            workspace=ws,
            state={
                "workdir": workdir,
                # Recorded so the offline verifier can ASSERT that the directory
                # it resolved belongs to the run whose trajectories it was
                # pointed at, instead of trusting a path it recomputed.
                "run_id": str(task_context.get(RUN_ID_KEY) or ""),
                "skill_mode": str(task_context.get("skill_mode") or ""),
                "skills_installed": n_skills,
            },
        )

    return provision


def attach_or_create(te, item_id: str, task_dir: str, task_context: dict):
    """Return (workspace, workdir, error). Creates once; reattaches afterwards.

    The provision-once/attach-afterwards handshake and the remembered failure are
    the core's (:meth:`TaskWorkspace.acquire`); what this adds is the per-run
    MANIFEST, which is how the verifier finds this run's workspace hours later.
    """
    _, delivery = _core()
    ws = _workspace(te, item_id, task_context)
    workspace, note, state = ws.acquire(
        _provision_task_rootfs(te, item_id, task_dir, task_context)
    )
    workdir = str(state.get("workdir") or te.DEFAULT_WORKDIR)
    if workspace is None:
        # A remembered failure is replayed verbatim; a fresh one is wrapped once.
        message = note if delivery.ENV_MISSING_MARKER in note else \
            delivery.env_missing_message(note, _ENV_MISSING_GUIDANCE)
        return None, workdir, message
    # Republished on attach too, so a manifest lost to a --reset or a partial
    # write is restored by the next call rather than staying gone until the run
    # ends.
    publish_manifest(te, item_id, task_context, ws.root, workdir)
    return workspace, workdir, ""


def required_paths(task_context: dict) -> list[str]:
    """The absolute output paths the loader read out of the instruction."""
    _, delivery = _core()
    return delivery.contract_required_paths(task_context)


def delivery_reminder(rootfs: Path, task_context: dict) -> str:
    """A warning about required paths still absent, or "" when all are present.

    Appended to the tool's own result so it reaches the agent WHILE it still has
    turns left; the Judge only sees the same fact afterwards, too late to act on.

    Deliberately a REMINDER, not a gate: the extracted paths are a regex guess at
    what the instruction named, so a false positive must cost the agent one line
    of text and never block a correct command.
    """
    _, delivery = _core()
    paths = required_paths(task_context)
    if not paths:
        return ""
    return delivery.absent_paths_note(
        delivery.missing_paths(rootfs, paths),
        "These paths were detected in the task instruction; if the task asks "
        "for them, they must exist HERE at exactly these absolute paths before "
        "you finish. Write them with this tool now rather than describing them "
        "in your answer, and do not substitute a scratch directory.",
    )


def _rmtree_workspace(task_context: dict) -> None:
    """Delete one task's writable workspace (built rootfs + bases stay cached).

    Deliberately NOT named ``cleanup_workspace``: that name is the runtime's
    duck-typed end-of-task hook, and this workspace IS the submission the offline
    verifier grades. Deleting it at task end would erase the agent's answer before
    it is ever scored. Exposed for a deliberate operator-side sweep only.
    """
    ctx = task_context or {}
    item_id = str(ctx.get("item_id", "") or "").strip()
    if not item_id:
        return
    _workspace(_load_taskenv(), item_id, ctx).discard()


def reset_workspace(task_context: dict) -> None:
    """Runtime hook: drop this task's rootfs so a replan retry rebuilds it.

    Distinct from the absent ``cleanup_workspace``: this fires BETWEEN attempts,
    while the workspace is not yet anybody's submission. Keeping it would hand
    the retry the failed attempt's output file, which an agent that checks before
    writing reads as "already done".

    Only the writable clone goes; the built base stays cached, so the next
    provision is one copytree rather than a Dockerfile replay.
    """
    _rmtree_workspace(task_context)


def run(script: str = "", task_context=None) -> str:
    cmd = (script or "").strip()
    if not cmd:
        return "Error: 'script' is required — pass the bash command(s) to execute."

    if _blocks_search_engine(cmd):
        return _SEARCH_BLOCKED_MESSAGE

    ctx = task_context or {}
    item_id = str(ctx.get("item_id", "") or "").strip()
    task_dir = str(ctx.get("task_dir", "") or "").strip()
    if not item_id or not task_dir:
        return (
            "Error: this task's identity is not in context, so its environment "
            "cannot be located (env_missing). The loader must attach item_id and "
            "task_dir to Task.context and the Executor must inject it into this "
            "tool via task_context."
        )

    te = _load_taskenv()
    sb = te.load_sandbox()
    _, delivery = _core()
    if not sb.sandbox_available():
        return delivery.env_missing_message(
            "user namespaces are not usable on this host, so this task's "
            "environment cannot be created",
            _ENV_MISSING_GUIDANCE,
        )

    # The runner serializes on workspace_resource_key(); this file lock is the
    # process-level safety net for direct calls and concurrent sweeps.
    with sb.file_lock(_workspace(te, item_id, ctx).run_lock_path()):
        ws, workdir, err = attach_or_create(te, item_id, task_dir, ctx)
        if ws is None:
            return err
        timeout = call_timeout(ctx)
        try:
            # A few items need the host pid view to run their own toolchain at
            # all; the build already used it, so the agent's shell must match or
            # the practised environment and the built one disagree. See
            # _taskenv._HOST_PID_VIEW_ITEMS.
            #
            # env_extra replays the Dockerfile's own ENV. 13 of the 87 images
            # install their dependencies into a venv and put it on PATH with
            # `ENV PATH="/opt/venv/bin:$PATH"`; a process environment does not
            # survive into a filesystem, so without the marker the agent's shell
            # started on the sandbox default PATH and every import of a package
            # the build had installed raised ModuleNotFoundError.
            r = ws.run(cmd, timeout=timeout, cwd=workdir,
                       env_extra=te.read_env_marker(ws.root),
                       host_pid_view=item_id in te._HOST_PID_VIEW_ITEMS)
        except Exception as e:  # noqa: BLE001
            return f"Error executing bash in this task's environment: {e}"
        reminder = delivery_reminder(ws.root, ctx)

    if r.timed_out:
        return _clip(
            f"Your command did not finish within {timeout}s and was killed "
            f"(timeout). Partial output:\n{r.output or ''}\n\n"
            "Simplify or split the command and try again."
        )

    body = (
        f"{delivery.exit_code_line(r.exit_code)}\n"
        f"output:\n{r.output if r.output else '(no output)'}\n\n"
    )
    body += (
        "The command succeeded." if r.exit_code == 0 else
        "The command exited non-zero. Read the error above, fix the command, and "
        "try again."
    )
    # Clip the command's own output first, so a chatty command cannot push the
    # delivery reminder out of the result.
    return _clip(body) + reminder
