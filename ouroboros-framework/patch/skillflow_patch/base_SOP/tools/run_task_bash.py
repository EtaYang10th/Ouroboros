"""Seed tool: run_task_bash — the agent's shell inside THIS SkillFlow task's env.

Every SkillFlow instruction names absolute paths under ``/app/workspace`` that
exist only because the task's ``environment/`` Dockerfile created them, and the
deliverable is a FILE written back there (an xlsx or json the task's own pytest
suite opens). Without this tool the agent has no route into that environment: the
inputs are missing on the host, and anything it writes lands where no grader
reads.

So the tool builds the task environment by replaying the Dockerfile in a rootless
userns+chroot sandbox (shared ``_taskenv``), keeps ONE writable clone per task per
RUN, and executes the agent's bash in it. Filesystem effects PERSIST across calls,
so the agent can act, inspect, and self-correct.

Grading contract: ``patch/skillflow_patch/verify_skillflow.py`` clones THIS SAME
workspace and runs the task's ``tests/test.sh`` against it. The files left here
ARE the submission; there is no separate answer channel. ``tests/`` and
``solution/`` are never in the build context (the shim mirrors ``environment/``
only), so the oracle answer files — ``orders_oracle.xlsx`` and friends, which the
suite diffs against — are absent from the agent's environment by construction.

Why this is a separate file from skills_patch's namesake rather than a shared one
- ``_WORKSPACE_SUBDIR`` and ``_RUNS_INDEX_DIR`` must differ. Both patches key the
  workspace off ``work_dir``/item_id, so identical directory names would have a
  SkillFlow task and a same-named SkillsBench task overwrite each other's
  submission and each other's per-run manifest.
- the build context is the SHIMMED mirror, not the source package (see
  ``patch/skillflow_patch/taskpkg.py``): SkillFlow's declared base image is not
  published, so the Dockerfile's FROM is rewritten before it is hashed and built.

Deliberately NO ``cleanup_workspace``: that name is the runtime's end-of-task
hook, and this workspace is the thing being graded.

``reset_workspace`` IS defined, and the distinction matters: it fires between
attempts, when the workspace is not yet anybody's submission. A retry that keeps
the failed attempt's rootfs inherits its output file, and an agent that checks
before writing then reports the task already done — spending an attempt
re-confirming the artifact that just scored zero.
"""

from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path

__TOOL_META__ = {
    "name": "run_task_bash",
    "description": (
        "Execute bash command(s) inside THIS task's real Linux environment and "
        "return the combined stdout/stderr plus the exit code. This environment is "
        "the one the task description refers to: the absolute paths it mentions "
        "(e.g. /app/workspace/dataset/...) exist HERE, not on the machine running "
        "you, so all of the task's work must happen through this tool. Filesystem "
        "changes PERSIST across your calls, like a real shell session, so you can "
        "build up state and inspect it. Use it to TEST and DEBUG: run a command, "
        "read the output, fix it, repeat.\n"
        "YOUR DELIVERABLE IS THE FILE(S) YOU LEAVE IN THIS ENVIRONMENT. Grading "
        "opens the output file at the exact path the task names and compares its "
        "contents; your written answer is not read. So write the file HERE, then "
        "verify it exists and has the required shape (sheet names, column order, "
        "row order, formatting) by reading it back with this tool.\n"
        "WHERE 'HERE' IS. Commands run with this environment's own working "
        "directory as cwd (the task's Dockerfile WORKDIR, usually /app/workspace), "
        "and relative paths resolve against it. Any /tmp/sea/... scratch path you "
        "may see in your task metadata is a path on the HOST, not in this "
        "container: writing a deliverable to it produces a file no grader can "
        "read. Use the absolute paths the task names.\n"
        "Notes: a bare `cd` does not carry over between calls (each call is a fresh "
        "shell) — chain such steps with '&&' in one call. Python and the packages "
        "the task's environment installed are available. Network access works, so "
        "you can pip install and call APIs.\n"
        "Each call has a generous wall-clock budget sized from THIS task's own "
        "declared time budget, so a genuinely long step (installing packages, OCR "
        "over a few hundred images) is expected to fit — you do not need to "
        "artificially chop work into tiny pieces. If a call does time out, the "
        "message states the limit and returns partial output.\n"
        "ENVIRONMENT LIMIT — /proc is NOT available, so `ps`, `pgrep`, `pidof`, "
        "`top` and kill-by-search report nothing no matter how you invoke them. Do "
        "not spend turns trying to make them work. Use filesystem evidence instead "
        "(e.g. a log file that keeps growing). Everything else — files, "
        "permissions, packages — behaves normally."
    ),
    "source": "user",
    "provenance": "base",
    "native": False,
    "input_schema": {
        "script": "str - the bash command(s) to execute in this task's environment",
    },
    "dependencies": [],
    # ONE writable clone per task per run, so concurrent calls must be serialized
    # (see workspace_resource_key). Deliberately NO cleanup_workspace: this
    # workspace IS the submission and must outlive the task for the offline
    # verifier to grade it.
    "workspace_scoped": True,
    "tags": ["base", "skillflow", "bash", "sandbox"],
}

_MAX_OUTPUT_CHARS = 4000

# ── The per-CALL ceiling, derived from the task's per-TASK budget ─────────────
#
# ``[agent].timeout_sec`` in a task.toml is a budget for the WHOLE agent run
# (1800s on every one of the 166 tasks upstream). This tool is one bash call
# inside a many-call, many-subtask run, so spending the entire task budget on a
# single call is not defensible: one runaway command would consume the budget
# every later call needs.
#
# So the declared number is read as the per-TASK budget it is, and one call gets a
# quarter of it — 450s here, enough for the longest step these tasks have (OCR
# over a few hundred scans, or an apt/pip install), while leaving room for at
# least three more calls. The bracket caps what one stuck command can cost on a
# shared box and keeps a task with a small declared budget usable at all.
_CALL_BUDGET_FRACTION = 0.25
_MIN_CALL_TIMEOUT = 180
_MAX_CALL_TIMEOUT = 1800
_DEFAULT_TASK_BUDGET = 1800  # matches the loader's fallback (upstream's value)


def call_timeout(task_context: dict) -> int:
    """The wall-clock ceiling for ONE bash call in this task, in seconds."""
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
# The sandbox shares the host's network on purpose (pip/apt are what the tasks'
# own Dockerfiles need), so the block has to be by DESTINATION rather than by
# turning networking off.
#
# Why block it here: every SkillFlow answer is computed from files the task ships
# — scanned images, spreadsheets, csv references. There is nothing on the web to
# find, so a search is always a detour, and on the sibling SkillsBench suite this
# shape was measured directly: 21 items spent turns querying a search engine for a
# published answer and none of them wrote their deliverable.
#
# Scope is deliberately narrow: search engines only, so `pip install`, `apt-get`
# and `git clone` keep working.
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
#: MUST differ from every other patch's: the path is keyed by work_dir + item_id,
#: so a shared name would let two suites overwrite each other's submission.
_WORKSPACE_SUBDIR = "skillflow-sandbox"

# Context key holding the RUN's identity (see ``run_scope``).
RUN_ID_KEY = "run_id"

# Per-run index of "which directory holds this item's submission", published
# beside the sandbox cache. The verifier runs later, as a separate process with
# only a trajectory dir to go on; a LOOKUP is what lets it find the right
# workspace instead of re-deriving a path. Named apart from skills-runs for the
# same reason the workspace is.
_RUNS_INDEX_DIR = "skillflow-runs"


def _load_taskenv():
    """Import the sibling _taskenv.py helper (shared with the offline verifier)."""
    path = Path(__file__).resolve().parent / "_taskenv.py"
    spec = importlib.util.spec_from_file_location("_ouro_skillflow_taskenv", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _taskpkg():
    """This patch's layout/shim module (shared with the loader and verifier)."""
    root = Path(__file__).resolve().parents[4]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from patch.skillflow_patch import taskpkg

    return taskpkg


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

    Two runs of the same item must never share a writable rootfs: the workspace IS
    the submission, so a second run would overwrite the first one's answer and
    grading would then read the later run's artifact under the earlier one's
    label. ``item_id`` alone cannot separate them, and neither can anything
    process-local — one task spans the worker AND the synthesized-tool
    subprocess, both of which must land on the same directory. The run's own id,
    carried in ``Task.context``, is the one key with both properties.
    """
    return te_slug_safe(str((task_context or {}).get(RUN_ID_KEY, "") or "").strip())


def te_slug_safe(value: str) -> str:
    """Filesystem-safe form of a run id, without needing _taskenv loaded."""
    return "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in value)


def workspace_dir(te, item_id: str, task_context: dict) -> Path:
    """The per-RUN workspace path, shared by every process of THAT run."""
    explicit = str((task_context or {}).get("work_dir", "") or "").strip()
    sb = te.load_sandbox()
    root = Path(explicit).expanduser() if explicit else sb.cache_root() / te.slug(item_id)
    scope = run_scope(task_context)
    return root / (f"{_WORKSPACE_SUBDIR}-{scope}" if scope else _WORKSPACE_SUBDIR)


def manifest_path(te, run_id: str, item_id: str) -> Path:
    """Where the (run_id, item_id) -> workspace record lives.

    Under the sandbox cache root rather than inside the workspace, so it survives
    the workspace being pruned and is findable without already knowing the path it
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

    A call with NO run_id publishes nothing: its workspace is the single legacy
    unscoped path, already derivable, and indexing it would let any unscoped
    caller (a test, a direct debugging call) redirect grading at its own scratch
    directory.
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
            "family": str((task_context or {}).get("group_key") or ""),
        })
    except OSError:
        pass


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
    """The call-serialization lock for a workspace directory."""
    tw, _ = _core()
    return tw.TaskWorkspace(
        None, ws_dir, item_id="", label=_WORKSPACE_SUBDIR
    ).run_lock_path()


_ENV_MISSING_GUIDANCE = (
    "Proceed with your best reasoning but note that nothing could be executed "
    "or verified."
)


def _provision_task_rootfs(te, item_id: str, task_dir: str, task_context: dict):
    """SkillFlow's own provisioner: replay the Dockerfile, then clone per run.

    ``task_dir`` is the SHIMMED build context (see ``taskpkg.task_dir_for``): the
    dataset's declared base image is unpublished, so the FROM is rewritten before
    the context is hashed and built. Resolving the shim here as well as in the
    loader is what keeps a direct tool call (a test, the offline verifier) building
    the same bytes as a run.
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
        return tw.Provisioned(
            workspace=ws,
            state={
                "workdir": workdir,
                # Recorded so the offline verifier can ASSERT that the directory
                # it resolved belongs to the run whose trajectories it was
                # pointed at, instead of trusting a path it recomputed.
                "run_id": str(task_context.get(RUN_ID_KEY) or ""),
                "family": str(task_context.get("group_key") or ""),
            },
        )

    return provision


def build_context_dir(task_context: dict) -> tuple[str, str]:
    """The shimmed build context for this task, or ("", error).

    Prefers ``task_dir`` when the loader already resolved it (the normal path, and
    the only one where the mirror is guaranteed to exist before the sandbox lock
    is taken), and falls back to resolving it from ``source_dir`` so a direct call
    still works.
    """
    ctx = task_context or {}
    explicit = str(ctx.get("task_dir", "") or "").strip()
    if explicit:
        return explicit, ""
    source = str(ctx.get("source_dir", "") or "").strip()
    item_id = str(ctx.get("item_id", "") or "").strip()
    if not source or not item_id:
        return "", "no-task-dir"
    resolved, err = _taskpkg().task_dir_for(source, item_id)
    return (str(resolved), "") if resolved is not None else ("", err)


def attach_or_create(te, item_id: str, task_dir: str, task_context: dict):
    """Return (workspace, workdir, error). Creates once; reattaches afterwards.

    The provision-once/attach-afterwards handshake and the remembered failure are
    the core's (:meth:`TaskWorkspace.acquire`); what this adds is the per-run
    MANIFEST, which is how the verifier finds this run's workspace later.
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
    it is ever scored. Exposed for a deliberate operator-side sweep only
    (``prune_workspaces.py``).
    """
    ctx = task_context or {}
    item_id = str(ctx.get("item_id", "") or "").strip()
    if not item_id:
        return
    _workspace(_load_taskenv(), item_id, ctx).discard()


def reset_workspace(task_context: dict) -> None:
    """Runtime hook: drop this task's rootfs so a replan retry rebuilds it.

    Only the writable clone is deleted. The built base rootfs stays in the
    sandbox cache, so the next :func:`attach_or_create` re-clones from it instead
    of replaying the Dockerfile — the cost of a reset is one copytree, not a
    rebuild.

    Safe to call when nothing was ever created: ``discard`` removes a directory
    that may not exist, and the following call provisions from scratch.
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
    task_dir, ctx_err = build_context_dir(ctx)
    if not item_id or not task_dir:
        return (
            "Error: this task's identity is not in context, so its environment "
            f"cannot be located (env_missing{':' + ctx_err if ctx_err else ''}). "
            "The loader must attach item_id and task_dir to Task.context and the "
            "Executor must inject it into this tool via task_context."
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
            # env_extra replays the Dockerfile's own ENV. 8 of the 166 images
            # install their dependencies into a venv and put it on PATH with
            # `ENV PATH="/opt/venv/bin:$PATH"`; a process environment does not
            # survive into a filesystem, so without the marker the agent's shell
            # starts on the sandbox default PATH and every import of a package
            # the build installed raises ModuleNotFoundError.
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
