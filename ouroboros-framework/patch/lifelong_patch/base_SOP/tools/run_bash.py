"""Seed tool: run_bash — execute the agent's bash in the task's real OS sandbox.

Gives LifelongAgentBench os_interaction online environment feedback. Without it
the agent writes a bash script once and never runs it, so a broken command looks
identical to a working one and there is nothing to correct against. This
tool closes that loop: it rebuilds the SAME per-case environment the offline
verifier uses (a rootless userns+chroot sandbox seeded by the task's
``initialization_command_item``), runs the agent's bash, and returns stdout +
stderr + exit code. The agent sees that observation next turn and can
self-correct before emitting its FINAL ```bash fence.

Faithful to upstream semantics (see LifelongAgentBench os_interaction/task.py +
container.py): the upstream task keeps ONE long-lived container per sample and
runs the init script, then each agent command, then the eval script inside it —
so FILESYSTEM effects (created files, chmod, users) PERSIST across turns, while
per-command shell state (cwd from a bare `cd`) does not (each command is a fresh
`bash -c`). We mirror that exactly: one persistent Workspace per task (keyed by
item_id), init run ONCE on first use, and every run_bash call executes in that
same rootfs so state accumulates. Grading is by the eval script's exit code
against the FINAL environment state, NOT against the text the agent submits — so
the agent should make its commands actually change the environment.

Task-agnostic seam it rides on: the Executor injects ``Task.context`` into any
synthesized tool whose ``run()`` declares a ``task_context`` parameter (opt-in;
see Executor.set_task_context / _exec_synthesized). This tool opts in to read
``item_id`` (sandbox key) and ``initialization_command_item`` (the init script).
It never reads / never returns ``evaluation_info`` (the grading key), so it
cannot leak the answer.

Degrades gracefully: if the sandbox is unavailable (no user namespaces /
rootfs) or init fails, it returns an explanatory error string (tagged
env_missing) instead of raising, so the Judge attributes the gap and the loop
records the lesson.

The workspace LIFECYCLE (provision once, attach afterwards, remember a failed
build, serialize concurrent callers) is the framework's, via
:class:`ouroboros.core.task_workspace.TaskWorkspace`. What stays here is what is
true only of this benchmark: the OS image to build, keying the workspace by
item_id, seeding it with the task's ``initialization_command_item``, and tearing
it down at task end (unlike a benchmark whose workspace IS its submission).
"""

from __future__ import annotations

import hashlib
import importlib.util
import os
from pathlib import Path

__TOOL_META__ = {
    "name": "run_bash",
    "description": (
        "Execute bash command(s) inside THIS task's real Linux sandbox and return "
        "the combined stdout/stderr plus the exit code. The environment is the "
        "same one the task was initialized in, and filesystem changes PERSIST "
        "across your run_bash calls (like a real shell session), so you can build "
        "up state and inspect it. Use this to TEST and DEBUG your commands before "
        "committing to a final answer: run them, read the output/errors, fix, and "
        "repeat. Note that a bare `cd` does not carry over between separate calls "
        "(each call is a fresh shell) — chain such steps with '&&' in one call. "
        "Grading checks the FINAL state of the environment, so make your commands "
        "actually apply the change. Only once it works should you put your FINAL "
        "commands in a ```bash fence.\n"
        "ENVIRONMENT LIMIT — /proc is NOT available in this sandbox, so the "
        "process-inspection tools do not work: `ps`, `pgrep`, `pidof`, `top` and "
        "`kill`-by-search will report nothing or fail, no matter how you invoke "
        "them. Do not spend turns trying to mount /proc or to make them work; "
        "they cannot work here. If you need to show a background program is "
        "running, use filesystem evidence instead — e.g. check that its log file "
        "exists and is still growing (compare the size or a timestamp before and "
        "after a short sleep), or have it write a PID/heartbeat file. Everything "
        "else (files, permissions, users, groups, packages) behaves normally."
    ),
    "source": "user",
    "provenance": "base",
    "native": False,
    "input_schema": {
        "script": "str - the bash command(s) to execute in this task's sandbox",
    },
    "dependencies": [],
    # ONE persistent workspace per task, so concurrent calls must be serialized
    # and the workspace is swept at task end. The runtime reads the actual key
    # and teardown from workspace_resource_key / cleanup_workspace below.
    "workspace_scoped": True,
    "tags": ["base", "lifelong", "os_interaction", "bash", "execute"],
}

# This tool's own cap on the observation it returns. The runtime clips again to
# `worker.executor.tool_message_chars`, which THIS patch overrides to 1500
# (patch/lifelong_patch/config.yaml) — well below this ceiling, so in practice
# the runtime budget is the binding one.
_MAX_OUTPUT_CHARS = 4000
_DEFAULT_IMAGE = "ubuntu:24.04"
_AGENT_TIMEOUT = 180
_INIT_TIMEOUT = 120

#: Names this workspace kind on disk and in the runner's serialization key.
_WORKSPACE_LABEL = "lifelong-sandbox"


def _load_sandbox():
    """Import the sibling _sandbox.py helper (patch-local, not gitignored)."""
    path = Path(__file__).resolve().parent / "_sandbox.py"
    spec = importlib.util.spec_from_file_location("_lifelong_sandbox", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _core():
    """The framework's task-workspace + delivery modules.

    Imported through the sandbox helper's sys.path bootstrap (it already puts the
    framework root on the path so this file works when loaded BY PATH, which is
    how the Executor runs a seed tool).
    """
    _load_sandbox()
    from ouroboros.core import delivery, task_workspace

    return task_workspace, delivery


def _clip(text: str) -> str:
    if len(text) <= _MAX_OUTPUT_CHARS:
        return text
    return text[:_MAX_OUTPUT_CHARS] + f"\n... [output truncated at {_MAX_OUTPUT_CHARS} chars]"


def _slug(value: str) -> str:
    return "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in value) or "task"


def _workspace_dir(sb, item_id: str, task_context: dict) -> Path:
    """Resolve the stable task workspace path shared by short-lived workers."""
    explicit = str(task_context.get("work_dir", "") or "").strip()
    task_root = Path(explicit).expanduser() if explicit else sb.cache_root() / _slug(item_id)
    return task_root / _WORKSPACE_LABEL


def _workspace(sb, item_id: str, task_context: dict, init_script: str = ""):
    """This task's :class:`TaskWorkspace`.

    The init script is the workspace's FINGERPRINT: a stored rootfs seeded by a
    different script is not this task's environment, so the core rebuilds rather
    than attaches.
    """
    tw, _ = _core()
    return tw.TaskWorkspace(
        sb,
        _workspace_dir(sb, item_id, task_context or {}),
        item_id=item_id,
        label=_WORKSPACE_LABEL,
        fingerprint=hashlib.sha256((init_script or "").encode("utf-8")).hexdigest(),
    )


def workspace_resource_key(task_context: dict) -> str:
    """Runner contract: serialize calls that return the same resource key."""
    ctx = task_context or {}
    item_id = str(ctx.get("item_id", "") or "").strip()
    sb = _load_sandbox()
    return _workspace(sb, item_id, ctx).resource_key()


_ENV_MISSING_GUIDANCE = (
    "Proceed with your best-reasoned commands but note they were not verified."
)


def _provision_os_rootfs(sb, init_script: str):
    """The benchmark's own provisioner: clone the OS image, run the init script.

    Returns a callable in the shape ``TaskWorkspace.acquire`` expects. Everything
    it does is LifelongAgentBench knowledge — which image reproduces the upstream
    container, and that a task is seeded by its ``initialization_command_item``.
    """
    tw, _ = _core()

    def provision(rootfs_dir: Path, publish) -> "object":
        base = sb.ensure_os_rootfs() or sb.ensure_rootfs(_DEFAULT_IMAGE)
        if base is None:
            return tw.Provisioned(error=(
                "OS sandbox rootfs unavailable — the rootfs could not be located "
                "or pulled"
            ))
        ws = sb.Workspace(base, root=rootfs_dir)
        ws.__enter__()
        # A long init is distinguishable from a build that never started, so an
        # interrupted one is not mistaken for a fresh directory.
        publish("initializing", owner_pid=os.getpid())
        warning = ""
        if init_script.strip():
            ri = ws.run(init_script, timeout=_INIT_TIMEOUT)
            if ri.timed_out:
                return tw.Provisioned(
                    error=f"initialization timed out after {_INIT_TIMEOUT}s"
                )
            if ri.exit_code not in (0, None):
                warning = (
                    "Warning: the task initialization script exited with code "
                    f"{ri.exit_code}. The environment may be incomplete. Init output:\n"
                    f"{_clip(ri.output or '')}"
                )
        return tw.Provisioned(workspace=ws, warning=warning)

    return provision


def _get_or_create_workspace(
    sb, item_id: str, init_script: str, task_context: dict
) -> "tuple[object, str]":
    """Attach to this task's sandbox, provisioning it once. (ws, note).

    ``ws`` is None when the environment is unavailable, and the note is then an
    ``env_missing``-tagged message the Judge attributes as infrastructure rather
    than as an agent error.
    """
    _, delivery = _core()
    ws = _workspace(sb, item_id, task_context, init_script)
    workspace, note, _state = ws.acquire(_provision_os_rootfs(sb, init_script))
    if workspace is None:
        return None, delivery.env_missing_message(note, _ENV_MISSING_GUIDANCE)
    return workspace, note


def cleanup_workspace(task_context: dict) -> None:
    """Delete one task's writable workspace; shared rootfs caches are retained.

    This benchmark grades by REPLAYING the agent's final script, so the workspace
    is scratch and is swept at task end — unlike a benchmark whose workspace is
    itself the graded submission and must outlive the task.
    """
    ctx = task_context or {}
    item_id = str(ctx.get("item_id", "") or "").strip()
    if not item_id:
        return
    _workspace(_load_sandbox(), item_id, ctx).discard()


def reset_workspace(task_context: dict) -> None:
    """Runtime hook: drop this task's scratch rootfs before a replan retry.

    Same deletion as ``cleanup_workspace``, at a different moment and for a
    different reason. Here the hazard is specific to replay grading: state the
    previous attempt left makes the environment DISAGREE with the one the final
    script will be replayed in, so an agent that reads a leftover artifact writes
    a script depending on work it never did, and grading fails on a fresh tree.
    """
    cleanup_workspace(task_context)


def run(script: str = "", task_context=None) -> str:
    cmd = (script or "").strip()
    if not cmd:
        return "Error: 'script' is required — pass the bash command(s) to execute."

    ctx = task_context or {}
    item_id = str(ctx.get("item_id", "") or "").strip()
    if not item_id:
        return (
            "Error: no task item_id in context, so a per-task sandbox cannot be "
            "keyed (env_missing). This tool needs the loader to "
            "attach item_id/initialization_command_item to Task.context and "
            "the Executor must inject it (task_context) into this tool."
        )

    sb = _load_sandbox()
    _, delivery = _core()
    if not sb.sandbox_available():
        return delivery.env_missing_message(
            "user namespaces are not usable on this host, so your bash cannot be "
            "executed for real",
            _ENV_MISSING_GUIDANCE,
        )

    init_item = ctx.get("initialization_command_item") or {}
    init_script = init_item.get("script", "") if isinstance(init_item, dict) else ""

    workspace = _workspace(sb, item_id, ctx, init_script)
    # The runner should serialize workspace_resource_key(); this file lock is a
    # process-level safety net for direct calls and cleanup races.
    with sb.file_lock(workspace.run_lock_path()):
        ws, err = _get_or_create_workspace(sb, item_id, init_script, ctx)
        if ws is None:
            return err

        try:
            r = ws.run(cmd, timeout=_AGENT_TIMEOUT)
        except Exception as e:  # noqa: BLE001
            return f"Error executing bash in sandbox: {e}"

    if r.timed_out:
        return _clip(
            f"Your command did not finish within {_AGENT_TIMEOUT}s and was killed "
            f"(timeout). Partial output:\n{r.output or ''}\n\n"
            "Simplify or split the command and try run_bash again."
        )

    prefix = err + "\n\n" if err else ""  # surface any init warning once
    body = (
        f"{prefix}{delivery.exit_code_line(r.exit_code)}\n"
        f"output:\n{r.output if r.output else '(no output)'}\n\n"
    )
    if r.exit_code == 0:
        # Just the fact. The "grading checks the FINAL environment state, put your
        # commands in a ```bash fence" reminder is already in this tool's own
        # description, in the loader's query, and in the adjudication card — three
        # places the model reads every turn. Repeating it on all 501 successful
        # calls cost 205 tokens/task to restate what the prompt already said.
        body += "The command succeeded."
    else:
        body += (
            "The command exited non-zero. Read the error above, fix the command, "
            "and try run_bash again."
        )
    # Clip the command's own output first, so a chatty command cannot push the
    # delivery observation out of the result.
    return _clip(body) + _delivery_note(ws.root, ctx)


def _delivery_note(rootfs: Path, task_context: dict) -> str:
    """A ``still absent`` observation for declared paths missing from the sandbox.

    The loader declares ``required_paths`` for os_interaction, and the core's
    delivery check consumes exactly this line as a real filesystem fact. Without
    it the check silently degraded to the mention heuristic — matching a path in
    command TEXT — which passes for an episode where nothing was ever written.
    """
    _, delivery = _core()
    paths = delivery.contract_required_paths(task_context)
    if not paths:
        return ""
    return delivery.absent_paths_note(
        delivery.missing_paths(rootfs, paths),
        "These paths were named in the task instruction; if the task asks for "
        "them, they must exist HERE at exactly these absolute paths before you "
        "finish. Write them with this tool now rather than describing them in "
        "your answer.",
    )
