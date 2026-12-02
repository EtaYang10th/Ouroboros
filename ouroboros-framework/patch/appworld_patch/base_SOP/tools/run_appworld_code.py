"""Execute Python inside this task's live AppWorld environment.

THE ONE THING THAT SHAPES THIS FILE
-----------------------------------
This module is loaded and run in a FRESH SUBPROCESS on every call
(``ouroboros.runtime.synth_tool_runner``). So there is no in-process place to
keep "which server holds this task's world" — a module-level variable would be
discarded before the agent's next line of code. The lease file written by
``env_pool`` is that memory, and this tool re-reads it every call.

The consequence worth stating: the world's state lives in the SERVER, not here.
Variables the agent defines persist across calls (verified against a live server:
``x=1+1`` then ``print(x+5)`` prints 7) because the server keeps one IPython
shell per world, and this tool only forwards code to it.

FIRST CALL INITIALIZES, LATER CALLS DO NOT
------------------------------------------
``POST /initialize`` resets the world to the task's start state. Calling it twice
would silently discard everything the agent had done, so it runs only when this
task does not already hold a lease. That makes the lease file's presence the
record of "world already built", which is also why the verifier can trust it.

THE LEASE IS GIVEN BACK, THE WORLD IS NOT SAVED
-----------------------------------------------
``cleanup_workspace`` releases the lease and nothing else. The two halves of that
are separate decisions.

Releasing MUST happen here: the pool holds one slot per live task, and the only
other reclaim path is "stale for an hour AND the holder is dead". Measured when
this hook was missing: 8 slots were pinned by the first 8 tasks and the remaining
79 all reported "no environment available", i.e. the run deadlocked with every
server idle. ``Executor.aclose`` is the task boundary, after every attempt has
been scored, so releasing here cannot take a replan's world away mid-retry.

NOT saving is equally deliberate. ``save`` belongs to scoring — it must run
before the evaluator reads the databases — so it lives in the verifier, which is
the one place that runs with the task in hand. And ``close()`` is skipped
entirely: it does not persist anything, and the next task to claim this slot
resets the world with ``POST /initialize`` regardless.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Optional

__TOOL_META__ = {
    "name": "run_appworld_code",
    "description": (
        "Execute Python code inside THIS task's live AppWorld environment and "
        "return whatever it printed. The environment exposes `apis` for calling "
        "the app APIs (e.g. `apis.spotify.login(username=..., password=...)`) and "
        "`apis.api_docs.*` for looking up what APIs exist and what parameters "
        "they take. Variables and imports PERSIST across calls, so you can build "
        "up state step by step and reuse a login token you obtained earlier. "
        "Use `print(...)` to see anything — an expression's value alone is not "
        "returned. This is the only way to affect the task: grading reads the "
        "app databases' final state, so work must be executed here, and the task "
        "must be finished with `apis.supervisor.complete_task()`."
    ),
    "source": "user",
    "provenance": "base",
    "native": False,
    "input_schema": {
        "code": "str - the Python code to execute in this task's AppWorld shell",
    },
    "dependencies": [],
    # ONE world per task, held by ONE server, so concurrent subtask calls must be
    # serialized: two interleaved executes would race inside a single IPython
    # shell. The runtime reads the key and the teardown from
    # workspace_resource_key / cleanup_workspace below.
    "workspace_scoped": True,
    "tags": ["base", "appworld", "python", "api", "execute"],
}

#: This tool's own cap on what it returns. The runtime clips again to
#: `worker.executor.tool_message_chars` (this patch sets 3000), so that is
#: normally the binding limit; this one keeps a runaway dump from being built.
_MAX_OUTPUT_CHARS = 6000

_HERE = Path(__file__).resolve().parent
#: <fw>/patch/appworld_patch/base_SOP/tools/ -> <fw>/patch/appworld_patch/
_PATCH_DIR = _HERE.parents[1]

_ENV_MISSING_GUIDANCE = (
    "The AppWorld environment is not available, so no work can be done on this "
    "task. This is an infrastructure problem, NOT something your code can fix: "
    "do not retry with different code, and do not claim the task was completed. "
    "The operator starts the environment pool with "
    "`python patch/appworld_patch/serve_envs.py start`."
)


def _load_by_path(path: Path, name: str):
    """Import a patch-local module by path.

    Needed because this file is loaded BY PATH (both by the runtime's tool runner
    and by the tests), so ``patch.appworld_patch...`` is not necessarily on
    sys.path and a package-relative import would fail.
    """
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault(name, module)
    spec.loader.exec_module(module)
    return module


def _pool():
    """This patch's environment-server pool module."""
    return _load_by_path(_PATCH_DIR / "env_pool.py", "_ouro_appworld_pool")


def _client():
    """This patch's environment-server HTTP client."""
    return _load_by_path(_HERE / "_appworld_env.py", "_ouro_appworld_client")


def workspace_resource_key(task_context: dict) -> str:
    """Calls sharing this key are run one at a time.

    Keyed on (item_id, run_id) — the same pair the lease is keyed on — so the
    serialization boundary is exactly one world. Two DIFFERENT tasks running in
    parallel get different keys and are not slowed down by each other.
    """
    ctx = task_context or {}
    item_id = str(ctx.get("item_id", "") or "").strip()
    run_id = str(ctx.get("run_id", "") or "").strip()
    return f"appworld:{run_id}:{item_id}"


def cleanup_workspace(task_context: dict) -> None:
    """Hand this task's environment server back to the pool. Never raises.

    Runs at the task boundary in a ``finally``, in a subprocess, on whatever
    context survived — so a missing ``item_id`` returns rather than raising: an
    exception here would be a teardown that takes the run down with it, and
    without an item_id there is no lease to name anyway.

    The world itself is left open: see the module docstring on why save belongs to
    the verifier and close is pointless.
    """
    ctx = task_context or {}
    item_id = str(ctx.get("item_id", "") or "").strip()
    if not item_id:
        return
    _pool().release(item_id, str(ctx.get("run_id", "") or ""))


def preflight() -> dict:
    """Report whether the environment pool is up. Read by run_eval at startup.

    Reported as a FAILURE when no server answers, which is fatal because the
    loader lists this tool in ``required_tools``. That is the intent: finding out
    on task 1 of 168 that nothing is listening would fill the memory pool with
    "the environment is broken" lessons that outlive the outage.
    """
    try:
        pool = _pool()
        status = pool.pool_status(timeout=5.0)
    except Exception as exc:  # noqa: BLE001 - a broken probe is this tool's finding
        return {"ok": False, "detail": f"{type(exc).__name__}: {exc}"}
    reachable = status.get("reachable") or []
    ports = status.get("ports") or []
    if not reachable:
        return {
            "ok": False,
            "detail": (
                f"no AppWorld environment server answered on {ports}. Start the "
                f"pool with `python patch/appworld_patch/serve_envs.py start`."
            ),
        }
    return {
        "ok": True,
        "detail": (
            f"{len(reachable)}/{len(ports)} environment servers up "
            f"({len(status.get('leases') or {})} leased)"
        ),
    }


def _attach(pool, client, item_id: str, run_id: str) -> tuple[Optional[str], str]:
    """This task's server URL, initializing its world on first use.

    Returns ``(url, note)``; url None means no environment could be obtained and
    the note explains why. The initialize call happens ONLY when no lease exists,
    so a second tool call attaches to the world already built rather than
    resetting the agent's progress.
    """
    lease = pool.find_lease(item_id, run_id)
    if lease is not None:
        return str(lease.get("url") or ""), ""

    try:
        lease = pool.acquire(item_id, run_id)
    except pool.PoolLockUnavailable as exc:
        # Refusing is the safe answer: handing out a slot without a working lock
        # lets two tasks share one world.
        return None, f"the environment pool cannot be locked ({exc})"
    if lease is None:
        return None, (
            "every AppWorld environment server is currently held by another "
            "task. This run's concurrency is set higher than the server pool "
            "size; the operator must start more servers or lower "
            "runtime.max_parallel_tasks."
        )

    url = str(lease.get("url") or "")
    reply = client.initialize(url, item_id, run_id)
    if not reply.ok:
        # Hand the slot back: holding a lease on a server whose world we failed
        # to build would strand it for the rest of the run.
        pool.release(item_id, run_id)
        return None, f"could not initialize the task environment ({reply.error})"
    return url, "environment initialized"


def _clip(text: str) -> str:
    """Bound one observation, saying so rather than truncating silently."""
    if len(text) <= _MAX_OUTPUT_CHARS:
        return text
    head = text[:_MAX_OUTPUT_CHARS]
    return (
        f"{head}\n\n[... output truncated at {_MAX_OUTPUT_CHARS} characters. "
        f"Print less at a time: select the fields you need instead of dumping "
        f"whole API responses.]"
    )


def run(code: str = "", task_context: Optional[dict] = None) -> str:
    """Execute ``code`` in this task's AppWorld shell and return its output."""
    ctx = task_context or {}
    item_id = str(ctx.get("item_id", "") or "").strip()
    if not str(code or "").strip():
        return (
            "Error: `code` is required and must be non-empty. Pass the Python to "
            "run in this task's AppWorld environment."
        )
    if not item_id:
        # Missing plumbing, not a bad agent call: say so without inviting a retry
        # that cannot succeed.
        return (
            "Error: no task environment is bound to this call (item_id is "
            "missing from the task context), so there is nothing to execute "
            "against. This is a harness problem, not something your code can fix."
        )

    try:
        pool = _pool()
        client = _client()
    except Exception as exc:  # noqa: BLE001
        return f"Error: AppWorld environment client unavailable ({exc}). {_ENV_MISSING_GUIDANCE}"

    run_id = str(ctx.get("run_id", "") or "")
    url, note = _attach(pool, client, item_id, run_id)
    if url is None:
        return f"Error: {note}\n\n{_ENV_MISSING_GUIDANCE}"

    reply = client.execute(url, item_id, str(code))
    if not reply.ok:
        # A transport/HTTP failure is the harness's fault. Returned rather than
        # raised so the episode continues, but labelled so the agent does not
        # read it as "my code was wrong".
        return (
            f"Error: the AppWorld environment did not run your code "
            f"({reply.error}). {_ENV_MISSING_GUIDANCE}"
        )

    output = reply.text
    if not output.strip():
        # AppWorld returns exactly what the block printed, so an empty string is
        # the normal result of code that printed nothing. Saying so prevents the
        # agent reading silence as failure and re-running the same mutation.
        return (
            "(the code ran and printed nothing; note that only print(...) "
            "produces output here, an expression's value alone does not)"
        )
    return _clip(output)
