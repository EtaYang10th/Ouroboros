"""Call one of this episode's mock-service tools, and record the call.

THE ONE THING THAT SHAPES THIS FILE
-----------------------------------
This module is loaded and run in a FRESH SUBPROCESS on every call
(``ouroboros.runtime.synth_tool_runner``). So there is no in-process place to
keep "which slot holds this episode's services" — a module-level variable is
discarded before the agent's next line. Two files carry that memory instead:

- the LEASE (``service_pool``), which says which port block is ours;
- the DISPATCH LOG written here, which is the episode's own record of what it
  actually called.

WHY THE DISPATCH LOG EXISTS AT ALL
----------------------------------
This is the load-bearing decision in the patch, and it is forced by where the
core calls the verifier. ``Worker.run`` scores the episode at worker.py:2210 and
BUILDS the ``Experience`` at 2293 — so at scoring time the trajectory is a local
variable in a coroutine the verifier cannot reach, and ``TaskVerifier.score``
receives only ``(task, final_answer)``. ``Task.context`` is no help either: the
Executor forwards a ``dict(task.context)`` COPY, and this tool's copy has crossed
a JSON socket into another process, so nothing written to it here is visible
anywhere.

Upstream's grader needs the dispatches: ``compute_robustness`` reads
``response_status``, and ``_first_write_dispatch`` reads the timestamp of the
first write endpoint to decide whether retrieval happened BEFORE the first
mutation. Neither is recoverable from the final answer. So each call is appended
to a file keyed by (item_id, run_id) which the verifier reads afterwards. Same
shape as the lease, and for the same reason.

WHY A SINGLE TOOL RATHER THAN ONE PER ENDPOINT
----------------------------------------------
The tool catalogue is PER EPISODE (``notes_list``/``notes_get``/``notes_share``
for one, ``helpdesk_tickets_update``/``kb_search`` for another), and the seed
registry is fixed at run start. A generated-per-episode tool set would mean
mutating the registry between tasks, which is what ``tool_only`` context and one
dispatching tool avoid: the episode's catalogue arrives in the prompt, and the
tool validates the name against the same context the loader built.

SERVICES ARE STARTED ON FIRST CALL
----------------------------------
Claiming the slot and starting the six services happens on the first call, not at
run start, because the fixture is chosen per episode and cannot be changed after
the process boots (see ``service_runner``). Later calls find the lease and skip
straight to the HTTP request.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Optional

__TOOL_META__ = {
    "name": "past_service_call",
    "description": (
        "Call one of THIS task's service tools and return the service's JSON "
        "response. Pass `tool_name` (one of the tool names listed in the task) "
        "and `arguments` (a JSON object matching that tool's arguments). This is "
        "the only way to read or change anything for this task: grading reads "
        "what the services actually recorded, so an action you only describe "
        "does not count. Call the read tools first so your answer uses the "
        "record's real ids and values."
    ),
    "source": "user",
    "provenance": "base",
    "native": False,
    "input_schema": {
        "tool_name": "str - which of the task's tools to call",
        "arguments": "dict - that tool's arguments as a JSON object",
    },
    "dependencies": [],
    # ONE set of services per episode, holding fixture state in process globals,
    # so concurrent subtask calls must be serialized: two interleaved calls would
    # race inside one uvicorn worker and the audit log would interleave with them.
    "workspace_scoped": True,
    "tags": ["base", "past", "service", "http"],
}

#: Cap on one returned observation. The runtime clips again to
#: `worker.executor.tool_message_chars`; this keeps a runaway dump from being built.
_MAX_OUTPUT_CHARS = 6000

#: How long one service call may take. These are localhost FastAPI handlers
#: returning fixture data, so anything approaching this is a hung process.
_HTTP_TIMEOUT_S = 30.0

_HERE = Path(__file__).resolve().parent
#: <fw>/patch/past_patch/base_SOP/tools/ -> <fw>/patch/past_patch/
_PATCH_DIR = _HERE.parents[1]

_SERVICES_MISSING_GUIDANCE = (
    "This task's services are not available, so no work can be done on it. This "
    "is an infrastructure problem, NOT something your arguments can fix: do not "
    "retry with different arguments, and do not claim the task was completed."
)


def _load_by_path(path: Path, name: str):
    """Import a patch-local module by path.

    Needed because this file is loaded BY PATH (by the runtime's tool runner and
    by the tests), so ``patch.past_patch...`` is not necessarily importable and a
    package-relative import would fail.
    """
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


def _pool():
    return _load_by_path(_PATCH_DIR / "service_pool.py", "_ouro_past_pool")


def _runner():
    return _load_by_path(_PATCH_DIR / "service_runner.py", "_ouro_past_runner")


def _dispatch_log():
    return _load_by_path(_PATCH_DIR / "dispatch_log.py", "_ouro_past_dispatch")


def workspace_resource_key(task_context: dict) -> str:
    """Calls sharing this key are run one at a time.

    Keyed on (item_id, run_id) — the same pair the lease is keyed on — so the
    serialization boundary is exactly one episode's service set. Two DIFFERENT
    episodes running in parallel get different keys and do not slow each other.
    """
    ctx = task_context or {}
    item_id = str(ctx.get("item_id", "") or "").strip()
    run_id = str(ctx.get("run_id", "") or "").strip()
    return f"past:{run_id}:{item_id}"


def cleanup_workspace(task_context: dict) -> None:
    """Stop this episode's services and hand the slot back. Never raises.

    Runs at the task boundary in a ``finally``, in a subprocess, on whatever
    context survived — so a missing ``item_id`` returns rather than raising: an
    exception here would be a teardown that takes the run down with it.

    Both halves matter. Skipping the RELEASE is not survivable: the pool holds
    one slot per live episode and its only other reclaim path is "stale for 30
    minutes AND the holder is dead", so a run wider than the pool deadlocks with
    every service idle. (Measured on appworld when this hook was missing: 8 slots
    pinned by the first 8 tasks, the remaining 79 all reporting "no environment
    available".) Stopping the SERVICES matters because they hold this episode's
    fixture: 24 leaked uvicorns would also exhaust the box over a full run.

    Ordering is deliberate: services die BEFORE the lease is dropped, so no other
    episode can claim the slot while the old processes still hold its ports.
    """
    ctx = task_context or {}
    item_id = str(ctx.get("item_id", "") or "").strip()
    if not item_id:
        return
    run_id = str(ctx.get("run_id", "") or "")
    try:
        pool = _pool()
        lease = pool.find_lease(item_id, run_id)
        if lease is not None:
            try:
                _runner().stop_slot(int(lease.get("slot", -1)))
            except Exception:  # noqa: BLE001 - teardown must not raise
                pass
        pool.release(item_id, run_id)
    except Exception:  # noqa: BLE001
        pass


def preflight() -> dict:
    """Report whether this patch can serve services at all.

    Deliberately does NOT probe ports. Services are started per episode and
    stopped at task end, so an idle pool has nothing listening — probing would
    report a healthy pool as broken and, because the loader lists this tool in
    ``required_tools``, refuse to start a working run.

    What IS checked is the part that cannot heal itself: the upstream clone must
    be present (no ``mock_services/`` means every episode fails identically), and
    the lease directory must be lockable (an unlockable pool hands one slot to two
    episodes, which corrupts both silently).
    """
    try:
        pool = _pool()
        runner = _runner()
        repo = runner.repo_dir()
        if not (repo / "mock_services").is_dir():
            return {
                "ok": False,
                "detail": (
                    f"PAST-Bench mock services not found under {repo}. Clone the "
                    f"benchmark to dataset/past_bench/repo or set "
                    f"{runner.REPO_DIR_ENV}."
                ),
            }
        status = pool.pool_status()
        # Take and drop the pool lock: this is the failure that otherwise shows up
        # as two episodes quietly sharing one fixture.
        pool.clear_leases("__preflight_probe__")
        return {
            "ok": True,
            "detail": (
                f"{len(status['slots'])} service slot(s) from port "
                f"{status['port_base']}, {status['free']} free; repo {repo}"
            ),
        }
    except Exception as exc:  # noqa: BLE001 - a broken probe is this tool's finding
        return {"ok": False, "detail": f"{type(exc).__name__}: {exc}"}


def _attach(pool, runner, ctx: dict) -> tuple[Optional[dict[str, str]], int, str]:
    """This episode's ``({service: base_url}, slot, note)``.

    ``None`` urls means no services could be obtained and the note says why. The
    services are started ONLY when no lease exists yet, so a second tool call
    attaches to the running set rather than restarting them and wiping the audit
    log the grader reads.
    """
    item_id = str(ctx.get("item_id", "") or "").strip()
    run_id = str(ctx.get("run_id", "") or "")
    services = ctx.get("past_services") or []

    lease = pool.find_lease(item_id, run_id)
    if lease is not None:
        slot = int(lease.get("slot", -1))
        ports = {str(k): int(v) for k, v in (lease.get("ports") or {}).items()}
        return runner.slot_service_urls(ports), slot, ""

    try:
        lease = pool.acquire(item_id, run_id)
    except pool.PoolLockUnavailable as exc:
        # Refusing is the safe answer: a slot handed out without a working lock
        # lets two episodes share one fixture.
        return None, -1, f"the service pool cannot be locked ({exc})"
    if lease is None:
        return None, -1, (
            "every PAST-Bench service slot is currently held by another task. "
            "This run's concurrency is set higher than the slot count; the "
            "operator must raise OURO_PAST_SLOTS or lower "
            "runtime.max_parallel_tasks."
        )

    slot = int(lease.get("slot", -1))
    ports = {str(k): int(v) for k, v in (lease.get("ports") or {}).items()}
    urls, note = runner.start_episode_services(slot, services, ports)
    if not urls or "did not answer" in note:
        # Hand the slot back: holding a lease on services we failed to start
        # would strand it for the rest of the run.
        try:
            runner.stop_slot(slot)
        except Exception:  # noqa: BLE001
            pass
        pool.release(item_id, run_id)
        return None, -1, f"could not start this task's services ({note})"
    return urls, slot, note


def _clip(text: str) -> str:
    """Bound one observation, saying so rather than truncating silently."""
    if len(text) <= _MAX_OUTPUT_CHARS:
        return text
    head = text[:_MAX_OUTPUT_CHARS]
    return (
        f"{head}\n\n[... response truncated at {_MAX_OUTPUT_CHARS} characters. "
        f"Request less at a time: narrow your arguments instead of listing "
        f"everything.]"
    )


def _tool_spec(ctx: dict, tool_name: str) -> Optional[dict[str, Any]]:
    for spec in ctx.get("past_tools") or []:
        if str((spec or {}).get("name", "")) == tool_name:
            return spec
    return None


def _service_of(url: str, urls: dict[str, str], ctx: dict) -> str:
    """Which declared service an endpoint URL belongs to.

    Matched on the upstream URL's PATH prefix (``/notes/share`` -> ``notes``)
    rather than its port, because the upstream port in task.yaml is not the port
    this slot actually serves.
    """
    path = str(url or "").split("://", 1)[-1]
    path = path[path.find("/"):] if "/" in path else ""
    head = path.strip("/").split("/", 1)[0]
    runner = _runner()
    for name in urls:
        if runner.route_prefix(name) == head:
            return name
    for spec in ctx.get("past_services") or []:
        name = str((spec or {}).get("name", ""))
        if runner.route_prefix(name) == head:
            return name
    return head


def run(
    tool_name: str = "",
    arguments: Optional[dict] = None,
    task_context: Optional[dict] = None,
) -> str:
    """Call ``tool_name`` against this episode's services and return the response."""
    ctx = task_context or {}
    item_id = str(ctx.get("item_id", "") or "").strip()
    tool_name = str(tool_name or "").strip()
    catalogue = ctx.get("past_tools") or []

    if not item_id:
        # Missing plumbing, not a bad agent call: say so without inviting a retry
        # that cannot succeed.
        return (
            "Error: no task services are bound to this call (item_id is missing "
            "from the task context), so there is nothing to call. This is a "
            "harness problem, not something your arguments can fix."
        )
    if not tool_name:
        names = ", ".join(str(s.get("name", "")) for s in catalogue) or "(none)"
        return f"Error: `tool_name` is required. Available for this task: {names}"

    spec = _tool_spec(ctx, tool_name)
    if spec is None:
        names = ", ".join(str(s.get("name", "")) for s in catalogue) or "(none)"
        return (
            f"Error: '{tool_name}' is not one of this task's tools. Available: "
            f"{names}. Use one of those names exactly."
        )

    if arguments is None:
        arguments = {}
    if not isinstance(arguments, dict):
        # A JSON string is the common near-miss; accepting it costs nothing and
        # saves a turn that would otherwise be spent on a formatting correction.
        try:
            arguments = json.loads(str(arguments))
        except (TypeError, ValueError):
            return (
                "Error: `arguments` must be a JSON object (e.g. "
                '{"note_id": "NOTE-1"}).'
            )
        if not isinstance(arguments, dict):
            return "Error: `arguments` must be a JSON object, not a list or scalar."

    try:
        pool = _pool()
        runner = _runner()
        log = _dispatch_log()
    except Exception as exc:  # noqa: BLE001
        return f"Error: PAST-Bench service layer unavailable ({exc}). {_SERVICES_MISSING_GUIDANCE}"

    urls, _slot, note = _attach(pool, runner, ctx)
    if urls is None:
        return f"Error: {note}\n\n{_SERVICES_MISSING_GUIDANCE}"

    service = _service_of(str(spec.get("url", "")), urls, ctx)
    base = urls.get(service)
    if not base:
        return (
            f"Error: this task's '{service}' service is not running, so "
            f"'{tool_name}' cannot be called. {_SERVICES_MISSING_GUIDANCE}"
        )

    # Upstream's URL carries the route; only its host:port is replaced with the
    # leased one. Rewriting the path instead would mean re-deriving 40+ routes.
    upstream = str(spec.get("url", ""))
    tail = upstream.split("://", 1)[-1]
    route = tail[tail.find("/"):] if "/" in tail else "/"
    url = f"{base.rstrip('/')}{route}"
    method = str(spec.get("method", "POST") or "POST").upper()

    body = json.dumps(arguments).encode("utf-8")
    request = urllib.request.Request(  # noqa: S310 - fixed localhost scheme
        url, data=body if method != "GET" else None,
        headers={"Content-Type": "application/json"}, method=method,
    )
    started = time.monotonic()
    status = 0
    payload: Any = None
    error = ""
    try:
        with urllib.request.urlopen(request, timeout=_HTTP_TIMEOUT_S) as resp:  # noqa: S310
            status = int(resp.status)
            raw = resp.read()
    except urllib.error.HTTPError as exc:
        # A 4xx/5xx is a real service answer and MUST be recorded: upstream's
        # `compute_robustness` scores recovery from exactly these, so swallowing
        # one would silently hand the episode a free 1.0 on robustness.
        status = int(exc.code)
        raw = exc.read() or b""
        error = f"HTTP {status}"
    except (urllib.error.URLError, OSError, ValueError) as exc:
        latency = (time.monotonic() - started) * 1000.0
        log.record(
            item_id=item_id, run_id=str(ctx.get("run_id", "") or ""),
            tool_name=tool_name, endpoint_url=route, request_body=arguments,
            response_status=0, response_body=None, latency_ms=latency,
        )
        return (
            f"Error: this task's '{service}' service did not respond "
            f"({type(exc).__name__}: {exc}). {_SERVICES_MISSING_GUIDANCE}"
        )

    latency = (time.monotonic() - started) * 1000.0
    try:
        payload = json.loads(raw)
    except (json.JSONDecodeError, UnicodeDecodeError):
        payload = raw.decode("utf-8", errors="replace")

    # Recorded with the UPSTREAM route as endpoint_url, not the leased URL:
    # upstream's `_WRITE_ENDPOINT_PATTERNS` matches on paths like
    # "/notes/share", and a host:port-prefixed local URL still contains the path,
    # but keeping the path canonical makes the record readable and slot-independent.
    log.record(
        item_id=item_id, run_id=str(ctx.get("run_id", "") or ""),
        tool_name=tool_name, endpoint_url=route, request_body=arguments,
        response_status=status, response_body=payload, latency_ms=latency,
    )

    rendered = payload if isinstance(payload, str) else json.dumps(
        payload, ensure_ascii=False, indent=1
    )
    if error:
        return _clip(
            f"The '{tool_name}' call returned {error}. Response:\n{rendered}"
        )
    return _clip(rendered)
