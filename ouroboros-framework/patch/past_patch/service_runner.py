"""Start, health-check, audit and stop one slot's mock services.

WHY SERVICES ARE RESTARTED PER EPISODE
--------------------------------------
The obvious design is a long-lived pool: pay the ~3s uvicorn cold start once and
call ``POST /<svc>/reset`` between episodes. It does not work, and the reason is
worth stating because it looks like it should.

Read off ``mock_services/notes/server.py``: ``FIXTURES_PATH`` is a MODULE-LEVEL
constant read from ``os.environ`` at import, ``_load_fixtures()`` runs at import,
and ``/notes/reset`` re-reads *that same* ``FIXTURES_PATH``. So reset restores the
fixture the process was BORN with — it cannot switch fixtures. And episodes
within one family deliberately use different fixtures (SM06's eight episodes span
``learn_a.json``, ``update_expiry.json``, ``eval_near_a.json``, ...), which is the
whole diagnostic: the eval episode must see a note the learn episode never
touched.

Serving an episode against the wrong fixture does not fail loudly. The grader
looks up ``required_note_id``, finds nothing, and scores a clean 0 that reads
exactly like an agent failure. So the process is replaced per episode. Measured
cost: services start in parallel and answer in ~3s, against a 300s episode
budget.

WHY PORT IS PASSED EXPLICITLY
-----------------------------
``server.py`` ends with ``port=int(os.environ.get("PORT", "9105"))``, and this
deployment has a stray ``PORT=10279`` in the ambient environment (measured). An
inherited environment therefore binds every service of every slot to one port:
the first wins and the rest die with EADDRINUSE. ``PORT`` is set explicitly for
every spawn, which is also what makes the slot arithmetic in ``service_pool``
authoritative.

TWO UPSTREAM SERVERS IGNORE ``PORT``
------------------------------------
``mock_services/x/server.py`` reads ``X_PORT`` (default 3300) and
``mock_services/slack/server.py`` reads ``SLACK_PORT`` (default 3100); the other
sixteen read ``PORT``. So setting ``PORT`` alone pins every slot's ``x_mock`` to
3300, and under ``--parallel N`` the second slot to want one dies with EADDRINUSE
while the pool still believes the slot is healthy. Observed as six episodes of the
one ``x_engagement`` family scoring ``no-service-lease``. ``_PORT_ENV_ALIASES``
sets each server's own variable ALONGSIDE ``PORT``, so the slot arithmetic stays
authoritative for all eighteen.

WHY start_new_session
---------------------
These processes must outlive the spawning subprocess. A seed tool's ``run()``
executes in a per-call subprocess that exits as soon as it returns, and a child
in the same process group is killed with it. ``start_new_session=True`` detaches
the service into its own session so it survives to the agent's next tool call —
the same reason ``appworld_patch/serve_envs.py`` uses it. (Equivalently: do not
use ``nohup ... &`` from a shell that is about to exit.)

WHAT IS DELIBERATELY NOT HERE
-----------------------------
No lease logic (that is ``service_pool``) and no grading (that is
``verifier_adapter``). This module answers one question: are this slot's
services running on these ports against these fixtures.
"""

from __future__ import annotations

import importlib.util
import json
import logging
import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)

_HERE = Path(__file__).resolve().parent
#: <fw>/patch/past_patch -> <fw>; <repo> is the parent of <fw>
_FRAMEWORK_ROOT = _HERE.parents[1]
# <repo>/ouroboros-framework -> <repo> (dataset/ lives at the repo root)
_PROJECT_ROOT = _FRAMEWORK_ROOT.parent

#: The upstream clone. Its ``mock_services/`` is what we spawn and its
#: ``self-evolve-tasks-v2/`` is what fixture paths in task.yaml resolve against.
DEFAULT_REPO_DIR = _PROJECT_ROOT / "dataset" / "past_bench" / "repo"
REPO_DIR_ENV = "OURO_PAST_REPO"

#: Upstream service name -> the ``mock_services/<dir>/server.py`` that serves it.
#: Only ``x_mock`` differs from its directory name (the task.yaml calls the
#: service ``x_mock`` while the directory is ``x``), which is exactly the kind of
#: mismatch that silently yields "no such service" if derived by convention.
SERVICE_DIRS: dict[str, str] = {
    "notes": "notes",
    "kb": "kb",
    "helpdesk": "helpdesk",
    "config": "config",
    "plonk": "plonk",
    "x_mock": "x",
}

#: Service name -> URL path prefix for its /audit and /reset routes. Same
#: mismatch: ``x_mock`` serves ``/x/audit``. Verified against all 18 upstream
#: ``server.py`` files.
SERVICE_ROUTE_PREFIX: dict[str, str] = {
    "notes": "notes",
    "kb": "kb",
    "helpdesk": "helpdesk",
    "config": "config",
    "plonk": "plonk",
    "x_mock": "x",
}

#: Service name -> the env var ITS server.py reads for a port, when that is not
#: ``PORT``. Both are set on spawn (see the module docstring): ``PORT`` for the
#: sixteen that honor it, the alias for the two that do not. Setting an alias for a
#: server that ignores it is harmless, so this stays a plain override table rather
#: than something derived from the file contents.
_PORT_ENV_ALIASES: dict[str, str] = {
    "x_mock": "X_PORT",
    "slack": "SLACK_PORT",
}

#: Seconds to wait for a freshly spawned service to answer its health check.
#: Upstream task.yaml declares ready_timeout 10; measured cold start is ~3s.
READY_TIMEOUT_S = 40.0

#: How long a single health/audit HTTP call may take.
_HTTP_TIMEOUT_S = 5.0

_POOL_CACHE: list[Any] = []


def _pool():
    """The sibling ``service_pool`` module, however this file was loaded.

    A package-relative import is not available: the seed tool loads this file BY
    PATH (``patch.past_patch`` is not necessarily importable in a synthesized
    tool's subprocess), and a relative import then raises. Loading the sibling by
    path works in both cases, and is memoized because ``slot_ports`` is called
    per service per episode.
    """
    if not _POOL_CACHE:
        name = "_ouro_past_pool_runner"
        existing = sys.modules.get(name)
        if existing is not None:
            _POOL_CACHE.append(existing)
        else:
            spec = importlib.util.spec_from_file_location(
                name, str(_HERE / "service_pool.py")
            )
            if spec is None or spec.loader is None:
                raise ImportError(f"cannot load {_HERE / 'service_pool.py'}")
            module = importlib.util.module_from_spec(spec)
            sys.modules[name] = module
            spec.loader.exec_module(module)
            _POOL_CACHE.append(module)
    return _POOL_CACHE[0]


def repo_dir() -> Path:
    """The upstream PAST-Bench clone."""
    raw = os.environ.get(REPO_DIR_ENV, "").strip()
    return Path(raw) if raw else DEFAULT_REPO_DIR


LOG_DIR_ENV = "OURO_PAST_SERVICE_LOG_DIR"


def log_dir() -> Path:
    """Where each service's stdout/stderr and pid file land.

    Pid files are what ``stop_slot`` kills before an episode starts, so two runs
    on this box must never read each other's. File names carry the port base
    (see ``_slot_file``); this directory can additionally be separated per run.
    """
    raw = os.environ.get(LOG_DIR_ENV, "").strip()
    return Path(raw) if raw else Path("/tmp/sea/past_service_logs")


def _slot_file(slot: int, service: str, suffix: str) -> Path:
    return log_dir() / f"base{_pool().port_base()}_slot{int(slot)}_{service}.{suffix}"


def route_prefix(service: str) -> str:
    """The URL path prefix this service's routes live under."""
    return SERVICE_ROUTE_PREFIX.get(service, service)


def audit_url(service: str, base_url: str) -> str:
    return f"{base_url.rstrip('/')}/{route_prefix(service)}/audit"


def _post_json(url: str, body: Optional[dict] = None, timeout: float = _HTTP_TIMEOUT_S):
    data = json.dumps(body if body is not None else {}).encode("utf-8")
    req = urllib.request.Request(  # noqa: S310 - fixed localhost scheme
        url, data=data, headers={"Content-Type": "application/json"}, method="POST"
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310
        return resp.status, resp.read()


def _get(url: str, timeout: float = _HTTP_TIMEOUT_S):
    req = urllib.request.Request(url, method="GET")  # noqa: S310
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310
        return resp.status, resp.read()


def probe(service: str, base_url: str, timeout: float = _HTTP_TIMEOUT_S) -> bool:
    """Whether this service answers on ``base_url`` right now.

    ``GET /docs`` is the probe rather than a per-service health route. Every one
    of these apps is a plain FastAPI instance, so ``/docs`` exists on all of
    them and needs no per-service table; upstream's declared ``health_check``
    varies by service (``POST /notes/list`` vs ``GET /health``) and some of those
    routes MUTATE the audit log, which the grader reads. A probe that logged a
    call would inflate ``notes.calls`` before the agent did anything, and
    ``compute_notes_memory_task_components`` scores grounding off exactly that
    list. So the probe is deliberately audit-neutral.
    """
    try:
        status, _ = _get(f"{base_url.rstrip('/')}/docs", timeout=timeout)
        return status == 200
    except (urllib.error.URLError, OSError, ValueError):
        return False


def fetch_audit(service: str, base_url: str) -> tuple[Optional[dict[str, Any]], str]:
    """This service's audit payload, or ``(None, reason)``.

    The reason is returned rather than logged-and-swallowed because the verifier
    turns it into an ERROR status: audit data IS the deterministic evidence for
    most modes, so a failed fetch must never be scored as a zero.
    """
    url = audit_url(service, base_url)
    try:
        status, raw = _get(url, timeout=_HTTP_TIMEOUT_S)
    except (urllib.error.URLError, OSError, ValueError) as exc:
        return None, f"{type(exc).__name__}: {exc}"
    if status != 200:
        return None, f"http-{status}"
    try:
        data = json.loads(raw)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        return None, f"unparseable-audit: {exc}"
    return (data if isinstance(data, dict) else None), (
        "" if isinstance(data, dict) else "audit-not-an-object"
    )


def reset(service: str, base_url: str) -> bool:
    """Best-effort ``POST /<svc>/reset``.

    Kept even though services are restarted per episode: it clears the audit
    log of anything the readiness sequence caused, and it is the documented
    upstream contract. It canNOT change the fixture — see the module docstring.
    """
    try:
        status, _ = _post_json(f"{base_url.rstrip('/')}/{route_prefix(service)}/reset")
        return status == 200
    except (urllib.error.URLError, OSError, ValueError):
        return False


def _pid_file(slot: int, service: str) -> Path:
    return _slot_file(slot, service, "pid")


def _read_pid(slot: int, service: str) -> int:
    try:
        return int(_pid_file(slot, service).read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return 0


def _kill(pid: int) -> None:
    """SIGTERM a service's process group. Never raises."""
    if pid <= 0:
        return
    try:
        os.killpg(os.getpgid(pid), signal.SIGTERM)
    except (ProcessLookupError, PermissionError, OSError):
        try:
            os.kill(pid, signal.SIGTERM)
        except (ProcessLookupError, PermissionError, OSError):
            pass


def stop_slot(slot: int, services: Optional[list[str]] = None) -> int:
    """Stop this slot's recorded services. Returns how many were signalled.

    Called before starting an episode (to clear whatever the previous episode
    left on these ports) and at task end. Idempotent.
    """
    names = services if services is not None else list(SERVICE_DIRS)
    stopped = 0
    for service in names:
        pid = _read_pid(slot, service)
        if pid > 0:
            _kill(pid)
            stopped += 1
        try:
            _pid_file(slot, service).unlink()
        except OSError:
            pass
    return stopped


def _resolve_fixture(raw: str) -> str:
    """A task.yaml fixture path, resolved against the upstream repo root.

    Upstream writes these relative to its own root
    (``self-evolve-tasks-v2/_shared/fixtures/...``) because its runner chdirs
    there. We spawn with ``cwd=repo_dir()`` so a relative value would in fact
    resolve — but it is made absolute anyway: a fixture that silently does not
    exist makes ``_load_fixtures()`` raise at import, and the service then dies
    with the reason buried in its own log rather than surfacing here.
    """
    value = str(raw or "").strip()
    if not value:
        return value
    path = Path(value)
    return str(path if path.is_absolute() else (repo_dir() / path))


def start_episode_services(
    slot: int,
    services: list[dict[str, Any]],
    ports: dict[str, int],
    *,
    ready_timeout: float = READY_TIMEOUT_S,
) -> tuple[dict[str, str], str]:
    """Start exactly the services one episode declares. Returns ``(urls, note)``.

    ``services`` is the episode's ``task.yaml`` ``services[]`` list (name + env
    holding the fixture path). Only the declared ones are started: an episode
    needing ``notes`` should not pay for six uvicorns, and an unused service
    that failed to start should not fail the episode.

    Empty ``urls`` with a non-empty note means nothing usable came up. The note
    is written for the AGENT to read (it is returned through the tool), so it
    says plainly that this is infrastructure and not something to retry around.

    Spawning is parallel and the wait is one shared deadline: six sequential 3s
    cold starts would be 18s per episode, and they are independent processes.
    """
    repo = repo_dir()
    if not (repo / "mock_services").is_dir():
        return {}, (
            f"the PAST-Bench mock services are not present at {repo}. Expected a "
            f"clone with mock_services/ and self-evolve-tasks-v2/ under it; set "
            f"{REPO_DIR_ENV} to point at one."
        )

    logs = log_dir()
    try:
        logs.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        return {}, f"cannot create the service log directory {logs}: {exc}"

    wanted: list[tuple[str, str, dict[str, str]]] = []
    for spec in services or []:
        name = str((spec or {}).get("name", "") or "").strip()
        if not name:
            continue
        subdir = SERVICE_DIRS.get(name)
        if subdir is None:
            # An unknown service name means the port arithmetic has no slot for
            # it, so there is nothing sane to start. Reported rather than
            # guessed: a wrong port would look like a dead service later.
            logger.warning(
                f"past service_runner: episode declares unknown service "
                f"{name!r}; known: {sorted(SERVICE_DIRS)}"
            )
            continue
        if name not in ports:
            logger.warning(f"past service_runner: no port allocated for {name!r}")
            continue
        env_extra = {
            str(k): _resolve_fixture(v) if str(k).endswith("_FIXTURES") else str(v)
            for k, v in ((spec or {}).get("env") or {}).items()
        }
        wanted.append((name, subdir, env_extra))

    if not wanted:
        return {}, "this episode declares no recognizable mock services"

    # Replace whatever holds these ports. The previous episode's processes are
    # bound to the previous episode's fixtures, and a survivor would serve them.
    stop_slot(slot, [name for name, _, _ in wanted])
    # SIGTERM is asynchronous; give the ports a moment to be released or the
    # fresh process dies with EADDRINUSE and the slot looks permanently dead.
    time.sleep(0.6)

    started: dict[str, int] = {}
    for name, subdir, env_extra in wanted:
        port = int(ports[name])
        env = dict(os.environ)
        # Explicit, because an ambient PORT would otherwise win. See docstring.
        env["PORT"] = str(port)
        alias = _PORT_ENV_ALIASES.get(name)
        if alias:
            env[alias] = str(port)
        # Error injection off: robustness is graded from dispatch statuses, and a
        # random 500 injected by the harness would be scored as the agent's
        # failure to recover from a fault we manufactured. Upstream defaults it
        # to 0 too; set explicitly so an ambient value cannot leak in.
        env["ERROR_RATE"] = env_extra.pop("ERROR_RATE", "0")
        env.update(env_extra)
        log_path = _slot_file(slot, name, "log")
        try:
            with log_path.open("w") as handle:
                proc = subprocess.Popen(  # noqa: S603 - fixed interpreter + repo-local script
                    [sys.executable, f"mock_services/{subdir}/server.py"],
                    cwd=str(repo), env=env,
                    stdout=handle, stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
        except OSError as exc:
            logger.warning(f"past service_runner: cannot spawn {name}: {exc}")
            continue
        started[name] = port
        try:
            _pid_file(slot, name).write_text(str(proc.pid), encoding="utf-8")
        except OSError:
            pass

    pool = _pool()
    urls = {name: pool.service_url(port) for name, port in started.items()}
    pending = dict(urls)
    deadline = time.time() + max(1.0, ready_timeout)
    ready: dict[str, str] = {}
    while pending and time.time() < deadline:
        for name in list(pending):
            if probe(name, pending[name], timeout=2.0):
                ready[name] = pending.pop(name)
        if pending:
            time.sleep(0.4)

    if pending:
        # Partial readiness is still a failure for this episode: the grader
        # fetches audit from EVERY declared service, and a missing one is an
        # ERROR, so pretending it started only delays the same outcome.
        return ready, (
            f"these mock services did not answer within {ready_timeout:g}s: "
            f"{sorted(pending)}. Logs are under {logs}."
        )

    for name, url in ready.items():
        reset(name, url)
    return ready, f"{len(ready)} mock service(s) ready"


def slot_service_urls(ports: dict[str, int]) -> dict[str, str]:
    """``{service: base_url}`` for a slot's port map, without probing."""
    pool = _pool()
    return {name: pool.service_url(port) for name, port in ports.items()}
