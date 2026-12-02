"""One AppWorld environment server per concurrent task, leased from a pool.

WHY A POOL EXISTS AT ALL
------------------------
AppWorld's own parallelization guide states the constraint plainly: "the process
operating as a server can hold one world state at a time", because each task
mocks the current time process-wide via freezegun. So N concurrent tasks need N
server processes, and something has to decide which task gets which one.

That something cannot be an in-process registry. A seed tool's ``run()`` executes
in a fresh subprocess spawned per call (``ouroboros.runtime.synth_tool_runner``),
so nothing a tool assigns to a variable survives to the next call. The lease is
therefore a FILE: written by whichever subprocess claims the slot, read by every
later subprocess of the same task, and by the verifier at scoring time.

WHY THE LEASE IS RECLAIMABLE, NOT OWNED
---------------------------------------
A crashed task would otherwise burn a slot for the rest of the run, and with 8
slots and a few hundred tasks that ends as a deadlock. Two things prevent it:

- ``POST /initialize`` resets the server's world unconditionally, so a slot that
  still holds a dead task's world is not damaged by being handed to a new task.
  Reclaiming is safe by construction, not by cleanup discipline.
- A lease carries an mtime and is reclaimable once it is older than
  :data:`_LEASE_STALE_S` with no live holder, so the pool self-heals.

WHY LEASES LIVE ON LOCAL DISK, NOT UNDER results/
-------------------------------------------------
``flock`` on this deployment's network mount returns ENOSYS (measured: it raises
``OSError 38`` under ``/mnt/...`` and succeeds under ``/tmp``), which is the same
constraint that already forces ``ouroboros.core.rootless`` to default its sandbox
cache to ``/tmp/sea/cache``. A lock that cannot be taken is worse than no lock:
two subprocesses would both believe they claimed the last slot. So the lease
directory defaults to local disk.

That is not a loss of durability that matters here. A lease is meaningful only
while the server pool it points at is running, and the pool is local to the box
too — both are run-scoped state, not artifacts.

WHAT IS DELIBERATELY NOT HERE
-----------------------------
No knowledge of tasks, prompts or scoring: this module hands out a base URL and
takes it back. The tool decides what to execute against it, and the verifier
decides what a result means.
"""

from __future__ import annotations

import contextlib
import fcntl
import json
import logging
import os
import time
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)


class PoolLockUnavailable(RuntimeError):
    """The pool cannot be locked, so slots cannot be handed out safely."""


#: A lease whose file has not been touched for this long, and whose recorded pid
#: is gone, may be taken by another task. Sized well above a slow task's gap
#: between tool calls (an LLM turn plus an API round trip) so a live-but-thinking
#: task is never robbed of its world mid-episode.
_LEASE_STALE_S = 3600.0

#: Default pool, matching config.yaml's `appworld.server_ports`. Kept here too so
#: the tool degrades to a sane probe when the patch config cannot be read.
DEFAULT_PORTS: tuple[int, ...] = (8910, 8911, 8912, 8913, 8914, 8915, 8916, 8917)

DEFAULT_HOST = "127.0.0.1"

#: Env var overrides, so an operator can point a run at a different pool without
#: editing the patch (and so the tests can use throwaway ports).
PORTS_ENV = "OURO_APPWORLD_PORTS"
HOST_ENV = "OURO_APPWORLD_HOST"
SLOT_DIR_ENV = "OURO_APPWORLD_SLOT_DIR"

_FRAMEWORK_ROOT = Path(__file__).resolve().parents[2]

#: Local disk, because flock is unimplemented on the network mount (see the
#: module docstring). Overridable via OURO_APPWORLD_SLOT_DIR, but an override
#: pointing at a no-flock filesystem re-introduces the race it avoids.
_DEFAULT_SLOT_DIR = Path("/tmp/sea/appworld_slots")


@contextlib.contextmanager
def _file_lock(path: Path):
    """Cross-process exclusive lock over the whole pool.

    Self-contained rather than delegating to ``ouroboros.core.rootless.file_lock``
    (which is the same six lines): this module is loaded standalone BY PATH from
    the seed tool, where the core package is not necessarily importable, and one
    implementation that always works beats a fallback that is only exercised in
    the case nobody tests.

    An ENOSYS from flock is escalated, not swallowed. The alternative — proceeding
    unlocked — lets two subprocesses claim the same slot and silently corrupt two
    tasks' worlds, which is far worse than a loud failure naming the fix.
    """
    p = Path(path)
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise PoolLockUnavailable(f"cannot create lease directory {p.parent}: {exc}") from exc
    try:
        with p.open("a+") as handle:
            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            except OSError as exc:
                raise PoolLockUnavailable(
                    f"file locking is not available on {p.parent} ({exc.strerror}). "
                    f"Point {SLOT_DIR_ENV} at a local filesystem "
                    f"(default: {_DEFAULT_SLOT_DIR})."
                ) from exc
            try:
                yield
            finally:
                with contextlib.suppress(OSError):
                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    except PoolLockUnavailable:
        raise
    except OSError as exc:
        raise PoolLockUnavailable(f"cannot open lease lock {p}: {exc}") from exc


def pool_ports() -> tuple[int, ...]:
    """The ports this deployment's pool listens on."""
    raw = os.environ.get(PORTS_ENV, "").strip()
    if not raw:
        return DEFAULT_PORTS
    ports: list[int] = []
    for chunk in raw.replace(",", " ").split():
        try:
            ports.append(int(chunk))
        except ValueError:
            continue
    return tuple(ports) or DEFAULT_PORTS


def pool_host() -> str:
    return os.environ.get(HOST_ENV, "").strip() or DEFAULT_HOST


def server_url(port: int) -> str:
    return f"http://{pool_host()}:{int(port)}"


def slot_dir() -> Path:
    """Where leases live. One small JSON file per port."""
    raw = os.environ.get(SLOT_DIR_ENV, "").strip()
    return Path(raw) if raw else _DEFAULT_SLOT_DIR


def _lease_path(port: int) -> Path:
    return slot_dir() / f"slot_{int(port)}.json"


def _pool_lock_path() -> Path:
    """The single lock serializing every claim/release across processes."""
    return slot_dir() / ".pool.lock"


def _pid_alive(pid: int) -> bool:
    """Whether a recorded holder process still exists."""
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        # Exists but is not ours; still a live holder.
        return True
    except OSError:
        return False
    return True


def _read_lease(port: int) -> Optional[dict[str, Any]]:
    """One slot's lease record, or None when the slot is free."""
    path = _lease_path(port)
    try:
        raw = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return None
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        # A half-written lease is not a claim. Treating it as free is safe:
        # /initialize resets the world anyway.
        return None
    if not isinstance(data, dict) or not str(data.get("item_id", "")).strip():
        return None
    try:
        data["_mtime"] = path.stat().st_mtime
    except OSError:
        data["_mtime"] = 0.0
    return data


def _is_reclaimable(lease: dict[str, Any], now: float) -> bool:
    """Whether a held slot may be taken from its recorded holder.

    Both conditions must hold: the holder process is gone AND the lease has not
    been refreshed recently. Requiring both is what keeps a live task that is
    merely slow (waiting on an LLM turn) from losing its world.
    """
    if _pid_alive(int(lease.get("pid", 0) or 0)):
        return False
    return (now - float(lease.get("_mtime", 0.0))) > _LEASE_STALE_S


def _write_lease(port: int, item_id: str, run_id: str) -> dict[str, Any]:
    """Claim a slot for one item. Caller must hold the pool lock."""
    record = {
        "port": int(port),
        "url": server_url(port),
        "item_id": str(item_id),
        "run_id": str(run_id or ""),
        "pid": os.getpid(),
        "claimed_at": time.time(),
    }
    path = _lease_path(port)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Atomic publish: a reader must never see a partially written lease.
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(record, indent=1), encoding="utf-8")
    tmp.replace(path)
    return record


def find_lease(item_id: str, run_id: str = "") -> Optional[dict[str, Any]]:
    """The slot this item already holds, or None.

    Read WITHOUT the pool lock on purpose: it is the hot path (every tool call
    after the first is a plain lookup), and a stale read can only cause the
    caller to fall through to :func:`acquire`, which does take the lock.
    """
    item_id = str(item_id or "").strip()
    if not item_id:
        return None
    run_id = str(run_id or "")
    for port in pool_ports():
        lease = _read_lease(port)
        if lease is None:
            continue
        if lease.get("item_id") == item_id and str(lease.get("run_id", "")) == run_id:
            return lease
    return None


def acquire(item_id: str, run_id: str = "") -> Optional[dict[str, Any]]:
    """This item's slot, claiming a free one if it does not hold one yet.

    Returns None when every slot is held by a live task. That is a legitimate
    outcome, not an error: the caller should report it as "no environment
    available" rather than proceeding against someone else's world, which would
    corrupt two tasks at once.

    The whole scan-and-claim runs under ONE lock, so two subprocesses racing for
    the last slot cannot both win.
    """
    item_id = str(item_id or "").strip()
    if not item_id:
        return None
    run_id = str(run_id or "")
    ports = pool_ports()
    with _file_lock(_pool_lock_path()):
        now = time.time()
        free: list[int] = []
        stale: list[int] = []
        for port in ports:
            lease = _read_lease(port)
            if lease is None:
                free.append(port)
                continue
            if lease.get("item_id") == item_id and str(lease.get("run_id", "")) == run_id:
                # Already ours; refresh the mtime so a slow task is not judged stale.
                return _write_lease(port, item_id, run_id)
            if _is_reclaimable(lease, now):
                stale.append(port)
        # Prefer a genuinely free slot; reclaim only when there is no other way.
        for port in free:
            return _write_lease(port, item_id, run_id)
        for port in stale:
            logger.warning(
                f"appworld env_pool: reclaiming slot {port} from a dead holder "
                f"for {item_id}. /initialize resets the world, so the slot is "
                f"usable as-is."
            )
            return _write_lease(port, item_id, run_id)
    return None


def release(item_id: str, run_id: str = "") -> bool:
    """Give this item's slot back. True when a lease was actually removed.

    Idempotent: releasing twice, or releasing something never acquired, is a
    no-op. The seed tool's task-end hook calls this in a ``finally``, so it must
    never raise: an exception there would take down the teardown of everything
    else the task held.
    """
    item_id = str(item_id or "").strip()
    if not item_id:
        return False
    run_id = str(run_id or "")
    try:
        with _file_lock(_pool_lock_path()):
            for port in pool_ports():
                lease = _read_lease(port)
                if lease is None:
                    continue
                if (
                    lease.get("item_id") == item_id
                    and str(lease.get("run_id", "")) == run_id
                ):
                    try:
                        _lease_path(port).unlink()
                    except OSError:
                        return False
                    return True
    except PoolLockUnavailable as exc:
        # Called from a task-end `finally`; raising here would turn one slot that
        # cannot be handed back into a failed teardown for the whole task.
        logger.warning(f"appworld env_pool: cannot release {item_id} ({exc})")
        return False
    return False


def clear_leases(run_id: str = "") -> int:
    """Drop lease files, returning how many were removed.

    With no ``run_id`` every lease goes; with one, only that run's. Called at run
    start (a previous run's leases would otherwise occupy the pool until they went
    stale) and by ``serve_envs.py stop``.

    Safe by construction rather than by care: ``POST /initialize`` resets whatever
    world a server holds, so a slot freed here is usable as-is by the next task.
    """
    run_id = str(run_id or "")
    removed = 0
    try:
        with _file_lock(_pool_lock_path()):
            for port in pool_ports():
                lease = _read_lease(port)
                if lease is None:
                    continue
                if run_id and str(lease.get("run_id", "")) != run_id:
                    continue
                try:
                    _lease_path(port).unlink()
                    removed += 1
                except OSError:
                    continue
    except PoolLockUnavailable as exc:
        logger.warning(f"appworld env_pool: cannot clear leases ({exc})")
    return removed


def reachable_ports(timeout: float = 5.0) -> list[int]:
    """Which pool ports answer their index route right now.

    A plain TCP connect would be too generous: uvicorn accepts connections
    before the app finishes loading the 9 apps (measured 4-5s on a cold start),
    and a tool that executed against a half-loaded server would get a confusing
    500 instead of "not ready yet".
    """
    import socket
    import urllib.error
    import urllib.request

    alive: list[int] = []
    for port in pool_ports():
        try:
            with urllib.request.urlopen(  # noqa: S310 - fixed localhost scheme
                f"{server_url(port)}/", timeout=timeout
            ) as resp:
                if resp.status == 200:
                    alive.append(port)
        except (urllib.error.URLError, socket.timeout, OSError, ValueError):
            continue
    return alive


def pool_status(timeout: float = 5.0) -> dict[str, Any]:
    """Human-readable pool state, for preflight and the serve CLI."""
    alive = reachable_ports(timeout=timeout)
    leases = {}
    for port in pool_ports():
        lease = _read_lease(port)
        if lease is not None:
            leases[port] = {
                "item_id": lease.get("item_id"),
                "run_id": lease.get("run_id"),
                "pid": lease.get("pid"),
                "held_for_s": round(time.time() - float(lease.get("_mtime", 0.0)), 1),
            }
    return {
        "ports": list(pool_ports()),
        "reachable": alive,
        "unreachable": [p for p in pool_ports() if p not in alive],
        "leases": leases,
        "free": len([p for p in alive if p not in leases]),
        "slot_dir": str(slot_dir()),
    }
