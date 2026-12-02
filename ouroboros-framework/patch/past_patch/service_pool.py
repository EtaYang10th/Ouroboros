"""One GROUP of mock-service ports per concurrent task, leased from a pool.

WHY A POOL, AND WHY A GROUP RATHER THAN A PORT
----------------------------------------------
A PAST-Bench episode needs 1-3 mock services at once (a notes task needs
``notes``; a helpdesk task needs ``helpdesk`` + ``kb``), and each service is a
separate uvicorn process holding its fixture state in MODULE-LEVEL globals. Two
episodes cannot share one process: the second would see the first's ``_shared``
and ``_updates`` lists and the grader reads exactly those.

So the unit handed out is a SLOT — a whole block of ports, one per service name
— not an individual port. A slot is the smallest thing an episode can own
without any state crossing between episodes.

WHY THE LEASE IS A FILE
-----------------------
A seed tool's ``run()`` executes in a fresh subprocess per call
(``ouroboros.runtime.synth_tool_runner``), so nothing assigned to a variable
survives to the agent's next tool call. The lease is therefore a FILE: written
by whichever subprocess claims the slot, read by every later subprocess of the
same task, and by the verifier at scoring time. Same arrangement as
``appworld_patch/env_pool.py``, and for the same reason.

WHY LEASES LIVE ON LOCAL DISK
-----------------------------
``flock`` on this deployment's network mount returns ENOSYS (measured: it raises
``OSError 38`` under ``/mnt/...`` and succeeds under ``/tmp``), the same
constraint that already forces ``ouroboros.core.rootless`` to default its
sandbox cache to ``/tmp/sea/cache``. A lock that cannot be taken is worse than
no lock: two subprocesses would both believe they claimed the last slot and two
episodes would share one fixture. So :class:`PoolLockUnavailable` is raised
rather than swallowed, and the lease directory defaults to local disk.

Nothing durable is lost. A lease is meaningful only while the service processes
it points at are running, and those are local to the box too.

WHY A LEASE IS RECLAIMABLE
--------------------------
A crashed task would otherwise burn a slot for the rest of the run, and with 4
slots and 211 episodes that ends as a deadlock. A lease carries an mtime and is
reclaimable once its recorded holder process is gone AND it has not been
refreshed for :data:`_LEASE_STALE_S`. Requiring BOTH is what keeps a live task
that is merely slow (waiting on an LLM turn) from losing its services.

Reclaiming is safe here for a specific reason: this patch RESTARTS a slot's
services per episode (see ``service_runner``), because the fixture path is read
at process import and cannot be changed by ``POST /reset``. So a slot that still
holds a dead episode's fixture is not damaged by being handed on — the next
claimant replaces the processes outright.

WHAT IS DELIBERATELY NOT HERE
-----------------------------
No knowledge of episodes, prompts, fixtures or scoring, and no process spawning:
this module hands out a port block and takes it back. ``service_runner`` decides
what to start on those ports, and the verifier decides what a result means.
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
#: is gone, may be taken by another episode. Sized well above a slow episode's
#: gap between tool calls (an LLM turn plus an API round trip).
_LEASE_STALE_S = 1800.0

#: Every service name that appears in any episode's ``task.yaml`` (measured over
#: all 211 episodes: notes 99, kb 80, helpdesk 76, config 8, plonk 8, x_mock 8).
#: The ORDER is load-bearing: a service's port is ``base + slot*stride + index``,
#: so reordering this tuple silently moves every port and orphans running
#: processes. Append only.
SERVICE_NAMES: tuple[str, ...] = (
    "notes", "kb", "helpdesk", "config", "plonk", "x_mock",
)

#: First port of slot 0. Chosen above the framework's other pools (appworld
#: 8910-8917, dashboards 8901-8905/9001-9002) and clear of upstream's own
#: defaults (3100-3300, 9100-9210) so a stray upstream-default process can never
#: be mistaken for a pooled one.
DEFAULT_PORT_BASE = 19300

#: Ports per slot. One per service name plus headroom, so adding a 7th service
#: does not renumber existing slots.
PORT_STRIDE = 10

#: How many concurrent episodes the pool serves. 4 slots x 6 services = 24
#: uvicorn processes, each ~60MB resident.
DEFAULT_SLOTS = 4

DEFAULT_HOST = "127.0.0.1"

#: Env overrides, so an operator can repoint a run without editing the patch
#: (and so the tests can use throwaway ports and a throwaway lease dir).
SLOTS_ENV = "OURO_PAST_SLOTS"
PORT_BASE_ENV = "OURO_PAST_PORT_BASE"
HOST_ENV = "OURO_PAST_HOST"
SLOT_DIR_ENV = "OURO_PAST_SLOT_DIR"

#: Local disk, because flock is unimplemented on the network mount (see the
#: module docstring). Overridable via OURO_PAST_SLOT_DIR, but an override
#: pointing at a no-flock filesystem re-introduces the race it avoids.
_DEFAULT_SLOT_DIR = Path("/tmp/sea/past_slots")


def _int_env(name: str, default: int) -> int:
    """A positive int from the environment, or the default. Never raises."""
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        logger.warning(f"past service_pool: ignoring invalid {name}={raw!r}")
        return default
    return value if value > 0 else default


def slot_count() -> int:
    return _int_env(SLOTS_ENV, DEFAULT_SLOTS)


def port_base() -> int:
    return _int_env(PORT_BASE_ENV, DEFAULT_PORT_BASE)


def pool_host() -> str:
    return os.environ.get(HOST_ENV, "").strip() or DEFAULT_HOST


def slot_dir() -> Path:
    """Where leases live. One small JSON file per slot."""
    raw = os.environ.get(SLOT_DIR_ENV, "").strip()
    return Path(raw) if raw else _DEFAULT_SLOT_DIR


def slot_ports(slot: int) -> dict[str, int]:
    """This slot's ``{service_name: port}`` map.

    Derived arithmetically rather than stored, so the tool, the runner and the
    verifier all compute the same answer from the slot number alone — there is
    no table that could disagree with a running process.
    """
    base = port_base() + int(slot) * PORT_STRIDE
    return {name: base + idx for idx, name in enumerate(SERVICE_NAMES)}


def service_url(port: int) -> str:
    return f"http://{pool_host()}:{int(port)}"


def all_slots() -> tuple[int, ...]:
    return tuple(range(slot_count()))


def _lease_path(slot: int) -> Path:
    return slot_dir() / f"slot_{int(slot)}.json"


def _pool_lock_path() -> Path:
    """The single lock serializing every claim/release across processes."""
    return slot_dir() / ".pool.lock"


@contextlib.contextmanager
def _file_lock(path: Path):
    """Cross-process exclusive lock over the whole pool.

    Self-contained rather than delegating to ``ouroboros.core.rootless.file_lock``
    (which is the same six lines): this module is loaded standalone BY PATH from
    the seed tool, where the core package is not necessarily importable, and one
    implementation that always works beats a fallback nobody exercises.

    An ENOSYS from flock is escalated, not swallowed. Proceeding unlocked lets
    two subprocesses claim the same slot and silently corrupt two episodes'
    fixtures, which is far worse than a loud failure naming the fix.
    """
    p = Path(path)
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise PoolLockUnavailable(
            f"cannot create lease directory {p.parent}: {exc}"
        ) from exc
    try:
        with p.open("a+") as handle:
            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            except OSError as exc:
                raise PoolLockUnavailable(
                    f"file locking is not available on {p.parent} "
                    f"({exc.strerror}). Point {SLOT_DIR_ENV} at a local "
                    f"filesystem (default: {_DEFAULT_SLOT_DIR})."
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


def _read_lease(slot: int) -> Optional[dict[str, Any]]:
    """One slot's lease record, or None when the slot is free."""
    path = _lease_path(slot)
    try:
        raw = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return None
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        # A half-written lease is not a claim. Treating it as free is safe: the
        # next claimant restarts the slot's services anyway.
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
    been refreshed recently. See the module docstring on why requiring both
    matters for a live-but-thinking episode.
    """
    if _pid_alive(int(lease.get("pid", 0) or 0)):
        return False
    return (now - float(lease.get("_mtime", 0.0))) > _LEASE_STALE_S


def _write_lease(slot: int, item_id: str, run_id: str) -> dict[str, Any]:
    """Claim a slot for one episode. Caller must hold the pool lock."""
    ports = slot_ports(slot)
    record = {
        "slot": int(slot),
        "ports": ports,
        "urls": {name: service_url(port) for name, port in ports.items()},
        "item_id": str(item_id),
        "run_id": str(run_id or ""),
        "pid": os.getpid(),
        "claimed_at": time.time(),
    }
    path = _lease_path(slot)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Atomic publish: a reader must never see a partially written lease.
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(record, indent=1), encoding="utf-8")
    tmp.replace(path)
    return record


def find_lease(item_id: str, run_id: str = "") -> Optional[dict[str, Any]]:
    """The slot this episode already holds, or None.

    Read WITHOUT the pool lock on purpose: it is the hot path (every tool call
    after the first is a plain lookup), and a stale read can only send the
    caller on to :func:`acquire`, which does take the lock.
    """
    item_id = str(item_id or "").strip()
    if not item_id:
        return None
    run_id = str(run_id or "")
    for slot in all_slots():
        lease = _read_lease(slot)
        if lease is None:
            continue
        if lease.get("item_id") == item_id and str(lease.get("run_id", "")) == run_id:
            return lease
    return None


def acquire(item_id: str, run_id: str = "") -> Optional[dict[str, Any]]:
    """This episode's slot, claiming a free one if it does not hold one yet.

    Returns None when every slot is held by a live episode. That is a
    legitimate outcome, not an error: the caller should report it as "no
    services available" rather than proceeding against another episode's
    fixture, which would corrupt two episodes at once.

    The whole scan-and-claim runs under ONE lock, so two subprocesses racing
    for the last slot cannot both win.
    """
    item_id = str(item_id or "").strip()
    if not item_id:
        return None
    run_id = str(run_id or "")
    with _file_lock(_pool_lock_path()):
        now = time.time()
        free: list[int] = []
        stale: list[int] = []
        for slot in all_slots():
            lease = _read_lease(slot)
            if lease is None:
                free.append(slot)
                continue
            if (
                lease.get("item_id") == item_id
                and str(lease.get("run_id", "")) == run_id
            ):
                # Already ours; refresh the mtime so a slow episode is not
                # judged stale.
                return _write_lease(slot, item_id, run_id)
            if _is_reclaimable(lease, now):
                stale.append(slot)
        # Prefer a genuinely free slot; reclaim only when there is no other way.
        for slot in free:
            return _write_lease(slot, item_id, run_id)
        for slot in stale:
            logger.warning(
                f"past service_pool: reclaiming slot {slot} from a dead holder "
                f"for {item_id}. The slot's services are restarted per episode, "
                f"so no fixture state carries over."
            )
            return _write_lease(slot, item_id, run_id)
    return None


def release(item_id: str, run_id: str = "") -> bool:
    """Give this episode's slot back. True when a lease was actually removed.

    Idempotent: releasing twice, or releasing something never acquired, is a
    no-op. The seed tool's task-end hook calls this in a ``finally``, so it must
    never raise — an exception there would take down the teardown of everything
    else the task held.
    """
    item_id = str(item_id or "").strip()
    if not item_id:
        return False
    run_id = str(run_id or "")
    try:
        with _file_lock(_pool_lock_path()):
            for slot in all_slots():
                lease = _read_lease(slot)
                if lease is None:
                    continue
                if (
                    lease.get("item_id") == item_id
                    and str(lease.get("run_id", "")) == run_id
                ):
                    try:
                        _lease_path(slot).unlink()
                    except OSError:
                        return False
                    return True
    except PoolLockUnavailable as exc:
        # Called from a task-end `finally`; raising here would turn one slot
        # that cannot be handed back into a failed teardown for the whole task.
        logger.warning(f"past service_pool: cannot release {item_id} ({exc})")
        return False
    return False


def clear_leases(run_id: str = "") -> int:
    """Drop lease files, returning how many were removed.

    With no ``run_id`` every lease goes; with one, only that run's. Called at
    run start (a previous run's leases would otherwise occupy the pool until
    they went stale) and by ``serve_services.py stop``.
    """
    run_id = str(run_id or "")
    removed = 0
    try:
        with _file_lock(_pool_lock_path()):
            for slot in all_slots():
                lease = _read_lease(slot)
                if lease is None:
                    continue
                if run_id and str(lease.get("run_id", "")) != run_id:
                    continue
                try:
                    _lease_path(slot).unlink()
                    removed += 1
                except OSError:
                    continue
    except PoolLockUnavailable as exc:
        logger.warning(f"past service_pool: cannot clear leases ({exc})")
    return removed


def pool_status() -> dict[str, Any]:
    """Human-readable pool state, for preflight and the serve CLI.

    Reports LEASES ONLY and never probes a port. Reachability is not a pool
    property here: this patch starts a slot's services when the episode claims
    it and stops them at task end, so "nothing is listening" is the normal
    resting state of an idle pool and probing would report a healthy pool as
    broken.
    """
    leases: dict[int, dict[str, Any]] = {}
    for slot in all_slots():
        lease = _read_lease(slot)
        if lease is not None:
            leases[slot] = {
                "item_id": lease.get("item_id"),
                "run_id": lease.get("run_id"),
                "pid": lease.get("pid"),
                "held_for_s": round(time.time() - float(lease.get("_mtime", 0.0)), 1),
            }
    return {
        "slots": list(all_slots()),
        "port_base": port_base(),
        "services": list(SERVICE_NAMES),
        "leases": leases,
        "free": len([s for s in all_slots() if s not in leases]),
        "slot_dir": str(slot_dir()),
    }
