"""Start / stop / inspect the pool of AppWorld environment servers.

WHY AN OPERATOR SCRIPT RATHER THAN AUTOSTART
--------------------------------------------
AppWorld ships ``AppWorld.initializer(start_servers=True)``, which starts servers
and stops them on context exit. That shape does not fit here: the thing that
needs a server is a seed tool running in a per-call subprocess, so a
context-managed pool owned by the harness process would be torn down and rebuilt
constantly, and each rebuild costs the 4-5s app load.

So the pool is long-lived and OUTSIDE the run, like the Qdrant instance
``scripts/start_qdrant.sh`` manages. One start before a run, one stop after it,
and any number of runs in between.

APPWORLD_ROOT IS SET HERE, ONCE
-------------------------------
The servers resolve ``./data`` and ``./experiments`` relative to APPWORLD_ROOT,
so it must point at ``dataset/appworld`` or a server will silently serve no
tasks. Deriving it from this file's location (rather than trusting the operator's
cwd) is what makes ``python patch/appworld_patch/serve_envs.py start`` work from
anywhere.

Usage::

    python patch/appworld_patch/serve_envs.py start [--count 8]
    python patch/appworld_patch/serve_envs.py status
    python patch/appworld_patch/serve_envs.py stop
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_FRAMEWORK_ROOT = _HERE.parents[1]
# <repo>/ouroboros-framework -> <repo> (dataset/ lives at the repo root)
_REPO_ROOT = _FRAMEWORK_ROOT.parent

#: The APPWORLD_ROOT the whole patch agrees on. `data/` lives under it, and
#: `experiments/` is symlinked from here into results/appworld/.
APPWORLD_ROOT = _REPO_ROOT / "dataset" / "appworld"

_LOG_DIR = _FRAMEWORK_ROOT / "results" / "appworld" / "server_logs"
_PID_FILE = _FRAMEWORK_ROOT / "results" / "appworld" / "server_pids.json"

if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
import env_pool  # noqa: E402


def _appworld_bin() -> str:
    """The appworld CLI, preferring the one next to the running interpreter."""
    candidate = Path(sys.executable).parent / "appworld"
    if candidate.is_file():
        return str(candidate)
    found = shutil.which("appworld")
    if found:
        return found
    _NOT_INSTALLED = (
        "appworld CLI not found. Install it into this environment first: "
        "pip install -c <constraints> 'appworld @ "
        "git+https://github.com/StonyBrookNLP/appworld.git'"
    )
    raise SystemExit(_NOT_INSTALLED)


def _preflight_root() -> None:
    """Refuse to start servers that would serve an empty benchmark."""
    tasks = APPWORLD_ROOT / "data" / "tasks"
    if not tasks.is_dir():
        raise SystemExit(
            f"AppWorld data not found at {tasks}. Download it first: "
            f"cd {APPWORLD_ROOT} && APPWORLD_ROOT={APPWORLD_ROOT} "
            f"appworld download data"
        )


def _record_pids(pids: dict[int, int]) -> None:
    _PID_FILE.parent.mkdir(parents=True, exist_ok=True)
    _PID_FILE.write_text(
        json.dumps({str(k): v for k, v in pids.items()}, indent=1), encoding="utf-8"
    )


def _read_pids() -> dict[int, int]:
    try:
        raw = json.loads(_PID_FILE.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    out: dict[int, int] = {}
    for port, pid in (raw or {}).items():
        try:
            out[int(port)] = int(pid)
        except (TypeError, ValueError):
            continue
    return out
def cmd_start(count: int, wait: float) -> int:
    """Start one server per pool port, then wait until they answer."""
    _preflight_root()
    ports = list(env_pool.pool_ports())[: max(1, count)]
    _LOG_DIR.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["APPWORLD_ROOT"] = str(APPWORLD_ROOT)
    binary = _appworld_bin()

    already = set(env_pool.reachable_ports(timeout=2.0))
    pids = _read_pids()
    for port in ports:
        if port in already:
            print(f"port {port}: already serving, left alone")
            continue
        log = _LOG_DIR / f"env_{port}.log"
        with log.open("a") as handle:
            proc = subprocess.Popen(  # noqa: S603 - fixed binary, int port
                [binary, "serve", "environment", "--port", str(port)],
                cwd=str(APPWORLD_ROOT), env=env,
                stdout=handle, stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        pids[port] = proc.pid
        print(f"port {port}: started pid {proc.pid} (log: {log})")
    _record_pids(pids)

    deadline = time.time() + wait
    pending = [p for p in ports]
    while pending and time.time() < deadline:
        time.sleep(2.0)
        alive = set(env_pool.reachable_ports(timeout=3.0))
        pending = [p for p in pending if p not in alive]
    if pending:
        print(f"NOT READY after {wait:g}s: {pending}. Check logs in {_LOG_DIR}.")
        return 1
    print(f"all {len(ports)} servers ready: {ports}")
    return 0


def cmd_stop(clear_leases: bool) -> int:
    """Stop every recorded server, then optionally drop stale leases."""
    pids = _read_pids()
    for port, pid in sorted(pids.items()):
        try:
            os.killpg(os.getpgid(pid), signal.SIGTERM)
            print(f"port {port}: SIGTERM to pid {pid}")
        except (ProcessLookupError, PermissionError, OSError) as exc:
            print(f"port {port}: pid {pid} not stopped ({type(exc).__name__})")
    if pids:
        time.sleep(3.0)
    still = env_pool.reachable_ports(timeout=2.0)
    if still:
        print(f"still answering (not started by us?): {still}")
    try:
        _PID_FILE.unlink()
    except OSError:
        pass
    if clear_leases:
        removed = 0
        for path in sorted(env_pool.slot_dir().glob("slot_*.json")):
            try:
                path.unlink()
                removed += 1
            except OSError:
                continue
        print(f"cleared {removed} lease file(s)")
    return 0


def cmd_status() -> int:
    print(json.dumps(env_pool.pool_status(timeout=3.0), indent=1))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="command", required=True)

    p_start = sub.add_parser("start", help="start the server pool")
    p_start.add_argument("--count", type=int, default=len(env_pool.DEFAULT_PORTS),
                         help="how many pool ports to serve (default: all)")
    p_start.add_argument("--wait", type=float, default=180.0,
                         help="seconds to wait for readiness")

    p_stop = sub.add_parser("stop", help="stop the server pool")
    p_stop.add_argument("--keep-leases", action="store_true",
                        help="do not delete lease files")

    sub.add_parser("status", help="show pool reachability and leases")

    args = ap.parse_args()
    if args.command == "start":
        return cmd_start(args.count, args.wait)
    if args.command == "stop":
        return cmd_stop(not args.keep_leases)
    return cmd_status()


if __name__ == "__main__":
    raise SystemExit(main())
