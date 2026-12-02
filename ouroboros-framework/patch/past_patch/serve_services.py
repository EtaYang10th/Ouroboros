"""Inspect and clean up the PAST-Bench mock-service pool.

WHY THERE IS NO `start`
-----------------------
This is the one place this patch differs from ``appworld_patch/serve_envs.py``, and
the difference is forced rather than chosen. An AppWorld server can be started once
and reused for every task because ``POST /initialize`` resets its world. A PAST-Bench
mock service canNOT: its fixture PATH is a module-level constant read at import, and
``POST /reset`` re-reads that same path, so a running process is permanently bound to
one episode's fixture. Episodes within a family use different fixtures on purpose.

So services are started by the seed tool when an episode claims a slot, with that
episode's fixture, and stopped at task end. There is nothing for an operator to
pre-start. What an operator does need is to SEE the pool and to clean up after a
crashed run, which is what this script is.

Usage::

    python patch/past_patch/serve_services.py status
    python patch/past_patch/serve_services.py stop      # kill strays, drop leases
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import service_pool  # noqa: E402
import service_runner  # noqa: E402


def cmd_status() -> int:
    status = service_pool.pool_status()
    status["repo_dir"] = str(service_runner.repo_dir())
    status["repo_present"] = (service_runner.repo_dir() / "mock_services").is_dir()
    status["service_logs"] = str(service_runner.log_dir())
    # Which ports actually answer right now. Unlike the appworld pool this is
    # EXPECTED to be empty when idle, so it is reported as an observation rather
    # than as health.
    live: dict[str, list[int]] = {}
    for slot in service_pool.all_slots():
        for name, port in service_pool.slot_ports(slot).items():
            if service_runner.probe(name, service_pool.service_url(port), timeout=1.0):
                live.setdefault(str(slot), []).append(port)
    status["answering_now"] = live
    print(json.dumps(status, indent=1))
    return 0


def cmd_stop(keep_leases: bool) -> int:
    """Kill every slot's recorded services and (by default) drop the leases.

    Both halves matter after a crashed run: leaked uvicorns hold the ports the
    next run needs, and a leftover lease makes the pool look full for the 30
    minutes until it goes stale.
    """
    stopped = 0
    for slot in service_pool.all_slots():
        stopped += service_runner.stop_slot(slot)
    print(f"signalled {stopped} recorded service process(es)")
    if not keep_leases:
        removed = service_pool.clear_leases()
        print(f"cleared {removed} lease file(s)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="command", required=True)
    sub.add_parser("status", help="show slots, leases and which ports answer")
    p_stop = sub.add_parser("stop", help="kill stray services and drop leases")
    p_stop.add_argument("--keep-leases", action="store_true",
                        help="do not delete lease files")
    args = ap.parse_args()
    if args.command == "stop":
        return cmd_stop(args.keep_leases)
    return cmd_status()


if __name__ == "__main__":
    raise SystemExit(main())
