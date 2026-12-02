"""Snapshot and restore the ``past`` dataset's asset pool, for branch forking.

WHY THIS EXISTS
---------------
A family's ``history_plan`` has three branch modes, and one of them cannot be
expressed by ordering alone::

    fresh        start from an empty pool
    continue     carry the pool forward
    from_anchor  start from the pool as it was after a NAMED episode

SM06 is the canonical case: ``update_or_stabilize_exception_expiry`` saves the
anchor ``sm06_post_update``, and the three eval episodes each start FROM that
anchor. The point is that they are siblings, not a sequence — ``eval_near_a`` must
not see what ``eval_near_b`` wrote, because both are asking the same question of
the same learned state. Running them sequentially would make the second's result
depend on the first's memory writes.

So the driver needs "save the pool under a name" and "put the pool back to that
name", which is what this module provides.

ONLY AT A PROCESS BOUNDARY. THIS IS NOT A STYLE PREFERENCE.
-----------------------------------------------------------
Restoring while a run holds the pool open silently does not work, for three
independent reasons, each verified in the code that causes it:

- ``MemoryVault._snapshot_cache`` is keyed on a ``generation`` counter bumped only
  by the vault's OWN writes. An out-of-band Qdrant replacement does not bump it,
  so the vault keeps serving pre-restore rows from cache.
- ``ToolRegistry`` / ``SkillPacker`` keep an in-memory copy between refreshes
  (one per task), so a restore under a live process is only partly seen until
  then, and the tombstones a restore removes stay in that process's memory.

The driver therefore runs each branch as a separate ``run_eval`` invocation and
calls this module BETWEEN invocations. :func:`restore_anchor` refuses to run when
it can see a live holder, rather than appearing to succeed.

WHAT IS CAPTURED
----------------
Both halves of a dataset's state, because either alone is incoherent:

- FILES under ``.sea/past/``: ``tools/registry.json``, ``tools/code/*.py``,
  ``skills/<name>/{meta.json,instructions.md,tools.json}``,
  ``skills/tombstones.json``, ``events.jsonl``, ``sweep_state.json``,
  ``seed_registered*.json``.
- VECTORS: the ``sea_memories_past`` Qdrant collection, via the native snapshot
  REST API. Verified that ``sea_tools`` / ``sea_experiences`` are declared in
  config but NEVER created — ``ensure_collection`` is only ever called by
  ``MemoryVault`` — so one collection is the whole vector side.

An alias is resolved before use: a collection such as ``sea_memories_<ds>`` may be an alias for
``sea_memories_<ds>_rebuild``, and a snapshot uploaded under
an alias name lands in the wrong place or fails outright.

WHY NOT asset_backups/backup.sh
-------------------------------
That script is whole-tree: its ``ASSET_SOURCES`` copies all of ``.sea/`` and its
restore uses ``rsync --delete``, so restoring a ``past`` anchor would delete every
OTHER dataset's assets created since. This module is rooted at the dataset
directory so ``--delete`` cannot reach a sibling. The Qdrant REST calls are the
same ones that script already proved out.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)

def _anchor_root() -> Path:
    """Root dir that holds every dataset's anchors.

    Anchors are REBUILDABLE within a single branch-forking driver session:
    :func:`save_anchor` writes them and :func:`restore_anchor` reads them back
    between the ``run_eval`` invocations of one family. They never need to
    outlive that session. So they default to node-local ``/tmp``, which survives
    across the invocations of one session and is wiped between sessions — exactly
    the anchor lifetime — and, unlike a dir under ``.sea/``, does not consume the
    project's small data-root quota (see the 2026-11-19 disk incident). ``/tmp``
    is also immune to the two things the old ``.sea/_past_anchors`` location was
    chosen to dodge: it is not swept by the next pool snapshot nor by ``--reset``.

    ``OURO_PAST_ANCHOR_DIR`` overrides the root with an absolute path, for a
    deployment that must keep anchors somewhere specific.
    """
    raw = os.environ.get("OURO_PAST_ANCHOR_DIR", "").strip()
    if raw:
        return Path(raw).expanduser()
    return Path("/tmp") / "ouroboros_past_anchors"

#: The one collection this dataset has (see the module docstring).
_MEMORY_BASE = "sea_memories"

_HTTP_LONG_S = 900.0
_HTTP_UPLOAD_S = 3600.0


class SnapshotError(RuntimeError):
    """An anchor could not be saved or restored. Never partially reported."""


def _qdrant_url() -> str:
    from ouroboros.core.config import get_settings

    raw = os.environ.get("QDRANT_URL", "").strip()
    if raw:
        return raw.rstrip("/")
    store = get_settings().vector_store
    return f"http://{store.host}:{store.port}"


def collection_name(dataset: str = "past") -> str:
    from ouroboros.core.config import get_qdrant_collection

    return get_qdrant_collection(_MEMORY_BASE, dataset)


def resolve_collection(dataset: str = "past") -> tuple[str, Optional[str]]:
    """``(logical_name, real_name_or_None)``, following an alias if one exists.

    Ported from ``scripts/clear_asset_marks.resolve_collection``: payload and
    snapshot operations must name the REAL collection, not an alias. None means
    the collection does not exist yet, which is the normal state before a
    dataset's first run and is not an error.
    """
    name = collection_name(dataset)
    try:
        from qdrant_client import QdrantClient

        from ouroboros.core.config import get_settings

        store = get_settings().vector_store
        client = QdrantClient(host=store.host, port=store.port)
        real = {c.name for c in client.get_collections().collections}
        if name in real:
            return name, name
        for alias in client.get_aliases().aliases:
            if alias.alias_name == name:
                return name, alias.collection_name
    except Exception as exc:  # noqa: BLE001
        raise SnapshotError(f"cannot reach Qdrant to resolve {name}: {exc}") from exc
    return name, None


def sea_dir(dataset: str = "past") -> Path:
    from ouroboros.core.config import get_sea_dir

    return get_sea_dir(dataset)


def anchor_dir(name: str, dataset: str = "past") -> Path:
    return _anchor_root() / dataset / str(name)


def _live_holders(dataset: str = "past") -> list[int]:
    """Pids of live ``run_eval.py`` processes working on this dataset.

    A best-effort guard, not a lock: it exists because a silent
    restore-under-a-live-run is the single most damaging way to use this module
    (see the module docstring — the corruption is invisible and the numbers still
    look plausible). A false negative degrades to no guard; a true positive saves
    a run.

    Read from ``/proc/<pid>/cmdline`` ARGV rather than by grepping ``pgrep -af``
    output, because a substring match on a command LINE also matches things that
    merely mention the command: the driver's own shell, an editor, and — the case
    that actually bit — the very shell that is about to invoke this restore, since
    its one-liner contains both ``run_eval.py`` and ``--dataset past``. That false
    positive makes the guard refuse every legitimate restore, which is worse than
    no guard: the operator's next move is ``--force``, and then the guard is gone
    when it is really needed.

    So a holder must be a PYTHON process whose argv contains ``run_eval.py`` as an
    argument in its own right, not a shell whose argv happens to contain that text.
    """
    pids: list[int] = []
    self_pid = os.getpid()
    try:
        entries = [p for p in Path("/proc").iterdir() if p.name.isdigit()]
    except OSError:
        return []
    for entry in entries:
        pid = int(entry.name)
        if pid == self_pid:
            continue
        try:
            argv = (entry / "cmdline").read_bytes().split(b"\0")
        except OSError:
            # The process exited between listdir and read; not a holder.
            continue
        args = [a.decode("utf-8", "replace") for a in argv if a]
        if not args:
            continue
        # argv[0] must be an interpreter: a `bash -c "... run_eval.py ..."` names
        # the script only inside its script argument, never as argv[0].
        if "python" not in Path(args[0]).name:
            continue
        if not any(Path(a).name == "run_eval.py" for a in args[1:]):
            continue
        # The dataset must be a real argument pair, not a substring of some
        # longer name (`--dataset past_v2` must not match `past`).
        matched = False
        for idx, arg in enumerate(args):
            if arg == "--dataset" and idx + 1 < len(args) and args[idx + 1] == dataset:
                matched = True
            elif arg == f"--dataset={dataset}":
                matched = True
        if matched:
            pids.append(pid)
    return pids


def _rsync(src: Path, dest: Path, *, delete: bool) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    cmd = ["rsync", "-a"]
    if delete:
        cmd.append("--delete")
    # Trailing slashes: copy the CONTENTS of src into dest, so `--delete` is
    # scoped to dest's contents and can never touch a sibling dataset.
    cmd += [f"{src}/", f"{dest}/"]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)  # noqa: S603
    except (OSError, subprocess.SubprocessError) as exc:
        raise SnapshotError(f"rsync {src} -> {dest} failed: {exc}") from exc
    if result.returncode != 0:
        raise SnapshotError(
            f"rsync {src} -> {dest} exited {result.returncode}: "
            f"{result.stderr.strip()[:400]}"
        )


def _post(url: str, timeout: float) -> tuple[int, bytes]:
    req = urllib.request.Request(url, method="POST")  # noqa: S310
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310
            return int(resp.status), resp.read()
    except urllib.error.HTTPError as exc:
        return int(exc.code), exc.read() or b""


def _save_vectors(real: str, dest: Path) -> Optional[str]:
    """Create a Qdrant snapshot, download it, drop the server-side copy.

    The server copy is deleted because each is a full collection dump (measured
    ~550MB on a large pool) and they accumulate under
    ``.sea/qdrant_server/snapshots`` forever otherwise.
    """
    base = _qdrant_url()
    status, raw = _post(f"{base}/collections/{real}/snapshots", _HTTP_LONG_S)
    if status != 200:
        raise SnapshotError(
            f"Qdrant snapshot of {real} failed (HTTP {status}): "
            f"{raw.decode('utf-8', 'replace')[:300]}"
        )
    try:
        snap_name = json.loads(raw)["result"]["name"]
    except (json.JSONDecodeError, KeyError, TypeError) as exc:
        raise SnapshotError(f"unparseable snapshot response for {real}: {exc}") from exc

    target = dest / f"{real}.snapshot"
    url = f"{base}/collections/{real}/snapshots/{snap_name}"
    try:
        with urllib.request.urlopen(url, timeout=_HTTP_UPLOAD_S) as resp:  # noqa: S310
            target.write_bytes(resp.read())
    except (urllib.error.URLError, OSError) as exc:
        raise SnapshotError(f"downloading snapshot of {real} failed: {exc}") from exc
    if target.stat().st_size <= 0:
        raise SnapshotError(f"snapshot of {real} downloaded as 0 bytes")

    try:
        req = urllib.request.Request(url, method="DELETE")  # noqa: S310
        urllib.request.urlopen(req, timeout=120).read()  # noqa: S310
    except (urllib.error.URLError, OSError):
        logger.info(f"past pool_snapshot: left server-side snapshot {snap_name}")
    return snap_name


def _restore_vectors(real: str, snapshot_file: Path) -> None:
    """Replace a collection from a downloaded snapshot.

    ``priority=snapshot`` is what makes the snapshot's data authoritative over
    whatever the collection currently holds; without it Qdrant merges by record
    recency and a rolled-back memory survives.
    """
    base = _qdrant_url()
    url = f"{base}/collections/{real}/snapshots/upload?priority=snapshot"
    try:
        result = subprocess.run(  # noqa: S603 - fixed argv, local URL
            [
                "curl", "-s", "-o", "/dev/null", "-w", "%{http_code}",
                "--max-time", str(int(_HTTP_UPLOAD_S)),
                "-X", "POST", url,
                "-H", "Content-Type:multipart/form-data",
                "-F", f"snapshot=@{snapshot_file}",
            ],
            capture_output=True, text=True, timeout=_HTTP_UPLOAD_S + 60,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise SnapshotError(f"uploading snapshot to {real} failed: {exc}") from exc
    code = (result.stdout or "").strip()
    if code != "200":
        raise SnapshotError(
            f"Qdrant snapshot upload to {real} returned HTTP {code or '?'}: "
            f"{(result.stderr or '')[:300]}"
        )


def save_anchor(
    name: str, dataset: str = "past", *, tool_registry: Any = None
) -> dict[str, Any]:
    """Capture this dataset's pool under ``name``. Overwrites an existing anchor.

    ``tool_registry`` is flushed first when supplied. ``ToolRegistry`` buffers
    usage counters and only writes on ``_save()``, so a snapshot taken without a
    flush captures a ``registry.json`` that is missing the very episode that just
    ran — which is exactly the episode an anchor is meant to preserve.
    """
    name = str(name or "").strip()
    if not name:
        raise SnapshotError("an anchor needs a name")

    if tool_registry is not None:
        try:
            tool_registry.flush()
        except Exception as exc:  # noqa: BLE001
            logger.warning(f"past pool_snapshot: registry flush failed: {exc}")

    src = sea_dir(dataset)
    dest = anchor_dir(name, dataset)
    if dest.exists():
        shutil.rmtree(dest, ignore_errors=True)
    (dest / "files").mkdir(parents=True, exist_ok=True)

    if src.is_dir():
        _rsync(src, dest / "files", delete=True)
    else:
        # A dataset that has never run has no asset dir. That IS a valid anchor —
        # an empty pool — and recording it beats refusing, because a `fresh`
        # branch legitimately produces one.
        logger.info(f"past pool_snapshot: {src} does not exist; anchoring an empty pool")

    logical, real = resolve_collection(dataset)
    snap_name = None
    if real is not None:
        (dest / "vectors").mkdir(parents=True, exist_ok=True)
        snap_name = _save_vectors(real, dest / "vectors")

    meta = {
        "anchor": name,
        "dataset": dataset,
        "sea_dir": str(src),
        "collection_logical": logical,
        "collection_real": real,
        "server_snapshot_name": snap_name,
        "saved_at": __import__("time").strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    (dest / "MANIFEST.json").write_text(
        json.dumps(meta, indent=1), encoding="utf-8"
    )
    logger.info(
        f"past pool_snapshot: saved anchor {name!r} "
        f"(collection={real or 'none'}) to {dest}"
    )
    return meta


def restore_anchor(
    name: str, dataset: str = "past", *, force: bool = False
) -> dict[str, Any]:
    """Put this dataset's pool back to ``name``. Refuses while a run is live.

    ``force`` skips the live-holder check. It exists for the case where the guard
    misfires (a stale pgrep match), and is deliberately not the default: the
    corruption a live restore causes is silent, and silent corruption in an
    experiment about memory retention is the worst possible outcome here.
    """
    name = str(name or "").strip()
    dest = anchor_dir(name, dataset)
    manifest_path = dest / "MANIFEST.json"
    if not manifest_path.is_file():
        raise SnapshotError(
            f"no anchor {name!r} for dataset {dataset!r} (expected {manifest_path}). "
            f"An anchor is written by save_anchor after the episode named in the "
            f"family's history_plan."
        )
    meta = json.loads(manifest_path.read_text(encoding="utf-8"))

    if not force:
        holders = _live_holders(dataset)
        if holders:
            raise SnapshotError(
                f"refusing to restore anchor {name!r}: run_eval appears to be "
                f"running against dataset {dataset!r} (pid(s) {holders}). A "
                f"restore under a live run is silently ineffective — the memory "
                f"vault's snapshot cache, the tool registry's additive refresh "
                f"and the skill packer's monotonic state merge all re-apply the "
                f"pre-restore state. Stop the run, or pass force=True if this "
                f"pid is stale."
            )

    src_files = dest / "files"
    target = sea_dir(dataset)
    if src_files.is_dir():
        # --delete is what makes this a RESTORE rather than a merge: a tool or
        # skill created after the anchor must disappear, or the branch does not
        # start where the anchor says it does. Scoped to this dataset's dir.
        _rsync(src_files, target, delete=True)

    real = meta.get("collection_real")
    snapshot_file = dest / "vectors" / f"{real}.snapshot" if real else None
    if real and snapshot_file is not None and snapshot_file.is_file():
        _restore_vectors(str(real), snapshot_file)
    elif real:
        raise SnapshotError(
            f"anchor {name!r} names collection {real} but its snapshot file is "
            f"missing at {snapshot_file}. Restoring the files without the vectors "
            f"would leave the pool's disk and vector halves disagreeing."
        )

    logger.info(f"past pool_snapshot: restored anchor {name!r} from {dest}")
    return meta


def list_anchors(dataset: str = "past") -> list[str]:
    root = _anchor_root() / dataset
    if not root.is_dir():
        return []
    return sorted(
        p.name for p in root.iterdir() if (p / "MANIFEST.json").is_file()
    )


def drop_anchor(name: str, dataset: str = "past") -> bool:
    """Delete one anchor. True when something was removed."""
    dest = anchor_dir(name, dataset)
    if not dest.is_dir():
        return False
    shutil.rmtree(dest, ignore_errors=True)
    return True


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=["save", "restore", "list", "drop"])
    ap.add_argument("name", nargs="?", default="")
    ap.add_argument("--dataset", default="past")
    ap.add_argument(
        "--force", action="store_true",
        help="restore even when a run appears to hold the pool (see restore_anchor)",
    )
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        if args.action == "list":
            for anchor in list_anchors(args.dataset):
                print(anchor)
            return 0
        if not args.name:
            print(f"{args.action} needs an anchor name")
            return 2
        if args.action == "save":
            print(json.dumps(save_anchor(args.name, args.dataset), indent=1))
        elif args.action == "restore":
            print(json.dumps(
                restore_anchor(args.name, args.dataset, force=args.force), indent=1
            ))
        else:
            print("dropped" if drop_anchor(args.name, args.dataset) else "no such anchor")
    except SnapshotError as exc:
        print(f"ERROR: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
