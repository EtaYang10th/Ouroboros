"""Cross-process-safe persistence for the evolving asset stores.

Why this module exists
----------------------
``ToolRegistry`` and ``SkillPacker`` hold their pool in memory and persist it by
rewriting the WHOLE json file. Combined with a load that happens only once (at
construction), that turns every write into a silent full-table overwrite of
whatever another process wrote in the meantime::

    P1 loads {a}            P2 loads {a}
    P1 registers b          P2 registers c
    P1 writes {a, b}
                            P2 writes {a, c}     <- b is gone, nothing logged

This has cost a real batch: a seed tool was erased from a registry this way, and
because the seed marker then made SeedRegistrar skip re-registration, the loss
was permanent and silent — every later call to that tool returned
``Unknown tool``.

The three primitives here remove that failure mode:
  * ``cross_process_lock`` - an flock that the OTHER process also respects.
  * ``atomic_write_json``  - mkstemp + fsync + os.replace, so a reader never sees
    a half-written file and a crash cannot truncate the pool.
  * ``merge_write_json``   - read-modify-write UNDER the lock, so a writer only
    changes the keys it actually means to change.

Host constraint (do not "simplify" this away)
---------------------------------------------
``.sea/`` lives on the BF-bytefuse network mount under ``/mnt/...`` where
``fcntl.flock`` returns **ENOSYS**, while ``os.replace``/``fsync`` work fine.
``/tmp`` is local ext4 and locks normally. So the lock file is NEVER placed next
to the data file: it is derived from the data path's hash and kept under
``<tmpdir>/sea/locks/``. If flock turns out to be unavailable even there we
degrade to atomic-write-only (still crash-safe, no longer race-safe) and warn
once rather than failing the run.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)

try:
    import fcntl
except ImportError:  # non-POSIX - locking unavailable, atomic write still works
    fcntl = None  # type: ignore[assignment]

# Warn once per process instead of on every write when locking is unusable.
_LOCK_DEGRADED_WARNED = False


def lock_root() -> Path:
    """Directory holding lock files, on LOCAL disk (see module docstring)."""
    return Path(os.environ.get("OURO_LOCK_DIR") or (Path(tempfile.gettempdir()) / "sea" / "locks"))


def lock_path_for(target_path: str | os.PathLike) -> Path:
    """Map a data file to its lock file, keyed by the resolved absolute path.

    Two processes referring to the same data file through different relative
    paths or symlinks must land on the SAME lock, hence the resolve(). The name
    is a hash (not the path) so it stays short and filesystem-safe.
    """
    resolved = os.path.realpath(os.path.expanduser(str(target_path)))
    digest = hashlib.sha256(resolved.encode("utf-8")).hexdigest()[:32]
    return lock_root() / f"{digest}.lock"


def _warn_degraded(reason: str) -> None:
    global _LOCK_DEGRADED_WARNED
    if not _LOCK_DEGRADED_WARNED:
        _LOCK_DEGRADED_WARNED = True
        logger.warning(
            "store_file: cross-process locking unavailable (%s). Falling back to "
            "atomic-write-only: writes stay crash-safe but concurrent writers can "
            "still interleave. Set OURO_LOCK_DIR to a local-disk path to restore it.",
            reason,
        )


@contextmanager
def cross_process_lock(target_path: str | os.PathLike):
    """Hold an exclusive cross-process lock for ``target_path``.

    Degrades to a no-op (with a one-time warning) when the platform or the
    filesystem cannot do flock - an unlockable store is still better than a
    crashed run, and ``atomic_write_json`` keeps each individual write coherent.
    """
    if fcntl is None:
        _warn_degraded("fcntl module missing")
        yield False
        return
    lock_file = lock_path_for(target_path)
    try:
        lock_file.parent.mkdir(parents=True, exist_ok=True)
        handle = lock_file.open("a+")
    except OSError as e:
        _warn_degraded(f"cannot open lock file {lock_file}: {e}")
        yield False
        return
    try:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        except OSError as e:
            _warn_degraded(f"flock failed on {lock_file}: {e}")
            yield False
            return
        try:
            yield True
        finally:
            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
            except OSError:
                pass
    finally:
        try:
            handle.close()
        except OSError:
            pass


def atomic_write_json(path: str | os.PathLike, data: Any, *, indent: int = 2) -> None:
    """Write json so a concurrent reader sees either the old or the new file.

    mkstemp in the SAME directory (os.replace is only atomic within a
    filesystem) + fsync (so the payload is durable before it is published) +
    os.replace (the atomic publish). Verified to work on the BF-bytefuse mount.
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(data, indent=indent, ensure_ascii=False)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", dir=str(target.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, target)
        tmp_name = ""
    finally:
        if tmp_name:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass


def atomic_write_text(path: str | os.PathLike, text: str) -> None:
    """Same publish-by-rename guarantee as ``atomic_write_json``, for plain text.

    Used for the per-skill ``instructions.md`` bodies: a torn write there would
    silently truncate a skill's instructions, which is far worse than losing the
    whole file (a missing file is detected, a truncated one is not).
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", dir=str(target.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, target)
        tmp_name = ""
    finally:
        if tmp_name:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass


def read_json(path: str | os.PathLike, default: Any = None) -> Any:
    """Read json, returning ``default`` on a missing or unparsable file.

    A corrupt file must never take down the run: the caller's merge function
    then rebuilds from its own in-memory state (which is the pre-existing
    behaviour of both stores on a load failure).
    """
    target = Path(path)
    if not target.exists():
        return default
    try:
        return json.loads(target.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        logger.warning(f"store_file: unreadable json at {target} ({e}); using default")
        return default


def merge_write_json(
    path: str | os.PathLike,
    mutate: Callable[[Any], Any],
    *,
    default: Any = None,
    indent: int = 2,
) -> Any:
    """Read the CURRENT file, apply ``mutate``, and atomically write it back.

    The whole read-modify-write runs under ``cross_process_lock``, which is what
    makes it safe: ``mutate`` receives the state another process may have just
    written, so it can restrict itself to the keys it owns instead of clobbering
    the file with a stale snapshot. Returns the merged data that was written.
    """
    with cross_process_lock(path):
        current = read_json(path, default=default)
        merged = mutate(current)
        atomic_write_json(path, merged, indent=indent)
        return merged


def merge_write_mapping(
    path: str | os.PathLike,
    *,
    upserts: Optional[dict[str, Any]] = None,
    deletions: Optional[set[str]] = None,
    container_key: Optional[str] = None,
    id_key: str = "name",
) -> dict[str, Any]:
    """Merge keyed records into a json file, preserving records we never touched.

    Handles both on-disk shapes used by the asset stores:
      * ``container_key=None`` -> the document IS the mapping ``{id: record}``.
      * ``container_key="tools"`` -> the document is ``{"tools": [record, ...]}``,
        a LIST that must stay a list (its readers index it positionally-blind by
        ``id_key``). Order is preserved for records already on disk so diffs stay
        readable; new records append.

    Only ``upserts`` and ``deletions`` are applied. Anything else on disk - e.g.
    a seed tool another process just registered - survives untouched. That is the
    entire point of this function.
    """
    upserts = dict(upserts or {})
    deletions = set(deletions or set())

    def _mutate(current: Any) -> Any:
        if container_key is None:
            base = dict(current) if isinstance(current, dict) else {}
            for name in deletions:
                base.pop(name, None)
            base.update(upserts)
            return base
        records = []
        if isinstance(current, dict) and isinstance(current.get(container_key), list):
            records = [r for r in current[container_key] if isinstance(r, dict)]
        out: list[dict[str, Any]] = []
        seen: set[str] = set()
        for record in records:
            name = record.get(id_key)
            if not isinstance(name, str) or name in deletions or name in seen:
                continue
            seen.add(name)
            out.append(upserts.get(name, record))
        for name, record in upserts.items():
            if name not in seen and name not in deletions:
                out.append(record)
        merged = dict(current) if isinstance(current, dict) else {}
        merged[container_key] = out
        return merged

    return merge_write_json(path, _mutate, default={})
