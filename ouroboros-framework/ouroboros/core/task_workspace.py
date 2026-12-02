"""Per-task writable workspace with a published, crash-tolerant lifecycle.

A tool that gives the agent a real environment (a shell in a rootless rootfs, a
database, any per-task mutable state) needs the SAME five properties regardless
of which benchmark it serves:

1. ONE workspace per task, shared by every process that touches it. A task spans
   the worker AND the short-lived synthesized-tool subprocess, so the identity
   cannot be an in-memory object -- it has to be a directory plus a state file.
2. Provision ONCE. Whoever gets there first builds it and publishes ``ready``;
   every later call attaches, so the agent's earlier filesystem effects are still
   there.
3. Crash tolerance. A creator killed mid-build never publishes ``ready``, so its
   partial tree is discardable by the next caller that holds the lock.
4. A REMEMBERED failure. A build that failed once fails the same way, so the
   recorded reason is returned instead of re-entering a multi-minute build. This
   is not a micro-optimization: measured on SkillsBench, 20 damaged tasks with 4
   in flight turned into 134 timeouts, 108 of them on commands as trivial as
   ``echo hello``, purely because the ``damaged`` status was written and never
   read back.
5. Serialization. One writable tree cannot take concurrent writers, so calls
   sharing it are FIFO-ordered by the runner (see
   :mod:`ouroboros.runtime.tool_hooks`) and guarded by a cross-process lock as a
   safety net.

WHY THIS IS CORE, NOT A PATCH
-----------------------------
It was implemented twice, independently, in two dataset patches' shell tools --
same directory names, same atomic-write dance, same publish/reattach handshake.
Nothing in the list above mentions a benchmark. What IS dataset knowledge is
narrow and stays in the tool: WHICH rootfs to build, what identifies a workspace
(an item alone, or an item plus a run), which extra facts to record, and whether
the workspace may be torn down at task end -- a workspace that IS the graded
submission must outlive its task.

The duplication had already cost a divergence: only one copy read the ``damaged``
memo back (property 4), so the other kept rebuilding known-broken environments.

CONTRACT
--------
The caller supplies a ``provision`` callable and gets back a workspace handle:

    ws, note, state = TaskWorkspace(sb, dir, item_id=..., label=...).acquire(provision)

``provision(rootfs_dir, publish) -> Provisioned`` runs ONLY when a fresh build is
needed, with the lock already held. It returns the handle plus any extra state
leaves to publish; a non-empty ``error`` records the failure as ``damaged`` and
discards the partial tree. ``note`` carries a provisioning warning (or the
recorded error when the workspace is unavailable), so the caller can surface it
to the agent exactly once.

The sandbox module is INJECTED rather than imported so a caller can point at a
different implementation (an RL rollout does) and tests can supply a fake; the
only surface used is ``file_lock`` and ``Workspace.attach``.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)

#: Layout inside a workspace directory. Shared by every dataset so an operator
#: (and the pruning tooling) sees one shape on disk.
STATE_FILE = "state.json"
ROOTFS_DIR = "rootfs"
LOCK_FILE = ".workspace.lock"

#: Lifecycle statuses. Only ``READY`` may be attached to; only ``DAMAGED`` is a
#: remembered failure. Anything else means "a creator was interrupted here".
STATUS_CREATING = "creating"
STATUS_READY = "ready"
STATUS_DAMAGED = "damaged"

STATE_VERSION = 2


def write_state(path: Path, state: dict) -> None:
    """Publish ``state`` atomically, so no reader ever sees a half-written file.

    A torn state file is worse than a missing one: a truncated ``ready`` record
    would send the next caller to attach to a tree that was never finished.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".state-", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(state, handle, sort_keys=True)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    finally:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass


def read_state(path: Path) -> dict:
    """Read a state file, or ``{}`` when absent/unreadable/odd-shaped.

    Never raises: an unreadable state file means "provision again", which is
    always safe, whereas an exception here would fail the agent's call.
    """
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


@dataclass
class Provisioned:
    """What a ``provision`` callable reports back.

    - ``workspace``: the handle to hand the caller. None with an empty ``error``
      is treated as a failure too (a provisioner that returns nothing built
      nothing).
    - ``error``: non-empty => record ``damaged`` and discard the partial tree.
      The text is what a later call replays instead of rebuilding, so it should
      name the cause.
    - ``warning``: a non-fatal note (e.g. an init script that exited non-zero).
      Stored with the state so it is surfaced on reattach as well, once.
    - ``state``: extra leaves to publish alongside the standard ones (e.g. the
      working directory the build ended on, the run that owns it).
    """

    workspace: Optional[Any] = None
    error: str = ""
    warning: str = ""
    state: dict = field(default_factory=dict)


class TaskWorkspace:
    """One task's writable workspace directory and its lifecycle state.

    ``root`` is the workspace directory (holding ``state.json`` and ``rootfs/``);
    resolving it is the caller's job, because only the dataset knows whether a
    workspace is keyed by item alone or by item plus run.

    ``label`` names the workspace kind. It prefixes the serialization key and the
    run-lock filename, so two tools' workspaces can coexist under one task
    directory without colliding.

    ``fingerprint`` is an optional identity for the workspace's CONTENT (e.g. a
    hash of the init script). When given, a stored workspace whose fingerprint
    differs is rebuilt rather than attached -- the same directory would otherwise
    serve a task whose seeding has since changed.
    """

    def __init__(
        self,
        sandbox: Any,
        root: Path,
        *,
        item_id: str,
        label: str,
        fingerprint: str = "",
    ) -> None:
        self._sb = sandbox
        self.root = Path(root)
        self.item_id = str(item_id or "")
        self.label = str(label or "workspace")
        self.fingerprint = str(fingerprint or "")

    # -- paths ---------------------------------------------------------------
    @property
    def rootfs(self) -> Path:
        """The writable tree itself (what a provisioner populates)."""
        return self.root / ROOTFS_DIR

    @property
    def state_path(self) -> Path:
        return self.root / STATE_FILE

    @property
    def lock_path(self) -> Path:
        """Cross-process lock for the provision/attach transition."""
        return self.root / LOCK_FILE

    def run_lock_path(self) -> Path:
        """Lock serializing CALLS into this workspace.

        Two properties are load-bearing. It sits OUTSIDE ``root`` so a sweep that
        deletes the workspace cannot unlink the lock inode while another process
        holds it. And it is named after ``root``, so two workspaces sharing a
        parent (two runs of the same item) do not serialize on each other -- the
        lock exists to keep ONE tree from taking concurrent writers.
        """
        return self.root.parent / f".{self.label}.run.lock.{self.root.name}"

    def resource_key(self) -> str:
        """The runner's FIFO key: calls returning the same string are serialized."""
        return f"{self.label}:{self.root.resolve()}"

    # -- state ---------------------------------------------------------------
    def read(self) -> dict:
        return read_state(self.state_path)

    def publish(self, status: str, **extra: Any) -> None:
        """Record ``status`` for this workspace, atomically."""
        state = {
            "version": STATE_VERSION,
            "status": status,
            "item_id": self.item_id,
        }
        if self.fingerprint:
            state["fingerprint"] = self.fingerprint
        state.update(extra)
        write_state(self.state_path, state)

    def is_ready(self, state: Optional[dict] = None) -> bool:
        """Whether a published workspace may be attached to as-is.

        Every clause is a way the directory can be present but wrong: a workspace
        belonging to another item, one seeded by a different script, or a tree a
        creator never finished populating.
        """
        state = self.read() if state is None else state
        if state.get("status") != STATUS_READY:
            return False
        if str(state.get("item_id") or "") != self.item_id:
            return False
        if self.fingerprint and str(state.get("fingerprint") or "") != self.fingerprint:
            return False
        return self.rootfs.is_dir() and (self.rootfs / "bin").exists()

    def remembered_failure(self, state: Optional[dict] = None) -> str:
        """The recorded reason THIS item's build failed, or "".

        Guarded on ``item_id`` so the memo cannot suppress an unrelated task's
        build when both resolve to the same workspace directory.
        """
        state = self.read() if state is None else state
        if state.get("status") != STATUS_DAMAGED:
            return ""
        if str(state.get("item_id") or "") != self.item_id:
            return ""
        return str(state.get("error") or "build-failed")

    def discard(self) -> None:
        """Delete the whole workspace directory (caches elsewhere are untouched).

        Guarded by the RUN lock, not the provision lock, so a sweep cannot race a
        call that is mid-execution inside the tree.
        """
        with self._sb.file_lock(self.run_lock_path()):
            shutil.rmtree(self.root, ignore_errors=True)

    # -- the transition ------------------------------------------------------
    def acquire(
        self,
        provision: Callable[[Path, Callable[..., None]], Provisioned],
    ) -> tuple[Optional[Any], str, dict]:
        """Attach to this workspace, or build it once. Returns (ws, note, state).

        ``ws`` is None when the workspace is unavailable, and ``note`` then
        carries the reason to show the agent. On success ``note`` is any
        provisioning warning ("" normally) and ``state`` is the published record,
        so a caller can read back what the build decided (e.g. its workdir).

        ``provision(rootfs_dir, publish)`` is called with the lock held and only
        when a build is actually needed. ``publish(status, **extra)`` lets it
        record an intermediate status, so an interrupted long build is
        distinguishable from one that never started.
        """
        self.root.mkdir(parents=True, exist_ok=True)
        with self._sb.file_lock(self.lock_path):
            state = self.read()
            if self.is_ready(state):
                return (
                    self._sb.Workspace.attach(self.rootfs),
                    str(state.get("warning") or ""),
                    state,
                )
            # A build that already failed for THIS item fails the same way, so
            # replay the reason rather than spending minutes under the lock.
            failure = self.remembered_failure(state)
            if failure:
                return None, failure, state

            # An interrupted creator never published READY, so whatever is here
            # is a partial tree and is discardable now that the lock is held.
            shutil.rmtree(self.rootfs, ignore_errors=True)
            self.publish(STATUS_CREATING, owner_pid=os.getpid())

            try:
                result = provision(self.rootfs, self.publish)
            except Exception as e:  # noqa: BLE001 - a build fault is data, not a crash
                logger.warning(
                    "%s workspace %s: provisioning raised %s: %s",
                    self.label, self.root, type(e).__name__, e,
                )
                result = Provisioned(error=str(e))

            if result.workspace is None or result.error:
                shutil.rmtree(self.rootfs, ignore_errors=True)
                error = result.error or "provisioning produced no workspace"
                self.publish(STATUS_DAMAGED, error=error, **result.state)
                return None, error, self.read()

            self.publish(STATUS_READY, warning=result.warning, **result.state)
            return result.workspace, result.warning, self.read()
