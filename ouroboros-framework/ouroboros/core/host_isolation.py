"""Hide host directories from code the agent runs on the host.

``python_executor`` and evolved tools run as host subprocesses. Without a
filesystem boundary they can read anything the framework user can: other
tasks' work dirs under ``/tmp/sea``, driver logs, the asset pool, the dataset
(answers included) and the user's home. Those reads leaked answers into graded
runs and let tools "succeed" on files left behind by another task.

The boundary is a private mount namespace (``unshare -Urm``, no privileges
needed): every masked directory is covered by an empty tmpfs, then the paths the
call legitimately needs (its own work dir, caches, the interpreter) are bound
back in. Masks only change what THIS process tree sees; the host is untouched.

Secrets in the environment (API keys, tokens) are stripped for the same reason.
"""

from __future__ import annotations

import fnmatch
import logging
import os
import shlex
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional

logger = logging.getLogger(__name__)

_FRAMEWORK_ROOT = Path(__file__).resolve().parents[2]
# <project>/code/ouroboros-framework -> <project>
_PROJECT_ROOT = _FRAMEWORK_ROOT.parents[1]
_STASH_CANDIDATES = ("/tmp/ouro_iso_stash", "/dev/shm/ouro_iso_stash", "/var/tmp/ouro_iso_stash")

_available: Optional[bool] = None


def expand(path: str) -> str:
    """Resolve the ``{project_root}`` / ``{framework_root}`` / ``~`` placeholders."""
    text = str(path).replace("{project_root}", str(_PROJECT_ROOT)).replace(
        "{framework_root}", str(_FRAMEWORK_ROOT)
    )
    return os.path.normpath(os.path.expanduser(text))


def _under(path: str, root: str) -> bool:
    return path == root or path.startswith(root.rstrip("/") + "/")


def available() -> bool:
    """Whether unprivileged user+mount namespaces work here (probed once)."""
    global _available
    if _available:
        return True
    # Only a success is cached: a probe that timed out under host load must not
    # disable isolation (or, with required=True, every tool call) for the rest of
    # the process. Retry with a longer deadline; re-probe on the next call.
    for attempt in range(3):
        try:
            proc = subprocess.run(
                ["unshare", "-Urm", "true"], capture_output=True, timeout=60
            )
            if proc.returncode == 0:
                _available = True
                return True
        except (OSError, subprocess.SubprocessError):
            pass
        time.sleep(2 * (attempt + 1))
    _available = False
    logger.warning("host_isolation: user namespaces unavailable on this host")
    return False


@dataclass(frozen=True)
class IsolationPolicy:
    """Which host directories a call sees.

    ``mask``: directories covered by an empty tmpfs.
    ``allow``: paths (files or directories) bound back in even when under a mask.
    ``strip_env``: glob patterns of environment variable names to drop.
    """

    enabled: bool = True
    required: bool = True
    mask: tuple[str, ...] = ()
    allow: tuple[str, ...] = ()
    strip_env: tuple[str, ...] = ()
    keep_env: tuple[str, ...] = field(default=())

    @classmethod
    def from_settings(cls) -> "IsolationPolicy":
        from ouroboros.core.config import get_settings

        cfg = get_settings().worker.sandbox.host_isolation
        return cls(
            enabled=bool(cfg.enabled),
            required=bool(cfg.required),
            mask=tuple(cfg.mask),
            allow=tuple(cfg.allow),
            strip_env=tuple(cfg.strip_env),
            keep_env=tuple(cfg.keep_env),
        )

    def active(self) -> bool:
        return self.enabled and available()

    def env(self, env: dict[str, str]) -> dict[str, str]:
        """Return ``env`` minus every variable matching ``strip_env``."""
        if not self.enabled:
            return env
        out = {}
        for key, value in env.items():
            upper = key.upper()
            if any(fnmatch.fnmatchcase(upper, p.upper()) for p in self.keep_env):
                out[key] = value
            elif any(fnmatch.fnmatchcase(upper, p.upper()) for p in self.strip_env):
                continue
            else:
                out[key] = value
        return out

    def _plan(self, extra_allow: Iterable[str]) -> tuple[list[str], list[str]]:
        interpreter = {os.path.normpath(sys.prefix), os.path.normpath(sys.base_prefix)}
        masks = sorted({expand(m) for m in self.mask if m}, key=len)
        masks = [m for m in masks if os.path.isdir(m)]
        allows = {expand(a) for a in (*self.allow, *extra_allow) if a}
        allows |= interpreter
        allows = sorted(
            (a for a in allows if os.path.exists(a) and any(_under(a, m) for m in masks)),
            key=len,
        )
        return masks, allows

    def bootstrap(self, extra_allow: Iterable[str] = (), cwd: str = "") -> Optional[str]:
        """Shell script that sets up the namespace view, then ``exec "$@"``.

        Returns None when there is nothing to mask.
        """
        masks, allows = self._plan(extra_allow)
        if not masks:
            return None
        stash = next(
            (s for s in _STASH_CANDIDATES if not any(_under(s, m) for m in masks)),
            None,
        )
        if stash is None:
            raise RuntimeError("host_isolation: no stash location outside the masks")
        os.makedirs(stash, exist_ok=True)

        # Top-down by depth; at equal paths the mask goes first so the allow wins.
        # What each path needs depends only on the nearest op above it: a mask
        # under a mask is already hidden, an allow under an allow already shown.
        ops = sorted(
            [("mask", m) for m in masks] + [("allow", a) for a in allows],
            key=lambda op: (op[1].count("/"), op[0] != "mask", op[1]),
        )
        plan: list[tuple[str, str]] = []
        for i, (kind, path) in enumerate(ops):
            above = [o for o in ops[:i] if _under(path, o[1])]
            nearest = above[-1][0] if above else None  # ops are depth-ordered
            if kind == "mask" and nearest != "mask":
                plan.append((kind, path))
            elif kind == "allow" and nearest == "mask":
                plan.append((kind, path))
        binds = [p for k, p in plan if k == "allow"]

        q = shlex.quote
        lines = ["set -e", f"mount -t tmpfs tmpfs {q(stash)}"]
        slots = {}
        for i, path in enumerate(binds):
            slots[path] = f"{stash}/{i}"
            lines.append(f"mkdir -p {q(slots[path])}" if os.path.isdir(path)
                         else f": > {q(slots[path])}")
            lines.append(f"mount --rbind {q(path)} {q(slots[path])}")
        for kind, path in plan:
            if kind == "mask":
                lines.append(f"mount -t tmpfs -o mode=755 tmpfs {q(path)}")
                continue
            # The nearest op above is a mask: everything from it down is tmpfs,
            # so creating the mount point here never touches a real file.
            if os.path.isdir(path):
                lines.append(f"mkdir -p {q(path)}")
            else:
                lines.append(f"mkdir -p {q(os.path.dirname(path))}; : > {q(path)}")
            lines.append(f"mount --rbind {q(slots[path])} {q(path)}")
        # The stash still shows each allow WITHOUT the masks nested inside it.
        lines.append(f"umount -l {q(stash)}")
        if cwd:
            lines.append(f"cd {q(cwd)}")
        lines.append('exec "$@"')
        return "\n".join(lines)

    def wrap(self, argv: list[str], extra_allow: Iterable[str] = (), cwd: str = "") -> list[str]:
        """``argv`` run inside the isolated view (unchanged when inactive).

        Raises RuntimeError when isolation is required but unavailable.
        """
        if not self.enabled:
            return list(argv)
        if not available():
            if self.required:
                raise RuntimeError(
                    "host isolation is required but user namespaces are unavailable; "
                    "set worker.sandbox.host_isolation.required=false to run unisolated"
                )
            return list(argv)
        script = self.bootstrap(extra_allow, cwd=cwd)
        if script is None:
            return list(argv)
        return ["unshare", "-Urm", "bash", "-c", script, "ouro-isolated", *argv]


def policy() -> IsolationPolicy:
    return IsolationPolicy.from_settings()
