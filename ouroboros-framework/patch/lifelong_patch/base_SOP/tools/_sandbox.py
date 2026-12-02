#!/usr/bin/env python3
"""LifelongAgentBench's OS image, provisioned in the framework's rootless sandbox.

What is HERE is only what is true of LifelongAgentBench: which apt packages the
upstream ``scripts/dockerfile/os_interaction/default`` image installs, and the
sentinel binaries that prove the cache was built. :func:`ensure_os_rootfs` is the
one function this module adds.

Everything else — the user-namespace probe, the skopeo pull/unpack, the /dev + /proc
bootstrap, the path-escape guard, the process-group timeout, ``Workspace`` and the
fakeroot ownership emulation — is a general capability and now lives in
:mod:`ouroboros.core.rootless`. It used to live in this file, which made a
SkillsBench run (and the RL rollout, and both offline scorers) depend on the
lifelong patch being importable: ``patch/skills_patch``'s ``_taskenv`` loaded THIS
path to get a sandbox it has nothing to do with.

Every public name the previous single module exported is re-exported below, so
existing consumers that load this file by path keep working unchanged and the
agent still practises in the exact environment the scorer grades in. New code
should import :mod:`ouroboros.core.rootless` directly.

Why the ownership emulation is not here even though its motivation is lifelong's:
the mechanism (single-UID namespaces cannot chown, so fakeroot must intercept) is
a property of ROOTLESS CONTAINERS, not of this benchmark, and SkillsBench's own
tools call ``install_sudo_shim`` / ``purge_real_sudo`` too. The lifelong-specific
part of it is the decision to INSTALL fakeroot into this image, which is the apt
list below.
"""
from __future__ import annotations

import os
import shutil
import sys
import uuid
from pathlib import Path

# The framework root, so this file works when loaded BY PATH (as run_bash, the RL
# env and the offline scorer all do) rather than as part of an installed package.
_FRAMEWORK_ROOT = Path(__file__).resolve().parents[4]
if str(_FRAMEWORK_ROOT) not in sys.path:
    sys.path.insert(0, str(_FRAMEWORK_ROOT))

# ``_SUDO_SHIM`` is the one private name still re-exported: the ownership tests
# assert against its TEXT (a shim delegating to a stashed real sudo would escape
# fakeroot). Three others were re-exported "for existing readers" and had none;
# import them from ouroboros.core.rootless if ever needed. The PATH default is
# public there now (DEFAULT_PATH), because a caller replaying a Dockerfile has to
# expand ${PATH} against the same value the shell will see.
from ouroboros.core.rootless import (  # noqa: E402,F401
    _SUDO_SHIM,
    APT_SANDBOX_FLAG,
    DEFAULT_PATH,
    RunResult,
    Workspace,
    cache_root,
    dev_bootstrap,
    ensure_rootfs,
    file_lock,
    install_sudo_shim,
    ownership_prefix,
    purge_real_sudo,
    resolve_inside,
    rootfs_cache,
    sandbox_available,
    skopeo_path,
)

__all__ = [
    "APT_SANDBOX_FLAG", "DEFAULT_PATH", "RunResult", "Workspace", "cache_root",
    "dev_bootstrap", "ensure_os_rootfs", "ensure_rootfs", "file_lock",
    "install_sudo_shim", "ownership_prefix", "purge_real_sudo", "resolve_inside",
    "rootfs_cache", "sandbox_available", "skopeo_path",
]

# Cached lifelong-OS rootfs: ubuntu:24.04 + the upstream image's apt packages.
# LifelongAgentBench builds its OS container from `FROM ubuntu` +
# apt install python3 python3-pip git vim curl wget unzip zip tree
# (scripts/dockerfile/os_interaction/default). We reproduce that here so the
# per-case sandbox MATCHES the environment the ground truth was generated in.
# We additionally install `adduser`: on ubuntu:24.04 the high-level
# addgroup/adduser wrappers are no longer pre-seeded (only low-level
# useradd/groupadd from `passwd`), yet the tasks + their init/eval scripts use
# addgroup/adduser — without it every user/group task fails init with exit 127.
_OS_APT_PACKAGES = (
    # Upstream image packages (scripts/dockerfile/os_interaction/default) ...
    "python3 python3-pip git vim curl wget unzip zip tree "
    # ... plus tools ubuntu:24.04 no longer pre-seeds but the tasks/agents use:
    #   adduser -> high-level addgroup/adduser wrappers
    #   sudo    -> agents commonly prefix privileged commands with sudo; without
    #              it their scripts die with "sudo: command not found" (exit 127)
    #              even though they are already root inside the namespace. The
    #              upstream container ships sudo, so installing it is a fidelity fix.
    # fakeroot: makes chown/chgrp/useradd ownership observable inside the
    # single-UID namespace (see ouroboros.core.rootless, constraint #4).
    "adduser sudo fakeroot"
)
# Sentinel binaries that must exist for the cache to count as "built".
_OS_ROOTFS_MARKERS = (
    "usr/sbin/addgroup", "usr/bin/git", "usr/bin/tree", "usr/bin/sudo",
    "usr/bin/fakeroot",
)


def ensure_os_rootfs():
    """Return a rootfs matching the LifelongAgentBench OS image, or None.

    Clones the base ubuntu:24.04 rootfs ONCE, installs the upstream Dockerfile's
    apt packages (+ adduser), and caches it. Subsequent calls reuse the cache.
    Fully self-contained: no host apt/root, all inside the userns+chroot sandbox.
    ``APT_SANDBOX_FLAG`` keeps apt from dropping to `_apt`, which fails on
    setgroups in a single-UID user namespace (ouroboros.core.rootless, constraint #1).
    """
    cache = rootfs_cache() / "ubuntu_lifelong_os"
    if all((cache / m).exists() for m in _OS_ROOTFS_MARKERS):
        return cache
    with file_lock(rootfs_cache() / ".os-build.lock"):
        if all((cache / m).exists() for m in _OS_ROOTFS_MARKERS):
            return cache
        base = ensure_rootfs("ubuntu:24.04")
        if base is None:
            return None
        partial = Path(str(cache) + f".partial-{os.getpid()}-{uuid.uuid4().hex}")
        shutil.rmtree(partial, ignore_errors=True)
        shutil.copytree(base, partial, symlinks=True)
        ws = Workspace(partial, clone=False)
        ws.root = partial
        r = ws.run(
            f"apt-get update -qq {APT_SANDBOX_FLAG} >/dev/null 2>&1 && "
            f"apt-get install -y -qq {APT_SANDBOX_FLAG} {_OS_APT_PACKAGES} "
            ">/dev/null 2>&1; test -e /usr/sbin/addgroup && test -e /usr/bin/fakeroot",
            timeout=1200,
            emulate_ownership=False,  # provisioning wants real uid semantics
        )
        if r.exit_code != 0:
            shutil.rmtree(partial, ignore_errors=True)
            return None
        install_sudo_shim(partial)
        shutil.rmtree(cache, ignore_errors=True)
        partial.rename(cache)
        return cache
