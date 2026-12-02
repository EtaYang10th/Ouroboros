"""Rootless container sandbox: user namespace + chroot, with no privileged daemon.

This machine is a non-privileged (docker-in-docker) container: the docker daemon
path is unusable (`sudo docker run` -> "Error creating mount namespace before
pivot"). But it CAN create user namespaces, so we build a real, isolated sandbox
without any privileged daemon:

    unshare -Urmp --fork --map-root-user  (real root in a fresh user+mount+pid ns)
    + chroot into an image rootfs  (skopeo pulls/unpacks the rootfs)

Inside the namespace the invoking user is mapped to uid 0 and holds
CAP_SYS_CHROOT, so we build a private /dev (tmpfs + one bind per character device
+ a fresh devpts), rbind /proc, copy the host resolv.conf, and chroot into the
unpacked image — a genuine root filesystem with working networking and apt. See
_MOUNT_BOOTSTRAP for why each step has the exact form it does. Everything is torn
down automatically when the process exits: the mount/user/pid namespaces are
per-launch and self-cleaning.

Provisioning a specific IMAGE (which apt packages, which markers) is dataset
knowledge and belongs in the patch that needs it; :class:`Workspace` +
:func:`ensure_rootfs` are what such a patch builds on.

Environment constraints this module works around:
  1. setgroups is blocked in a single-UID user namespace, so apt's http method
     cannot drop to the `_apt` user (`E: Failed to setgroups`). Pass
     `-o APT::Sandbox::User=root` on every apt call to disable that privilege
     drop. (Callers do this; see :func:`apt_sandbox_flag`.)
  2. dpkg's fcntl file locks return ENOSYS on the networked BF-bytefuse mount
     under /mnt/..., so the rootfs cache and workspace clones MUST live on local
     disk. /tmp is local (nvme, ext4), so `cache_root()` and the workspace
     mkdtemp both target /tmp.
  3. proc/dev/devpts must be mounted and resolv.conf copied INSIDE the unshare
     mount namespace, right before chroot — done in Workspace.run's bootstrap.
  4. OWNERSHIP. A single-UID user namespace maps only one host uid, so chown /
     chgrp / useradd-driven ownership to any OTHER id fails with EINVAL, which
     breaks any task whose ground truth checks `stat %U/%G`. Multi-UID mapping is
     not available (this host is itself an unprivileged container with CapEff=0,
     and `newuidmap` refuses the /etc/subuid range with EPERM).
     The workable answer is `fakeroot` (see :func:`ownership_prefix`): it
     intercepts the stat/chown family via LD_PRELOAD and keeps the pretend
     ownership in a state file, which we persist per-workspace so the task's init
     script, every agent command, and the evaluation script all share ONE
     ownership view — the same three-phase contract the upstream container has.
     Two details are load-bearing:
       - FAKEROOTDONTTRYCHOWN=1: without it fakeroot still issues the real chown
         syscall, records the change, and then returns exit code 1. The agent
         reads that as failure and thrashes.
       - sudo must be shimmed (see _SUDO_SHIM). Real sudo is setuid, so the
         kernel strips LD_PRELOAD and every `sudo chown ...` escapes fakeroot's
         interception. We are already uid 0 inside the namespace, so a
         passthrough shim is both faithful and necessary.
     Fidelity boundary, stated plainly: ownership lives in fakeroot's state file,
     not in real inodes. A statically linked binary, or anything reading the raw
     filesystem without going through libc, will not see it. Shell + coreutils
     evaluation scripts do go through libc. On an image without fakeroot the
     emulation is a silent no-op (ownership_prefix probes for the binary), so
     images that never touch ownership — e.g. SkillsBench's python:*-slim bases —
     are unaffected.
  5. PROCESS ISOLATION and the run() timeout. Two coupled facts, see below.
  6. A fresh /proc cannot be mounted on this host. See below.

Public surface:
    sandbox_available()                  -> bool     (user namespaces usable?)
    ensure_rootfs(image)                 -> Path|None (skopeo pull+unpack, cached)
    Workspace(base_rootfs)               context mgr: clones a base rootfs into a
        .run(script, timeout, cwd) -> RunResult       throwaway dir; state persists
                                                       across .run calls; auto-clean

RunResult = namedtuple(exit_code, output, timed_out).

Constraint #5 in full — PROCESS ISOLATION AND THE TIMEOUT.
  a) PID namespace (`-p`, which requires `--fork`). Without it a script that
     starts a daemon leaks that daemon onto the HOST, which both accumulates
     zombies over a long eval and contaminates the next item: a leaked process is
     visible to item N+1's `pgrep` and turns into a false pass. With `-p --fork`,
     `unshare`'s child is pid 1 of a fresh pid namespace and the kernel reaps the
     whole namespace when that pid 1 exits.
     Consequence: a background process started inside one `run()` does NOT
     survive that `run()`. Init, agent and eval are three separate `run()` calls,
     hence three separate pid namespaces. Tasks that ask for "start a daemon,
     later verify it is alive" are therefore not scorable here; a dataset's
     scorer skips them explicitly rather than charging the agent for an
     environment limit.
  b) The timeout must actually fire. `subprocess.run(capture_output=True,
     timeout=...)` does NOT return when a surviving grandchild still holds the
     inherited stdout/stderr pipe: Python's timeout only kills the direct child,
     and the pipe read then blocks forever on the still-open write end. So run()
     redirects stdout/stderr to temporary FILES instead of pipes and uses Popen
     with `start_new_session=True`, so on timeout it can `os.killpg` the entire
     process group. run() then returns at the deadline with timed_out=True and
     whatever partial output was already written.

Constraint #6 in full — a fresh proc cannot be mounted here, but the host's can
  be rbind-ed, which is what this module does.
  The host's own /proc is docker-style masked (tmpfs over /proc/acpi, /proc/kcore
  etc., read-only binds over /proc/sys ...). When the caller's /proc view is
  incomplete the kernel refuses to let an unprivileged user namespace mount a NEW
  proc instance and returns EPERM; umounting the masks first does not help.
  `mount --rbind /proc` does succeed, with one consequence: ps/pgrep/top/pidof
  work but show the HOST's process list, not the pid namespace's. Containment is
  unaffected (it is enforced by the pid namespace, not by what /proc shows), but a
  task that greps /proc for "is my daemon running" can see unrelated host
  processes, so prefer not to score such tasks on process state.
"""
from __future__ import annotations

import fcntl
import os
import shlex
import shutil
import signal
import stat
import subprocess
import tempfile
import time
import uuid
from collections import namedtuple
from contextlib import contextmanager
from pathlib import Path

#: Where to look for the skopeo binary that pulls and unpacks base images.
#: Deployment-specific, hence the ``OURO_SKOPEO`` override (checked first, same
#: shape as ``OURO_SANDBOX_CACHE_DIR`` below): the list is only a convenience for
#: the hosts this has run on, and a new deployment should not need to edit core
#: source to name its own path.
_SKOPEO_ENV = "OURO_SKOPEO"
_SKOPEO_CANDIDATES = [
    Path("/usr/bin/skopeo"),
    Path("/usr/local/bin/skopeo"),
    Path("/workspace/skopeo"),
    # Framework-local copy (.sea/ is gitignored): <framework>/.sea/bin/skopeo.
    Path(__file__).resolve().parents[2] / ".sea" / "bin" / "skopeo",
]
# Reusable base rootfs cache. It is deliberately separate from each task's
# writable workspace and may outlive tasks.
_DEFAULT_CACHE_ROOT = Path("/tmp/sea/cache")

#: Subdirectory of the cache holding shared, read-only-after-publication base
#: images. The ``lifelong-sandbox`` component is HISTORICAL and deliberately kept:
#: it is a storage location, not a behaviour, and renaming it would orphan every
#: base image already unpacked on disk (13 images at the time of writing, tens of
#: GB) and silently re-pull them. Every dataset shares this one cache on purpose —
#: two benchmarks using ubuntu:24.04 should not unpack it twice.
_SHARED_IMAGE_SUBDIR = ("_shared", "lifelong-sandbox", "rootfs")

RunResult = namedtuple("RunResult", ["exit_code", "output", "timed_out"])

#: What ``${PATH}`` resolves to inside a :meth:`Workspace.run` before the image's
#: own environment has set one. PUBLIC because a caller replaying a Dockerfile has
#: to expand ``ENV PATH="/app/bin:${PATH}"`` against the very same value.
DEFAULT_PATH = "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"

#: apt option that keeps apt from dropping to the ``_apt`` user, which fails on
#: setgroups in a single-UID user namespace (constraint #1). Exposed as a constant
#: so a dataset provisioning its own image does not have to rediscover it.
APT_SANDBOX_FLAG = "-o APT::Sandbox::User=root"

# Namespace flags for every sandbox launch. `-p` (pid namespace) needs `--fork`,
# because the calling process cannot change its own pid: unshare has to fork so
# the CHILD becomes pid 1 of the new namespace. When that pid 1 exits the kernel
# kills and reaps everything else in the namespace, which is exactly the
# containment we want. Kept as one constant so the capability probe in
# sandbox_available() cannot drift from what run() actually does.
_UNSHARE_FLAGS = ("-Urmp", "--fork", "--map-root-user")

# The same set WITHOUT `p`, i.e. no pid namespace, for programs that locate
# themselves through /proc/<getpid()>/exe rather than /proc/self/exe. See the
# `host_pid_view` argument of run() for the measurement and the trade-off; it is
# opt-in per call and never the default.
_UNSHARE_FLAGS_HOST_PID = ("-Urm", "--fork", "--map-root-user")

# Grace period between SIGTERM and SIGKILL when tearing down a timed-out run.
_KILL_GRACE_SECONDS = 3

# Mount bootstrap run inside the namespace, immediately before chroot.
#
# /dev is built the way runc/Docker do it: a PRIVATE tmpfs, one bind per character
# device, then a fresh devpts. `mount --bind /dev` cannot work here — the pod's
# /dev carries submounts (devpts, shm, mqueue) and an unprivileged user namespace
# refuses a non-recursive bind of a mount with children (EINVAL, reported by
# mount(8) as "wrong fs type, bad option, bad superblock"). `--rbind /dev` does
# succeed but SHARES the pod's tmpfs, so a build writing to /dev would leak across
# tasks and onto the host; the tmpfs form isolates it.
#
# /proc falls back to `--rbind` of the host's /proc: a fresh `mount -t proc` is
# refused because the host's /proc is docker-masked (EPERM). The rbind gives
# working ps/pgrep and a real /proc/self/exe, at the cost of the host pid view.
#
# `gid=5` is omitted from the devpts options: Docker passes it (the host's `tty`
# group) but a single-UID namespace maps no gid 5, so the mount is refused
# outright and /dev/pts stays empty.
_MOUNT_BOOTSTRAP = (
    "mount -t tmpfs -o mode=755,size=64M tmpfs {root}/dev 2>/dev/null || true; "
    "mkdir -p {root}/dev/pts {root}/dev/shm {root}/proc 2>/dev/null || true; "
    # One bind per node. The bind target must exist first, and a plain file is a
    # valid target for binding a character device over.
    "for n in {nodes}; do : > {root}/dev/$n 2>/dev/null; "
    "mount --bind /dev/$n {root}/dev/$n 2>/dev/null || true; done; "
    "mount -t devpts -o mode=620,ptmxmode=666 devpts {root}/dev/pts "
    "2>/dev/null || true; "
    "ln -sfn pts/ptmx {root}/dev/ptmx 2>/dev/null || true; "
    "mount -t tmpfs tmpfs {root}/dev/shm 2>/dev/null || true; "
    # A fresh proc instance is refused on a docker-masked /proc; --rbind of the
    # host's own /proc yields working ps/pgrep and a real /proc/self/exe.
    "{{ mount -t proc proc {root}/proc || mount --rbind /proc {root}/proc; }} "
    "2>/dev/null || true; "
    # The stdio symlinks runc creates, and they must come AFTER /proc is mounted
    # because they point into it. /dev/fd is required by bash's process
    # substitution (`<(...)`).
    "ln -sfn /proc/self/fd {root}/dev/fd 2>/dev/null || true; "
    "ln -sfn /proc/self/fd/0 {root}/dev/stdin 2>/dev/null || true; "
    "ln -sfn /proc/self/fd/1 {root}/dev/stdout 2>/dev/null || true; "
    "ln -sfn /proc/self/fd/2 {root}/dev/stderr 2>/dev/null || true; "
    "cp /etc/resolv.conf {root}/etc/resolv.conf 2>/dev/null || true; "
)

# Character devices bound into the sandbox's /dev. `tty` is included because
# apt/dpkg probe it; `full` because some test suites assert ENOSPC behaviour.
_DEV_NODES = ("null", "zero", "full", "random", "urandom", "tty")


def dev_bootstrap(root) -> str:
    """The mount prelude for `root`, run inside the namespace before chroot."""
    q = shlex.quote(str(root))
    return _MOUNT_BOOTSTRAP.format(root=q, nodes=" ".join(_DEV_NODES))


# Process-local cache for the (slow-ish) user-namespace capability probe.
_USERNS_OK = None


def cache_root():
    """Return the deployment's local sandbox cache root."""
    return Path(os.environ.get("OURO_SANDBOX_CACHE_DIR", _DEFAULT_CACHE_ROOT)).expanduser()


def rootfs_cache():
    """Shared, read-only-after-publication base-image cache."""
    return cache_root().joinpath(*_SHARED_IMAGE_SUBDIR)


@contextmanager
def file_lock(path):
    """Cross-process exclusive lock, released automatically on process death."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _find(candidates):
    for c in candidates:
        if c.exists():
            return c
    return None


def skopeo_path():
    """The skopeo binary to pull base images with, or None.

    ``OURO_SKOPEO`` wins so a deployment can name its own install without editing
    this module; an override pointing at a nonexistent file falls through to the
    candidate list rather than disabling image pulls outright.
    """
    override = os.environ.get(_SKOPEO_ENV, "").strip()
    if override:
        p = Path(override).expanduser()
        if p.exists():
            return p
    return _find(_SKOPEO_CANDIDATES)


def sandbox_available():
    """True if this host can create a rootless user+mount+pid namespace.

    Probes with the EXACT flag set run() uses (``_UNSHARE_FLAGS``): the only
    reliable signal (a positive /proc/sys/user/max_user_namespaces can still be
    blocked by seccomp/apparmor), and it must cover ``-p`` too, or a host that
    allows user namespaces but forbids pid namespaces would pass the probe and
    then fail every run. Fast and side-effect-free; cached per process.
    """
    global _USERNS_OK
    if _USERNS_OK:
        return True
    # Only a success is cached. Under heavy host load (hundreds of concurrent
    # tasks, NFS stalls) the probe can time out on a host that does support
    # namespaces; caching that False made every later call in the process report
    # "env_missing" (2026-11-22: ~70% of sandbox calls lost this way). So retry a
    # few times with a longer deadline, and on failure re-probe on the next call.
    for attempt in range(3):
        try:
            r = subprocess.run(
                ["env", "-i", "unshare", *_UNSHARE_FLAGS, "true"],
                capture_output=True, timeout=60,
            )
            if r.returncode == 0:
                _USERNS_OK = True
                return True
        except (OSError, subprocess.SubprocessError):
            pass
        time.sleep(2 * (attempt + 1))
    _USERNS_OK = False
    return False


def ensure_rootfs(image="ubuntu:24.04"):
    """Return a path to an unpacked rootfs for `image`, or None if unavailable.

    Resolution order:
      1. cached under the shared image cache.
      2. skopeo pull + unpack (needs skopeo; network).
    """
    slug = image.replace(":", "_").replace("/", "_")
    dest = rootfs_cache() / slug
    if dest.is_dir() and (dest / "bin").exists():
        return dest

    sk = skopeo_path()
    if sk is None:
        return None
    with file_lock(rootfs_cache() / ".build.lock"):
        if dest.is_dir() and (dest / "bin").exists():
            return dest
        return _skopeo_unpack(sk, image, dest)


def _skopeo_unpack(sk, image, dest):
    """skopeo copy -> oci dir -> unpack all layers into dest rootfs."""
    import json as _json
    import tarfile

    cache = rootfs_cache()
    cache.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=str(cache)) as oci:
        cmd = [str(sk), "--insecure-policy", "copy",
               f"docker://{image}", f"oci:{oci}:latest"]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
        if r.returncode != 0:
            return None
        index = _json.loads((Path(oci) / "index.json").read_text())
        man_digest = index["manifests"][0]["digest"].split(":")[1]
        manifest = _json.loads(
            (Path(oci) / "blobs" / "sha256" / man_digest).read_text())
        tmp_root = Path(str(dest) + f".partial-{os.getpid()}-{uuid.uuid4().hex}")
        if tmp_root.exists():
            shutil.rmtree(tmp_root)
        tmp_root.mkdir(parents=True)
        for layer in manifest["layers"]:
            dg = layer["digest"].split(":")[1]
            blob = Path(oci) / "blobs" / "sha256" / dg
            with tarfile.open(blob) as tf:
                tf.extractall(tmp_root)
        if dest.exists():
            shutil.rmtree(dest, ignore_errors=True)
        tmp_root.rename(dest)
    return dest


# Ownership emulation state, kept inside the rootfs so it lives and dies with the
# workspace and is shared by init / agent / eval runs (upstream semantics).
_FAKEROOT_STATE = "/tmp/.sea_fakeroot.state"

# Passthrough sudo. Real sudo is setuid => the kernel drops LD_PRELOAD => fakeroot
# stops intercepting => `sudo chown` fails with EINVAL again. Inside the namespace
# we are already uid 0, so dropping the sudo layer changes nothing about what the
# command is allowed to do; it only keeps fakeroot's interception in place.
# `sudo -u <user> cmd` also degrades to running cmd as root: fakeroot cannot
# actually switch uid, and running as root is the closer approximation (the
# alternative, failing outright, breaks otherwise-correct scripts).
_SUDO_SHIM = """#!/bin/bash
# Installed by the ouroboros rootless sandbox. See rootless.py constraint #4.
while [ $# -gt 0 ]; do
  case "$1" in
    -n|-E|-H|-S|-b|-i|-s|-k|-A|-P) shift ;;
    -u|-g|-p|-C|-U|-r|-t|-T) shift 2 ;;
    --) shift; break ;;
    -*) shift ;;
    *) break ;;
  esac
done
[ $# -eq 0 ] && exec /bin/bash
exec "$@"
"""

_REAL_SUDO_REL = "usr/bin/sudo.real"


def purge_real_sudo(rootfs):
    """Remove a leftover ``usr/bin/sudo.real`` from a rootfs. Returns True if it
    removed one.

    The real setuid sudo must be DELETED, not renamed aside: left anywhere in the
    rootfs the agent can simply call it, and being setuid, the kernel drops
    LD_PRELOAD, fakeroot stops intercepting,
    and the ownership view the ground truth inspects (``stat %U/%G``) diverges
    from the one every shimmed command produced. That makes the SAME correct
    answer score differently depending on which sudo the agent happened to pick,
    which is the one thing the ownership emulation exists to prevent.

    Nothing needs it: ``_SUDO_SHIM`` is a pure argument-stripping passthrough
    (``exec "$@"``) and never calls the real binary, ``sudoedit`` is a symlink to
    ``sudo`` (so it follows the shim), and no code in this repo references
    ``sudo.real``. A separate function because an older cached rootfs may still
    contain one; it is applied to the per-task CLONE so a shared cache is never
    mutated under a concurrent reader.
    """
    real = Path(rootfs) / _REAL_SUDO_REL
    try:
        if real.exists() or real.is_symlink():
            real.unlink()
            return True
    except OSError:
        pass
    return False


def install_sudo_shim(rootfs):
    """Replace the setuid sudo with a passthrough shim (constraint #4).

    Baked into the cached rootfs so every workspace clone inherits it. The real
    binary is DELETED, not kept aside: see :func:`purge_real_sudo` for why a
    reachable copy breaks ownership scoring. Idempotent.
    """
    rootfs = Path(rootfs)
    sudo = rootfs / "usr/bin/sudo"
    try:
        purge_real_sudo(rootfs)
        sudo.write_text(_SUDO_SHIM)
        os.chmod(sudo, 0o755)
        return True
    except OSError:
        # A missing shim is not fatal: scripts that avoid sudo still work, and
        # ownership still emulates correctly for non-sudo commands.
        return False


def ownership_prefix(state_file=_FAKEROOT_STATE):
    """Shell prefix that runs a script under the shared fakeroot ownership view.

    ``-i`` loads the accumulated state and ``-s`` saves it back, so ownership set
    by an earlier run (the task's init script, or a previous agent command) is
    visible to every later one — including the evaluation script, which is what
    the ground truth inspects. Falls back to running the script unchanged when
    fakeroot is absent from the image (older cached rootfs), so the sandbox keeps
    working with the pre-fix behaviour instead of failing outright.

    The state file must never be left torn. ``faked --load`` rejects the WHOLE
    file on one malformed record ("Database load failed"), and from then on every
    command in the workspace fails before bash starts. A run killed by its
    timeout used to do exactly that, because faked saved straight into the live
    file. Measured 2026-11-26 under heavy load (load avg 60 on 32 cores): 72 of
    175 live workspaces held a torn last line, and ~16% of SkillFlow rungs lost
    their environment. So the save goes to a per-run temp file that replaces the
    live one only after fakeroot has returned, and any torn record already on
    disk is dropped before loading.
    """
    q_state = shlex.quote(state_file)
    # One faked record per line: dev=..,ino=..,mode=..,uid=..,gid=..,nlink=..,rdev=N
    rec = "'^dev=[^,]*,ino=.*,rdev=[0-9]+$'"
    return (
        # FAKEROOTKEY guard: the re-run restarts this same script from the top,
        # so without it the prefix runs again inside fakeroot and aborts with
        # "fakeroot: nested operation not yet supported".
        f'if [ -z "${{FAKEROOTKEY:-}}" ] && command -v fakeroot >/dev/null 2>&1; then\n'
        f'  _sea_s={q_state}\n'
        f'  [ -f "$_sea_s" ] || : > "$_sea_s"\n'
        f'  if grep -qvE {rec} "$_sea_s" 2>/dev/null; then\n'
        f'    grep -E {rec} "$_sea_s" > "$_sea_s.fix.$$"; mv -f "$_sea_s.fix.$$" "$_sea_s"\n'
        f'  fi\n'
        f'  fakeroot -i "$_sea_s" -s "$_sea_s.new.$$" -- /bin/bash "$0" "$@"\n'
        f'  _sea_rc=$?\n'
        f'  [ -f "$_sea_s.new.$$" ] && mv -f "$_sea_s.new.$$" "$_sea_s"\n'
        f'  exit $_sea_rc\n'
        f'fi\n'
    )


def resolve_inside(root, rel_dest):
    """Resolve ``rel_dest`` (a path as seen from the rootfs's ``/``) under ``root``.

    Raises ValueError if the result would land outside the rootfs. Two distinct
    escapes are covered, and both are reachable from data we do not author:
    a benchmark's task package may ship its own ``Dockerfile``, whose ``COPY``
    destination reaches ``copy_into`` verbatim.

      1. ``..`` components. ``lstrip("/")`` only neutralises a leading slash, so
         ``/root/../../../../tmp/ESCAPED`` used to resolve to the HOST's
         ``/tmp/ESCAPED`` — fully outside the rootfs (measured).
      2. Symlinks. ``resolve()`` follows them, which is what we want: an ABSOLUTE
         symlink inside the rootfs (an image's ``/usr/bin/awk -> /etc/alternatives/awk``
         chain, or a Dockerfile's own ``ln -s``) means one thing to a chrooted
         process and another to us, who are writing from the host — following it
         lands on the HOST's ``/etc/...``. Rejecting is the conservative reading
         and the only one that cannot escape.

    Purely INTERNAL symlinks stay allowed, which matters because an unpacked
    ubuntu rootfs is full of them (``bin -> usr/bin``, ``lib -> usr/lib``):
    those are relative, so they resolve back under ``root`` and pass.

    Note what is NOT rejected: ``/etc/passwd`` resolves to ``<root>/etc/passwd``,
    i.e. the rootfs's own file, which is a legitimate Dockerfile destination.
    The trap it alludes to is pathlib's, not the caller's: ``root / "/etc/passwd"``
    DISCARDS the left operand. The ``lstrip("/")`` below is what prevents that,
    so it is load-bearing rather than cosmetic.
    """
    root_resolved = Path(root).resolve()
    dst = (root_resolved / str(rel_dest).lstrip("/")).resolve()
    if dst != root_resolved and not str(dst).startswith(str(root_resolved) + os.sep):
        raise ValueError(
            f"destination escapes rootfs: {rel_dest!r} -> {dst} (rootfs {root_resolved})"
        )
    return dst


def _terminate_group(proc):
    """SIGTERM then SIGKILL the child's whole process group; never raise.

    The child was started with ``start_new_session=True``, so it leads its own
    process group and one signal reaches every descendant that has not changed
    group. Killing the group rather than just the child is what makes the timeout
    path deterministic: the direct child is `unshare`, and killing only that
    could leave its pid-1 grandchild mid-teardown.
    """
    for sig, wait in ((signal.SIGTERM, _KILL_GRACE_SECONDS), (signal.SIGKILL, 5)):
        if proc.poll() is not None:
            return
        try:
            os.killpg(proc.pid, sig)
        except (OSError, ProcessLookupError):
            try:
                proc.kill()
            except OSError:
                pass
        try:
            proc.wait(timeout=wait)
            return
        except subprocess.TimeoutExpired:
            continue


def _spawn(cmd, timeout):
    """Run `cmd`, capturing combined output via a file. Returns RunResult.

    Uses a temporary file rather than a pipe because a pipe's read blocks while
    ANY process (including a daemon the script left behind) still holds the write
    end, which makes ``subprocess.run(timeout=...)`` overshoot its deadline
    indefinitely. A file read cannot block, so the timeout is real.
    """
    with tempfile.TemporaryFile(mode="w+b") as sink:
        proc = subprocess.Popen(
            cmd, stdin=subprocess.DEVNULL, stdout=sink,
            stderr=subprocess.STDOUT, start_new_session=True,
        )
        timed_out = False
        try:
            exit_code = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            exit_code = 124
            _terminate_group(proc)
        sink.flush()
        sink.seek(0)
        output = sink.read().decode("utf-8", "replace")
    return RunResult(exit_code, output, timed_out)


def _copy_regular_only(src, dst, *, follow_symlinks=True):
    """copy2, but silently skip anything that is not a regular file or symlink.

    ``shutil.copytree`` raises ``[Errno 6]`` on a FIFO, socket or device node, and
    a rootfs the agent has worked in can easily contain one (a dev server leaves
    its IPC endpoints behind), which would fail the whole clone. A pipe or socket
    only has meaning while its process is alive, and that process is gone by the
    time a clone happens, so the directory entry is preserved and the node is not
    recreated.
    """
    mode = os.lstat(src).st_mode
    if not (stat.S_ISREG(mode) or stat.S_ISLNK(mode)):
        return dst
    return shutil.copy2(src, dst, follow_symlinks=follow_symlinks)


def clone_tree(src, dst, dirs_exist_ok=False):
    """Copy a rootfs tree, tolerating the special files a live sandbox leaves."""
    return shutil.copytree(
        src, dst, symlinks=True, dirs_exist_ok=dirs_exist_ok,
        copy_function=_copy_regular_only,
    )


class Workspace:
    """A throwaway, writable rootfs clone. State persists across .run() calls.

    Cloning the base rootfs (copy) keeps the shared cache pristine while letting
    a task's init script, agent commands, and evaluation script all see each
    other's filesystem effects -- exactly the upstream container semantics.
    """

    def __init__(self, base_rootfs, clone=True, root=None):
        self._base = Path(base_rootfs)
        self._clone = clone
        self.root = Path(root) if root is not None else None

    def __enter__(self):
        if self._clone:
            if self.root is None:
                parent = cache_root() / "_ephemeral"
                parent.mkdir(parents=True, exist_ok=True)
                self.root = Path(tempfile.mkdtemp(prefix="sea_ws_", dir=str(parent)))
                clone_tree(self._base, self.root, dirs_exist_ok=True)
            else:
                clone_tree(self._base, self.root)
            # Applied to the CLONE, never to the shared base cache: rootfs caches
            # built before sudo.real was removed still carry it, and mutating a
            # cache another process may be cloning is not safe.
            purge_real_sudo(self.root)
        else:
            self.root = self._base
        return self

    def __exit__(self, *exc):
        if self._clone and self.root and self.root.exists():
            shutil.rmtree(self.root, ignore_errors=True)
        return False

    @classmethod
    def attach(cls, root):
        """Attach to an already initialized writable rootfs without cloning."""
        ws = cls(root, clone=False)
        ws.root = Path(root)
        return ws

    def put_file(self, rel_path, content, mode=0o644):
        """Write a file inside the rootfs (rel_path relative to /).

        Raises ValueError if ``rel_path`` resolves outside the rootfs; see
        :func:`resolve_inside`.
        """
        dst = resolve_inside(self.root, rel_path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, bytes):
            dst.write_bytes(content)
        else:
            dst.write_text(content)
        os.chmod(dst, mode)

    def copy_into(self, host_path, rel_dest):
        """Copy a host file/dir into the rootfs at rel_dest.

        Raises ValueError if ``rel_dest`` resolves outside the rootfs; see
        :func:`resolve_inside`. This is the entry point a task-supplied
        Dockerfile's ``COPY`` destination reaches, so the check belongs here and
        not only in the caller.
        """
        dst = resolve_inside(self.root, rel_dest)
        dst.parent.mkdir(parents=True, exist_ok=True)
        if os.path.isdir(host_path):
            shutil.copytree(host_path, dst, symlinks=True, dirs_exist_ok=True)
        else:
            shutil.copy2(host_path, dst)

    def run(self, script, timeout=120, cwd="/root", env_extra=None,
            emulate_ownership=True, host_pid_view=False):
        """Run a bash script inside the rootfs as real root (userns + chroot).

        Returns RunResult(exit_code, output, timed_out). Launches
        `unshare -Urmp --fork --map-root-user`, then inside that namespace mounts
        /proc, binds /dev, mounts a fresh devpts, copies the host resolv.conf,
        and chroots into the rootfs. The environment is sanitized (env -i) and
        rebuilt with a safe TMPDIR/locale. The user script is written to a file
        INSIDE the rootfs and executed there, so nothing user-controlled is
        interpolated into a command line (no shell injection).

        Output is collected through a temporary FILE, and the child runs in its
        own session so a timeout can kill the whole process group; both are
        required for the timeout to actually fire when the script left a daemon
        holding stdout. Anything still running in the pid namespace is reaped by
        the kernel when the namespace's pid 1 goes away, so no process escapes to
        the host.

        ``emulate_ownership`` re-executes the script under a workspace-persistent
        fakeroot so chown/chgrp/useradd ownership is observable and shared across
        runs (see constraint #4). Turn it off only for provisioning (apt install),
        where the real uid semantics are what we want.

        ``host_pid_view`` drops the PID NAMESPACE for this call. Needed only by
        programs that find their own executable through ``/proc/<getpid()>/exe``
        instead of the ``/proc/self/exe`` magic link. Because /proc here is the
        host's (constraint #6), an in-namespace pid indexes a DIFFERENT host
        process, so such a readlink returns the wrong entry or EACCES — Lean 4
        does exactly this and reports "failed to locate application". Without the
        pid namespace getpid() returns the host pid and the readlink succeeds.

        The cost is containment: "when pid 1 exits the kernel reaps the namespace"
        no longer applies, so a script that leaves a daemon behind leaks it to the
        host. The process-group kill in ``_spawn`` is the remaining backstop. Opt
        in per call, for a task that cannot work otherwise; never the default.
        """
        if not sandbox_available():
            return RunResult(127, "user namespaces not available", False)

        env_kv = {
            "PATH": DEFAULT_PATH, "HOME": "/root",
            "DEBIAN_FRONTEND": "noninteractive",
            "TMPDIR": "/tmp", "LC_ALL": "C", "LANG": "C",
        }
        if emulate_ownership:
            # Without this fakeroot performs the real chown too, fails, and
            # returns 1 even though it recorded the change.
            env_kv["FAKEROOTDONTTRYCHOWN"] = "1"
        if env_extra:
            env_kv.update({str(k): str(v) for k, v in env_extra.items()})

        # Stage the user script inside the rootfs; the chroot executes it by
        # path, so the arbitrary script bytes never touch a shell command line.
        inner_rel = f"tmp/.sea_run_{uuid.uuid4().hex}.sh"
        host_script = self.root / inner_rel
        host_script.parent.mkdir(parents=True, exist_ok=True)
        header = ""
        if emulate_ownership:
            # Self re-exec under fakeroot, BEFORE the cd so the prefix cannot be
            # affected by a missing cwd.
            header += ownership_prefix()
        header += f"cd {shlex.quote(cwd)} 2>/dev/null || true\n"
        host_script.write_text(header + script)
        inner_path = "/" + inner_rel

        q_root = shlex.quote(str(self.root))
        env_str = " ".join(f"{k}={shlex.quote(v)}" for k, v in env_kv.items())
        bootstrap = (
            dev_bootstrap(self.root)
            + f"exec chroot {q_root} /usr/bin/env -i {env_str} "
            f"/bin/bash {shlex.quote(inner_path)}"
        )
        flags = _UNSHARE_FLAGS_HOST_PID if host_pid_view else _UNSHARE_FLAGS
        cmd = ["env", "-i", "unshare", *flags, "/bin/bash", "-c", bootstrap]
        try:
            return _spawn(cmd, timeout)
        finally:
            try:
                host_script.unlink()
            except OSError:
                pass
