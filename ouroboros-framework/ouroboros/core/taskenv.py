#!/usr/bin/env python3
"""Build a Dockerfile-defined task environment ONCE, for the agent AND the verifier.

Written for benchmarks whose task packages ship an ``environment/Dockerfile``
provisioning the container their instruction text refers to by absolute path
(``/root/test.bib``, ``/root/answer.json``, ...) — SkillsBench, SkillFlow, and
anything else of that shape. Nothing else materialises those paths, so an agent
running outside that environment hits ENOENT on every path the task names and
starts improvising against the host filesystem instead.

Each benchmark passes its own ``namespace``, which is the only thing separating
one dataset's rootfs cache and prepared bases from another's. The measurements
quoted throughout ("80 of the 87 Dockerfiles run apt", ...) come from SkillsBench,
the dataset this replay engine was built against; they are kept because they are
the evidence for why each step has the shape it does.

This module replays the Dockerfile inside the rootless userns+chroot sandbox and
caches the result, keyed by the build context's content hash. Both consumers
clone that ONE cached rootfs:

  - the patch's bash seed tool (agent side): a persistent writable clone per task,
    so the agent can inspect, act, and observe its own effects across turns.
  - the patch's offline verifier (grading side): a throwaway clone of the agent's
    final workspace, plus ``verifier/``, then ``verifier/test.sh``.

Building once and cloning is what keeps the practised environment and the graded
environment identical; rebuilding independently on each side is where they drift.

Rootless specifics that are load-bearing:

  - ``APT::Sandbox::User=root``. 80 of the 87 Dockerfiles run apt, and apt's http
    method cannot drop to the ``_apt`` user in a single-UID namespace
    (``E: Failed to setgroups`` -> ``Method http has died unexpectedly``, which
    surfaced as ``build-failed:run(exit=100)`` on every task). Rather than
    rewriting each task's RUN text, a drop-in at
    ``/etc/apt/apt.conf.d/99-ouro-rootless`` is installed before the replay, so
    the task's own commands run verbatim.

  - ``oracle/`` and ``verifier/`` are NOT in the build context. The Dockerfile
    never copies them, so they cannot enter the agent's environment; the verifier
    adds them itself, after the agent is gone. 30 of the 87 verifiers hardcode
    their expected values, so this boundary is what keeps the score meaningful.

The sandbox implementation comes from :mod:`ouroboros.core.rootless` — the
framework's own rootless user-namespace + chroot machinery.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import uuid
from pathlib import Path

_HERE = Path(__file__).resolve().parent
# The framework root, so a patch that reaches this module through a BY-PATH
# forwarding shim (the Executor loads seed tools that way, and the offline
# verifiers do too) can still resolve its siblings.
_FRAMEWORK_ROOT = _HERE.parents[1]

#: Namespace used when a caller does not pass one. Datasets are expected to pass
#: their own: it is the only thing keeping one dataset's rootfs cache and prepared
#: bases from colliding with another's.
DEFAULT_NAMESPACE = "taskenv"

# Dockerfile WORKDIR default, and where the built rootfs records the WORKDIR it
# ended on, so the agent and the verifier agree on the task's working directory
# without re-parsing the Dockerfile.
DEFAULT_WORKDIR = "/root"
WORKDIR_MARKER = ".ouro_taskenv_workdir"

# Where the built rootfs records the ENV the Dockerfile accumulated.
#
# The replay applies each ENV to the RUN lines that follow it, but nothing about
# a process environment survives into a filesystem, so the built rootfs used to
# carry no trace of it: an image installing a venv with
# ``ENV PATH="/opt/venv/bin:$PATH"`` built fine and then handed the agent a shell
# whose PATH was the sandbox default, so the venv's python was invisible and the
# task failed with ModuleNotFoundError on a package the build had installed.
# Recorded as JSON beside WORKDIR_MARKER, and read back by the agent's shell and
# by the grader so all three stages see the same environment.
ENV_MARKER = ".ouro_taskenv_env"

# Base images this rootless backend can build. Others are reported as
# infra-skips so a sandbox limitation never counts as an agent failure.
SUPPORTED_BASES = (
    "ubuntu:24.04",
    "ubuntu:20.04",
    "python:3.12-slim",
    "python:3.11-slim",
    "python:3.12.8-slim",
)

_APT_CONF_REL = "etc/apt/apt.conf.d/99-ouro-rootless"
_APT_CONF_BODY = 'APT::Sandbox::User "root";\n'

# uv, pre-installed into the prepared base. 49 of the 87 verifiers run pytest
# through `uvx --with <pinned pkgs> pytest ...`, and 45 of them fetch uv at test
# time with `curl -LsSf https://astral.sh/uv/<ver>/install.sh | sh`.
#
# That INSTALLER (not uv itself) reads /proc/self/exe, which cannot be mounted on
# this host (sandbox constraint #6). It still completes, but it prints
# `error: no /proc/self/exe available` on the way out, and its `source
# $HOME/.local/bin/env` line lands too late for some scripts — measured: the
# ORACLE solution scored 0 with 9/9 tests passing when run directly, purely
# because the verifier never reached pytest. Installed uv runs fine here
# (verified: `uv 0.9.7`, and `uvx --with pytest==8.4.1` resolves and runs), so
# pre-installing it removes the fragile step while leaving the verifier's own
# command untouched — including its version pins, which uvx still resolves.
_UV_VERSION = "0.9.7"
_UV_INSTALL = (
    f"curl -LsSf https://astral.sh/uv/{_UV_VERSION}/install.sh "
    "| env UV_INSTALL_DIR=/usr/local/bin INSTALLER_NO_MODIFY_PATH=1 sh"
)

# Do NOT fake /proc/self/exe with a symlink to uv. /proc/self/exe means "the binary
# of the process asking", so a fixed symlink answers "uv" to every asker — node's
# single-file launcher reads it to re-exec itself, and playwright's browser
# installer then re-executes as `uv <...>.js` and fails in a way that looks like a
# CDN outage. /proc is rbind-mounted from the host (see
# ouroboros.core.rootless._MOUNT_BOOTSTRAP), so the real link already answers.

# Installed into the prepared base so the task's own Dockerfile can chown.
# Without it, any package whose postinst chowns a path (fontconfig-config ->
# `chown: changing ownership of '/usr/local/share/fonts': Invalid argument`)
# fails to configure and takes its dependents down with it — which is how a
# plain `apt-get install python3 python3-pip` ended as exit=100.
# Installed into the prepared base, one package per line of reasoning:
#   fakeroot        - lets the image's own RUN lines chown. Without it any package
#                     whose postinst chowns a path (fontconfig-config ->
#                     `chown: ... Invalid argument`) fails to configure and takes
#                     its dependents down, which is how a plain
#                     `apt-get install python3 python3-pip` ended as exit=100.
#   curl            - the uv installer needs it, and many tasks assume it.
#   ca-certificates - HTTPS for both.
# Deliberately NOT python3/python3-pip: the python:*-slim images already ship
# python and pip under /usr/local/bin, and layering Debian's python3 on top makes
# python3-minimal's postinst fail, which then aborts the whole install (measured:
# the python:3.12-slim base would not build at all, and its 26 tasks were reported
# as rootfs-unavailable). Images that need python get it from `_PREP_FALLBACK`.
_PREP_PACKAGES = "fakeroot curl ca-certificates"
# Only installed when the image has no python at all (e.g. bare ubuntu).
_PREP_FALLBACK = "python3 python3-pip"
_PREP_MARKER = ".ouro_taskenv_prepared"

# setuptools, restored into the prepared base. The python:*-slim images stopped
# shipping it (measured: `import setuptools` -> ModuleNotFoundError on
# python:3.12-slim), so any package still importing `pkg_resources` dies at
# IMPORT time, inside the Dockerfile's own RUN, and the whole task is then
# reported as a container-build failure rather than an agent error.
#
# Measured on the two seisbench tasks (earthquake-phase-association,
# seismic-phase-picking): pip installs 0.10.2 fine, then seisbench/__init__.py
# line 7 `import pkg_resources` raises and the build exits 1. With setuptools
# present the same import succeeds (only a DeprecationWarning remains).
#
# Pinned <82 because 82 removes pkg_resources outright, which would put us back
# where we started; seisbench itself asks for <81 in its warning text. This is a
# BASE-level fix, not a task-level one: the tasks' Dockerfiles are upstream's and
# stay untouched, and any other task whose dependency still uses pkg_resources
# gets the same floor.
_PREP_PIP = "setuptools<82"

# Tasks whose toolchain locates its own executable through /proc/<getpid()>/exe
# and therefore cannot run inside our PID namespace. See
# `rootless.Workspace.run(host_pid_view=...)` for the mechanism and its cost.
#
# lean4-proof: Lean's runtime does `readlink("/proc/<getpid()>/exe")`
# (upstream src/runtime/io.cpp:lean_io_app_path) and reports any failure as
# "error: failed to locate application". Since /proc is the host's, the
# in-namespace pid belongs to an unrelated host process and the readlink returns
# EACCES, so `lean --version` failed at Dockerfile line 25 and the whole task was
# recorded container-never-built. Measured that it is neither PATH nor a partial
# unpack: elan installs an 881MB toolchain, ldd resolves every library, and
# `lake --version` succeeds from the same shell — only `lean` fails.
#
# Keyed by item_id rather than detected, because the failure surfaces as a
# generic message from a task's own RUN line and guessing from that text would
# silently widen the exception. Add an item only with a measurement.
_HOST_PID_VIEW_ITEMS = frozenset({"lean4-proof"})

_BUILD_TIMEOUT = 2400
_PREP_TIMEOUT = 1800

# How much of a failing RUN's output survives into the build-failure note.
#
# This was 3 lines / 220 chars, and for apt and pip the last 3 lines are always
# generic boilerplate ("E: Sub-process /usr/bin/dpkg returned an error code (1)",
# "note: This error originates from a subprocess"). That cap alone left 4 build
# failures unclassifiable: the line naming the failing package or wheel had
# already been discarded. See _salient_lines for how the identifying line is kept
# even when the tail is boilerplate.
_BUILD_LOG_TAIL_LINES = 30
_BUILD_LOG_MAX_CHARS = 2000

# Lines that name WHICH package or step failed, as opposed to reporting that
# something did. Matched case-sensitively against apt/dpkg/pip/make output.
_SALIENT_RE = re.compile(
    r"(^E: |^dpkg: error|^dpkg: dependency|Errors were encountered while processing"
    r"|Unable to locate package|^ERROR: |Could not find a version"
    r"|No matching distribution|Failed building wheel|error: subprocess-exited-with-error"
    r"|^\s*error: |command not found|No such file or directory"
    r"|Permission denied|returned a non-zero code|Hash Sum mismatch"
    r"|Temporary failure resolving|^make.*\*\*\*|Segmentation fault)"
)

_sandbox_mod = None


def sandbox_default_path() -> str:
    """What ``${PATH}`` expands to when a Dockerfile has not set one yet.

    Read from the sandbox module rather than restated here, so Dockerfile expansion
    cannot desync from the shell actually running the commands.
    """
    return load_sandbox().DEFAULT_PATH


def load_sandbox():
    """Return the framework's rootless sandbox module (cached per process).

    The agent practises in this sandbox and is graded in it; both halves resolve
    the SAME core module, which is what keeps them from drifting.
    """
    global _sandbox_mod
    if _sandbox_mod is not None:
        return _sandbox_mod
    import sys

    if str(_FRAMEWORK_ROOT) not in sys.path:
        sys.path.insert(0, str(_FRAMEWORK_ROOT))
    from ouroboros.core import rootless

    _sandbox_mod = rootless
    return _sandbox_mod


def slug(value: str) -> str:
    """Filesystem-safe form of an arbitrary identifier."""
    return "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in str(value)) or "task"


# Where a task's candidate skills are placed when the run injects them.
#
# SkillsBench ships them at ``environment/skills/<name>/SKILL.md``, but only 2 of
# the 87 Dockerfiles COPY that directory — by design: upstream's harness mounts
# skills at RUN time under a `--skill-mode` switch (see the repo's AGENTS.md:
# `--skill-mode with-skill --skills-dir tasks/<id>/environment/skills/`), so the
# image itself stays skill-free and the same image serves every arm.
#
# Without this step most tasks never see a skill at all and a with-skill run is
# really a no-skill baseline.
#
# The path mirrors claude-code's discovery location (``~/.claude/skills/``, per
# docs/harnesses/skill-invocation-surfaces.md) so a skill written for that
# convention finds its own relative ``references/`` and ``assets/`` files, and is
# ALSO symlinked at /skills for a short, stable path to name in the prompt.
SKILLS_HOME = "root/.claude/skills"
SKILLS_LINK = "/skills"


def skill_specs(task_dir: str | Path) -> list[dict[str, str]]:
    """Return ``[{name, description, path}]`` for the task's candidate skills.

    ``description`` comes from the SKILL.md frontmatter, which is what upstream
    puts in the model's context: the agent needs it to judge whether a skill is
    worth reading, and a bare name cannot carry that. Bodies are NOT returned —
    citation-management's SKILL.md alone is 33KB and the executor resends its
    context every turn, so bodies are read on demand through the sandbox instead.
    """
    skills_dir = Path(task_dir) / "environment" / "skills"
    if not skills_dir.is_dir():
        return []
    out: list[dict[str, str]] = []
    for md in sorted(skills_dir.glob("*/SKILL.md")):
        out.append({
            "name": md.parent.name,
            "description": _frontmatter_description(md),
            "path": f"{SKILLS_LINK}/{md.parent.name}/SKILL.md",
        })
    return out


def _frontmatter_description(md: Path) -> str:
    """The `description:` value from a SKILL.md's YAML frontmatter, or ""."""
    try:
        text = md.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    if not text.startswith("---"):
        return ""
    block = text.split("---", 2)
    if len(block) < 3:
        return ""
    try:
        import yaml
        meta = yaml.safe_load(block[1]) or {}
    except Exception:  # noqa: BLE001 - a malformed skill must not abort the task
        return ""
    if not isinstance(meta, dict):
        return ""
    return " ".join(str(meta.get("description", "") or "").split())


def install_skills(ws, task_dir: str | Path) -> int:
    """Copy the task's candidate skills into the rootfs. Returns how many landed.

    Applied to the per-task WORKSPACE CLONE, never to the cached task rootfs: the
    cache is shared by every arm of the comparison, so baking skills in would leak
    them into the no-skill baseline and destroy the contrast being measured.
    """
    skills_dir = Path(task_dir) / "environment" / "skills"
    if not skills_dir.is_dir():
        return 0
    n = 0
    for sub in sorted(p for p in skills_dir.iterdir() if p.is_dir()):
        try:
            ws.copy_into(str(sub), f"/{SKILLS_HOME}/{sub.name}")
            n += 1
        except (OSError, ValueError):
            # ValueError: a skill directory named so that the destination leaves
            # the rootfs. Skipping one skill is the existing failure mode here.
            pass
    if n:
        # Short stable alias, so the prompt can name one path regardless of image.
        ws.run(f"ln -sfn /{SKILLS_HOME} {SKILLS_LINK}", timeout=60, cwd="/")
    return n


_HEREDOC_RE = re.compile(r"<<-?\s*['\"]?(\w+)['\"]?")


def _join_continuations(raw: str) -> list[str]:
    """Collapse a Dockerfile into logical lines: continuations and heredocs.

    Heredoc bodies must stay attached to their RUN rather than being read as new
    instructions. ``RUN python - <<'PY'`` followed by a script containing
    ``from transformers import ...`` otherwise looks like a second FROM, and the
    base image is then taken to be "transformers" — reported as
    ``unsupported-base:transformers`` and the whole task skipped (measured on
    debug-trl-grpo and latex-formula-extraction).
    """
    lines: list[str] = []
    buf = ""
    heredoc: str | None = None
    for line in raw.splitlines():
        if heredoc is not None:
            buf += "\n" + line
            if line.strip() == heredoc:
                lines.append(buf)
                buf, heredoc = "", None
            continue

        s = line.rstrip()
        buf = (buf + " " + s.strip()) if buf else s
        if buf.rstrip().endswith("\\"):
            buf = buf.rstrip()[:-1]
            continue
        match = _HEREDOC_RE.search(buf)
        if match:
            heredoc = match.group(1)
            continue
        if buf.strip():
            lines.append(buf.strip())
        buf = ""
    if buf.strip():
        lines.append(buf.strip())
    return lines


def parse_dockerfile(env_dir: Path) -> tuple[str | None, list[tuple[str, str]]]:
    """Return (base_image, [(op, args), ...]) for RUN/COPY/ADD/ENV/WORKDIR.

    A base image of None means the Dockerfile is absent or its FROM is not a
    plain image reference (multi-stage, ARG-interpolated); callers treat that as
    an infra-skip rather than guessing.

    ``ARG`` is parsed for its DEFAULT VALUE and threaded into the build's variable
    scope, because a RUN line may reference it. Dropping ARG silently expanded
    ``git checkout "$SYZKALLER_COMMIT"`` to ``git checkout ""``, which git rejects
    with "empty string is not a valid pathspec" — reported as
    build-failed:run(exit=128) on syzkaller-ppdev-syzlang, and indistinguishable
    from a network failure in the log. 3 Dockerfiles declare an ARG.

    ARG values are also what an ``ARG``-interpolated FROM needs, so the ARG scope
    is applied to the FROM image reference too.
    """
    df = Path(env_dir) / "Dockerfile"
    if not df.exists():
        return None, []

    base: str | None = None
    directives: list[tuple[str, str]] = []
    # ARGs declared BEFORE the first FROM are Docker's "global scope" and are what
    # an ARG-interpolated FROM resolves against.
    args: dict[str, str] = {}
    for ln in _join_continuations(df.read_text(encoding="utf-8", errors="replace")):
        if ln.startswith("#"):
            continue
        parts = ln.split(None, 1)
        op = parts[0].upper()
        arg = parts[1] if len(parts) > 1 else ""
        if op == "ARG":
            name, _, default = arg.partition("=")
            name = name.strip()
            if name:
                args[name] = default.strip().strip('"\'')
                # Visible to later RUN lines as an ordinary variable.
                directives.append(("ENV", f"{name}={args[name]}"))
        elif op == "FROM":
            toks = [t for t in arg.split() if not t.startswith("--")]
            image = _expand_env(toks[0], args) if toks else None
            # Multi-stage: the LAST stage is the one that ships, and only its
            # directives apply. Earlier stages exist to be copied FROM, and their
            # RUN lines must not be replayed here.
            base = image
            # A stage resets ENV/WORKDIR but NOT the global ARG scope, so the
            # ARG-derived ENVs are re-seeded for the surviving stage.
            directives = [("ENV", f"{k}={v}") for k, v in args.items()]
        elif op in ("RUN", "COPY", "ADD", "ENV", "WORKDIR"):
            directives.append((op, arg))
    return base, directives


def _parse_env(arg: str, current: dict[str, str]) -> list[tuple[str, str]]:
    """Parse an ENV directive, handling both `k=v ...` and `k v` forms.

    Docker expands ``$VAR`` / ``${VAR}`` in an ENV value; without that,
    ``ENV PATH="/app/bin:${PATH}"`` is taken literally and every later command in
    the build fails with "command not found" (measured on jax-computing-basics,
    whose pip3 vanished this way and looked like a missing package). Unknown names
    resolve against the sandbox's own default PATH, then to empty, matching
    Docker's treatment of an unset variable.
    """
    toks = arg.split()
    if not toks:
        return []
    if "=" in toks[0]:
        pairs = [
            (t.split("=", 1)[0], t.split("=", 1)[1].strip('"\''))
            for t in toks if "=" in t
        ]
    else:
        head = arg.split(None, 1)
        pairs = [(head[0], head[1].strip('"\''))] if len(head) == 2 else []
    return [(k, _expand_env(v, current)) for k, v in pairs]


def _expand_env(value: str, current: dict[str, str]) -> str:
    """Substitute ${VAR} / $VAR from the build's accumulated ENV, then defaults."""
    def repl(m: "re.Match[str]") -> str:
        name = m.group(1) or m.group(2)
        if name in current:
            return current[name]
        return sandbox_default_path() if name == "PATH" else ""

    return re.sub(r"\$\{(\w+)\}|\$(\w+)", repl, value)


def _parse_copy(arg: str) -> tuple[list[str], str | None]:
    """Split a COPY/ADD argument into (sources, dest); flags are ignored."""
    toks = [t for t in arg.split() if not t.startswith("--")]
    if len(toks) < 2:
        return [], None
    return toks[:-1], toks[-1]


def _do_copy(ws, env_dir: Path, srcs: list[str], dest: str, workdir: str) -> bool:
    """Copy build-context sources into the rootfs, Docker COPY semantics.

    ``dest`` comes verbatim from the task package's own Dockerfile, which is
    dataset-supplied external data, so it is not trusted to stay inside the
    rootfs. ``Workspace.copy_into`` rejects an escaping destination with
    ValueError; catching it here turns a hostile or malformed Dockerfile into
    this task's ``build-failed`` note (see the caller, ``_replay``) instead of
    an exception that would abort the whole eval.

    The DIRECTORY rule is the subtle one, and getting it wrong is silent. Docker
    copies the CONTENTS of a source directory, not the directory itself: for
    ``COPY api-simulator/ /services/api-simulator/`` the result is
    ``/services/api-simulator/package.json``, NOT
    ``/services/api-simulator/api-simulator/package.json``. Nesting it makes the
    Dockerfile's next ``RUN`` fail on ENOENT, which reads like a broken task package
    but is ours. 14 of the 87 Dockerfiles use this form.
    """
    dest_abs = dest if dest.startswith("/") else f"{workdir.rstrip('/')}/{dest}"
    for src in srcs:
        matches = (
            sorted(env_dir.glob(src)) if any(c in src for c in "*?[")
            else [env_dir / src]
        )
        if not matches:
            return False
        for m in matches:
            if not m.exists():
                return False
            if m.is_dir():
                # Contents, not the directory: copy each child into dest. A
                # trailing slash on the SOURCE is Docker's explicit spelling of
                # this, but the rule holds without it too.
                base = dest_abs.rstrip("/") if (
                    dest_abs.endswith("/") or len(srcs) > 1 or len(matches) > 1
                ) else dest_abs
                if len(srcs) > 1 or len(matches) > 1:
                    # Multiple sources: each keeps its own name under dest.
                    base = f"{dest_abs.rstrip('/')}/{m.name}"
                try:
                    for child in sorted(m.iterdir()):
                        ws.copy_into(str(child), f"{base.rstrip('/')}/{child.name}")
                except (OSError, ValueError):
                    return False
                continue
            multi = dest_abs.endswith("/") or len(srcs) > 1 or len(matches) > 1
            target = f"{dest_abs.rstrip('/')}/{m.name}" if multi else dest_abs
            try:
                ws.copy_into(str(m), target)
            except (OSError, ValueError):
                return False
    return True


def _copy_from_image(ws, arg: str, workdir: str) -> tuple[bool, str]:
    """Handle `COPY --from=<image> src... dest` by unpacking that image.

    Only a registry reference is resolvable: it is pulled with skopeo (already the
    mechanism for base images) and files are copied out of the unpacked rootfs. A
    bare stage NAME refers to an earlier build stage that this single-stage replay
    does not have, so it is reported instead of being quietly skipped.
    """
    source = arg.split("--from=", 1)[1].split()[0]
    rest = arg.split("--from=", 1)[1].split()[1:]
    srcs, dest = _parse_copy(" ".join(rest))
    if dest is None:
        return True, ""  # nothing to copy
    if "/" not in source and ":" not in source:
        return False, f"unsupported-copy-from-stage:{source}"

    sb = load_sandbox()
    src_rootfs = sb.ensure_rootfs(source)
    if src_rootfs is None:
        return False, f"unsupported-copy-from-image:{source}"
    dest_abs = dest if dest.startswith("/") else f"{workdir.rstrip('/')}/{dest}"
    for rel in srcs:
        host = Path(src_rootfs) / rel.lstrip("/")
        if not host.exists():
            return False, f"build-failed:copy-from({source}:{rel})"
        multi = dest_abs.endswith("/") or len(srcs) > 1
        target = f"{dest_abs.rstrip('/')}/{host.name}" if multi else dest_abs
        try:
            ws.copy_into(str(host), target)
        except (OSError, ValueError) as e:
            # ValueError: the Dockerfile's dest escapes the rootfs. Same trust
            # boundary as _do_copy — report the task, do not raise.
            return False, f"build-failed:copy-from({e})"
    return True, ""


def context_digest(env_dir: Path) -> str:
    """Content hash of the build context, so a task edit invalidates the cache.

    Only the Dockerfile and the files it could copy are hashed; ``skills/`` is
    included because those candidate skill files are part of what the agent is
    evaluated on using.
    """
    env_dir = Path(env_dir)
    h = hashlib.sha256()
    for p in sorted(env_dir.rglob("*")):
        if not p.is_file():
            continue
        h.update(str(p.relative_to(env_dir)).encode("utf-8"))
        h.update(b"\0")
        h.update(hashlib.sha256(p.read_bytes()).digest())
    return h.hexdigest()[:16]


def taskenv_cache_dir(sb, item_id: str, digest: str,
                      namespace: str = DEFAULT_NAMESPACE) -> Path:
    """Where the built task rootfs is cached (local disk; see sandbox constraint #2).

    ``namespace`` separates datasets. Two benchmarks can ship an item of the same
    name whose Dockerfiles differ, and the digest alone would not stop the one
    built second from being served to the first.
    """
    return sb.rootfs_cache() / slug(namespace) / f"{slug(item_id)}-{digest}"


def force_rmtree(path: Path) -> None:
    """Delete a built rootfs, including its read-only directories.

    A plain ``rmtree(ignore_errors=True)`` SILENTLY leaves the tree behind when a
    replayed image dropped write permission on a directory (measured: a suricata
    base left 83 MB undeletable under ``usr/bin`` and ``root``). Since the caller
    then reports success, the orphan is never noticed. Restoring owner-write on
    the way down is what makes the delete actually happen.
    """
    path = Path(path)
    if not path.exists():
        return
    for parent, dirnames, _ in os.walk(path, topdown=True):
        for name in (parent, *(os.path.join(parent, d) for d in dirnames)):
            try:
                os.chmod(name, os.stat(name).st_mode | 0o700)
            except OSError:
                pass
    shutil.rmtree(path, ignore_errors=True)


def reap_orphan_partials(parent: Path) -> int:
    """Delete ``*.partial-<pid>-*`` dirs whose building process is gone.

    Both build paths publish by atomic rename and clean up on the way out, but
    neither survives a SIGKILL — and a run that outgrows its timeout or its
    memory is killed, not unwound. Measured after one large sweep: 370 orphans
    holding ~700 GB, one task alone leaving 67 copies, because nothing ever
    reclaimed them. A live builder's dir is left strictly alone (its pid still
    exists), so this is safe to call while other tasks are building.
    """
    reaped = 0
    try:
        entries = list(Path(parent).glob("*.partial-*"))
    except OSError:
        return 0
    for entry in entries:
        match = re.search(r"\.partial-(\d+)-", entry.name)
        if not match:
            continue
        try:
            os.kill(int(match.group(1)), 0)
            continue  # still building
        except OSError:
            pass
        force_rmtree(entry)
        reaped += 1
    return reaped


def build_lock_path(sb, cache: Path) -> Path:
    """The lock guarding ONE task rootfs build.

    Kept as a sibling of the cache dir rather than inside it, so publishing the
    build (an atomic rename over ``cache``) cannot move the lock file.
    """
    cache = Path(cache)
    return cache.parent / f".{cache.name}.build.lock"


def install_apt_shim(ws) -> None:
    """Disable apt's privilege drop, which cannot work in a single-UID namespace.

    Written as an apt.conf.d drop-in rather than injected into each RUN command,
    so the task's own Dockerfile lines execute verbatim.
    """
    try:
        ws.put_file(_APT_CONF_REL, _APT_CONF_BODY)
    except OSError:
        # Images without apt (or an unwritable path) simply do not need it.
        pass


def install_uv(ws) -> bool:
    """Pre-install uv, and mirror it where the verifiers look for it.

    Covers both shapes: verifiers that expect uv to be present already, and the
    45 that re-run the upstream installer into ``$HOME/.local/bin`` (whose PATH
    edit makes that copy authoritative, so it is symlinked to the same binary).

    Runs UNDER fakeroot: the release tarball carries uid/gid 1001/117, and a
    single-UID namespace rejects that chown, so plain tar aborts with
    "Cannot change ownership to uid 1001" and nothing is installed (sandbox
    constraint #4).
    """
    ws.run(_UV_INSTALL, timeout=600, cwd="/", emulate_ownership=True)
    try:
        # A stale /proc/self/exe symlink from an earlier build of this base would
        # be shadowed by the /proc mount, but it also breaks the mount point, so
        # clear it and leave /proc an empty mount target.
        stale_exe = ws.root / "proc" / "self" / "exe"
        if stale_exe.is_symlink() or stale_exe.exists():
            stale_exe.unlink()
        (ws.root / "proc").mkdir(parents=True, exist_ok=True)
        local_bin = ws.root / "root" / ".local" / "bin"
        local_bin.mkdir(parents=True, exist_ok=True)
        for name in ("uv", "uvx"):
            link = local_bin / name
            if not (link.is_symlink() or link.exists()):
                link.symlink_to(f"/usr/local/bin/{name}")
    except OSError:
        return False
    return (ws.root / "usr/local/bin/uv").exists()


def ensure_prepared_base(sb, image: str,
                         namespace: str = DEFAULT_NAMESPACE) -> Path | None:
    """Return a rootfs for `image` pre-seeded for rootless Dockerfile replay.

    Two things the pristine image lacks in a single-UID namespace: the apt
    privilege-drop override, and ``fakeroot`` (so ownership-setting postinst
    scripts do not abort the whole install — sandbox constraint #4). Prepared once
    per (namespace, base image) and shared by every task on it, since replaying it
    per task would cost an apt round trip each.
    """
    cache = sb.rootfs_cache() / f"{slug(namespace)}_base_{slug(image)}"
    if (cache / _PREP_MARKER).exists():
        return cache

    with sb.file_lock(sb.rootfs_cache() / f".{slug(namespace)}-base.lock"):
        if (cache / _PREP_MARKER).exists():
            return cache
        base = sb.ensure_rootfs(image)
        if base is None:
            return None
        reap_orphan_partials(cache.parent)
        partial = Path(f"{cache}.partial-{os.getpid()}-{uuid.uuid4().hex}")
        force_rmtree(partial)
        partial.parent.mkdir(parents=True, exist_ok=True)
        try:
            sb.clone_tree(base, partial)
            ws = sb.Workspace.attach(partial)
            install_apt_shim(ws)
            r = ws.run(
                "apt-get update -qq >/dev/null 2>&1; "
                f"apt-get install -y -qq {_PREP_PACKAGES} >/dev/null 2>&1; "
                # Only add a python if the image has none; see _PREP_FALLBACK.
                "command -v python3 >/dev/null || "
                f"apt-get install -y -qq {_PREP_FALLBACK} >/dev/null 2>&1; "
                # pkg_resources floor; see _PREP_PIP. Best-effort: a base whose
                # pip is externally managed (PEP 668) must not fail the whole
                # prep, so the check below does not gate on it.
                f"python3 -m pip install --no-cache-dir -q '{_PREP_PIP}' "
                ">/dev/null 2>&1 || python3 -m pip install --no-cache-dir -q "
                f"--break-system-packages '{_PREP_PIP}' >/dev/null 2>&1 || true; "
                "command -v fakeroot >/dev/null && command -v python3 >/dev/null "
                "&& command -v curl >/dev/null",
                timeout=_PREP_TIMEOUT, cwd="/", emulate_ownership=True,
            )
            if r.exit_code != 0:
                force_rmtree(partial)
                return None
            if not install_uv(ws):
                # 49 verifiers reach pytest only through uv. Publishing a base
                # without it would score those tasks 0 for an environment reason
                # and look like agent error, so fail the build instead.
                force_rmtree(partial)
                return None
            sb.install_sudo_shim(partial)
            (partial / _PREP_MARKER).write_text(image, encoding="utf-8")
            force_rmtree(cache)
            partial.rename(cache)
            return cache
        except OSError:
            force_rmtree(partial)
            return None


def build_log_excerpt(output: str) -> str:
    """The part of a failing RUN's output that identifies WHAT failed.

    Keeps the tail (where the failure is reported) but PREPENDS any earlier line
    that names the failing package, wheel or step, because apt and pip put that
    line well above their final summary. Returns a single line with ' | '
    separators so the note stays greppable.
    """
    lines = [ln.strip() for ln in (output or "").strip().splitlines() if ln.strip()]
    if not lines:
        return ""
    tail = lines[-_BUILD_LOG_TAIL_LINES:]
    seen = set(tail)
    salient = [ln for ln in lines[:-len(tail)] if _SALIENT_RE.search(ln)
               and ln not in seen]
    kept = salient[-_BUILD_LOG_TAIL_LINES:] + tail
    joined = " | ".join(kept)
    if len(joined) <= _BUILD_LOG_MAX_CHARS:
        return joined
    # Truncate from the FRONT: the failure itself is at the end.
    return "..." + joined[-_BUILD_LOG_MAX_CHARS:]


def _replay(ws, env_dir: Path, directives: list[tuple[str, str]],
            item_id: str = "") -> tuple[bool, str, dict[str, str], str]:
    """Replay directives in `ws`. Returns (ok, workdir, env, note).

    ``env`` is what the Dockerfile's ENV lines accumulated, already expanded. It
    is returned rather than kept local because the agent's shell and the grader
    run in a fresh process each and would otherwise lose it (see ENV_MARKER).
    """
    workdir = DEFAULT_WORKDIR
    env_extra: dict[str, str] = {}
    host_pid_view = item_id in _HOST_PID_VIEW_ITEMS
    for op, arg in directives:
        if op == "WORKDIR":
            workdir = arg.strip() or DEFAULT_WORKDIR
            ws.run(f"mkdir -p {workdir}", timeout=60, cwd="/")
        elif op == "ENV":
            env_extra.update(dict(_parse_env(arg, env_extra)))
        elif op in ("COPY", "ADD"):
            # `COPY --from=X` reads from somewhere other than the build context.
            # An external IMAGE can be pulled and copied from; a named earlier
            # STAGE cannot exist in a single-stage replay, and saying so beats
            # copying from the build context and publishing a rootfs that
            # silently lacks what the task needs.
            if "--from=" in arg:
                ok, note = _copy_from_image(ws, arg, workdir)
                if not ok:
                    return False, workdir, env_extra, note
                continue
            srcs, dest = _parse_copy(arg)
            if dest is None:
                continue
            if not _do_copy(ws, env_dir, srcs, dest, workdir):
                return False, workdir, env_extra, f"build-failed:copy({arg[:48]})"
        elif op == "RUN":
            # emulate_ownership=True: the task's RUN lines are arbitrary, and
            # ownership-setting package scripts abort without fakeroot. The
            # persisted fakeroot state means the agent and the verifier later see
            # the same ownership view the build produced.
            r = ws.run(arg, timeout=_BUILD_TIMEOUT, cwd=workdir,
                       env_extra=env_extra, emulate_ownership=True,
                       host_pid_view=host_pid_view)
            if r.timed_out:
                return False, workdir, env_extra, "build-failed:run-timeout"
            if r.exit_code != 0:
                return False, workdir, env_extra, (
                    f"build-failed:run(exit={r.exit_code}) "
                    f"{build_log_excerpt(r.output)}"
                )
    return True, workdir, env_extra, ""


def dockerfile_workdir(task_dir: str | Path) -> str:
    """The directory the built rootfs ends on, WITHOUT building it.

    Same answer the build records in ``WORKDIR_MARKER`` and the tool passes as
    ``cwd``: the last WORKDIR the Dockerfile declares, else DEFAULT_WORKDIR. The
    loader needs it while composing the query, long before any build exists, so
    it is derived from the parse rather than from the marker file.
    """
    env_dir = Path(task_dir) / "environment"
    try:
        _, directives = parse_dockerfile(env_dir)
    except OSError:
        return DEFAULT_WORKDIR
    workdir = DEFAULT_WORKDIR
    for op, arg in directives:
        if op == "WORKDIR":
            workdir = arg.strip() or DEFAULT_WORKDIR
    return workdir


def write_env_marker(rootfs: str | Path, env: dict[str, str]) -> None:
    """Record the build's accumulated ENV beside the built rootfs.

    Best-effort, like WORKDIR_MARKER's own write: a rootfs that builds but cannot
    record its environment is still a usable rootfs, and losing the marker costs
    the agent the venv PATH rather than the whole task.
    """
    try:
        Path(rootfs).joinpath(ENV_MARKER).write_text(
            json.dumps({k: str(v) for k, v in (env or {}).items()},
                       ensure_ascii=False, sort_keys=True),
            encoding="utf-8",
        )
    except (OSError, TypeError, ValueError):
        pass


def read_env_marker(rootfs: str | Path) -> dict[str, str]:
    """The ENV the build ended on, for a rootfs or a clone of one. ``{}`` if absent.

    Values are already ``_expand_env``-expanded, so ``PATH`` is the absolute list
    the build itself used — pass it straight to ``Workspace.run(env_extra=...)``
    and do NOT expand it again (a second pass would find no ``${PATH}`` to
    substitute and only risks mangling a literal ``$`` a task chose to set).

    Never raises: a rootfs built before this marker existed, or one whose marker
    was truncated, must still be runnable and gradable.
    """
    if not rootfs:
        return {}
    try:
        raw = Path(rootfs).joinpath(ENV_MARKER).read_text(encoding="utf-8")
    except (OSError, ValueError):
        return {}
    try:
        data = json.loads(raw)
    except (ValueError, TypeError):
        return {}
    if not isinstance(data, dict):
        return {}
    return {str(k): str(v) for k, v in data.items() if isinstance(k, str) and k}


def classify_unsupported(base_image: str | None) -> str | None:
    """Infra-skip reason for a base image this backend cannot build, else None."""
    if base_image is None:
        return "no-dockerfile"
    if base_image not in SUPPORTED_BASES:
        return f"unsupported-base:{base_image}"
    return None


def ensure_task_rootfs(task_dir: str | Path, item_id: str,
                       namespace: str = DEFAULT_NAMESPACE,
                       ) -> tuple[Path | None, str, str]:
    """Build (or reuse) the task's environment rootfs.

    Returns ``(rootfs, workdir, error)``. On success ``error`` is empty; on
    failure ``rootfs`` is None and ``error`` carries an infra-skip reason. The
    build is guarded by a cross-process lock and published by an atomic rename,
    so concurrent callers never observe a half-built rootfs.

    The ENV the build ended on is recorded in the rootfs itself (see
    ENV_MARKER / :func:`read_env_marker`) rather than returned, because the
    consumers that need it are separate processes reading a clone.
    """
    sb = load_sandbox()
    task_dir = Path(task_dir)
    env_dir = task_dir / "environment"
    base, directives = parse_dockerfile(env_dir)

    unsupported = classify_unsupported(base)
    if unsupported:
        return None, DEFAULT_WORKDIR, unsupported

    digest = context_digest(env_dir)
    cache = taskenv_cache_dir(sb, item_id, digest, namespace)
    marker = cache / WORKDIR_MARKER
    if marker.exists():
        return cache, marker.read_text(encoding="utf-8").strip() or DEFAULT_WORKDIR, ""

    # Per-rootfs lock, not one global build lock. The lock exists so two callers
    # do not replay the SAME Dockerfile into the same cache dir concurrently; a
    # build only ever concerns its own cache dir, so scoping it there is
    # sufficient. Measured cost of the global version: one task's doomed
    # multi-minute rebuild blocked every other task's `echo`, which is how 5
    # tasks with healthy environments still timed out (see /tmp/failure_diagnosis.md).
    # Concurrency across DIFFERENT tasks is bounded by max_parallel_tasks; the
    # shared BASE-image prep keeps its own lock (.<namespace>-base.lock), so the
    # expensive apt round trip is still done once per image.
    with sb.file_lock(build_lock_path(sb, cache)):
        if marker.exists():
            return cache, marker.read_text(encoding="utf-8").strip() or DEFAULT_WORKDIR, ""
        # Under the lock, so a concurrent build of the SAME rootfs cannot have its
        # in-progress dir judged here (and a different task's live dir is skipped
        # by the pid check anyway).
        reap_orphan_partials(cache.parent)
        return _build_and_publish(sb, base, env_dir, directives, cache, item_id,
                                  namespace)


def _build_and_publish(sb, base, env_dir, directives, cache, item_id="",
                       namespace: str = DEFAULT_NAMESPACE):
    """Replay the Dockerfile into a partial dir, then publish it atomically."""
    base_rootfs = ensure_prepared_base(sb, base, namespace)
    if base_rootfs is None:
        return None, DEFAULT_WORKDIR, f"rootfs-unavailable:{base}"

    partial = Path(f"{cache}.partial-{os.getpid()}-{uuid.uuid4().hex}")
    force_rmtree(partial)
    partial.parent.mkdir(parents=True, exist_ok=True)
    try:
        # Copy the base rootfs explicitly and attach without cloning, so the
        # partial dir survives for the atomic rename below (mirrors
        # _sandbox.ensure_os_rootfs's provisioning pattern).
        sb.clone_tree(base_rootfs, partial)
        ws = sb.Workspace.attach(partial)
        ok, workdir, build_env, note = _replay(ws, env_dir, directives, item_id)
        if not ok:
            force_rmtree(partial)
            return None, workdir, note
        (partial / WORKDIR_MARKER).write_text(workdir, encoding="utf-8")
        # Written under the same publication barrier as the workdir marker, so a
        # rootfs that exists always carries both or neither.
        write_env_marker(partial, build_env)
        force_rmtree(cache)
        partial.rename(cache)
        return cache, workdir, ""
    except Exception as e:  # noqa: BLE001
        force_rmtree(partial)
        return None, DEFAULT_WORKDIR, f"build-failed:{type(e).__name__}:{e}"
