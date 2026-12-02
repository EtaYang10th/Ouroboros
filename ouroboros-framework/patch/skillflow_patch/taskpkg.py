"""SkillFlow task packages: the layout translation and the base-image rewrite.

Shared by the loader, the seed tool and the offline verifier, so all three agree
on where a task's build context, verifier and reference solution live without a
second source of truth.

Two facts about SkillFlow need translating before the framework's Dockerfile
replay engine (:mod:`ouroboros.core.taskenv`) can build a task:

1. DIRECTORY NAMES. SkillFlow ships ``tests/`` and ``solution/`` where the engine
   and this patch's grader expect ``verifier/`` and ``oracle/``, and
   ``instruction.md`` where SkillsBench has a front-mattered ``task.md``. The
   instruction/budget half is read straight from the source package
   (:func:`read_instruction`, :func:`timeouts`); the grading half is resolved by
   :func:`verifier_dir` / :func:`oracle_dir`, which point INTO the source package
   rather than copying it. Duplicating 5MB of answer keys per task buys nothing
   and gives a stale copy a chance to be graded.

2. THE BASE IMAGE DOES NOT EXIST. All 166 Dockerfiles start
   ``FROM skillevlove/harbor-cli-openhands:ubuntu24.04``, which is not published:
   the registry returns 401, the Hub API 404, and that account has no public
   repositories. It is not needed either — it only preinstalls vendor coding CLIs
   (claude-code / qwen-code / gemini-cli / codex / kimi-cli), and Ouroboros IS the
   agent. So the FROM line is rewritten to ``ubuntu:24.04`` (measured: 16/16
   probe tasks build and their oracles score, 12 of 16 reward=1 with the other 4
   failing on an upstream oracle bug rather than the sandbox).

   The rewrite must NOT be done by editing the dataset in place, and it cannot be
   done at build time either: ``taskenv.context_digest`` hashes the build context
   to key the rootfs cache, so the bytes that get hashed have to be the bytes that
   get built, and they have to be STABLE across processes or every run rebuilds
   from scratch. Hence :func:`ensure_shim`: a mirror of ``environment/`` under
   ``.sea/skillflow/shimmed/`` whose Dockerfile carries the rewritten FROM and
   whose payload files are HARDLINKS to the originals.

Why hardlinks: the payload is 1.6GB across 859 files (image scans, xlsx fixtures)
and the mirror lives on the same filesystem as the dataset, so linking costs
inodes and nothing else. A cross-device shim root degrades to a copy rather than
failing — correctness first, and the fallback is what makes
``OURO_SKILLFLOW_SHIM_DIR`` usable on local scratch.

The mirror is regenerated when the source is newer than the recorded stamp
(:func:`_source_stamp`), so editing a task package is picked up while a repeated
run pays one stat walk. It carries ONLY ``environment/`` — never ``tests/`` or
``solution/`` — so nothing under the shim can leak an expected value into a build
context the agent can read.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
from pathlib import Path

logger = logging.getLogger(__name__)

#: Directory names, SkillFlow -> what this patch's grader asks for.
SOURCE_ENV_DIR = "environment"
SOURCE_VERIFIER_DIR = "tests"
SOURCE_ORACLE_DIR = "solution"
SOURCE_INSTRUCTION = "instruction.md"
SOURCE_MANIFEST = "task.toml"

#: Per-family difficulty order, easiest first. The file upstream ships next to a
#: family's task directories; it is the benchmark's core protocol, not metadata.
RANKING_FILE = "ALL_TASK_DIFFICULTY_RANKING.json"

#: The published stand-in for SkillFlow's unpublished base. Deliberately one of
#: ``taskenv.SUPPORTED_BASES`` and deliberately NOT added to that tuple: widening
#: the whitelist with an image that cannot be pulled would turn "this base is
#: unbuildable" from an infra-skip into a build that fails halfway.
SHIM_BASE_IMAGE = "ubuntu:24.04"

#: Overrides where the rewritten build contexts are mirrored. Point it at local
#: scratch to keep the project mount clean; the mirror then costs a real copy,
#: because hardlinks do not cross filesystems.
SHIM_DIR_ENV = "OURO_SKILLFLOW_SHIM_DIR"

#: Records which source tree a mirror was built from, so a stale one is rebuilt
#: instead of silently graded.
_STAMP_FILE = ".ouro_skillflow_shim.json"

_ITEM_SEP = "__"


def item_id(family: str, task: str) -> str:
    """``<family>__<task>`` — unique across the suite.

    Task directory names are only unique WITHIN a family upstream (several
    families ship a ``harbor_gdpval_*``), and item_id keys the trajectory file,
    the rootfs cache and the workspace, so a collision would have two tasks
    grading each other's artifact.
    """
    return f"{family}{_ITEM_SEP}{task}"


def split_item_id(value: str) -> tuple[str, str]:
    """``<family>__<task>`` back into its parts, ("", "") if it is not one.

    Split from the RIGHT: family names contain ``-`` and ``&`` but the separator
    appears once, while task names may contain ``_`` runs.
    """
    text = str(value or "")
    if _ITEM_SEP not in text:
        return "", ""
    family, _, task = text.partition(_ITEM_SEP)
    return family, task


def source_dir(tasks_root: Path | str, family: str, task: str) -> Path:
    """The upstream task package: instruction, environment, tests, solution."""
    return Path(tasks_root) / family / task


def verifier_dir(source: Path | str) -> Path:
    """This task's grading suite, INSIDE the source package (``tests/``)."""
    return Path(source) / SOURCE_VERIFIER_DIR


def oracle_dir(source: Path | str) -> Path:
    """This task's reference solution, INSIDE the source package (``solution/``)."""
    return Path(source) / SOURCE_ORACLE_DIR


def read_instruction(source: Path | str) -> str:
    """The task statement (``instruction.md``), or "" when it is missing.

    No frontmatter to split, unlike SkillsBench's ``task.md``: SkillFlow keeps
    the machine-readable half in ``task.toml`` (see :func:`timeouts`).
    """
    path = Path(source) / SOURCE_INSTRUCTION
    try:
        return path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return ""


def timeouts(source: Path | str, agent_default: float,
             verifier_default: float) -> tuple[float, float]:
    """``([agent].timeout_sec, [verifier].timeout_sec)`` from ``task.toml``.

    Upstream declares 1800s for the agent on every task and 300 or 600 for the
    verifier. A malformed or absent manifest degrades to the caller's defaults:
    losing the task entirely would cost more than running it on a fallback budget.
    """
    data = read_manifest(source)

    def _pick(section: str, default: float) -> float:
        block = data.get(section)
        if not isinstance(block, dict):
            return float(default)
        try:
            value = float(block.get("timeout_sec"))
        except (TypeError, ValueError):
            return float(default)
        return value if value > 0 else float(default)

    return _pick("agent", agent_default), _pick("verifier", verifier_default)


def read_manifest(source: Path | str) -> dict:
    """``task.toml`` as a dict, ``{}`` if absent or unparseable.

    ``tomllib`` is stdlib from 3.11 and this framework's floor is 3.11, so there
    is no third-party TOML dependency to carry.
    """
    path = Path(source) / SOURCE_MANIFEST
    try:
        import tomllib

        with path.open("rb") as handle:
            data = tomllib.load(handle)
    except (OSError, ValueError, ImportError):
        return {}
    except Exception:  # noqa: BLE001 — tomllib.TOMLDecodeError subclasses ValueError
        return {}
    return data if isinstance(data, dict) else {}


def metadata(source: Path | str) -> dict[str, str]:
    """``[metadata]`` fields worth keeping for analysis (difficulty, category)."""
    block = read_manifest(source).get("metadata")
    if not isinstance(block, dict):
        return {}
    return {
        "difficulty": str(block.get("difficulty") or ""),
        "category": str(block.get("category") or ""),
    }


def shim_root() -> Path:
    """Where rewritten build contexts are mirrored.

    Defaults inside this dataset's own asset dir, which is on the same filesystem
    as the dataset, so the mirror is hardlinks. It is REGENERABLE, which is what
    makes it safe to keep somewhere ``--reset`` will delete: the next load
    rebuilds it byte-identically, so the rootfs cache still hits.
    """
    explicit = str(os.environ.get(SHIM_DIR_ENV, "") or "").strip()
    if explicit:
        return Path(explicit).expanduser()
    from ouroboros.core.config import get_sea_dir

    return get_sea_dir("skillflow") / "shimmed"


def rewrite_from(dockerfile_text: str, base_image: str = SHIM_BASE_IMAGE) -> str:
    """Replace the ``FROM`` line's image with ``base_image``.

    Only the image reference moves; every other directive is preserved verbatim,
    because the rest of the Dockerfile is what the task is actually made of.
    SkillFlow is single-stage throughout, so there is exactly one FROM to rewrite.
    """
    out: list[str] = []
    for line in (dockerfile_text or "").splitlines():
        if line.strip().upper().startswith("FROM "):
            out.append(f"FROM {base_image}")
        else:
            out.append(line)
    return "\n".join(out) + "\n"


def _source_stamp(env_dir: Path) -> dict:
    """Identity of a source build context: file count, bytes, newest mtime.

    Stat-only. Enough to notice an edited or re-downloaded task package without
    re-hashing 1.6GB on every load; the authoritative content hash is
    ``taskenv.context_digest``, computed on the MIRROR, which is what keys the
    rootfs cache.
    """
    files = 0
    total = 0
    newest = 0.0
    for path in sorted(env_dir.rglob("*")):
        try:
            st = path.lstat()
        except OSError:
            continue
        files += 1
        total += st.st_size
        newest = max(newest, st.st_mtime)
    return {"files": files, "bytes": total, "mtime": round(newest, 3),
            "base_image": SHIM_BASE_IMAGE, "source": str(env_dir)}


def _mirror(env_dir: Path, dest: Path) -> None:
    """Hardlink the build context into ``dest``, then rewrite its Dockerfile.

    Hardlinks because the payload is 1.6GB of fixtures that nothing mutates: the
    replay COPIES out of this directory into a rootfs and never writes back. A
    cross-device destination cannot be linked, so it is copied instead —
    correctness over the saving.
    """
    shutil.rmtree(dest, ignore_errors=True)
    dest.mkdir(parents=True, exist_ok=True)
    for src in sorted(env_dir.rglob("*")):
        target = dest / src.relative_to(env_dir)
        if src.is_dir() and not src.is_symlink():
            target.mkdir(parents=True, exist_ok=True)
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(src, target)
        except OSError:
            # Different filesystem, or a symlink: copy2 handles both, and
            # follow_symlinks=False keeps a link a link.
            shutil.copy2(src, target, follow_symlinks=False)
    df = dest / "Dockerfile"
    if df.is_file():
        text = df.read_text(encoding="utf-8", errors="replace")
        # Unlinked first: the hardlink shares an inode with the DATASET's own
        # Dockerfile, so writing through it would edit the source tree.
        df.unlink()
        df.write_text(rewrite_from(text), encoding="utf-8")


def ensure_shim(source: Path | str, item: str,
                root: Path | None = None) -> tuple[Path | None, str]:
    """The buildable task dir for ``item``: ``(<shim>/<item>, "")`` or ``(None, err)``.

    Idempotent. The mirror is rebuilt only when the source's stat stamp differs
    from the one recorded beside it, so a repeat run pays one stat walk of the
    source and the rootfs cache keeps hitting (the digest is computed on bytes
    that did not change).

    Returns an error string instead of raising: one unbuildable package must not
    take the other 165 with it, and the caller reports it as an infra-skip.
    """
    source = Path(source)
    env_dir = source / SOURCE_ENV_DIR
    if not (env_dir / "Dockerfile").is_file():
        return None, f"no-dockerfile:{item}"

    dest = (Path(root) if root is not None else shim_root()) / item
    stamp_path = dest / _STAMP_FILE
    want = _source_stamp(env_dir)
    try:
        have = json.loads(stamp_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        have = None
    if have == want:
        return dest / SOURCE_ENV_DIR, ""

    try:
        _mirror(env_dir, dest / SOURCE_ENV_DIR)
        # Written LAST, so an interrupted mirror has no stamp and is rebuilt
        # rather than being trusted as complete.
        stamp_path.write_text(json.dumps(want, sort_keys=True), encoding="utf-8")
    except OSError as exc:
        shutil.rmtree(dest, ignore_errors=True)
        return None, f"shim-failed:{item}:{exc}"
    logger.info(
        f"skillflow: mirrored {item}'s build context ({want['files']} files, "
        f"{want['bytes'] / 1024 ** 2:.1f}MB) with FROM rewritten to "
        f"{SHIM_BASE_IMAGE}."
    )
    return dest / SOURCE_ENV_DIR, ""


def task_dir_for(source: Path | str, item: str,
                 root: Path | None = None) -> tuple[Path | None, str]:
    """The directory to hand ``taskenv.ensure_task_rootfs``, or an error.

    ``ensure_task_rootfs`` looks for ``<task_dir>/environment``, so what it needs
    is the mirror's PARENT — the shim dir itself.
    """
    env_dir, err = ensure_shim(source, item, root)
    if env_dir is None:
        return None, err
    return env_dir.parent, ""


def read_ranking(family_dir: Path | str) -> list[str]:
    """A family's task ids, easiest first. ``[]`` when the file is absent.

    The order IS the experiment: this benchmark measures whether a skill learned
    on an easy task transfers to a harder one in the same family, so a family run
    out of order (or with a hole in it) is not the protocol.
    """
    path = Path(family_dir) / RANKING_FILE
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    if not isinstance(data, list):
        return []
    return [str(x).strip() for x in data if str(x).strip()]
