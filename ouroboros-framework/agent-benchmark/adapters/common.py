"""Shared, deterministic primitives for source indexing."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1
SOURCES = ("lifelong", "skillsbench", "appworld", "past", "skillflow")


def canonical_bytes(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode(
        "utf-8"
    )


def hash_record(value: Any) -> str:
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def relative_ref(path: Path, repo_root: Path) -> str:
    """Return a portable repo-relative reference, rejecting paths outside the repo."""
    return path.resolve().relative_to(repo_root.resolve()).as_posix()


def stable_id(source: str, *parts: str) -> str:
    """Opaque ID avoids leaking source task names into future public cases."""
    if source not in SOURCES:
        raise ValueError(f"unknown source: {source}")
    return f"ep:{hash_record([source, *parts])}"


def case_id(episode_id: str, role: str, case_family: str, version: str) -> str:
    if not episode_id.startswith("ep:") or role not in {"judge", "manager", "worker"}:
        raise ValueError("invalid episode or role")
    return f"case:{hash_record([episode_id, role, case_family, version])}"


def asset_id(kind: str, content: bytes) -> str:
    if kind not in {"memory", "skill", "tool"}:
        raise ValueError(f"unknown asset kind: {kind}")
    return f"asset:{kind}:{hashlib.sha256(content).hexdigest()[:16]}"


@dataclass(frozen=True)
class TaskRef:
    task_id: str
    task_path: str
    task_sha256: str
    family_id: str | None = None
    locator: str | None = None
    environment_refs: tuple[str, ...] = ()
    verifier_kind: str = "none"
    missing_reasons: tuple[str, ...] = ()


def make_task(
    repo_root: Path,
    task_id: str,
    path: Path,
    *,
    family_id: str | None = None,
    locator: str | None = None,
    environment_refs: tuple[str, ...] = (),
    verifier_kind: str = "none",
    missing_reasons: tuple[str, ...] = (),
) -> TaskRef:
    return TaskRef(
        task_id=task_id,
        task_path=relative_ref(path, repo_root),
        task_sha256=hash_file(path),
        family_id=family_id,
        locator=locator,
        environment_refs=environment_refs,
        verifier_kind=verifier_kind,
        missing_reasons=missing_reasons,
    )
