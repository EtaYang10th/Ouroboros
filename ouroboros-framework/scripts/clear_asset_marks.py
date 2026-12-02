#!/usr/bin/env python
"""Zero the accumulated MARKERS on a dataset's asset pool, keeping the assets.

An asset pool holds two different kinds of state. The ASSETS themselves -- tool
code and schemas, skill instructions, memory content and its vector -- are the
thing that took a run to produce. The MARKERS on top of them -- usage/success/
useful/harmful counters, the memory retrieval score, harm notes, the governance
cadence counter -- are accumulated bookkeeping about how those assets performed.

This resets only the second kind, so a pool can be re-measured from a neutral
start without re-forging anything. Asset COUNTS never change: same tools, same
skills, same Qdrant points, same vectors, same content.

Default is a DRY RUN that prints what would change; ``--yes`` writes.

    # preview several pools
    python scripts/clear_asset_marks.py --dataset lifelong,skills --dataset appworld

    # actually clear
    python scripts/clear_asset_marks.py --dataset lifelong --yes

``--dataset`` may be repeated AND comma-separated; the two forms combine.
Paths and collection names are resolved through ouroboros.core.config, so
OURO_DATA_ROOT is honoured and a dataset's Qdrant alias is followed to the
collection it points at.

Deliberately NOT touched: ``created_at`` / ``last_accessed`` timestamps, memory
``content`` / ``embedding`` / ``tags`` / ``type`` / ``usage_mode`` /
``provenance`` / ``source_task_id``, tool identity and schemas, and the skills'
``abstract_embedding``. A tool entry's ``updated_at`` IS refreshed, matching
what the registry's own counter writers do.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
from pathlib import Path
from typing import Any, Optional

_FRAMEWORK_ROOT = Path(__file__).resolve().parents[1]
if str(_FRAMEWORK_ROOT) not in sys.path:
    sys.path.insert(0, str(_FRAMEWORK_ROOT))

from ouroboros.core.clock import now_iso  # noqa: E402
from ouroboros.core.config import (  # noqa: E402
    get_qdrant_collection,
    get_sea_dir,
    get_settings,
)
from ouroboros.core.schemas import Memory  # noqa: E402
from ouroboros.core.store_file import merge_write_json  # noqa: E402
from ouroboros.evolution.tool_registry import ToolEntry  # noqa: E402

logger = logging.getLogger("clear_asset_marks")

# Counters cleared on each tool registry entry. Everything else in the entry is
# the asset (id/name/description/code_path/schemas/dependencies/provenance/
# source/tags/created_at) and is preserved.
TOOL_COUNTERS: tuple[str, ...] = (
    "injected_count",
    "usage_count",
    "success_count",
    "failure_count",
    "useful_count",
    "harmful_count",
    "frozen_useful_count",
    "frozen_harmful_count",
)

# Counters cleared on each memory payload.
MEMORY_COUNTERS: tuple[str, ...] = (
    "access_count",
    "retrieved_count",
    "success_count",
    "failure_count",
    "useful_count",
    "harmful_count",
    "frozen_useful_count",
    "frozen_harmful_count",
    "amend_count",
)

# Counters cleared on each skill's meta.json.
SKILL_COUNTERS: tuple[str, ...] = (
    "usage_count",
    "retrieved_count",
    "useful_count",
    "harmful_count",
    "frozen_useful_count",
    "frozen_harmful_count",
)

# Pre-rename key names still sitting in on-disk records. The rename landed in
# code only, so a clearing pass is the moment to drop the stale key rather than
# carry a compatibility shim forever.
LEGACY_KEYS: tuple[str, ...] = ("core_count",)

POOLS = ("tools", "memory", "skills", "sweep")


def default_memory_score() -> float:
    """The Memory schema's own default, so the reset value cannot drift from it."""
    default = Memory.model_fields["score"].default
    return float(default)


def check_schema_coverage() -> list[str]:
    """Confirm every counter this script clears still exists, and warn about new ones.

    A counter added to the schema but not listed here would silently survive a
    clearing pass, which is the failure mode worth being noisy about.
    """
    problems: list[str] = []
    for label, fields, listed in (
        ("ToolEntry", ToolEntry.model_fields, TOOL_COUNTERS),
        ("Memory", Memory.model_fields, MEMORY_COUNTERS),
    ):
        for key in listed:
            if key not in fields:
                problems.append(f"{label}.{key} is cleared here but no longer in the schema")
        for key in fields:
            if key.endswith("_count") and key not in listed:
                problems.append(f"{label}.{key} looks like a counter but is not cleared")
    return problems


def cleared_tool_entry(entry: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    """Return (entry with counters zeroed and legacy keys dropped, changed?).

    ``updated_at`` IS refreshed: the registry's own writers bump it on every
    counter change, so leaving it at the last real usage would date the file to
    a state that no longer exists on disk.
    """
    out = dict(entry)
    changed = False
    for key in TOOL_COUNTERS:
        if out.get(key) != 0:
            changed = True
        out[key] = 0
    for key in LEGACY_KEYS:
        if key in out:
            del out[key]
            changed = True
    if changed:
        out["updated_at"] = now_iso()
    return out, changed


def clear_tools(dataset: str, *, apply: bool) -> dict[str, Any]:
    path = get_sea_dir(dataset) / "tools" / "registry.json"
    stat: dict[str, Any] = {"path": str(path), "exists": path.exists(), "entries": 0,
                            "changed": 0, "before": {}, "legacy_keys": 0}
    if not path.exists():
        return stat

    doc = json.loads(path.read_text(encoding="utf-8"))
    entries = doc.get("tools", []) if isinstance(doc, dict) else list(doc)
    stat["entries"] = len(entries)
    before = {key: 0 for key in TOOL_COUNTERS}
    before.update({key: 0 for key in LEGACY_KEYS})
    for entry in entries:
        for key in before:
            before[key] += int(entry.get(key) or 0)
        if any(key in entry for key in LEGACY_KEYS):
            stat["legacy_keys"] += 1
        _, changed = cleared_tool_entry(entry)
        if changed:
            stat["changed"] += 1
    stat["before"] = before

    if apply and stat["changed"]:
        def _mutate(current: Any) -> Any:
            records = current.get("tools", []) if isinstance(current, dict) else []
            cleaned = [cleared_tool_entry(r)[0] if isinstance(r, dict) else r for r in records]
            merged = dict(current) if isinstance(current, dict) else {}
            merged["tools"] = cleaned
            return merged

        merge_write_json(path, _mutate, default={"tools": []})
    return stat


def clear_skills(dataset: str, *, apply: bool) -> dict[str, Any]:
    """Zero every counter (and the harm notes) in each skill's meta.json.

    Rewrites only those keys through the merge writer, so the
    ``abstract_embedding`` is carried over verbatim from whatever is on disk.
    """
    skills_dir = get_sea_dir(dataset) / "skills"
    stat: dict[str, Any] = {"dir": str(skills_dir), "entries": 0, "changed": 0,
                            "before": {key: 0 for key in SKILL_COUNTERS}}
    cleared = {key: 0 for key in SKILL_COUNTERS}
    cleared["recent_harm_notes"] = []
    if not skills_dir.is_dir():
        return stat

    for meta_path in sorted(skills_dir.glob("*/meta.json")):
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            logger.warning(f"unreadable skill meta {meta_path}: {e}")
            continue
        stat["entries"] += 1
        for key in SKILL_COUNTERS:
            stat["before"][key] += int(meta.get(key) or 0)
        if all(int(meta.get(k) or 0) == 0 for k in SKILL_COUNTERS) and not meta.get(
            "recent_harm_notes"
        ):
            continue
        stat["changed"] += 1
        if apply:
            merge_write_json(
                meta_path,
                lambda doc: {**(doc if isinstance(doc, dict) else {}), **cleared},
                default={},
            )
    return stat


def clear_sweep_state(dataset: str, *, apply: bool) -> dict[str, Any]:
    """Zero the governance cadence counter in sweep_state.json.

    ``completed_count`` decides when the next periodic sweep fires, so a pool
    whose markers are gone but whose counter sits at 2528 would trip governance
    on the very next task against zero evidence.
    """
    path = get_sea_dir(dataset) / "sweep_state.json"
    stat: dict[str, Any] = {"path": str(path), "exists": path.exists(),
                            "changed": 0, "before": {"completed_count": 0}}
    if not path.exists():
        return stat
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        logger.warning(f"unreadable sweep_state {path}: {e}")
        return stat
    current = int((doc or {}).get("completed_count") or 0)
    stat["before"]["completed_count"] = current
    if current:
        stat["changed"] = 1
        if apply:
            merge_write_json(
                path,
                lambda d: {**(d if isinstance(d, dict) else {}), "completed_count": 0},
                default={},
            )
    return stat


def resolve_collection(client: Any, dataset: str) -> tuple[str, Optional[str]]:
    """Map a dataset to its LIVE collection name, following an alias if one exists.

    e.g. ``sea_memories_lifelong`` may be an alias for ``sea_memories_lifelong_rebuild``;
    payload writes must name the real collection, not the alias.
    """
    name = get_qdrant_collection("sea_memories", dataset)
    real = {c.name for c in client.get_collections().collections}
    if name in real:
        return name, name
    for alias in client.get_aliases().aliases:
        if alias.alias_name == name:
            return name, alias.collection_name
    return name, None


def _vector_fingerprint(vector: Any) -> Optional[str]:
    """Stable digest of a point's vector, for a before/after identity check."""
    if vector is None:
        return None
    if isinstance(vector, dict):
        items = sorted(vector.items())
        blob = json.dumps([[k, [repr(x) for x in v]] for k, v in items])
    else:
        blob = json.dumps([repr(x) for x in vector])
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def clear_memory(dataset: str, *, apply: bool, batch: int = 256) -> dict[str, Any]:
    """Reset the marker keys in every memory payload of a dataset's collection.

    Uses ``set_payload`` with an explicit key list, which merges into the stored
    payload. Vectors and every key not named here (content, embedding copy,
    created_at, source_task_id, tags, type, usage_mode, provenance) are never
    part of the request, so they cannot be disturbed. ``delete_payload`` removes
    the pre-rename key.
    """
    stat: dict[str, Any] = {"collection": None, "resolved": None, "exists": False,
                            "points": 0, "changed": 0, "legacy_keys": 0,
                            "before": {}, "sample": None}
    settings = get_settings()
    try:
        from qdrant_client import QdrantClient
        client = QdrantClient(host=settings.vector_store.host,
                              port=settings.vector_store.port)
    except Exception as e:  # noqa: BLE001
        logger.error(f"cannot reach Qdrant at {settings.vector_store.host}: {e}")
        stat["error"] = str(e)
        return stat

    name, resolved = resolve_collection(client, dataset)
    stat["collection"], stat["resolved"] = name, resolved
    if resolved is None:
        return stat
    stat["exists"] = True
    stat["points"] = client.count(resolved, exact=True).count
    reset_score = default_memory_score()
    before = {key: 0 for key in MEMORY_COUNTERS}
    before.update({key: 0 for key in LEGACY_KEYS})
    before["score_sum"] = 0.0
    before["score_off_default"] = 0
    before["promoted_to_skill"] = 0
    before["recent_harm_notes"] = 0

    dirty_ids: list[Any] = []
    legacy_ids: list[Any] = []
    offset = None
    while True:
        points, offset = client.scroll(resolved, limit=batch, offset=offset,
                                       with_payload=True, with_vectors=False)
        for point in points:
            payload = point.payload or {}
            for key in MEMORY_COUNTERS:
                before[key] += int(payload.get(key) or 0)
            for key in LEGACY_KEYS:
                before[key] += int(payload.get(key) or 0)
            score = float(payload.get("score", reset_score))
            before["score_sum"] += score
            off_default = abs(score - reset_score) > 1e-12
            if off_default:
                before["score_off_default"] += 1
            if payload.get("promoted_to_skill"):
                before["promoted_to_skill"] += 1
            if payload.get("recent_harm_notes"):
                before["recent_harm_notes"] += 1
            has_legacy = any(key in payload for key in LEGACY_KEYS)
            if has_legacy:
                legacy_ids.append(point.id)
            needs_reset = (
                off_default
                or has_legacy
                or bool(payload.get("promoted_to_skill"))
                or bool(payload.get("recent_harm_notes"))
                or any(int(payload.get(k) or 0) for k in MEMORY_COUNTERS)
                or any(k not in payload for k in MEMORY_COUNTERS)
            )
            if needs_reset:
                dirty_ids.append(point.id)
        if offset is None:
            break

    stat["before"] = before
    stat["changed"] = len(dirty_ids)
    stat["legacy_keys"] = len(legacy_ids)
    if not apply or not dirty_ids:
        return stat
    probe_id = dirty_ids[0]
    probe_before = client.retrieve(resolved, ids=[probe_id], with_vectors=True,
                                   with_payload=True)
    probe_vector = _vector_fingerprint(probe_before[0].vector) if probe_before else None
    probe_content = (probe_before[0].payload or {}).get("content") if probe_before else None

    cleared = {key: 0 for key in MEMORY_COUNTERS}
    cleared["score"] = reset_score
    cleared["promoted_to_skill"] = False
    cleared["promoted_into"] = ""
    cleared["recent_harm_notes"] = []

    for start in range(0, len(dirty_ids), batch):
        chunk = dirty_ids[start:start + batch]
        client.set_payload(collection_name=resolved, payload=cleared, points=chunk, wait=True)
    if legacy_ids:
        for start in range(0, len(legacy_ids), batch):
            chunk = legacy_ids[start:start + batch]
            client.delete_payload(collection_name=resolved, keys=list(LEGACY_KEYS),
                                  points=chunk, wait=True)

    probe_after = client.retrieve(resolved, ids=[probe_id], with_vectors=True,
                                  with_payload=True)
    after_vector = _vector_fingerprint(probe_after[0].vector) if probe_after else None
    after_content = (probe_after[0].payload or {}).get("content") if probe_after else None
    stat["sample"] = {
        "id": str(probe_id),
        "vector_sha256": probe_vector,
        "vector_unchanged": probe_vector == after_vector,
        "content_unchanged": probe_content == after_content,
    }
    return stat


def parse_datasets(values: list[str]) -> list[str]:
    """Flatten repeated and comma-separated --dataset values, preserving order."""
    out: list[str] = []
    for value in values:
        for piece in value.split(","):
            piece = piece.strip()
            if piece and piece not in out:
                out.append(piece)
    return out


def report_dataset(dataset: str, result: dict[str, Any], *, apply: bool) -> None:
    verb = "cleared" if apply else "would clear"
    tools, mem = result["tools"], result["memory"]
    skills, sweep = result["skills"], result["sweep"]

    print(f"\n--- {dataset} ---")
    if tools["exists"]:
        sums = " ".join(f"{k}={v}" for k, v in tools["before"].items() if v)
        print(f"  tools    : {tools['entries']} entries, {verb} {tools['changed']}"
              f"   before: {sums or 'all zero'}"
              + (f"   legacy-key entries: {tools['legacy_keys']}" if tools["legacy_keys"] else ""))
    else:
        print(f"  tools    : no registry.json at {tools['path']}")

    if mem["exists"]:
        b = mem["before"]
        avg = (b["score_sum"] / mem["points"]) if mem["points"] else 0.0
        sums = " ".join(f"{k}={b[k]}" for k in MEMORY_COUNTERS + LEGACY_KEYS if b.get(k))
        print(f"  memory   : {mem['collection']} -> {mem['resolved']}, {mem['points']} points, "
              f"{verb} {mem['changed']}")
        print(f"             before: avg_score={avg:.4f} off-default={b['score_off_default']} "
              f"{sums or 'counters all zero'} "
              f"harm_notes={b['recent_harm_notes']} promoted={b['promoted_to_skill']}")
        if mem.get("sample"):
            s = mem["sample"]
            print(f"             sample {s['id']}: vector_unchanged={s['vector_unchanged']} "
                  f"content_unchanged={s['content_unchanged']}")
    else:
        print(f"  memory   : collection {mem['collection']} not found (nothing to clear)")

    print(f"  skills   : {skills['entries']} meta.json, {verb} {skills['changed']}"
          f"   before: usage_count={skills['before']['usage_count']}")
    if sweep["exists"]:
        print(f"  sweep    : completed_count {sweep['before']['completed_count']} -> "
              f"{'0' if apply else '0 (pending)'}")
    else:
        print("  sweep    : no sweep_state.json (nothing to clear)")


def clear_dataset(dataset: str, *, apply: bool, pools: tuple[str, ...] = POOLS) -> dict[str, Any]:
    """Clear the selected marker pools for one dataset; returns per-pool stats."""
    empty = {"exists": False, "entries": 0, "changed": 0, "before": {},
             "path": "", "legacy_keys": 0, "points": 0, "collection": None,
             "resolved": None, "sample": None}
    result: dict[str, Any] = {name: dict(empty) for name in POOLS}
    if "tools" in pools:
        result["tools"] = {**empty, **clear_tools(dataset, apply=apply)}
    if "memory" in pools:
        result["memory"] = {**empty, **clear_memory(dataset, apply=apply)}
    if "skills" in pools:
        result["skills"] = {**empty, **clear_skills(dataset, apply=apply)}
    if "sweep" in pools:
        result["sweep"] = {**empty, **clear_sweep_state(dataset, apply=apply)}
    return result


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Zero accumulated asset markers for one or more datasets "
                    "(dry-run unless --yes).",
    )
    parser.add_argument("--dataset", action="append", required=True, metavar="NAME",
                        help="Dataset whose pool to clear. Repeatable and/or "
                             "comma-separated (--dataset a,b --dataset c).")
    parser.add_argument("--pools", default=",".join(POOLS),
                        help=f"Comma-separated subset of {','.join(POOLS)} (default: all).")
    parser.add_argument("--yes", action="store_true",
                        help="Actually write. Without it nothing is modified.")
    parser.add_argument("--json", dest="as_json", action="store_true",
                        help="Also emit the raw per-dataset stats as JSON.")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    datasets = parse_datasets(args.dataset)
    pools = tuple(p.strip() for p in args.pools.split(",") if p.strip())
    unknown = [p for p in pools if p not in POOLS]
    if unknown:
        parser.error(f"unknown pool(s) {unknown}; choose from {list(POOLS)}")

    for problem in check_schema_coverage():
        logger.warning(problem)

    mode = "APPLY (writing)" if args.yes else "DRY RUN (no writes)"
    print(f"clear_asset_marks: {mode}")
    print(f"  datasets: {', '.join(datasets)}")
    print(f"  pools   : {', '.join(pools)}")
    print(f"  score reset value: {default_memory_score()}")

    stats = {}
    for dataset in datasets:
        stats[dataset] = clear_dataset(dataset, apply=args.yes, pools=pools)
        report_dataset(dataset, stats[dataset], apply=args.yes)

    if args.as_json:
        print("\nJSON:")
        print(json.dumps(stats, indent=2, default=str))
    if not args.yes:
        print("\nNothing was written. Re-run with --yes to apply.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
