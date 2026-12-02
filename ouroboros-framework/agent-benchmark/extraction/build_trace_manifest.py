"""Combine frozen trace exams and emit one manifest per role."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

BENCH_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BENCH_ROOT))

from adapters.common import hash_file  # noqa: E402

from extraction.build_trace_suite import VERSION, write  # noqa: E402

BENCHMARK_INPUTS = (
    "data/build_inputs/base_cases.json",
    "data/native_task_judge_v1/manifest.json",
    "data/scienceworld/task_judge_v1/manifest.json",
    "data/asset_contribution_v1/manifest.json",
)
# ScienceWorld enters the exam through its task-level Judge cases, not the stratified base set.
EXCLUDED_BASE_CASE_PREFIX = "data/scienceworld/trace_exams_v5/"
BENCHMARK_MANIFEST = "data/manifests/agent_benchmark.json"
BENCHMARK_INDEX = "data/manifests/agent_benchmark_index.json"


def _combine(
    root: Path, refs: list[str], *, exclude_prefix: str | None = None
) -> tuple[list[dict], list[dict], dict]:
    entries, snapshots, hashes, seen = [], [], {}, set()
    for ref in refs:
        path = root / ref
        manifest = json.loads(path.read_text())
        if hash_file(root / manifest["source_index_ref"]) != manifest["source_index_sha256"]:
            raise ValueError(f"source index changed: {ref}")
        snapshots.append({"manifest_ref": ref, "manifest_sha256": hash_file(path)})
        for entry in manifest["cases"]:
            if exclude_prefix and entry["case_ref"].startswith(exclude_prefix):
                continue
            case_path = root / entry["case_ref"]
            if entry["case_id"] in seen or hash_file(case_path) != entry["case_sha256"]:
                raise ValueError("duplicate or changed case")
            seen.add(entry["case_id"])
            entries.append(entry)
            oracle = case_path.parents[2] / "oracles" / entry["role"] / f"{entry['case_id']}.json"
            hashes[entry["case_id"]] = hash_file(oracle)
    entries.sort(key=lambda entry: (entry["role"], entry["case_id"]))
    return entries, snapshots, hashes


def _write_combined(
    root: Path, entries: list[dict], snapshots: list[dict], hashes: dict,
    *, manifest_id: str, manifest_ref: str, index_ref: str, indexer: str,
) -> None:
    write(root / index_ref, {"source_manifests": snapshots, "oracle_hashes": hashes})
    manifest = {
        "schema_version": 1,
        "manifest_id": manifest_id,
        "split": "dev",
        "seed": 0,
        "source_index_ref": index_ref,
        "source_index_sha256": hash_file(root / index_ref),
        "cases": entries,
        "build_versions": {
            "schema": 1,
            "indexer": indexer,
            "prompts": {role: VERSION for role in ("judge", "manager", "worker")},
        },
    }
    write(root / manifest_ref, manifest)
    for role in ("judge", "manager", "worker"):
        write(
            root / manifest_ref.replace(".json", f"_{role}.json"),
            {
                **manifest,
                "manifest_id": f"{manifest_id}-{role}",
                "cases": [entry for entry in entries if entry["role"] == role],
            },
        )


def build_benchmark(*, root: Path = BENCH_ROOT) -> dict:
    """The released exam: base cases, task-level Judge cases (ScienceWorld included) and asset-contribution cases."""
    outputs = [BENCHMARK_MANIFEST, BENCHMARK_INDEX] + [
        BENCHMARK_MANIFEST.replace(".json", f"_{role}.json") for role in ("judge", "manager", "worker")
    ]
    existing = [ref for ref in outputs if (root / ref).exists()]
    if existing:
        raise FileExistsError("refusing to overwrite benchmark manifests: " + ", ".join(existing))
    entries, snapshots, hashes = _combine(
        root, list(BENCHMARK_INPUTS), exclude_prefix=EXCLUDED_BASE_CASE_PREFIX
    )
    _write_combined(
        root, entries, snapshots, hashes,
        manifest_id="agent-benchmark",
        manifest_ref=BENCHMARK_MANIFEST,
        index_ref=BENCHMARK_INDEX,
        indexer=VERSION + "+native-task-judge-v1+scienceworld-task-judge-v1+asset-contribution-v1",
    )
    return {"manifest": BENCHMARK_MANIFEST, "cases_by_role": dict(Counter(e["role"] for e in entries))}


def build_manifest(refs: list[str], manifest_ref: str, *, root: Path = BENCH_ROOT) -> dict:
    """Combine any frozen sub-manifests into one manifest plus per-role manifests."""
    if (root / manifest_ref).exists():
        raise FileExistsError(f"refusing to overwrite manifest: {manifest_ref}")
    entries, snapshots, hashes = _combine(root, refs)
    _write_combined(
        root, entries, snapshots, hashes,
        manifest_id=Path(manifest_ref).stem.replace("_", "-"),
        manifest_ref=manifest_ref,
        index_ref=manifest_ref.replace(".json", "_index.json"),
        indexer=VERSION,
    )
    return {"manifest": manifest_ref, "cases_by_role": dict(Counter(e["role"] for e in entries))}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", action="store_true", required=True, help="build the released exam")
    parser.parse_args()
    print(json.dumps(build_benchmark(), sort_keys=True))
