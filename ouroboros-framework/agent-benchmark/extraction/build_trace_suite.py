"""Build small role exams and confidence records from existing frozen traces."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

BENCH_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = BENCH_ROOT.parents[2]  # agent-benchmark -> ouroboros-framework -> code -> project root
sys.path.insert(0, str(BENCH_ROOT))

from adapters.common import (  # noqa: E402
    SOURCES,
    canonical_bytes,
    case_id,
    hash_file,
    hash_record,
)
from scoring.attribution_evidence import (  # noqa: E402
    history_is_validated,
    mechanism_history_summary,
)

from extraction.trace_evidence import (  # noqa: E402
    extract_assets,
    scrub,
    visible_actions,
)

VERSION = "trace-exams-v1"


def write(path: Path, value: object) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(canonical_bytes(value) + b"\n")
    return hash_file(path)


def public_assets(assets: list[dict]) -> list[dict]:
    return [{key: asset[key] for key in ("asset_id", "kind", "text")} for asset in assets]


def case(episode: str, role: str, family: str, public: dict, *, version: str = VERSION) -> dict:
    return {
        "schema_version": 1,
        "case_id": case_id(episode, role, family, version),
        "episode_id": episode,
        "role": role,
        "split": "dev",
        "case_family": family,
        "prompt_version": version,
        "public_input": public,
        "input_sha256": hash_record(public),
    }


def base_oracle(value: dict, source: str, provenance: dict, *, version: str = VERSION) -> dict:
    return {
        "schema_version": 1,
        "case_id": value["case_id"],
        "episode_id": value["episode_id"],
        "role": value["role"],
        "fact": {
            "gradeability": "strict",
            "verifier_kind": "local_trace_contract",
            "verifier_status": "pass",
            "constraint_results": [],
            "evidence_refs": [],
            "exclusion_reasons": [],
        },
        "attribution": [],
        "targets": {},
        "construction": {
            "rule_version": version,
            "seed": 0,
            "sampling_pool_id": source + "_existing_traces",
            "input_hashes": provenance,
            "source": source,
        },
    }


def judge_schema() -> dict:
    cited = {
        "type": "object",
        "properties": {"asset_id": {"type": "string"}, "evidence": {"type": "string"}},
        "required": ["asset_id", "evidence"],
        "additionalProperties": False,
    }
    constraint = {
        "type": "object",
        "properties": {
            "constraint_id": {"type": "string"},
            "satisfied": {"type": "boolean"},
            "evidence": {"type": "string"},
        },
        "required": ["constraint_id", "satisfied", "evidence"],
        "additionalProperties": False,
    }
    return {
        "type": "object",
        "properties": {
            "subtask_outcome": {"type": "string", "enum": ["success", "failure", "uncertain"]},
            "diagnosis": {"type": "string"},
            "diagnosis_claims": {
                "type": "object",
                "properties": {
                    "outcome": {"type": "string", "enum": ["success", "failure", "uncertain"]}
                },
                "required": ["outcome"],
                "additionalProperties": False,
            },
            "useful_assets": {"type": "array", "items": cited},
            "harmful_assets": {"type": "array", "items": cited},
            "neutral_assets": {"type": "array", "items": {"type": "string"}},
            "constraints": {"type": "array", "items": constraint},
            "confidence": {"type": "number", "minimum": 0, "maximum": 1},
        },
        "required": [
            "subtask_outcome",
            "diagnosis",
            "diagnosis_claims",
            "useful_assets",
            "harmful_assets",
            "neutral_assets",
            "constraints",
            "confidence",
        ],
        "additionalProperties": False,
    }


def save_case(root: Path, value: dict, oracle: dict, entries: list[dict]) -> None:
    path = root / "cases" / value["role"] / f"{value['case_id']}.json"
    entries.append(
        {
            "case_id": value["case_id"],
            "role": value["role"],
            "case_ref": path.relative_to(BENCH_ROOT).as_posix(),
            "case_sha256": write(path, value),
        }
    )
    write(root / "oracles" / value["role"] / f"{value['case_id']}.json", oracle)


def oracle_hashes(root: Path, entries: list[dict]) -> dict:
    hashes = {
        entry["case_id"]: hash_file(root / "oracles" / entry["role"] / f"{entry['case_id']}.json")
        for entry in entries
    }
    path = root / "oracles/integrity.json"
    previous = json.loads(path.read_text()) if path.is_file() else {}
    write(path, {**previous, **hashes})
    return hashes


@lru_cache(maxsize=8)
def _history_source(ref: str, digest: str) -> dict:
    path = (REPO_ROOT / ref).resolve()
    if not path.is_relative_to(REPO_ROOT.resolve()):
        raise ValueError("history source escapes repository")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("history source byte hash changed")
    return json.loads(raw)


def _freeze_history_proof(record: dict, root: Path, cache: dict) -> dict:
    key = (
        "proof",
        record["source_trace_sha256"],
        record["source_csv_sha256"],
        record["subtask_index"],
        record["item_hash"],
    )
    if key not in cache:
        trace = _history_source(record["source_trace_ref"], record["source_trace_sha256"])
        raw = trace["subtask_records"][record["subtask_index"]]
        item = record["source_item_id"]
        start = (raw.get("raw_io") or {}).get("start_input") or {}
        proof = {
            "schema_version": 1,
            "item_hash": record["item_hash"],
            "family_id": record["family_id"],
            "observed_at": record["observed_at"],
            "provenance": {
                name: record[name]
                for name in ("source_trace_sha256", "source_csv_sha256", "subtask_index")
            },
            "ground_truth": {"gt_policy": record["gt_policy"]},
            "payload": {
                "assets": public_assets(extract_assets(raw, item)),
                "actions": visible_actions(raw, item),
                "original_input": scrub(start.get("user", ""), item),
                "original_system": scrub(start.get("system", ""), item),
            },
        }
        path = root / "history_proofs" / (hash_record(proof) + ".json")
        cache[key] = {
            "proof_ref": path.relative_to(BENCH_ROOT).as_posix(),
            "proof_sha256": write(path, proof),
        }
    return {
        name: value
        for name, value in record.items()
        if name not in {"source_trace_ref", "source_item_id", "gt_policy"}
    } | cache[key]


def _history(
    item: dict,
    target: dict,
    records: list[dict],
    root: Path,
    cache: dict,
    exposures: dict | None = None,
) -> None:
    mechanism = item.get("mechanism_evidence")
    if not mechanism:
        return
    earlier = [
        record
        for record in records
        if record["item_hash"] != target["item_hash"]
        and record["observed_at"] < target["observed_at"]
        and record["scope"] == mechanism["scope"]
    ]
    by_item = defaultdict(list)
    for record in earlier:
        by_item[record["item_hash"]].append(record)
    resolved = []
    conflicts = 0
    for group in by_item.values():
        if len({record["label"] for record in group}) == 1:
            resolved.append(
                min(group, key=lambda record: (record["observed_at"], hash_record(record)))
            )
        else:
            conflicts += 1
    resolved.sort(key=lambda record: record["item_hash"])
    if not resolved:
        return
    resolved = [_freeze_history_proof(record, root, cache) for record in resolved]
    count_key = tuple(
        Counter(record["label"] for record in resolved)[label]
        for label in ("useful", "harmful", "neutral")
    )
    if count_key not in cache:
        cache[count_key] = mechanism_history_summary(resolved)
    summary = {
        **cache[count_key],
        "distinct_tasks": len(resolved),
        "distinct_families": len({record["family_id"] for record in resolved}),
    }
    document = {
        "asset_id": item["asset_id"],
        "scope": mechanism["scope"],
        "reference_time": target["observed_at"],
        "target_item_hash": target["item_hash"],
        "records": resolved,
        "excluded_conflicting_tasks": conflicts,
    }
    if exposures is not None:
        observed = [
            {"item_hash": key, "observed_at": value}
            for key, value in sorted(exposures.items())
            if key != target["item_hash"] and value < target["observed_at"]
        ]
        document["exposures"] = observed
        document["coverage"] = {
            "observed_tasks": len(observed),
            "resolved_tasks": len(resolved),
            "conflicting_tasks": conflicts,
            "unresolved_tasks": len(observed) - len(resolved) - conflicts,
        }
    path = root / "history" / f"{hash_record(document)}.json"
    digest = write(path, document)
    item["history_evidence"] = {
        **summary,
        "history_ref": path.relative_to(BENCH_ROOT).as_posix(),
        "history_sha256": digest,
        "target_item_hash": target["item_hash"],
        "as_of": target["observed_at"],
        "same_task_excluded": True,
    }
    if "coverage" in document:
        item["history_evidence"]["coverage"] = document["coverage"]
    item["historically_validated"] = True
    item["historically_validated"] = history_is_validated(item)
    item["posterior_probability"] = summary[
        "posterior_positive" if item["label"] == "useful" else "posterior_negative"
    ]
    item["confidence_interval"] = summary["posterior_interval"]


def build_golden(*, limit: int = 120, scan_limit: int = 0) -> dict:
    """Retired: the private CSV-labelled source this builder served is no longer
    part of the benchmark. Kept as a stub so imports keep resolving; every
    public source is built with build_source_microtasks.py."""
    raise SystemExit("build_golden is retired; use build_source_microtasks.py.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=SOURCES, default=SOURCES[0])
    parser.add_argument("--limit", type=int, default=120)
    parser.add_argument("--scan-limit", type=int, default=0)
    parser.parse_args()
    raise SystemExit("Source microtasks are built with build_source_microtasks.py.")


if __name__ == "__main__":
    main()
