"""Audit frozen role cases before calling a manifest a benchmark release.

Labels are claims: strict attribution requires reproducible interventions,
while mechanism attribution must anchor adopted rules to frozen assets and
actions. Task results and historical Judge verdicts alone establish neither.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Any

import jsonschema

BENCH_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = BENCH_ROOT.parents[2]  # agent-benchmark -> ouroboros-framework -> code -> project root
if str(BENCH_ROOT) not in sys.path:
    sys.path.insert(0, str(BENCH_ROOT))

from adapters.common import SOURCES, canonical_bytes, hash_file, hash_record  # noqa: E402
from scoring.attribution_evidence import (  # noqa: E402
    history_is_validated,
    mechanism_history_summary,
    mechanism_label,
    validated_attribution,
)
from scoring.evidence_integrity import (  # noqa: E402
    HistoryProofAudit,
    mechanism_evidence_issues,
    validate_history_proof,
)

ROLES = ("judge", "manager", "worker")
SOURCE_ROLES = {source: ROLES for source in SOURCES}
SOURCE_ROLES["scienceworld"] = ("judge",)
# Their delivered memories never name a called operation, so no asset-contribution Manager case exists.
SOURCE_ROLES["skillflow"] = ("judge", "worker")
SOURCE_ROLES["skillsbench"] = ("judge", "worker")
SCIENCEWORLD_TASK_JUDGE_RULE = "scienceworld-task-judge-v1-hard-success-per-type"
MIN_GRADEABLE_PER_SOURCE_ROLE = 5
MIN_GRADEABLE_PER_ROLE = 30
REQUIRED_CAPABILITIES = (
    "judge_outcome",
    "judge_diagnosis_consistency",
    "judge_long_useful_location",
    "judge_long_harmful_location",
    "judge_useful",
    "judge_harmful",
    "judge_stable_useful",
    "judge_stable_harmful",
    "judge_constraints",
    "judge_evidence_support",
    "manager_must_select",
    "manager_must_not_select",
    "manager_harm_avoidance",
    "manager_selection_count",
    "worker_asset_following",
    "worker_terminal_state",
    "worker_constraints",
)
FORBIDDEN_PUBLIC_KEYS = {
    "oracle",
    "ground_truth",
    "answer_key",
    "solution",
    "verifier_result",
    "asset_verdicts",
    "expected_signal",
    "history_mode",
    "target_actions",
    "target_state_assertions",
    "must_select",
    "must_not_select",
    "native_score",
    "native_done",
    "raw_jvm_score",
    "stop_reason",
    "verifier_score",
}


def _read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


@lru_cache(maxsize=8)
def _scienceworld_metrics_index(path_ref: str, expected_hash: str) -> tuple[str, dict, set] | None:
    path = Path(path_ref)
    if not path.is_file() or hash_file(path) != expected_hash:
        return None
    metrics = _read(path)
    by_item = {}
    duplicates = set()
    for row in metrics.get("items", []):
        item_id = row.get("item_id")
        if item_id in by_item:
            duplicates.add(item_id)
        else:
            by_item[item_id] = row
    return metrics.get("scorer", ""), by_item, duplicates


def _schema(name: str) -> dict[str, Any]:
    return _read(BENCH_ROOT / "schemas" / f"{name}.schema.json")


def _within(root: Path, ref: str) -> Path:
    path = (root / ref).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError(f"reference escapes benchmark root: {ref}")
    return path


def _public_key_leaks(value: Any, location: str = "public_input") -> list[str]:
    leaks: list[str] = []
    if isinstance(value, dict):
        for key, child in value.items():
            path = f"{location}.{key}"
            if path == "public_input.output_schema":
                # The answer contract names fields the role writes, e.g. asset_verdicts; it holds no data.
                continue
            if key.lower() in FORBIDDEN_PUBLIC_KEYS or key.lower().startswith("raw_jvm_"):
                leaks.append(path)
            leaks.extend(_public_key_leaks(child, path))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            leaks.extend(_public_key_leaks(child, f"{location}[{index}]"))
    return leaks


def _pair_issues(pair: dict[str, Any], label: str, asset: str) -> list[str]:
    required = (
        "asset_id",
        "source_task_hash",
        "state_hash",
        "worker_hash",
        "verifier_hash",
        "other_assets_hash",
        "seed",
        "worker_deterministic",
        "present_trace_ref",
        "present_trace_sha256",
        "absent_trace_ref",
        "absent_trace_sha256",
        "verifier_ref",
        "present_success",
        "absent_success",
        "present_constraints_ok",
        "absent_constraints_ok",
        "trajectory_aligned",
        "replay_hash",
    )
    missing = [key for key in required if key not in pair]
    if missing:
        return ["pair_missing:" + ",".join(missing)]
    problems = []
    if pair["asset_id"] != asset:
        problems.append("pair_asset_mismatch")
    if not pair["trajectory_aligned"]:
        problems.append("trajectory_alignment_failed")
    if (
        pair["worker_deterministic"]
        and label == "useful"
        and not (
            pair["present_success"] is True
            and pair["absent_success"] is False
            and pair["present_constraints_ok"] is True
        )
    ):
        problems.append("useful_pair_direction_invalid")
    if (
        pair["worker_deterministic"]
        and label == "harmful"
        and not (
            pair["present_success"] is False
            and pair["absent_success"] is True
            or pair["present_constraints_ok"] is False
            and pair["absent_constraints_ok"] is True
        )
    ):
        problems.append("harmful_pair_direction_invalid")
    return problems


def _intervention_artifact_issues(pair: dict[str, Any], root: Path) -> list[str]:
    issues: list[str] = []
    expected_replay_hash = hash_record(
        {key: value for key, value in pair.items() if key != "replay_hash"}
    )
    if pair.get("replay_hash") != expected_replay_hash:
        issues.append("intervention_record_hash_mismatch")
    for condition in ("present", "absent"):
        ref = pair.get(f"{condition}_trace_ref")
        expected_hash = pair.get(f"{condition}_trace_sha256")
        if not isinstance(ref, str):
            issues.append(f"{condition}_trace_ref_missing")
            continue
        path = _within(root, ref)
        parts = path.relative_to(root.resolve()).parts
        if not (
            parts and parts[0] == "data" and "interventions" in parts and path.suffix == ".json"
        ):
            issues.append(f"{condition}_trace_not_private")
            continue
        if not path.is_file() or hash_file(path) != expected_hash:
            issues.append(f"{condition}_trace_hash_mismatch")
            continue
        try:
            branch = _read(path)
            jsonschema.validate(branch, _schema("intervention_run"))
        except (ValueError, jsonschema.ValidationError) as exc:
            issues.append(f"{condition}_trace_invalid:{exc}")
            continue
        for key in (
            "asset_id",
            "source_task_hash",
            "state_hash",
            "worker_hash",
            "verifier_hash",
            "other_assets_hash",
            "seed",
            "worker_deterministic",
        ):
            if branch[key] != pair[key]:
                issues.append(f"{condition}_trace_{key}_mismatch")
        if branch["condition"] != condition:
            issues.append(f"{condition}_trace_condition_mismatch")
        if branch["success"] != pair[f"{condition}_success"]:
            issues.append(f"{condition}_trace_success_mismatch")
        if branch["constraints_ok"] != pair[f"{condition}_constraints_ok"]:
            issues.append(f"{condition}_trace_constraints_mismatch")
    ref = pair.get("verifier_ref")
    if not isinstance(ref, str):
        issues.append("verifier_ref_missing")
    else:
        path = _within(root, ref)
        parts = path.relative_to(root.resolve()).parts
        if not (parts and parts[0] == "data" and "graders" in parts):
            issues.append("verifier_ref_not_private")
        elif not path.is_file() or hash_file(path) != pair.get("verifier_hash"):
            issues.append("verifier_hash_mismatch")
    return issues


def _mechanism_history_issues(
    item: dict, root: Path, proof_audit: HistoryProofAudit | None = None
) -> list[str]:
    evidence = item.get("history_evidence")
    if item.get("evidence_tier") != "mechanism" or not evidence:
        return []
    ref = evidence.get("history_ref")
    if not isinstance(ref, str):
        return ["mechanism_history_ref_missing"]
    path = _within(root, ref)
    parts = path.relative_to(root.resolve()).parts
    if not (parts and parts[0] == "data" and {"history", "histories"}.intersection(parts)):
        return ["mechanism_history_not_private"]
    if not path.is_file() or hash_file(path) != evidence.get("history_sha256"):
        return ["mechanism_history_hash_mismatch"]
    history = _read(path)
    records = history.get("records")
    if not isinstance(records, list):
        return ["mechanism_history_records_missing"]
    issues = []
    if history.get("asset_id") != item["asset_id"]:
        issues.append("mechanism_history_asset_mismatch")
    try:
        summary = mechanism_history_summary(records)
    except (ValueError, TypeError, AttributeError):
        return issues + ["mechanism_history_records_invalid"]
    for key in ("method", "label_counts", "distinct_tasks", "distinct_families"):
        if evidence.get(key) != summary[key]:
            issues.append(f"mechanism_history_{key}_mismatch")
    for key in ("posterior_positive", "posterior_negative", "posterior_interval"):
        if evidence.get(key) != summary[key]:
            issues.append(f"mechanism_history_{key}_mismatch")
    for key in ("posterior_predictive_useful", "posterior_predictive_harmful"):
        if key in evidence and evidence[key] != summary[key]:
            issues.append(f"mechanism_history_{key}_mismatch")
    try:
        cutoff = datetime.fromisoformat(evidence["as_of"].replace("Z", "+00:00"))
        if history.get("reference_time", evidence["as_of"]) != evidence["as_of"]:
            issues.append("mechanism_history_cutoff_mismatch")
        if (
            history.get("scope", item["mechanism_evidence"]["scope"])
            != item["mechanism_evidence"]["scope"]
        ):
            issues.append("mechanism_history_scope_mismatch")
        for record in records:
            if "proof_ref" in record:
                issues.extend(
                    proof_audit.validate(record, item["asset_id"])
                    if proof_audit is not None
                    else validate_history_proof(record, item["asset_id"], root)
                )
            timestamp = datetime.fromisoformat(record["timestamp"].replace("Z", "+00:00"))
            if timestamp >= cutoff:
                issues.append("mechanism_history_future_item")
            if record.get("observed_at", record["timestamp"]) != record["timestamp"]:
                issues.append("mechanism_history_time_mismatch")
            if (
                record.get("scope", item["mechanism_evidence"]["scope"])
                != item["mechanism_evidence"]["scope"]
            ):
                issues.append("mechanism_history_scope_mismatch")
            if record["item_hash"] == evidence.get("target_item_hash"):
                issues.append("mechanism_history_same_item")
            if record["label"] in {"useful", "harmful"}:
                probe = {
                    "asset_id": item["asset_id"],
                    "mechanism_evidence": record.get("mechanism_evidence"),
                }
                if mechanism_label(probe) != record["label"]:
                    issues.append("mechanism_history_record_not_supported")
        if "coverage" in history:
            exposures = history.get("exposures", [])
            ids = {record["item_hash"] for record in exposures}
            coverage = {
                "observed_tasks": len(ids),
                "resolved_tasks": len(records),
                "conflicting_tasks": history["excluded_conflicting_tasks"],
                "unresolved_tasks": len(ids) - len(records) - history["excluded_conflicting_tasks"],
            }
            if (
                len(ids) != len(exposures)
                or min(coverage.values()) < 0
                or history["coverage"] != coverage
                or evidence.get("coverage") != coverage
                or not {record["item_hash"] for record in records} <= ids
                or any(
                    record["item_hash"] == evidence.get("target_item_hash")
                    or datetime.fromisoformat(record["observed_at"].replace("Z", "+00:00"))
                    >= cutoff
                    for record in exposures
                )
            ):
                issues.append("mechanism_history_coverage_invalid")
    except (KeyError, AttributeError, ValueError, TypeError):
        issues.append("mechanism_history_time_invalid")
    if not evidence.get("target_item_hash"):
        issues.append("mechanism_history_target_item_missing")
    return issues


def _case_issues(
    case: dict[str, Any],
    oracle: dict[str, Any],
    root: Path = BENCH_ROOT,
    *,
    case_path: Path | None = None,
    proof_audit: HistoryProofAudit | None = None,
) -> list[str]:
    issues: list[str] = []
    public = case["public_input"]
    if hash_record(public) != case["input_sha256"]:
        issues.append("public_input_hash_mismatch")
    if (case["case_id"], case["episode_id"], case["role"]) != (
        oracle["case_id"],
        oracle["episode_id"],
        oracle["role"],
    ):
        issues.append("case_oracle_identity_mismatch")
    issues.extend("public_key_leak:" + key for key in _public_key_leaks(public))

    candidates = {asset["asset_id"] for asset in public.get("candidate_assets", [])}
    visible = set(public.get("visible_asset_ids", []))
    if case["role"] == "manager" and len(candidates) != len(public["candidate_assets"]):
        issues.append("duplicate_candidate_asset")
    if case["role"] == "judge" and len(visible) != len(public["visible_asset_ids"]):
        issues.append("duplicate_visible_asset")

    pairs = oracle.get("interventions", [])
    strict_labels = {
        item["asset_id"]: item
        for item in oracle["attribution"]
        if item["evidence_tier"] == "strict"
    }
    if len(strict_labels) != sum(
        item["evidence_tier"] == "strict" for item in oracle["attribution"]
    ):
        issues.append("duplicate_strict_attribution")
    validated = validated_attribution(oracle)
    for asset, item in strict_labels.items():
        if item["label"] not in {"useful", "harmful", "neutral"}:
            issues.append(f"strict_label_uncertain:{asset}")
            continue
        matching = [pair for pair in pairs if pair.get("asset_id") == asset]
        if item["label"] in {"useful", "harmful"}:
            if not matching:
                issues.append(f"strict_label_without_intervention:{asset}")
            for pair in matching:
                issues.extend(
                    f"{problem}:{asset}" for problem in _pair_issues(pair, item["label"], asset)
                )
        elif not matching:
            issues.append(f"neutral_without_intervention:{asset}")
        if asset not in validated:
            issues.append(f"strict_label_not_supported:{asset}")
        if item.get("historically_validated") and not history_is_validated(item):
            issues.append(f"stable_label_without_history:{asset}")
    for item in oracle["attribution"]:
        if item.get("evidence_tier") != "mechanism":
            continue
        asset = item["asset_id"]
        if asset not in validated:
            issues.append(f"mechanism_label_not_supported:{asset}")
        if item.get("historically_validated") and not history_is_validated(item):
            issues.append(f"stable_label_without_history:{asset}")
        issues.extend(
            f"{problem}:{asset}" for problem in _mechanism_history_issues(item, root, proof_audit)
        )
    issues.extend(mechanism_evidence_issues(case, oracle, root, case_path=case_path))

    if case["role"] == "manager":
        targets = oracle["targets"].get("manager", {})
        groups = (
            set(targets.get("must_select", [])),
            set(targets.get("must_not_select", [])),
            set(targets.get("optional", [])),
        )
        equivalents = [set(group) for group in targets.get("equivalence_groups", [])]
        equivalent_members = set().union(*equivalents) if equivalents else set()
        if any(not group <= candidates for group in groups):
            issues.append("manager_target_outside_pool")
        if any(not group <= candidates for group in equivalents):
            issues.append("equivalence_group_outside_pool")
        if sum(map(len, equivalents)) != len(equivalent_members):
            issues.append("overlapping_equivalence_groups")
        if equivalent_members & set().union(*groups):
            issues.append("equivalence_group_overlaps_target")
        if any(groups[i] & groups[j] for i in range(3) for j in range(i + 1, 3)):
            issues.append("overlapping_manager_targets")
        if targets.get("evidence_status") in {"strict", "mechanism"}:
            selection_evidence = validated
            if targets.get("evidence_status") == "strict":
                selection_evidence = {
                    asset: item
                    for asset, item in validated.items()
                    if item["evidence_tier"] == "strict"
                }
            if not (groups[0] or groups[1] or equivalents):
                issues.append("strict_manager_without_target")
            for asset in groups[0]:
                if selection_evidence.get(asset, {}).get("label") != "useful":
                    issues.append(f"must_select_without_strict_positive:{asset}")
            for asset in groups[1]:
                if selection_evidence.get(asset, {}).get("label") != "harmful":
                    issues.append(f"must_not_select_without_strict_negative:{asset}")
            for asset in equivalent_members:
                if selection_evidence.get(asset, {}).get("label") != "useful":
                    issues.append(f"equivalent_without_strict_positive:{asset}")
            count_range = targets.get("acceptable_count_range")
            if count_range is not None and count_range[0] > count_range[1]:
                issues.append("invalid_acceptable_count_range")
    if case["role"] == "judge":
        targets = oracle["targets"].get("judge", {})
        if not set(targets.get("relevant_asset_ids", [])) <= visible:
            issues.append("judge_target_not_visible")
    if case["role"] == "worker":
        targets = oracle["targets"].get("worker", {})
        if targets.get("asset_following_gradeable") and not (
            public["assets"] and targets.get("target_actions")
        ):
            issues.append("worker_following_without_action_targets")
    if oracle.get("construction", {}).get("source") == "scienceworld":
        issues.extend(_scienceworld_evidence_issues(case, oracle))
    elif case.get("prompt_version", "").startswith("native-task-trace-v"):
        issues.extend(_native_task_issues(case, oracle))
    return issues


def _native_task_issues(case: dict[str, Any], oracle: dict[str, Any]) -> list[str]:
    from extraction.native_task_trace import (
        VERIFIER_KINDS,
        metrics_trajectory_dir,
        native_label,
        native_public_input,
    )

    construction = oracle.get("construction", {})
    source = construction.get("source")
    evidence = construction.get("source_evidence")
    if case.get("role") != "judge" or source not in VERIFIER_KINDS or not isinstance(evidence, dict):
        return ["native_task_evidence_missing"]
    issues: list[str] = []
    try:
        paths = {}
        for name, hash_name in (("trajectory_ref", "trajectory_sha256"), ("metrics_ref", "metrics_sha256")):
            path = (REPO_ROOT / evidence[name]).resolve()
            if not path.is_relative_to(REPO_ROOT.resolve()):
                return [f"native_task_{name}_escapes_repo"]
            if not path.is_file() or hash_file(path) != evidence[hash_name]:
                return [f"native_task_{name}_hash_mismatch"]
            paths[name] = path
        trajectory = _read(paths["trajectory_ref"])
        metrics = None if paths["metrics_ref"] == paths["trajectory_ref"] else _read(paths["metrics_ref"])
        expected_dir = metrics_trajectory_dir(source, metrics or {})
        if expected_dir and expected_dir != paths["trajectory_ref"].parent.name:
            issues.append("native_task_metrics_directory_mismatch")
        label = native_label(source, trajectory, metrics)
        target = oracle.get("targets", {}).get("judge", {})
        fact = oracle.get("fact", {})
        if (
            label is None
            or trajectory.get("item_id") != evidence["item_id"]
            or target.get("outcome") != label[0]
            or float(evidence["native_score"]) != label[1]
        ):
            issues.append("native_task_label_mismatch")
        if fact.get("verifier_kind") != VERIFIER_KINDS[source] or fact.get("gradeability") != "strict":
            issues.append("native_task_verifier_mismatch")
        if native_public_input(trajectory) != case.get("public_input"):
            issues.append("native_task_public_trace_mismatch")
        if oracle.get("attribution") or oracle.get("interventions") or set(oracle.get("targets", {})) != {"judge"}:
            issues.append("native_task_has_non_outcome_targets")
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        issues.append("native_task_evidence_invalid")
    return issues


def _scienceworld_evidence_issues(case: dict[str, Any], oracle: dict[str, Any]) -> list[str]:
    from extraction.scienceworld_trace import native_score_outcome, scienceworld_public_input

    issues: list[str] = []
    if case.get("role") != "judge" or oracle.get("role") != "judge":
        return ["scienceworld_not_judge_only"]
    construction = oracle.get("construction", {})
    evidence = construction.get("source_evidence")
    if not isinstance(evidence, dict):
        return ["scienceworld_source_evidence_missing"]

    paths = {}
    for name, hash_name in (
        ("trajectory_ref", "trajectory_sha256"),
        ("metrics_ref", "metrics_sha256"),
    ):
        ref = evidence.get(name)
        if not isinstance(ref, str):
            issues.append(f"scienceworld_{name}_missing")
            continue
        path = (REPO_ROOT / ref).resolve()
        if not path.is_relative_to(REPO_ROOT.resolve()):
            issues.append(f"scienceworld_{name}_escapes_repo")
            continue
        if not path.is_file():
            issues.append(f"scienceworld_{name}_hash_mismatch")
            continue
        if name == "trajectory_ref" and hash_file(path) != evidence.get(hash_name):
            issues.append(f"scienceworld_{name}_hash_mismatch")
            continue
        paths[name] = path
    if len(paths) != 2:
        return issues
    try:
        indexed = _scienceworld_metrics_index(
            str(paths["metrics_ref"]), evidence["metrics_sha256"]
        )
        if indexed is None:
            return issues + ["scienceworld_metrics_hash_mismatch"]
        scorer, rows_by_item, duplicate_items = indexed
        item_id = evidence["item_id"]
        if (
            scorer != "scienceworld-jvm"
            or item_id not in rows_by_item
            or item_id in duplicate_items
        ):
            return issues + ["scienceworld_metrics_item_missing_or_ambiguous"]
        row = rows_by_item[item_id]
        score = float(evidence["native_score"])
        metric_trajectory_ref = Path(str(row.get("trajectory_file") or ""))
        if not metric_trajectory_ref.is_absolute():
            metric_trajectory_ref = REPO_ROOT / metric_trajectory_ref
        metric_trajectory_path = metric_trajectory_ref.resolve()
        if (
            row.get("status") != "scored"
            or float(row.get("native_score")) != score
            or not metric_trajectory_path.is_relative_to(REPO_ROOT.resolve())
            or metric_trajectory_path != paths["trajectory_ref"].resolve()
        ):
            issues.append("scienceworld_metrics_record_mismatch")
        trajectory = _read(paths["trajectory_ref"])
        verifier = trajectory.get("verifier_score") or {}
        if (
            trajectory.get("item_id") != evidence["item_id"]
            or verifier.get("verifier_id") != "scienceworld-jvm"
            or verifier.get("status") != "scored"
            or float(verifier.get("score")) != score
        ):
            issues.append("scienceworld_trajectory_score_mismatch")
        if scienceworld_public_input(trajectory) != case.get("public_input"):
            issues.append("scienceworld_public_trace_mismatch")
        expected_outcome = native_score_outcome(score)
        if construction.get("rule_version") == SCIENCEWORLD_TASK_JUDGE_RULE:
            expected_outcome = "success" if score == 100 else "failure"
        target = oracle.get("targets", {}).get("judge", {})
        if target.get("outcome") != expected_outcome:
            issues.append("scienceworld_oracle_outcome_mismatch")
        result = oracle.get("fact", {}).get("verifier_result", {})
        if (
            oracle.get("fact", {}).get("verifier_kind") != "scienceworld-jvm"
            or oracle.get("fact", {}).get("gradeability") != "strict"
            or result.get("native_score") != score
            or result.get("success") is not (score == 100)
        ):
            issues.append("scienceworld_oracle_verifier_mismatch")
        if oracle.get("attribution") or oracle.get("interventions"):
            issues.append("scienceworld_has_unproven_asset_labels")
        if set(oracle.get("targets", {})) != {"judge"}:
            issues.append("scienceworld_has_non_judge_targets")
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        issues.append("scienceworld_source_evidence_invalid")
    return issues


def _volume_requirements(coverage: dict[str, dict[str, dict[str, int]]]) -> tuple[dict, list[str]]:
    sources = [source for source in SOURCES if source in coverage]
    sources.extend(
        source for source in SOURCE_ROLES if source not in SOURCES and source in coverage
    )
    role_totals = {
        role: sum(
            coverage[source][role]["gradeable"]
            for source in sources
            if role in SOURCE_ROLES[source]
        )
        for role in ROLES
    }
    missing = [
        f"{source}:{role}:{coverage[source][role]['gradeable']}/{MIN_GRADEABLE_PER_SOURCE_ROLE}"
        for source in sources
        for role in SOURCE_ROLES[source]
        if coverage[source][role]["gradeable"] < MIN_GRADEABLE_PER_SOURCE_ROLE
    ]
    missing.extend(
        f"{role}:total:{role_totals[role]}/{MIN_GRADEABLE_PER_ROLE}"
        for role in ROLES
        if role_totals[role] < MIN_GRADEABLE_PER_ROLE
    )
    return role_totals, missing


def audit_manifest(manifest_path: Path, *, root: Path = BENCH_ROOT) -> dict[str, Any]:
    manifest = _read(manifest_path)
    jsonschema.validate(manifest, _schema("manifest"))
    errors: list[str] = []
    index = _within(root, manifest["source_index_ref"])
    if not index.is_file() or hash_file(index) != manifest["source_index_sha256"]:
        errors.append("source_index_hash_mismatch")
    try:
        frozen_hashes = _read(index).get("oracle_hashes", {})
    except (OSError, ValueError):
        frozen_hashes = {}
    counts: dict[str, Counter] = defaultdict(Counter)
    capabilities: Counter = Counter()
    seen_ids: set[str] = set()
    seen_inputs: dict[str, str] = {}
    proof_audit = HistoryProofAudit(root)
    for entry in manifest["cases"]:
        cid = entry["case_id"]
        if cid in seen_ids:
            errors.append(f"{cid}:duplicate_case_id")
        seen_ids.add(cid)
        path = _within(root, entry["case_ref"])
        if not path.is_file() or hash_file(path) != entry["case_sha256"]:
            errors.append(f"{cid}:case_hash_mismatch")
            continue
        case = _read(path)
        try:
            jsonschema.validate(case, _schema(f"{entry['role']}_case"))
        except jsonschema.ValidationError as exc:
            errors.append(f"{cid}:case_schema:{exc.message}")
            continue
        if case["case_id"] != cid or case["role"] != entry["role"]:
            errors.append(f"{cid}:manifest_case_identity_mismatch")
        if case["split"] != manifest["split"] and manifest["split"] != "release":
            errors.append(f"{cid}:split_mismatch")
        if case["input_sha256"] in seen_inputs:
            errors.append(f"{cid}:duplicate_public_input:{seen_inputs[case['input_sha256']]}")
        seen_inputs[case["input_sha256"]] = cid
        source = None
        oracle = None
        oracle_candidates = [
            path.parents[2] / "oracles" / entry["role"] / f"{cid}.json",
            root / "data" / "oracles" / entry["role"] / f"{cid}.json",
        ]
        matches = sorted(
            {candidate.resolve() for candidate in oracle_candidates if candidate.is_file()}
        )
        if len(matches) != 1:
            errors.append(f"{cid}:oracle_missing_or_ambiguous")
            continue
        oracle = _read(matches[0])
        if frozen_hashes and frozen_hashes.get(cid) != hash_file(matches[0]):
            errors.append(f"{cid}:oracle_hash_mismatch")
        try:
            jsonschema.validate(oracle, _schema("oracle"))
        except jsonschema.ValidationError as exc:
            errors.append(f"{cid}:oracle_schema:{exc.message}")
            continue
        source = oracle.get("construction", {}).get("source")
        if source not in SOURCE_ROLES:
            errors.append(f"{cid}:source_provenance_missing")
            source = "unknown"
        counts[source][entry["role"] + "_total"] += 1
        case_issues = _case_issues(case, oracle, root, case_path=path, proof_audit=proof_audit)
        for pair in oracle.get("interventions", []):
            case_issues.extend(_intervention_artifact_issues(pair, root))
        errors.extend(f"{cid}:{issue}" for issue in case_issues)
        supported_assets = list(validated_attribution(oracle).values())
        gradeable = not case_issues and (
            (oracle["fact"]["gradeability"] == "strict" or bool(supported_assets))
            if entry["role"] == "judge"
            else oracle["targets"].get("manager", {}).get("evidence_status")
            in {"strict", "mechanism"}
            if entry["role"] == "manager"
            else bool(oracle["targets"].get("worker", {}).get("asset_following_gradeable"))
        )
        counts[source][entry["role"] + ("_gradeable" if gradeable else "_ungradeable")] += 1
        if not case_issues:
            strict_assets = supported_assets
            if entry["role"] == "judge":
                if oracle["fact"]["gradeability"] == "strict":
                    capabilities["judge_outcome"] += 1
                    if oracle["targets"]["judge"].get("diagnosis_gradeable"):
                        capabilities["judge_diagnosis_consistency"] += 1
                if case["case_family"] == "long_asset_search":
                    relevant = set(oracle["targets"]["judge"]["relevant_asset_ids"])
                    for label in ("useful", "harmful"):
                        if any(
                            item["asset_id"] in relevant and item["label"] == label
                            for item in strict_assets
                        ):
                            capabilities[f"judge_long_{label}_location"] += 1
                for label in ("useful", "harmful"):
                    if any(item["label"] == label for item in strict_assets):
                        capabilities[f"judge_{label}"] += 1
                    if any(
                        item["label"] == label and history_is_validated(item)
                        for item in strict_assets
                    ):
                        capabilities[f"judge_stable_{label}"] += 1
                known_constraints = {
                    item["constraint_id"]
                    for item in oracle["fact"]["constraint_results"]
                    if item["satisfied"] is not None
                }
                if known_constraints & set(case["public_input"]["visible_constraint_ids"]):
                    capabilities["judge_constraints"] += 1
                if any(item.get("evidence_spans") for item in strict_assets):
                    capabilities["judge_evidence_support"] += 1
            elif entry["role"] == "manager" and gradeable:
                target = oracle["targets"]["manager"]
                if target["must_select"] or target.get("equivalence_groups"):
                    capabilities["manager_must_select"] += 1
                if target["must_not_select"]:
                    capabilities["manager_must_not_select"] += 1
                if any(
                    item["label"] == "harmful" and item["asset_id"] in target["must_not_select"]
                    for item in strict_assets
                ):
                    capabilities["manager_harm_avoidance"] += 1
                if target.get("acceptable_count_range") is not None:
                    capabilities["manager_selection_count"] += 1
            elif entry["role"] == "worker" and gradeable:
                capabilities["worker_asset_following"] += 1
                target = oracle["targets"]["worker"]
                if target["target_state_assertions"]:
                    capabilities["worker_terminal_state"] += 1
                if oracle["fact"]["constraint_results"]:
                    capabilities["worker_constraints"] += 1
    errors.extend("history_proof_changed_during_audit:" + ref for ref in proof_audit.changed_refs())
    coverage_sources = list(SOURCES)
    if "scienceworld" in counts:
        coverage_sources.append("scienceworld")
    coverage = {
        source: {
            role: {
                "total": counts[source][role + "_total"],
                "gradeable": counts[source][role + "_gradeable"],
                "ungradeable": counts[source][role + "_ungradeable"],
            }
            for role in ROLES
        }
        for source in coverage_sources
    }
    missing_capabilities = [
        capability for capability in REQUIRED_CAPABILITIES if capabilities[capability] == 0
    ]
    role_totals, missing_volume = _volume_requirements(coverage)
    complete = not errors and not missing_capabilities and not missing_volume
    return {
        "manifest_id": manifest["manifest_id"],
        "complete": complete,
        "coverage": coverage,
        "capabilities": {name: capabilities[name] for name in REQUIRED_CAPABILITIES},
        "errors": sorted(errors),
        "missing_capabilities": missing_capabilities,
        "volume": {
            "minimum_per_source_role": MIN_GRADEABLE_PER_SOURCE_ROLE,
            "minimum_per_role": MIN_GRADEABLE_PER_ROLE,
            "gradeable_by_role": role_totals,
        },
        "missing_volume": missing_volume,
        "missing_gradeable": [
            f"{source}:{role}"
            for source in coverage_sources
            for role in SOURCE_ROLES[source]
            if coverage[source][role]["gradeable"] == 0
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--output", type=Path, help="write the audit report as JSON")
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args()
    report = audit_manifest(args.manifest)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_bytes(canonical_bytes(report) + b"\n")
    print(json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2))
    return int(bool(report["errors"] or args.require_complete and not report["complete"]))


if __name__ == "__main__":
    raise SystemExit(main())
