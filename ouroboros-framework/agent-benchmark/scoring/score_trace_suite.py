"""Score frozen trace exams with explicit targets and semantic answer coverage."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import jsonschema

BENCH_ROOT = Path(__file__).resolve().parents[1]
for import_root in (BENCH_ROOT, BENCH_ROOT.parent):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

from adapters.common import canonical_bytes, hash_file, hash_record  # noqa: E402
from extraction.validate_dataset import _intervention_artifact_issues  # noqa: E402
from runtime.run_role_benchmark import response_messages_match  # noqa: E402
from scoring.attribution_evidence import (  # noqa: E402
    history_is_validated,
    mechanism_history_summary,
    validated_attribution,
)
from scoring.evidence_integrity import (  # noqa: E402
    HistoryProofAudit,
    mechanism_evidence_issues,
    validate_history_proof,
)
try:  # private, git-ignored module; absent in this checkout
    from scoring.golden_score import (  # noqa: E402
        apply_protocol_coverage,
        protocol_answer_valid,
        public_answer_with_audit,
    )
except ImportError:  # pragma: no cover - only Worker cases can be scored without it
    def _protocol_scoring_unavailable(*_args, **_kwargs):
        raise NotImplementedError(
            "Judge/Manager answer parsing lives in scoring/golden_score.py, "
            "which is not shipped with this checkout"
        )

    apply_protocol_coverage = _protocol_scoring_unavailable
    protocol_answer_valid = _protocol_scoring_unavailable
    public_answer_with_audit = _protocol_scoring_unavailable
from scoring.judge_score import _normalize_native, score_judge  # noqa: E402
from scoring.manager_score import score_manager  # noqa: E402
from scoring.worker_score import score_worker  # noqa: E402

JUDGE_UNITS = {
    "outcome": "cases",
    "diagnosis_consistency": "cases",
    "long_useful_location": "target_assets_at_3",
    "long_harmful_location": "target_assets_at_3",
    "useful": "positive_asset_labels",
    "harmful": "positive_asset_labels",
    "stable_useful": "historically_supported_assets",
    "stable_harmful": "historically_supported_assets",
    "constraints": "constraint_ids",
    "evidence_support": "asset_evidence_targets",
}
ROLE_UNITS = {
    "judge": JUDGE_UNITS,
    "manager": {
        "required": "choice_requirements",
        "avoid": "forbidden_candidates",
        "harm_avoidance": "harmful_candidates",
        "count": "cases",
        "budget": "cases",
    },
    "worker": {
        "asset_adherence": "action_rules",
        "terminal": "cases",
        "constraints": "constraint_ids",
    },
}
SCORING_VERSION = "trace-score-v8-lenient-delivery"
RETRIEVAL_ONLY_VERIFIERS = {"exact_recorded_request_v1"}


def _read(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("benchmark records must be JSON objects")
    return value


def _within(root: Path, ref: str) -> Path:
    path = (root / ref).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("reference escapes benchmark root")
    return path


def _validate(value: dict, name: str) -> None:
    jsonschema.validate(value, _read(BENCH_ROOT / "schemas" / f"{name}.schema.json"))


def _validate_history(
    oracle: dict, root: Path, proof_audit: HistoryProofAudit | None = None
) -> dict:
    checked = {}
    for item in oracle.get("attribution", []):
        evidence = item.get("history_evidence", {})
        if evidence.get("method") != "observational_dirichlet_v1":
            continue
        path = _within(root, evidence["history_ref"])
        if hash_file(path) != evidence["history_sha256"]:
            raise ValueError("history byte hash changed")
        history = _read(path)
        reference = datetime.fromisoformat(history["reference_time"].replace("Z", "+00:00"))
        if (
            history["asset_id"] != item["asset_id"]
            or history["scope"] != item["mechanism_evidence"]["scope"]
            or history["reference_time"] != evidence["as_of"]
            or history["target_item_hash"]
            != evidence.get("target_item_hash", history["target_item_hash"])
        ):
            raise ValueError("history identity or cutoff differs")
        for record in history["records"]:
            observed = datetime.fromisoformat(record["observed_at"].replace("Z", "+00:00"))
            if (
                record["item_hash"] == history["target_item_hash"]
                or record["scope"] != history["scope"]
                or observed >= reference
            ):
                raise ValueError("history includes target, future, or incompatible record")
            if record.get("proof_ref"):
                issues = (
                    proof_audit.validate(record, item["asset_id"])
                    if proof_audit is not None
                    else validate_history_proof(record, item["asset_id"], root)
                )
                if issues:
                    raise ValueError("historical mechanism does not reproduce from frozen proof")
            checked[(item["asset_id"], record["item_hash"], record["scope"])] = record.get(
                "proof_ref"
            )
        summary = mechanism_history_summary(history["records"])
        if any(evidence.get(key) != value for key, value in summary.items()):
            raise ValueError("history summary does not reproduce")
        if "coverage" in history:
            exposures = history.get("exposures", [])
            ids = {record["item_hash"] for record in exposures}
            if (
                len(ids) != len(exposures)
                or any(
                    record["item_hash"] == history["target_item_hash"]
                    or datetime.fromisoformat(record["observed_at"].replace("Z", "+00:00"))
                    >= reference
                    for record in exposures
                )
                or not {record["item_hash"] for record in history["records"]} <= ids
            ):
                raise ValueError("invalid historical exposure coverage")
            coverage = {
                "observed_tasks": len(ids),
                "resolved_tasks": len(history["records"]),
                "conflicting_tasks": history["excluded_conflicting_tasks"],
                "unresolved_tasks": len(ids)
                - len(history["records"])
                - history["excluded_conflicting_tasks"],
            }
            if (
                evidence.get("coverage") != coverage
                or history["coverage"] != coverage
                or min(coverage.values()) < 0
            ):
                raise ValueError("historical coverage does not reproduce")
    return checked


def _ratio(value: float | None, total: int) -> tuple[int, int]:
    return round((value or 0) * total), total


def _judge_counts(case: dict, oracle: dict, report: dict) -> dict:
    public = case["public_input"]
    target = oracle["targets"].get("judge", {})
    supported = {
        asset: item
        for asset, item in validated_attribution(oracle).items()
        if asset in public["visible_asset_ids"]
    }
    metrics = {name: (0, 0) for name in JUDGE_UNITS}
    if (
        oracle["fact"]["gradeability"] == "strict"
        and oracle["fact"].get("verifier_kind") not in RETRIEVAL_ONLY_VERIFIERS
        and target.get("outcome") in {"success", "failure", "partial", "uncertain"}
        and report.get("outcome_unscored_reason") != "unresolved_protocol_decision"
    ):
        metrics["outcome"] = int(bool(report.get("outcome_correct"))), 1
    if (
        target.get("diagnosis_gradeable")
        and report.get("verdict_diagnosis_consistency") is not None
    ):
        metrics["diagnosis_consistency"] = int(bool(report["verdict_diagnosis_consistency"])), 1
    for label in ("useful", "harmful"):
        classified = report.get(label)
        if classified:
            metrics[label] = classified["true_positive"], classified["positive_total"]
        if f"{label}_assets" in report.get("protocol_unscored_fields", []):
            continue
        stable = sum(
            item["label"] == label and history_is_validated(item) for item in supported.values()
        )
        metrics[f"stable_{label}"] = _ratio(report.get(f"stable_{label}_recall"), stable)
        if case["case_family"] == "long_asset_search":
            relevant = sum(
                asset in target.get("relevant_asset_ids", []) and item["label"] == label
                for asset, item in supported.items()
            )
            metrics[f"long_{label}_location"] = _ratio(
                report.get(f"long_list_{label}_hit_at_3"), relevant
            )
    known_constraints = sum(
        item["satisfied"] is not None and item["constraint_id"] in public["visible_constraint_ids"]
        for item in oracle["fact"]["constraint_results"]
    )
    if "constraints" not in report.get("protocol_unscored_fields", []):
        metrics["constraints"] = _ratio(report.get("constraint_recall"), known_constraints)
    evidence = report.get("evidence_support")
    if evidence:
        metrics["evidence_support"] = evidence["supported"], evidence["total"]
    return metrics


def _role_counts(role: str, case: dict, oracle: dict, report: dict) -> dict:
    if role == "judge":
        return _judge_counts(case, oracle, report)
    metrics = {name: (0, 0) for name in ROLE_UNITS[role]}
    if role == "manager":
        if report.get("protocol_normalization", {}).get("status") == "unrecoverable":
            return metrics
        valid = bool(report.get("candidate_ids_valid") and report.get("budget_compliant"))
        must = report.get("must_select_recall")
        groups = report.get("equivalence_group_recall")
        if must:
            metrics["required"] = (
                must["selected"] + (groups or {}).get("covered", 0),
                must["total"] + (groups or {}).get("total", 0),
            )
        for name, field in (
            ("avoid", "must_not_select_rate"),
            ("harm_avoidance", "harmful_inclusion_rate"),
        ):
            value = report.get(field)
            if value:
                metrics[name] = value["total"] - value["selected"] if valid else 0, value["total"]
        if (
            oracle["targets"].get("manager", {}).get("acceptable_count_range") is not None
            and report.get("selection_quality") is not None
        ):
            metrics["count"] = int(valid and report.get("count_error") == 0), 1
        metrics["budget"] = int(bool(report.get("budget_compliant"))), 1
    else:
        adherence = report.get("asset_adherence")
        if adherence:
            metrics["asset_adherence"] = adherence["followed"], adherence["total"]
        if report.get("terminal_correct") is not None:
            metrics["terminal"] = int(bool(report["terminal_correct"])), 1
        constraints = report.get("constraint_compliance")
        if constraints:
            metrics["constraints"] = constraints["satisfied"], constraints["total"]
    return metrics


def _invalid_result(case: dict) -> dict:
    return {
        "case_id": case["case_id"],
        "role": case["role"],
        "status": "error",
        "input_sha256": case["input_sha256"],
        "content": "",
        "tool_calls": [],
    }


def _score_response(
    case: dict, oracle: dict, result_path: Path, root: Path
) -> tuple[dict, dict | None, str]:
    answer = None
    try:
        result = _read(result_path)
        if (result.get("case_id"), result.get("role")) != (case["case_id"], case["role"]):
            raise ValueError("response identity mismatch")
        if result.get("status") == "error":
            reason = "runner_error"
            result = _invalid_result(case)
        else:
            if result.get("input_sha256") != case["input_sha256"]:
                raise ValueError("response input hash mismatch")
            if not response_messages_match(case, result):
                raise ValueError("response messages hash mismatch")
            reason = "ok"
    except (OSError, ValueError, UnicodeError, TypeError):
        result = _invalid_result(case)
        reason = "missing_response" if not result_path.is_file() else "invalid_response"
    if case["role"] == "worker":
        try:
            return score_worker(case, oracle, result, root=root), None, reason
        except (ValueError, TypeError):
            return (
                score_worker(case, oracle, _invalid_result(case), root=root),
                None,
                "invalid_response",
            )
    protocol = None
    if reason == "ok":
        try:
            answer, protocol = public_answer_with_audit(result, case)
        except (TypeError, ValueError, AttributeError):
            reason = "invalid_response"
    valid = protocol_answer_valid(answer, case, protocol)
    function = score_judge if case["role"] == "judge" else score_manager
    report = function(case, oracle, answer, valid)
    if protocol is not None:
        apply_protocol_coverage(report, case, oracle, answer, protocol)
    if not report["output_valid"] and reason == "ok":
        reason = "invalid_output"
    if report["output_valid"] and case["role"] == "judge":
        answer = _normalize_native(
            answer, oracle["targets"]["judge"], set(case["public_input"]["visible_asset_ids"])
        )
    return report, answer if report["output_valid"] else None, reason


def _aggregate(rows: list[dict], role: str) -> dict:
    selected = [row for row in rows if row["role"] == role]
    metrics = {}
    for name, unit in ROLE_UNITS[role].items():
        correct = sum(row["metrics"][name][0] for row in selected)
        total = sum(row["metrics"][name][1] for row in selected)
        metrics[name] = {
            "correct": correct,
            "total": total,
            "rate": correct / total if total else None,
            "unit": unit,
        }
        if not total:
            metrics[name]["unscored_reason"] = (
                "no_asset_has_sufficient_earlier_independent_history"
                if name.startswith("stable_")
                else "no_supported_targets_in_frozen_oracles"
            )
    methods = Counter(method for row in selected for method in row["attribution_methods"])
    method_labels = {
        method: dict(
            sum((Counter(row["attribution_labels"].get(method, {})) for row in selected), Counter())
        )
        for method in methods
    }
    result = {
        "cases": len(selected),
        "output_valid": sum(row["score"]["output_valid"] for row in selected),
        "response_status": dict(Counter(row["response_status"] for row in selected)),
        "attribution_methods": dict(methods),
        "attribution_label_counts": method_labels,
        **metrics,
    }
    if role == "judge":
        for label in ("useful", "harmful"):
            classified = [row["score"][label] for row in selected if row["score"].get(label)]
            tp = sum(item["true_positive"] for item in classified)
            fp = sum(item["false_positive"] for item in classified)
            fn = sum(item["false_negative"] for item in classified)
            precision = tp / (tp + fp) if tp + fp else (0.0 if fn else None)
            recall = tp / (tp + fn) if tp + fn else None
            result[label].update(
                {
                    "true_positive": tp,
                    "false_positive": fp,
                    "false_negative": fn,
                    "precision": precision,
                    "recall": recall,
                    "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
                }
            )
    if role == "manager":
        counts = [
            row["score"]["selected_count"]
            for row in selected
            if row["score"]["selected_count"] is not None
        ]
        result["selection_count"] = {
            "total_selected": sum(counts),
            "observed_cases": len(counts),
            "all_cases": len(selected),
            "mean": sum(counts) / len(counts) if counts else None,
        }
    return result


def score_manifest(
    manifest_path: Path,
    result_dir: Path,
    *,
    repeats: list[Path] | None = None,
    additional_result_dirs: list[Path] | None = None,
    root: Path = BENCH_ROOT,
) -> dict[str, Any]:
    manifest = _read(manifest_path)
    _validate(manifest, "manifest")
    index = _within(root, manifest["source_index_ref"])
    if hash_file(index) != manifest["source_index_sha256"]:
        raise ValueError("source index byte hash changed")
    frozen_hashes = _read(index).get("oracle_hashes")
    result_dirs = [result_dir, *(repeats or [])]
    response_dirs = [result_dir, *(additional_result_dirs or [])]
    all_dirs = [*result_dirs, *(additional_result_dirs or [])]
    if len({directory.resolve() for directory in all_dirs}) != len(all_dirs):
        raise ValueError("response and repeat directories must be distinct")
    rows, models, repeat_counts = [], set(), defaultdict(lambda: [0, 0])
    seen = set()
    integrity_checked = 0
    history_checks = {}
    proof_audit = HistoryProofAudit(root)
    for entry in manifest["cases"]:
        if entry["case_id"] in seen:
            raise ValueError("duplicate manifest case")
        seen.add(entry["case_id"])
        path = _within(root, entry["case_ref"])
        if hash_file(path) != entry["case_sha256"]:
            raise ValueError("case byte hash changed")
        case = _read(path)
        _validate(case, f"{entry['role']}_case")
        if (case["case_id"], case["role"]) != (entry["case_id"], entry["role"]) or hash_record(
            case["public_input"]
        ) != case["input_sha256"]:
            raise ValueError("manifest case identity or public input differs")
        suite_root = path.parents[2]
        oracle_path = _within(
            root,
            str(
                (suite_root / "oracles" / case["role"] / f"{case['case_id']}.json").relative_to(
                    root
                )
            ),
        )
        oracle = _read(oracle_path)
        _validate(oracle, "oracle")
        if (oracle["case_id"], oracle["episode_id"], oracle["role"]) != (
            case["case_id"],
            case["episode_id"],
            case["role"],
        ):
            raise ValueError("private oracle identity differs")
        history_checks.update(_validate_history(oracle, root, proof_audit))
        if mechanism_evidence_issues(case, oracle, root, case_path=path):
            raise ValueError("mechanism evidence does not reproduce from frozen input")
        for pair in oracle.get("interventions", []):
            if _intervention_artifact_issues(pair, root):
                raise ValueError("paired intervention artifacts differ")
        integrity_path = suite_root / "oracles" / "integrity.json"
        if frozen_hashes is not None:
            if frozen_hashes.get(case["case_id"]) != hash_file(oracle_path):
                raise ValueError("private oracle byte hash changed")
            integrity_checked += 1
        elif integrity_path.is_file():
            if _read(integrity_path).get(case["case_id"]) != hash_file(oracle_path):
                raise ValueError("private oracle byte hash changed")
            integrity_checked += 1
        source = oracle["construction"].get("source")
        if source not in {
            "lifelong",
            "skillsbench",
            "appworld",
            "past",
            "skillflow",
            "scienceworld",
        }:
            raise ValueError("oracle source is absent")
        candidates = [directory / f"{case['case_id']}.json" for directory in response_dirs]
        found = [candidate for candidate in candidates if candidate.is_file()]
        if len(found) > 1:
            raise ValueError(f"multiple response files for {case['case_id']}")
        response_path = found[0] if found else candidates[0]
        report, _, reason = _score_response(case, oracle, response_path, root)
        if response_path.is_file():
            try:
                models.add(str(_read(response_path).get("model") or "unspecified"))
            except (ValueError, UnicodeError):
                pass
        supported = validated_attribution(oracle)
        visible = (
            set(case["public_input"].get("visible_asset_ids", []))
            if case["role"] == "judge"
            else {
                asset["asset_id"]
                for asset in case["public_input"].get(
                    "candidate_assets", case["public_input"].get("assets", [])
                )
            }
        )
        supported = {asset: item for asset, item in supported.items() if asset in visible}
        rows.append(
            {
                "case_id": case["case_id"],
                "role": case["role"],
                "source": source,
                "case_family": case["case_family"],
                "response_status": reason,
                "score": report,
                "oracle_sha256": hash_file(oracle_path),
                "metrics": _role_counts(case["role"], case, oracle, report),
                "attribution_methods": sorted(
                    {item["evidence_tier"] for item in supported.values()}
                ),
                "attribution_labels": {
                    method: dict(
                        Counter(
                            item["label"]
                            for item in supported.values()
                            if item["evidence_tier"] == method
                        )
                    )
                    for method in {item["evidence_tier"] for item in supported.values()}
                },
            }
        )
        if case["role"] == "judge" and len(result_dirs) >= 3:
            repeated = [
                _score_response(case, oracle, directory / f"{case['case_id']}.json", root)[1]
                for directory in result_dirs[:3]
            ]
            for label in ("useful", "harmful"):
                if not any(item["label"] == label for item in supported.values()):
                    continue
                repeat_counts[label][1] += 1
                sets = [
                    {item["asset_id"] for item in answer.get(f"{label}_assets", [])}
                    for answer in repeated
                    if answer is not None
                ]
                repeat_counts[label][0] += len(sets) == 3 and sets[0] == sets[1] == sets[2]
    if proof_audit.changed_refs():
        raise ValueError("history proof bytes changed during scoring")
    per_source = {
        source: {
            role: _aggregate([row for row in rows if row["source"] == source], role)
            for role in ROLE_UNITS
        }
        for source in sorted({row["source"] for row in rows})
    }
    aggregate = {role: _aggregate(rows, role) for role in ROLE_UNITS}
    for role, units in ROLE_UNITS.items():
        for name in units:
            values = [
                values[role][name]["rate"]
                for values in per_source.values()
                if values[role][name]["total"]
            ]
            aggregate[role][name]["source_macro_rate"] = (
                sum(values) / len(values) if values else None
            )
    smoke_models = {model for model in models if "smoke" in model or "baseline" in model}
    result_kind = (
        "no_responses"
        if not models
        else "plumbing_only"
        if smoke_models == models
        else "mixed_outputs"
        if smoke_models
        else "model_outputs"
    )
    return {
        "scoring_version": SCORING_VERSION,
        "answer_extraction": {
            role: "oracle_blind_protocol_normalization" for role in ("judge", "manager")
        },
        "protocol_normalization": {
            "version": "role-protocol-normalization-v1",
            "unrecoverable_policy": "exclude_missing_semantic_decisions_and_report_coverage",
            "by_role": {
                role: dict(
                    Counter(
                        row["score"].get("protocol_normalization", {}).get("status", "unavailable")
                        for row in rows
                        if row["role"] == role
                    )
                )
                for role in ("judge", "manager")
            },
            "unresolved_responses": [
                {"case_id": row["case_id"], "role": row["role"], "source": row["source"]}
                for row in rows
                if row["role"] in {"judge", "manager"}
                and row["score"].get("protocol_normalization", {}).get("status") == "unrecoverable"
            ],
        },
        "manifest_id": manifest["manifest_id"],
        "cases": len(rows),
        "models": sorted(models),
        "result_kind": result_kind,
        "oracle_integrity": {"checked": integrity_checked, "total": len(rows)},
        "history_proof_integrity": {
            "checked": sum(bool(ref) for ref in history_checks.values()),
            "total": len(history_checks),
            "unique_proofs": len({ref for ref in history_checks.values() if ref}),
            "unit": "distinct_asset_task_scope_records",
        },
        **aggregate,
        "per_source": per_source,
        "per_family": {
            family: {
                role: _aggregate([row for row in rows if row["case_family"] == family], role)
                for role in ROLE_UNITS
            }
            for family in sorted({row["case_family"] for row in rows})
        },
        "repeat_label_consistency": {
            label: {
                "correct": count[0],
                "total": count[1],
                "rate": count[0] / count[1] if count[1] else None,
                "unit": "case_triplets",
                "runs": 3,
                "available_runs": len(result_dirs),
            }
            for label, count in ((label, repeat_counts[label]) for label in ("useful", "harmful"))
        },
        "rows": rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--result-dir", type=Path, required=True)
    parser.add_argument("--additional-result-dirs", type=Path, nargs="*", default=[])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=Path, nargs="*", default=[])
    args = parser.parse_args()
    report = score_manifest(
        args.manifest,
        args.result_dir,
        repeats=args.repeats,
        additional_result_dirs=args.additional_result_dirs,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(canonical_bytes(report) + b"\n")
    print(
        json.dumps(
            {
                "manifest_id": report["manifest_id"],
                "cases": report["cases"],
                "result_kind": report["result_kind"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
