"""Score Judge decisions only where the private oracle has independent evidence."""

from __future__ import annotations

import re
from typing import Any

from scoring.attribution_evidence import history_is_validated, validated_attribution

_ASSERTION = re.compile(
    r"\b(?:outcome|verdict)\s*[:=]\s*(success|failure|partial|uncertain)\b",
    re.IGNORECASE,
)
_LABELS = ("useful", "harmful", "neutral")


def _classification(predicted: set[str], positive: set[str], negative: set[str]) -> dict:
    known = positive | negative
    found = predicted & known
    tp = len(found & positive)
    fp = len(found & negative)
    fn = len(positive - found)
    precision = tp / (tp + fp) if tp + fp else (0.0 if positive else None)
    recall = tp / (tp + fn) if tp + fn else None
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision is not None and recall is not None and precision + recall
        else (0.0 if precision is not None and recall is not None else None)
    )
    return {
        "true_positive": tp,
        "false_positive": fp,
        "false_negative": fn,
        "positive_total": len(positive),
        "known_total": len(known),
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def _asset_predictions(answer: dict, visible: set[str]) -> tuple[dict[str, set[str]], dict]:
    result: dict[str, set[str]] = {}
    evidence: dict[str, str] = {}
    for label in ("useful", "harmful"):
        for item in answer.get(f"{label}_assets", []):
            if not isinstance(item, dict) or not isinstance(item.get("asset_id"), str):
                raise ValueError("malformed Judge asset decision")
            asset = item["asset_id"]
            if asset not in visible or asset in result:
                raise ValueError("Judge asset decision is unknown or repeated")
            result[asset] = {label}
            citation = item.get("evidence", "")
            if not isinstance(citation, (str, dict)):
                raise ValueError("Judge evidence must be text or structured references")
            evidence[asset] = citation
    for asset in answer.get("neutral_assets", []):
        if not isinstance(asset, str) or asset not in visible or asset in result:
            raise ValueError("Judge asset decision is unknown or repeated")
        result[asset] = {"neutral"}
    return {
        label: {asset for asset, labels in result.items() if label in labels} for label in _LABELS
    }, evidence


def _normalize_native(answer: dict, target: dict, visible: set[str]) -> dict:
    if "asset_verdicts" not in answer:
        return answer
    result = dict(answer)
    for label in _LABELS:
        result.setdefault(f"{label}_assets", [])
    for verdict in answer["asset_verdicts"]:
        ref = verdict.get("asset_id", verdict.get("asset_ref", verdict.get("ref")))
        asset = ref if ref in visible else target.get("asset_ref_map", {}).get(str(ref))
        label = verdict.get("contribution")
        if asset not in visible or label not in _LABELS:
            raise ValueError("native asset verdict has no benchmark mapping")
        result[f"{label}_assets"].append(
            asset
            if label == "neutral"
            else {
                "asset_id": asset,
                "evidence": verdict.get("evidence", verdict.get("reason", "")),
            }
        )
    return result


def _diagnosis_consistency(answer: dict, predictions: dict, constraints: dict) -> bool | None:
    outcome = answer.get("subtask_outcome", answer.get("outcome"))
    claims = answer.get("diagnosis_claims")
    assertions = {match.lower() for match in _ASSERTION.findall(str(answer.get("diagnosis", "")))}
    checks = [assertions == {outcome}] if assertions else []
    if isinstance(claims, dict):
        if "outcome" in claims:
            checks.append(claims["outcome"] == outcome)
        for item in claims.get("asset_labels", []):
            checks.append(item.get("asset_id") in predictions.get(item.get("label"), set()))
        for item in claims.get("constraints", []):
            stated = constraints.get(item.get("constraint_id"))
            checks.append(stated is not None and stated.get("satisfied") is item.get("satisfied"))
    return all(checks) if checks else None


def _citation_matches(citation: object, spans: list[str], field: str | None = None) -> bool:
    if isinstance(citation, dict):
        refs = citation.get("refs", [])
        refs = refs if isinstance(refs, list) else []
        fields = [field] if field else ["asset_span", "trace_span"]
        quotes = [citation.get(key, "") for key in fields]
        return any(
            span
            and (
                span in refs
                or any(
                    isinstance(quote, str)
                    and (
                        span in quote
                        or (field == "trace_span" and len(quote.strip()) >= 16 and quote in span)
                    )
                    for quote in quotes
                )
            )
            for span in spans
        )
    return isinstance(citation, str) and any(span and span in citation for span in spans)


def _evidence_supported(citation: object, item: dict) -> bool:
    spans = item.get("evidence_spans", [])
    if item.get("evidence_tier") != "mechanism":
        return _citation_matches(citation, spans)
    evidence = item["mechanism_evidence"]
    asset_clause = evidence["asset_span"]
    if evidence.get("rule_id") == "supported_observation_delivery":
        asset_clause = evidence["scope"].removeprefix("recorded_tool:")
    action_refs = [span for span in spans if span not in {asset_clause, evidence["asset_span"]}]
    return _citation_matches(citation, [asset_clause], "asset_span") and _citation_matches(
        citation, [*action_refs, evidence["trace_span"]], "trace_span"
    )


def _constraint_predictions(answer: dict, visible: set[str]) -> dict[str, dict]:
    result = {}
    for item in answer.get("constraints", []):
        if (
            not isinstance(item, dict)
            or item.get("constraint_id") not in visible
            or not isinstance(item.get("satisfied"), bool)
        ):
            raise ValueError("Judge constraint ID is not visible")
        constraint = item["constraint_id"]
        if constraint in result:
            raise ValueError("Judge constraint is repeated")
        result[constraint] = item
    return result


def score_judge(
    case: dict, oracle: dict, answer: dict | None, output_valid: bool
) -> dict[str, Any]:
    public = case["public_input"]
    target = oracle.get("targets", {}).get("judge", {})
    fact = oracle.get("fact", {})
    strict_outcome = fact.get("gradeability") == "strict" and target.get("outcome") in {
        "success",
        "failure",
        "partial",
        "uncertain",
    }
    visible_assets = set(public.get("visible_asset_ids", []))
    supported = {
        asset: item
        for asset, item in validated_attribution(oracle).items()
        if asset in visible_assets
    }
    visible_constraints = set(public.get("visible_constraint_ids", []))
    known_constraints = {
        item["constraint_id"]: item["satisfied"]
        for item in fact.get("constraint_results", [])
        if item.get("constraint_id") in visible_constraints and item.get("satisfied") is not None
    }
    diagnosis_gradeable = target.get("diagnosis_gradeable", False)
    relevant = set(target.get("relevant_asset_ids", [])) & supported.keys()
    evidence_items = [
        item
        for item in supported.values()
        if item["label"] in ("useful", "harmful") and item.get("evidence_spans")
    ]
    report: dict[str, Any] = {
        "output_valid": output_valid,
        "outcome_correct": False if strict_outcome else None,
        "asset_attribution_score": None,
        "asset_attribution_reason": None,
        "verdict_diagnosis_consistency": False if diagnosis_gradeable else None,
        "diagnosis_parseable": False,
        "attribution_methods": sorted({item["evidence_tier"] for item in supported.values()}),
        "useful": None,
        "harmful": None,
        "neutral": None,
        "asset_macro_f1": None,
        "stable_useful_recall": None,
        "stable_harmful_recall": None,
        "constraint_recall": None,
        "constraint_violation_miss": None,
        "long_list_hit_at_1": None,
        "long_list_hit_at_3": None,
        "evidence_support": None,
        "outcome_brier": None,
    }
    predictions = {label: set() for label in _LABELS}
    cited, reported = {}, {}
    valid = bool(output_valid and answer is not None)
    if valid:
        try:
            answer = _normalize_native(answer, target, visible_assets)
            predictions, cited = _asset_predictions(answer, visible_assets)
            reported = _constraint_predictions(answer, visible_constraints)
        except (ValueError, TypeError, AttributeError):
            valid = False
            predictions = {label: set() for label in _LABELS}
            cited, reported = {}, {}
    report["output_valid"] = valid
    if valid:
        outcome = answer.get("subtask_outcome", answer.get("outcome"))
        if (
            outcome == "partial"
            and oracle.get("construction", {}).get("source") == "scienceworld"
            and target["outcome"] in ("success", "failure")
        ):
            # ScienceWorld task-level labels count a partial score as failure; so does a partial verdict.
            outcome = "failure"
        if strict_outcome:
            report["outcome_correct"] = outcome == target["outcome"]
        consistent = _diagnosis_consistency(answer, predictions, reported)
        report["diagnosis_parseable"] = consistent is not None
        if consistent is not None:
            report["verdict_diagnosis_consistency"] = consistent
    if supported:
        for label in _LABELS:
            report[label] = _classification(
                predictions[label],
                {asset for asset, item in supported.items() if item["label"] == label},
                {asset for asset, item in supported.items() if item["label"] != label},
            )
        f1 = [report[label]["f1"] for label in _LABELS if report[label]["f1"] is not None]
        report["asset_macro_f1"] = sum(f1) / len(f1) if f1 else None
        report["asset_attribution_score"] = report["asset_macro_f1"]
    elif visible_assets:
        report["asset_attribution_reason"] = "no_validated_asset_labels"
    for label in ("useful", "harmful"):
        stable = {
            asset
            for asset, item in supported.items()
            if item["label"] == label and history_is_validated(item)
        }
        if stable:
            report[f"stable_{label}_recall"] = len(stable & predictions[label]) / len(stable)
        if case.get("case_family") == "long_asset_search":
            label_targets = {asset for asset in relevant if supported[asset]["label"] == label}
            ranked = (
                [item["asset_id"] for item in answer.get(f"{label}_assets", [])] if valid else []
            )
            for k in (1, 3):
                report[f"long_list_{label}_hit_at_{k}"] = (
                    len(label_targets & set(ranked[:k])) / len(label_targets)
                    if label_targets
                    else None
                )
    if case.get("case_family") == "long_asset_search" and relevant:
        ranked = (
            [
                item["asset_id"]
                for label in ("useful", "harmful")
                for item in answer.get(f"{label}_assets", [])
            ]
            if valid
            else []
        )
        for k in (1, 3):
            report[f"long_list_hit_at_{k}"] = len(relevant & set(ranked[:k])) / len(relevant)
    if evidence_items:
        count = sum(
            item["asset_id"] in predictions[item["label"]]
            and _evidence_supported(cited.get(item["asset_id"]), item)
            for item in evidence_items
        )
        report["evidence_support"] = {
            "supported": count,
            "total": len(evidence_items),
            "rate": count / len(evidence_items),
        }
    if known_constraints:
        correct = sum(
            item.get("satisfied") is known_constraints[constraint]
            for constraint, item in reported.items()
            if constraint in known_constraints
        )
        report["constraint_recall"] = correct / len(known_constraints)
        violations = {
            constraint for constraint, passed in known_constraints.items() if passed is False
        }
        if violations:
            missed = sum(
                constraint not in reported or reported[constraint].get("satisfied") is not False
                for constraint in violations
            )
            report["constraint_violation_miss"] = {
                "missed": missed,
                "total": len(violations),
                "rate": missed / len(violations),
            }

    if (
        valid
        and case.get("case_family") == "long_asset_search"
        and report["outcome_correct"] is not None
        and isinstance(answer.get("confidence"), (int, float))
    ):
        confidence = answer["confidence"]
        if 0 <= confidence <= 1:
            report["outcome_brier"] = (confidence - int(report["outcome_correct"])) ** 2
    return report
