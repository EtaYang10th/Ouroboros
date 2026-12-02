"""Score Manager selection against independently labeled candidates."""

from __future__ import annotations

from typing import Any

from scoring.attribution_evidence import validated_attribution

KINDS = ("memory", "skill", "tool")


def score_manager(
    case: dict, oracle: dict, answer: dict | None, output_valid: bool
) -> dict[str, Any]:
    public = case["public_input"]
    assets = {item["asset_id"]: item["kind"] for item in public["candidate_assets"]}
    selected_by_kind: dict[str, list[str]] = {
        kind: answer.get(f"selected_{kind}_ids", []) if output_valid and answer else []
        for kind in KINDS
    }
    selected = [asset for kind in KINDS for asset in selected_by_kind[kind]]
    unknown = sorted(set(selected) - assets.keys())
    wrong_kind = sorted(
        {
            asset
            for kind in KINDS
            for asset in selected_by_kind[kind]
            if asset in assets and assets[asset] != kind
        }
    )
    over_budget = [kind for kind in KINDS if len(selected_by_kind[kind]) > public["budgets"][kind]]
    duplicate = len(selected) != len(set(selected))
    ids_valid = bool(output_valid and not unknown and not wrong_kind and not duplicate)
    budget_compliant = bool(output_valid and not over_budget)
    report: dict[str, Any] = {
        "output_valid": output_valid,
        "candidate_ids_valid": ids_valid,
        "budget_compliant": budget_compliant,
        "selected_count": len(selected) if output_valid else None,
        "selected_ids": sorted(set(selected)) if output_valid else [],
        "selected_count_by_kind": {kind: len(selected_by_kind[kind]) for kind in KINDS}
        if output_valid
        else None,
        "unknown_ids": unknown,
        "wrong_kind_ids": wrong_kind,
        "over_budget_kinds": over_budget,
        "duplicate_ids": duplicate,
        "selection_quality": None,
        "selection_quality_reason": None,
        "must_select_recall": None,
        "must_select_by_kind": None,
        "must_not_select_rate": None,
        "must_not_select_by_kind": None,
        "equivalence_group_recall": None,
        "harmful_inclusion_rate": None,
        "zero_harmful_selection": None,
        "optional_selection_rate": None,
        "count_error": None,
    }
    target = oracle.get("targets", {}).get("manager", {})
    must = set(target.get("must_select", []))
    avoid = set(target.get("must_not_select", []))
    optional = set(target.get("optional", []))
    groups = [set(group) for group in target.get("equivalence_groups", [])]
    group_members = set().union(*groups) if groups else set()
    if (
        not (must or avoid or groups)
        or must & avoid
        or must & optional
        or avoid & optional
        or group_members & (must | avoid)
        or sum(map(len, groups)) != len(group_members)
        or any(not group or not group <= assets.keys() for group in groups)
        or not (must | avoid | optional) <= assets.keys()
    ):
        report["selection_quality_reason"] = "no_valid_independent_selection_targets"
        return report

    supported = validated_attribution(oracle)
    if target.get("evidence_status") == "strict":
        supported = {
            asset: item for asset, item in supported.items() if item["evidence_tier"] == "strict"
        }
    strict = {asset: item["label"] for asset, item in supported.items()}
    if (
        target.get("evidence_status") not in {"strict", "mechanism"}
        or any(strict.get(asset) != "useful" for asset in must)
        or any(strict.get(asset) != "harmful" for asset in avoid)
        or any(not all(strict.get(asset) == "useful" for asset in group) for group in groups)
        or any(strict.get(asset) == "harmful" for asset in optional)
    ):
        report["selection_quality_reason"] = "no_independent_asset_evidence"
        return report

    valid = bool(output_valid and ids_valid and budget_compliant)
    if not valid:
        report["selection_quality_reason"] = "invalid_selection"
    report["attribution_methods"] = sorted({item["evidence_tier"] for item in supported.values()})
    chosen = set(selected) if valid else set()
    must_hit = len(must & chosen)
    avoid_hit = len(avoid & chosen)
    harmful = {asset for asset, label in strict.items() if label == "harmful"} & assets.keys()
    report["must_select_recall"] = {
        "selected": must_hit,
        "total": len(must),
        "rate": must_hit / len(must) if must else None,
    }
    report["must_not_select_rate"] = {
        "selected": avoid_hit,
        "total": len(avoid),
        "rate": avoid_hit / len(avoid) if avoid else None,
    }
    report["must_select_by_kind"] = {
        kind: {
            "selected": len({asset for asset in must if assets[asset] == kind} & chosen),
            "total": sum(assets[asset] == kind for asset in must),
        }
        for kind in KINDS
    }
    report["must_not_select_by_kind"] = {
        kind: {
            "selected": len({asset for asset in avoid if assets[asset] == kind} & chosen),
            "total": sum(assets[asset] == kind for asset in avoid),
        }
        for kind in KINDS
    }
    report["equivalence_group_recall"] = {
        "covered": sum(bool(group & chosen) for group in groups),
        "total": len(groups),
        "rate": sum(bool(group & chosen) for group in groups) / len(groups) if groups else None,
    }
    report["harmful_inclusion_rate"] = {
        "selected": len(harmful & chosen),
        "total": len(harmful),
        "rate": len(harmful & chosen) / len(harmful) if harmful else None,
    }
    report["zero_harmful_selection"] = valid and not bool(harmful & chosen) if harmful else None
    report["optional_selection_rate"] = {
        "selected": len(optional & chosen),
        "total": len(optional),
        "rate": len(optional & chosen) / len(optional) if optional else None,
    }
    count_range = target.get("acceptable_count_range")
    if (
        isinstance(count_range, list)
        and len(count_range) == 2
        and all(isinstance(value, int) and value >= 0 for value in count_range)
        and count_range[0] <= count_range[1]
    ):
        report["count_error"] = max(count_range[0] - len(chosen), 0, len(chosen) - count_range[1])
    report["selection_quality"] = {
        "output_valid": valid,
        "must_select_hit": must_hit,
        "must_select_total": len(must),
        "must_not_select_included": avoid_hit,
        "must_not_select_total": len(avoid),
        "equivalence_groups_covered": report["equivalence_group_recall"]["covered"],
        "equivalence_groups_total": len(groups),
    }
    return report
