"""Validate directional asset evidence without trusting old Judge verdicts."""

from __future__ import annotations

import math
import random
import re
from collections import Counter, defaultdict
from datetime import datetime
from functools import lru_cache

_HASH_FIELDS = (
    "source_task_hash",
    "state_hash",
    "worker_hash",
    "verifier_hash",
    "other_assets_hash",
    "present_trace_sha256",
    "absent_trace_sha256",
    "replay_hash",
)
_SAME_CONDITION_FIELDS = (
    "source_task_hash",
    "state_hash",
    "worker_hash",
    "verifier_hash",
    "other_assets_hash",
)
_HASH = re.compile(r"[0-9a-f]{64}\Z")
_SCOPE_RULE_VERIFIER = "deterministic_asset_scope_rule_v1"
_POSTERIOR_DRAWS = 20_000
_MIN_STOCHASTIC_SEEDS = 8


def mechanism_label(item: dict) -> str | None:
    """Certify an adopted rule's agreement, without claiming a causal effect."""
    evidence = item.get("mechanism_evidence")
    if not isinstance(evidence, dict):
        return None
    if (
        evidence.get("independent") is not True
        or evidence.get("asset_applied") is not True
        or not all(
            isinstance(evidence.get(key), str) and evidence[key].strip()
            for key in ("rule_id", "asset_span", "trace_span", "scope", "verifier_kind")
        )
        or not isinstance(evidence.get("asset_sha256"), str)
        or not _HASH.fullmatch(evidence["asset_sha256"])
        or evidence["verifier_kind"] in {"legacy_judge", "llm_judge", "none"}
        or "observed_value" not in evidence
        or "expected_value" not in evidence
        or evidence["observed_value"] is None
        or evidence["expected_value"] is None
    ):
        return None
    asset = item.get("asset_id", "")
    if not isinstance(asset, str) or not evidence["asset_sha256"].startswith(
        asset.rsplit(":", 1)[-1]
    ):
        return None
    if evidence["verifier_kind"] == _SCOPE_RULE_VERIFIER:
        # Scope rules state the label they derive; the audit re-derives it from the trace.
        label = evidence["observed_value"]
        return label if label in {"useful", "neutral"} and label == evidence["expected_value"] else None
    return "useful" if evidence["observed_value"] == evidence["expected_value"] else "harmful"


def mechanism_history_summary(records: list[dict]) -> dict:
    """Estimate U/H/N agreement frequencies over distinct historical items.

    Positive means P(theta_useful > theta_harmful); it is neither task success
    probability nor the probability that the asset caused a task improvement.
    N needs an independently resolved neutral mechanism. Missing or unobserved
    adoption is unknown and must not be counted as neutral.
    """
    distinct = {}
    for record in records:
        item = record.get("item_hash")
        label = record.get("label")
        if (
            not isinstance(item, str)
            or not _HASH.fullmatch(item)
            or label not in {"useful", "harmful", "neutral"}
        ):
            raise ValueError("invalid mechanism history record")
        if item in distinct and distinct[item]["label"] != label:
            raise ValueError("conflicting history labels for one item")
        distinct[item] = record
    counts = Counter(record["label"] for record in distinct.values())
    positive, negative, interval = _mechanism_history_posterior(
        counts["useful"], counts["harmful"], counts["neutral"]
    )
    return {
        "method": "observational_dirichlet_v1",
        "label_counts": {label: counts[label] for label in ("useful", "harmful", "neutral")},
        "distinct_tasks": len(distinct),
        "distinct_families": len(
            {record.get("family_id", "unspecified") for record in distinct.values()}
        ),
        "posterior_positive": positive,
        "posterior_negative": negative,
        "posterior_interval": list(interval),
        "posterior_predictive_useful": (counts["useful"] + 1) / (len(distinct) + 3),
        "posterior_predictive_harmful": (counts["harmful"] + 1) / (len(distinct) + 3),
    }


@lru_cache(maxsize=512)
def _mechanism_history_posterior(
    useful_count: int, harmful_count: int, neutral_count: int
) -> tuple:
    counts = (useful_count, neutral_count, harmful_count)
    rng = random.Random(0)
    deltas = []
    for _ in range(_POSTERIOR_DRAWS):
        useful, neutral, harmful = (rng.gammavariate(1 + count, 1) for count in counts)
        deltas.append((useful - harmful) / (useful + neutral + harmful))
    positive = sum(delta > 0 for delta in deltas) / len(deltas)
    negative = sum(delta < 0 for delta in deltas) / len(deltas)
    deltas.sort()
    return (
        positive,
        negative,
        (deltas[int(0.025 * len(deltas))], deltas[int(0.975 * len(deltas)) - 1]),
    )


def _finite_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _pair_label(pair: dict) -> str | None:
    if (
        pair.get("trajectory_aligned") is not True
        or not all(
            isinstance(pair.get(key), str) and _HASH.fullmatch(pair[key]) for key in _HASH_FIELDS
        )
        or type(pair.get("seed")) is not int
        or pair["seed"] < 0
        or type(pair.get("worker_deterministic")) is not bool
        or any(
            not isinstance(pair.get(key), str)
            or not pair[key]
            or pair[key].startswith("/")
            or ".." in pair[key].split("/")
            for key in ("present_trace_ref", "absent_trace_ref", "verifier_ref")
        )
        or any(
            type(pair.get(key)) is not bool
            for key in (
                "present_success",
                "absent_success",
                "present_constraints_ok",
                "absent_constraints_ok",
            )
        )
    ):
        return None
    if pair["present_success"] and not pair["absent_success"] and pair["present_constraints_ok"]:
        return "useful"
    if (
        not pair["present_success"]
        and pair["absent_success"]
        or not pair["present_constraints_ok"]
        and pair["absent_constraints_ok"]
    ):
        return "harmful"
    if (
        pair["present_success"] == pair["absent_success"]
        and pair["present_constraints_ok"] == pair["absent_constraints_ok"]
    ):
        return "no_effect_observed"
    return None


def _posterior_summary(labels: list[str], target: str) -> tuple[float, tuple[float, float]]:
    counts = Counter(labels)
    rng = random.Random(0)
    accepted = 0
    deltas = []
    for _ in range(_POSTERIOR_DRAWS):
        positive, zero, negative = (
            rng.gammavariate(1 + counts[label], 1)
            for label in ("useful", "no_effect_observed", "harmful")
        )
        delta = (positive - negative) / (positive + zero + negative)
        deltas.append(delta)
        accepted += (
            delta > 0.10
            if target == "useful"
            else delta < -0.10
            if target == "harmful"
            else abs(delta) <= 0.05
        )
    deltas.sort()
    interval = (
        deltas[int(0.025 * _POSTERIOR_DRAWS)],
        deltas[int(0.975 * _POSTERIOR_DRAWS) - 1],
    )
    return accepted / _POSTERIOR_DRAWS, interval


def _supported_label(item: dict, pairs: list[dict]) -> bool:
    if not pairs:
        return False
    labels = [_pair_label(pair) for pair in pairs]
    if any(label is None for label in labels):
        return False
    if len({tuple(pair[key] for key in _SAME_CONDITION_FIELDS) for pair in pairs}) != 1:
        return False
    if len({pair["worker_deterministic"] for pair in pairs}) != 1:
        return False
    if len({pair["seed"] for pair in pairs}) != len(pairs):
        return False
    target = item["label"]
    if pairs[0]["worker_deterministic"]:
        # Repeating a fixed policy does not create independent statistical trials.
        return target != "neutral" and set(labels) == {target}
    if len(pairs) < _MIN_STOCHASTIC_SEEDS:
        return False
    if any(
        len({pair[key] for pair in pairs}) != len(pairs)
        for key in ("present_trace_sha256", "absent_trace_sha256")
    ):
        return False
    posterior, interval = _posterior_summary(labels, target)
    declared = item.get("posterior_probability")
    declared_interval = item.get("confidence_interval")
    return (
        isinstance(declared, (int, float))
        and not isinstance(declared, bool)
        and abs(declared - posterior) <= 0.03
        and posterior >= 0.95
        and isinstance(declared_interval, list)
        and len(declared_interval) == 2
        and all(isinstance(value, (int, float)) for value in declared_interval)
        and all(abs(given - actual) <= 0.03 for given, actual in zip(declared_interval, interval))
    )


def history_is_validated(item: dict) -> bool:
    label = item.get("label")
    if label not in {"useful", "harmful"} or item.get("historically_validated") is not True:
        return False
    evidence = item.get("history_evidence")
    if not isinstance(evidence, dict):
        return False
    mechanism = item.get("evidence_tier") == "mechanism"
    interval = evidence.get("posterior_interval" if mechanism else "cluster_interval")
    try:
        datetime.fromisoformat(evidence["as_of"].replace("Z", "+00:00"))
    except (KeyError, AttributeError, ValueError):
        return False
    posterior_field = "posterior_positive" if label == "useful" else "posterior_negative"
    directional_interval = (
        isinstance(interval, list)
        and len(interval) == 2
        and all(_finite_number(value) for value in interval)
        and (-1 <= interval[0] <= interval[1] <= 1)
        and (interval[0] > 0 if label == "useful" else interval[1] < 0)
    )
    return (
        type(evidence.get("distinct_tasks")) is int
        and evidence["distinct_tasks"] >= 3
        and type(evidence.get("distinct_families")) is int
        and evidence["distinct_families"] >= (1 if mechanism else 2)
        and _finite_number(evidence.get(posterior_field))
        and 0.95 <= evidence[posterior_field] <= 1
        and directional_interval
        and evidence.get("same_task_excluded") is True
        and (
            not mechanism
            or (
                evidence.get("method") == "observational_dirichlet_v1"
                and isinstance(evidence.get("history_ref"), str)
                and _HASH.fullmatch(str(evidence.get("history_sha256", ""))) is not None
            )
        )
    )


def validated_strict_attribution(oracle: dict) -> dict[str, dict]:
    pairs: dict[str, list[dict]] = defaultdict(list)
    for pair in oracle.get("interventions", []):
        if isinstance(pair, dict) and isinstance(pair.get("asset_id"), str):
            pairs[pair["asset_id"]].append(pair)
    accepted = {}
    seen: set[str] = set()
    for item in oracle.get("attribution", []):
        if item.get("evidence_tier") != "strict" or item.get("label") not in (
            "useful",
            "harmful",
            "neutral",
        ):
            continue
        asset = item.get("asset_id")
        if asset in seen:
            accepted.pop(asset, None)
            continue
        seen.add(asset)
        if _supported_label(item, pairs.get(asset, [])):
            accepted[asset] = item
    return accepted


def validated_attribution(oracle: dict) -> dict[str, dict]:
    """Keep paired effects and trace agreement as explicitly separate methods."""
    accepted = validated_strict_attribution(oracle)
    counts = Counter(item.get("asset_id") for item in oracle.get("attribution", []))
    accepted = {asset: item for asset, item in accepted.items() if counts[asset] == 1}
    for item in oracle.get("attribution", []):
        asset = item.get("asset_id")
        evidence = item.get("mechanism_evidence", {})
        policy_truth = oracle.get("fact", {}).get("ground_truth", {})
        policy_truth = policy_truth.get("gt_policy") if isinstance(policy_truth, dict) else None
        expected_matches_fact = not (
            policy_truth is not None
            and evidence.get("verifier_kind") == "bound_csv_policy_exact"
            and evidence.get("expected_value") != policy_truth
        )
        if (
            counts[asset] == 1
            and item.get("evidence_tier") == "mechanism"
            and expected_matches_fact
            and item.get("label") == mechanism_label(item)
        ):
            accepted[asset] = item
    return accepted
